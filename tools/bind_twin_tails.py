"""Bind a native scalp-and-two-tails mesh whose hanging lengths lie in front of the shoulders."""
import argparse
import copy
import hashlib
import itertools
import shutil
import subprocess
import sys
import tempfile
import uuid
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from cubism_attachment import affine, anchor, at, parents, physics, points, smooth, transform, warp_affine, zero
from cubism_doc_api import ModelDocument
from cubism_sdk_probe import probe
from cubism_verify_source_layers import image_mapping
from frozen_docs import verify_frozen_docs
from hair_turn import bend_chain, fringe_projection, scalp_blend, strand_points, strand_surface
from psd_workflow import ROOT, read, sha, write


XY = ("ParamAngleX", "ParamAngleY")
XYZ = (*XY, "ParamAngleZ")
# LEFT/RIGHT in Cubism refer to the character. Layout coordinates refer to the screen.
TAILS = (("viewer_left", "ParamTwinTailR"), ("viewer_right", "ParamTwinTailL"))


def to_parent(doc, graph, mesh, stop):
    xy = points(doc, zero(doc, doc.source(mesh)))
    parent = graph[mesh]
    while parent != stop:
        if parent is None or doc.source(parent).tag != "CWarpDeformerSource":
            raise ValueError(f"{mesh} does not share the expected head warp")
        xy = transform(xy, warp_affine(doc, doc.source(parent)))
        parent = graph[parent]
    return xy


def unmap(xy, matrix):
    return (xy - matrix[2]) @ np.linalg.inv(matrix[:2])


def similarity(source, target, xy):
    """Fit translation, rotation and uniform scale to the upper face without extrapolating shear."""
    a = source - source.mean(0)
    b = target - target.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    sign = np.sign(np.linalg.det(u @ vt))
    rotation = u @ np.diag([1.0, sign]) @ vt
    scale = (s[0] + sign * s[1]) / np.sum(a * a)
    return (xy - source.mean(0)) @ rotation * scale + target.mean(0)


def validate_layout(doc, layout):
    if layout["layout"] != "front_draped_twin_tails":
        raise ValueError("This binding requires an explicitly identified pair of front-draped tails")
    forehead = np.asarray(layout["fringe_landmarks"], dtype=float)
    if (forehead.shape != (3,2) or not np.isfinite(forehead).all()
            or not np.all(np.diff(forehead[:,0]) > 0)):
        raise ValueError("Provide matching left, center and right forehead landmarks in canvas pixels")
    if not 0 < layout["swing_degrees"] < 90:
        raise ValueError("Provide a positive, sub-right-angle tip swing")
    image = image_mapping(doc)[layout["artmesh"]]
    rgba = image["image"]
    if hashlib.sha256(rgba.tobytes()).hexdigest() != layout["embedded_rgba_sha256"]:
        raise ValueError("Recheck the hair layout on this source artwork")
    # Sample the actual embedded layer in its own registered native coordinates.
    a, b, tx, c, d, ty = image["placement"]
    if [a,b,c,d] != [1,0,0,1] or image["optional_placement"] != [1,0,0,0,1,0]:
        raise ValueError("The layout requires registered canvas pixels with unit scale and no rotation")
    alpha = np.array(rgba.getchannel("A"))
    x0, y0, x1, y1 = layout["alpha_gap"]
    lx, ly = int(tx), int(ty)
    if (tx != lx or ty != ly or not lx <= x0 < x1 <= lx+rgba.width
            or not ly <= y0 < y1 <= ly+rgba.height):
        raise ValueError("Shoulder window falls outside the embedded hair layer")
    band = alpha[y0-ly:y1-ly]
    if (band[:, x0-lx:x1-lx] >= 128).any() or not all(
            (half >= 128).any() for half in (band[:, :x0-lx], band[:, x1-lx:])):
        raise ValueError("The shoulder window must separate two visible tails. Check for real rear hair.")
    for side, _ in TAILS:
        part = layout[side]
        root, tip, shoulder = (np.array(part[k], dtype=float) for k in ("tie","tip","shoulder"))
        if not root[1] < layout["cap_bottom_y"] < shoulder[1] < tip[1]:
            raise ValueError("Verify tie, scalp bottom, shoulder and tip in canvas coordinates")
        for point in (root, tip):
            x, y = np.rint(point - [tx, ty]).astype(int)
            if not (0 <= x < rgba.width and 0 <= y < rgba.height and alpha[y,x] >= 128):
                raise ValueError(f"{side}: landmark is off the native hair")
    if not layout["viewer_left"]["tie"][0] < x0 < x1 < layout["viewer_right"]["tie"][0]:
        raise ValueError("Screen-side ties and the central shoulder gap disagree")


def measure(source, runtime, out, layout, grid):
    states = {"neutral": {}}
    states.update({f"key_{i}": dict(zip(XYZ, vals)) for i, vals in enumerate(grid) if any(vals)})
    out.mkdir()
    refs = [layout[k] for k in ("artmesh","fringe","face","shoulder_mesh","tie_mesh") if layout.get(k)]
    spec = out/"poses.json"
    write(spec,{"poses":states,"geometry_meshes":list(dict.fromkeys(refs)),"capture_sliders":False})
    playback = out/"playback"
    probe(runtime,spec,playback)
    actual = read(playback/"runtime_result.json")
    frames = [{"values":pose["parameters"],"meshes":read(playback/pose["geometry_file"])}
              for pose in actual["poses"].values()]
    path = out/"geometry.json"
    write(path,{"model_sha256":sha(source),"nonfinite":actual["nonfinite"],"canvas":actual["canvas"],"frames":frames})
    return path


def lattice_coverage(doc, branch, vertices):
    """Measure native vertices inside the actual neutral warp, including its local origin and scale."""
    matrix = warp_affine(doc,branch)
    local = unmap(vertices,matrix)
    lo, hi = local.min(0),local.max(0)
    inside = np.all(np.isfinite(local) & (local >= -1e-5) & (local <= 1+1e-5),axis=1)
    divisions = np.array([int(doc.field(branch,field).text) for field in ("col","row")])
    cells = (hi-lo)*divisions
    lattice = points(doc,zero(doc,branch))
    coverage = {"inside_vertices":int(inside.sum()),"vertex_count":len(vertices),
                "mesh_uv_bounds":[lo.tolist(),hi.tolist()],"grid_divisions":divisions.tolist(),
                "occupied_grid_cells_xy":cells.tolist(),
                "grid_uv_to_parent_local":matrix.tolist(),
                "parent_local_mesh_bounds":[vertices.min(0).tolist(),vertices.max(0).tolist()],
                "parent_local_grid_bounds":[lattice.min(0).tolist(),lattice.max(0).tolist()]}
    # The upper cap and two hanging lengths need samples on both sides and down the lengths.
    coverage["usable"] = bool(inside.all() and np.all(cells >= [2,4]))
    return local,coverage


def direction_lattice(doc, graph, mesh, head, front, vertices, xy_keys):
    parent = graph[mesh]
    branch_id = parent
    while branch_id != head and graph.get(branch_id) != head:
        if branch_id is None:
            raise ValueError("Attach the hair and fringe beneath the common head before creating their direction keys")
        branch_id = graph[branch_id]
    prior = {"id":branch_id}
    if branch_id not in (front,head):
        candidate = doc.source(branch_id)
        # Never edit a deformer that also owns another drawable.
        peers = []
        for other in graph:
            if other == mesh or doc.source(other).tag != "CArtMeshSource":
                continue
            ancestor = graph[other]
            while ancestor and ancestor != branch_id:
                ancestor = graph[ancestor]
            if ancestor:
                peers.append(other)
        if candidate.tag != "CWarpDeformerSource" or peers:
            prior.update(reason="requires_dedicated_warp",other_drawables=peers)
        else:
            forms = [p for p,_ in doc.forms(candidate)]
            if forms != [{}] and not (all(set(p)==set(XY) for p in forms)
                                      and {tuple(p[k] for k in XY) for p in forms} == xy_keys):
                raise ValueError(f"{branch_id} has additional motion keys. Start with the saved pre-hair CMO3 and its matching SDK export.")
            try:
                local,coverage = lattice_coverage(doc,candidate,vertices)
            except (ValueError,np.linalg.LinAlgError) as exc:
                prior.update(reason="noninvertible_or_curved_neutral_lattice",detail=str(exc))
            else:
                if coverage["usable"]:
                    return candidate,local,dict(coverage,strategy="kept_existing")
                prior.update(reason="insufficient_material_coverage",coverage=coverage)
    low,high = vertices.min(0),vertices.max(0)
    span = high-low
    if not np.isfinite(span).all() or np.any(span <= 0):
        raise ValueError("The two-dimensional native hair extent could not be established in its head parent")
    pad = .08*span
    rect = [*(low-pad).tolist(),*(span+2*pad).tolist()]
    ids = {doc.source_id(s) for s in doc.sources}
    names = {doc.label(s) for s in doc.sources}
    for i in itertools.count():
        suffix = str(i+1) if i else ""
        new_id,name = "NativeTwinTailXY"+suffix,"双马尾与头壳转向"+suffix
        if new_id not in ids and name not in names:
            break
    doc.apply({"op":"create_warp","id":new_id,"name":name,"parent":head,
               "rect":rect,"bezier":[3,5],"divisions":[12,20]})
    branch = doc.source(new_id)
    local,coverage = lattice_coverage(doc,branch,vertices)
    if not coverage["usable"]:
        raise ValueError(f"New native hair lattice does not cover its source mesh: {coverage}")
    strategy = "created_from_material_bounds" if branch_id in (front,head) else "replaced_unsuitable"
    return branch,local,dict(coverage,strategy=strategy,prior=prior)


def canvas_vertices(positions,canvas):
    ppu = canvas["pixels_per_unit"]
    return np.asarray(positions).reshape(-1,2)*[ppu,-ppu]+canvas["origin"]


def direction_and_swing(doc, layout, measured, grid, uses_legacy, canvas):
    mesh, fringe, front = (layout[k] for k in ("artmesh","fringe","fringe_warp"))
    graph = parents(doc)
    head = graph[front]
    rows = {}
    for frame in measured["frames"]:
        if all(k in XYZ or v == 0 for k,v in frame["values"].items()):
            rows[tuple(frame["values"].get(k,0) for k in XYZ)] = frame["meshes"]
    if set(grid) - rows.keys():
        raise ValueError("Missing official geometry for the requested yaw, pitch and roll grid")
    rest = rows[(0,0,0)]
    def world(frame, identifier):
        return canvas_vertices(frame[identifier],canvas)

    fringe_common = to_parent(doc, graph, fringe, head)
    # This independent head reference remains valid when the old tail lattice is
    # off-material, or already curved. Core gives the actual neutral hair, including
    # every transform on its old branch. Re-express it in this specific head parent.
    common_to_canvas,_ = affine(fringe_common,world(rest,fringe),.12)
    common = unmap(world(rest,mesh),common_to_canvas)
    front_obj = doc.source(front)
    front_rest = points(doc, zero(doc,front_obj))
    front_keys = {tuple(keys.get(k,0) for k in XY): points(doc,f) for keys,f in doc.forms(front_obj)}
    mesh_obj = doc.source(mesh)
    if len(doc.forms(mesh_obj)) != 1 or doc.forms(mesh_obj)[0][0]:
        raise ValueError("The hair mesh already has direct keys. Use the pre-hair source CMO3 and matching source_model3 recorded in binding.json, with a new output directory.")
    branch, local, coverage = direction_lattice(doc,graph,mesh,head,front,common,{k[:2] for k in grid})
    direction = doc.source_id(branch)
    grid_rest = points(doc,zero(doc,branch))
    grid_canvas = transform(grid_rest,common_to_canvas)
    front_canvas = transform(front_rest,common_to_canvas)
    # Preserve the exact neutral registration, including the original parent-local units.
    doc.set_ref(doc.named(mesh_obj,"targetDeformerGuid","CDeformerGuid"),doc.source_guid(branch))
    doc.apply({"op":"set_form_positions","target":mesh,"parameters":{},"space":"parent_local","positions":local.tolist()})
    face = layout["face"]
    landmarks = [anchor(doc,face,p) for p in layout["fringe_landmarks"]]
    skin0 = np.array([at(world(rest,face),landmark) for landmark in landmarks])
    garment = layout["shoulder_mesh"]
    shoulders = [anchor(doc,garment,layout[side]["shoulder"]) for side,_ in TAILS]
    split_x0, _, split_x1, _ = layout["alpha_gap"]
    right = smooth((grid_canvas[:,0] - split_x0)/(split_x1 - split_x0))
    cap_y = layout["cap_bottom_y"]
    center = (split_x0+split_x1)/2
    native = image_mapping(doc)[mesh]
    placement = native["placement"]
    lines = [strand_points(native["image"],layout[side]["tie"],layout[side]["tip"],side,center,
                           (placement[2],placement[5])) for side,_ in TAILS]
    blends = [scalp_blend(grid_canvas,line,center,cap_y)*lateral for line,lateral in zip(lines,(1-right,right))]
    forehead_span = skin0[-1,0]-skin0[0,0]
    positive = max(k[0] for k in grid)
    test = rows[positive,0,0]
    head_dx = np.mean([at(world(test,face),a)[0] for a in landmarks])-skin0[:,0].mean()
    body_dx = np.mean([(at(world(test,garment),a)-at(world(rest,garment),a))[0] for a in shoulders])
    yaw_orientation = 1 if head_dx>=body_dx else -1
    branch_forms = []
    fringe_forms = []
    neutral_branch = len(doc.forms(branch))==1
    for key in grid:
        xy_params = dict(zip(XY,key[:2]))
        tail_goal = grid_rest
        front_goal = front_rest
        if any(key):
            fr = rows[key]
            reference, _ = affine(front_rest, front_keys.get(key[:2], front_rest), .003)
            parent_to_world, _ = affine(transform(fringe_common,reference),world(fr,fringe),.15)
            skin = np.array([at(world(fr,face),landmark) for landmark in landmarks])
            yaw = np.deg2rad(key[0]*yaw_orientation)
            pitch = np.deg2rad(key[1])
            def cap_position(points):
                projected = fringe_projection(points,skin0,yaw,pitch)
                return similarity(skin0,skin,projected)
            if key[2] == 0:
                front_goal = unmap(cap_position(front_canvas),parent_to_world)
            cap = cap_position(grid_canvas)
            target = cap.copy()
            straight = rows[0,key[1],key[2]]
            skin_straight = np.array([at(world(straight,face),a) for a in landmarks])
            for line, blend, shoulder in zip(lines,blends,shoulders):
                root = cap_position(line[:1])[0]
                root0, end0 = similarity(skin0,skin_straight,fringe_projection(line[[0,-1]],skin0,0,pitch))
                free_dx = .7*(root0[0]-line[0,0])+.3*(end0[0]-line[-1,0])
                shoulder_dx = (at(world(fr,garment),shoulder)-at(world(straight,garment),shoulder))[0]
                if yaw:
                    sign = np.sign(yaw)
                    free_dx += sign*min(sign*shoulder_dx,0) - .36*forehead_span*np.sin(yaw)
                bent = bend_chain(line,root,free_dx)
                target += blend[:,None]*(strand_surface(grid_canvas,line,bent)-cap)
            tail_goal = unmap(target,parent_to_world)
        if key[2] == 0:
            fringe_forms.append({"parameters":xy_params,"template_parameters":{} if len(front_keys)==1 else xy_params,
                                 "positions":front_goal.tolist()})
        template = {} if neutral_branch else xy_params
        branch_forms.append({"parameters":dict(zip(XYZ,key)),"template_parameters":template,"positions":tail_goal.tolist()})
    axes = {axis:sorted({k[i] for k in grid}) for i,axis in enumerate(XYZ)}
    doc.apply({"op":"set_keyform_grid","target":front,"keys":{axis:axes[axis] for axis in XY},
               "forms":fringe_forms,"space":"parent_local"})
    doc.apply({"op":"set_keyform_grid","target":direction,"keys":axes,"forms":branch_forms,"space":"parent_local"})

    # The two controls address disjoint visible material below the cap. No
    # texture cut or new pixels are required, including along antialiased edges.
    mesh_canvas = world(rest,mesh)
    local_to_canvas,_ = affine(local,mesh_canvas,.12)
    side_r = smooth((mesh_canvas[:,0]-split_x0)/(split_x1-split_x0))
    template = "ParamHairSide" if "ParamHairSide" in doc.parameters else "ParamAngleX"
    for side,pid in TAILS:
        name = "左马尾" if side == "viewer_right" else "右马尾"
        doc.apply({"op":"create_parameter","parameter":pid,"name":name,"template":template,
                   "minValue":-1,"maxValue":1,"defaultValue":0})
    swing = {pid:[-1,0,1] for _,pid in TAILS}
    if uses_legacy:
        swing["ParamHairBack"] = [-1,0,1]
        doc.apply({"op":"set_parameter_label","parameter":"ParamHairBack","name":"双马尾合摆"})
    forms = []
    for values in itertools.product(*swing.values()):
        params = dict(zip(swing,values))
        delta = np.zeros_like(mesh_canvas)
        for (side,pid),lateral in zip(TAILS,(1-side_r,side_r)):
            tie = np.array(layout[side]["tie"])
            weight = lateral*smooth((mesh_canvas[:,1]-cap_y)/(layout[side]["tip"][1]-cap_y))
            angle = np.deg2rad(layout["swing_degrees"]*np.clip(params[pid]+params.get("ParamHairBack",0),-1,1))
            rotation = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
            v = mesh_canvas-tie
            delta += weight[:,None]*(v@rotation-v)
        form = local + delta@np.linalg.inv(local_to_canvas[:2])
        forms.append({"parameters":params,"template_parameters":{},"positions":form.tolist()})
    doc.apply({"op":"set_keyform_grid","target":mesh,"keys":swing,"forms":forms,"space":"parent_local"})
    written = points(doc,zero(doc,mesh_obj))
    neutral = transform(transform(written,warp_affine(doc,branch)),common_to_canvas)
    neutral_error = float(np.max(np.linalg.norm(neutral-mesh_canvas,axis=1)))
    if not np.isfinite(neutral_error) or neutral_error > .05:
        raise ValueError(f"Reparenting moved neutral native hair vertices by {neutral_error} canvas pixels")
    coverage.update(warp=direction,parent=head,source_mesh_parent=graph[mesh],parent_type=doc.source(head).tag,
                    parent_local_to_canvas=common_to_canvas.tolist(),
                    neutral_roundtrip_max_canvas_px=neutral_error,embedded_rgba_sha256=layout["embedded_rgba_sha256"])
    return coverage


def paired_physics(original, layout, remove_old):
    baseline = physics({"physics_scales":[1,1,1]})
    data = copy.deepcopy(original) if original else {"Version":3,"Meta":copy.deepcopy(baseline["Meta"]),"PhysicsSettings":[]}
    settings = data["PhysicsSettings"]
    names = {r["Id"]:r["Name"] for r in data["Meta"]["PhysicsDictionary"]}
    old = next((g for g in settings if [o["Destination"]["Id"] for o in g["Output"]] == ["ParamHairBack"]),None)
    if remove_old and old:
        settings.remove(old)
    length = [np.linalg.norm(np.array(layout[s]["tip"])-layout[s]["tie"]) for s,_ in TAILS]
    for (side,pid),lever in zip(TAILS,length):
        group = copy.deepcopy(old or baseline["PhysicsSettings"][-1])
        group["Id"] = "TwinTailPhysics"+pid[-1]
        group["Output"][0]["Destination"]["Id"] = pid
        for v in group["Vertices"][1:]:
            v["Delay"] = min(1, v["Delay"]*float(np.sqrt(lever/np.mean(length))))
        settings.append(group)
        names[group["Id"]] = "左马尾" if side=="viewer_right" else "右马尾"
    data["Meta"].update(PhysicsSettingCount=len(settings),TotalInputCount=sum(len(g["Input"]) for g in settings),
                        TotalOutputCount=sum(len(g["Output"]) for g in settings),VertexCount=sum(len(g["Vertices"]) for g in settings),
                        PhysicsDictionary=[{"Id":g["Id"],"Name":names[g["Id"]]} for g in settings])
    return data


def checked_file(root, name):
    path = (root/name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Invalid runtime reference {name}")
    return path


def preserve_programs(original, target):
    """Retain the published motion/expression groups and their files on the newly exported moc."""
    src, dst = read(original), read(target)
    refs = {**src["FileReferences"],**dst["FileReferences"]}
    def files(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, list):
            for entry in value:
                yield from files(entry)
        elif isinstance(value, dict):
            for key,entry in value.items():
                if key in ("File","Sound") or isinstance(entry,(list,dict)):
                    yield from files(entry)
    for kind,value in src["FileReferences"].items():
        if kind in dst["FileReferences"]:
            continue
        for name in files(value):
            actual = checked_file(original.parent,name)
            path = target.parent/name
            path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists() and sha(path)!=sha(actual):
                raise ValueError(f"Runtime asset name collision: {name}")
            shutil.copyfile(actual,path)
    write(target,{**src,**dst,"FileReferences":refs})


def verify_exported_neutral(model,runtime,layout,source_geometry,source_canvas,out):
    mesh = layout["artmesh"]
    artwork = image_mapping(ModelDocument(model))[mesh]["image"]
    if hashlib.sha256(artwork.tobytes()).hexdigest()!=layout["embedded_rgba_sha256"]:
        raise ValueError(f"Native export changed the embedded hair material {mesh}")
    out.mkdir()
    spec = out/"poses.json"
    write(spec,{"poses":{"neutral":{}},"geometry_meshes":[mesh],"capture_sliders":False})
    probe(runtime,spec,out/"playback")
    actual = read(out/"playback/runtime_result.json")
    frame = read(out/"playback"/actual["poses"]["neutral"]["geometry_file"])
    source = next(row for row in source_geometry["frames"] if not any(row["values"].values()))
    old = canvas_vertices(source["meshes"][mesh],source_canvas)
    new = canvas_vertices(frame[mesh],actual["canvas"])
    if new.shape != old.shape or actual["nonfinite"] or actual["load_errors"]:
        raise ValueError("Native SDK export did not reproduce the complete neutral hair mesh")
    error = float(np.max(np.linalg.norm(new-old,axis=1)))
    if not np.isfinite(error) or error > .05:
        raise ValueError(f"Official SDK neutral hair moved by {error} canvas pixels after reparenting")
    return {"vertex_count":len(new),"max_canvas_px":error,
            "sdk_receipt_sha256":sha(out/"playback/probe_receipt.json")}


def run(source, runtime, layout_path, output, measurements=None):
    snapshot = verify_frozen_docs()
    doc, layout = ModelDocument(source), read(layout_path)
    validate_layout(doc,layout)
    original_sha = sha(source)
    refs = read(runtime)["FileReferences"]
    native = read(runtime.parent/"export_receipt.json")
    hashes = {item["path"]:item["sha256"] for item in native["outputs"]}
    if native["source_sha256"] != original_sha or sha(checked_file(runtime.parent,refs["Moc"])) != hashes[refs["Moc"]]:
        raise ValueError("CMO3 and native runtime export must be the same version")
    original_physics = read(checked_file(runtime.parent,refs["Physics"])) if "Physics" in refs else None
    old_keys = [keys for keys,_ in doc.forms(doc.source(layout["fringe_warp"]))]
    if old_keys == [{}]:
        face = doc.source(layout["face"])
        graph = parents(doc)
        while face is not None:
            old_keys = [keys for keys,_ in doc.forms(face)]
            if len(old_keys)==9 and all(set(keys)==set(XY) for keys in old_keys):
                break
            parent = graph.get(doc.source_id(face))
            face = doc.source(parent) if parent else None
    if not all(set(keys)==set(XY) for keys in old_keys):
        raise ValueError("Use a dedicated neutral fringe warp under the head and complete the native facial XY grid first")
    xy_grid = [tuple(keys[k] for k in XY) for keys in old_keys]
    if len(xy_grid)!=9 or len(set(xy_grid))!=9 or (0,0) not in xy_grid:
        raise ValueError("Expected the current native head-turn grid")
    roll = doc.parameters["ParamAngleZ"]
    low, high = (float(doc.field(roll,k).text) for k in ("minValue","maxValue"))
    if not low < 0 < high or float(doc.field(roll,"defaultValue").text)!=0:
        raise ValueError("Expected a centered head-roll axis")
    grid = [(x,y,z) for x,y in xy_grid for z in (low,low/2,0,high/2,high)]
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp, ExitStack() as cleanup:
        # A Windows private temp directory has a protected ACL. Publish from a
        # normal sibling so the model, receipt and descendants inherit their project access.
        stage = output.parent / ("." + output.name + "." + uuid.uuid4().hex + ".pending")
        stage.mkdir()
        cleanup.callback(shutil.rmtree, stage, ignore_errors=True)
        measured_path = measurements or measure(source,runtime,stage/"measurements",layout,grid)
        measured = read(measured_path)
        if measured["model_sha256"]!=original_sha or measured.get("nonfinite")!=0:
            raise ValueError("Geometry must come from this version of the running model")
        other_rear = [doc.source_id(o) for o in doc.sources if o.tag!="CPartSource" and doc.source_id(o)!="NativeRearSway"
                      and any("ParamHairBack" in k for k,_ in doc.forms(o))]
        legacy = "ParamHairBack" in doc.parameters and not other_rear
        export = read(runtime.parent/"native_settings.json")
        canvas = measured.get("canvas",{"pixels_per_unit":export["pixels_per_unit"],"origin":export["origin_pixels"]})
        coverage = direction_and_swing(doc,layout,measured,grid,legacy,canvas)
        authored = Path(temp)/"authored.cmo3"
        doc.write_new(authored)
        settings = stage/"twin_tails.physics3.json"
        write(settings,paired_physics(original_physics,layout,legacy))
        model = stage/"TwinTails.cmo3"
        command = [sys.executable,"-B",str(ROOT/"tools/cubism_physics_import.py"),str(authored),
                   "--physics",str(settings),"--output",str(model),"--heap-gb","4"]
        if original_physics:
            command.append("--replace-existing")
        subprocess.run(command,check=True)
        sdk = stage/"native_export"
        subprocess.run([sys.executable,"-B",str(ROOT/"tools/cubism_native_export.py"),str(model),
                        "--output-dir",str(sdk),"--pixels-per-unit",str(export["pixels_per_unit"]),
                        "--origin",*map(str,export["origin_pixels"]),"--heap-gb","4"],check=True)
        packaged = stage/"runtime"
        shutil.copytree(sdk,packaged,ignore=shutil.ignore_patterns("*.log","export_receipt.json","native_settings.json"))
        preserve_programs(runtime,packaged/"TwinTails.model3.json")
        coverage["sdk_neutral"] = verify_exported_neutral(
            model,packaged/"TwinTails.model3.json",layout,measured,canvas,stage/"neutral_registration")
        if sha(source)!=original_sha:
            raise ValueError("Source changed while preparing the candidate")
        write(stage/"binding.json",{"source":str(source.resolve()),"source_sha256":original_sha,
              "source_model3":str(runtime.resolve()),"source_model3_sha256":sha(runtime),"frozen":snapshot,
              "layout":layout,"layout_sha256":sha(layout_path),"measurements_sha256":sha(measured_path),
              "direction_warp_coverage":coverage,
              "model":"TwinTails.cmo3","model_sha256":sha(model),"runtime":"runtime/TwinTails.model3.json",
              "files":{str(f.relative_to(packaged)):sha(f) for f in packaged.rglob("*") if f.is_file()},
              "rear_curtain":"not_applicable","independent_tail_parameters":[pid for _,pid in TAILS],
              "other_rear_parameter_users":other_rear,"visual_acceptance":False})
        stage.rename(output)
    return output/"TwinTails.cmo3"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,epilog=(
        "Layout JSON: layout=front_draped_twin_tails; artmesh, fringe, tie_mesh, face, shoulder_mesh and "
        "fringe_warp are current Cubism IDs. Supply embedded_rgba_sha256, alpha_gap=[x0,y0,x1,y1], "
        "cap_bottom_y, three fringe_landmarks from screen left to right, and swing_degrees. "
        "viewer_left and viewer_right each contain tie, shoulder and tip as [x,y] in source canvas pixels."))
    for flag in ("source","runtime","layout","output"):
        parser.add_argument("--"+flag,type=Path,required=True)
    parser.add_argument("--measurements",type=Path,help="Optional same-version Core geometry at the nine XY poses and five head-roll values")
    args = parser.parse_args()
    print(run(args.source.resolve(),args.runtime.resolve(),args.layout.resolve(),args.output.resolve(),args.measurements))
