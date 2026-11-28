"""Measure each neutral-gaze iris against its own sclera on actual Cubism head poses."""
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label

from cubism_attachment import anchor, at
from cubism_doc_api import ModelDocument
from cubism_sdk_probe import probe
from cubism_verify_source_layers import image_mapping
from psd_workflow import read, sha, write
from rigging_handoff import material, project_handoff


def source_psd(project, handoff):
    pointer = project/"rigging/config/registered_psd.json"
    if pointer.is_file():
        file = Path(read(pointer)["psd"])
        if file.is_file() and sha(file) == handoff["psd_sha256"]:
            return file
    export = Path(read(project/"processed/export_manifest.json")["output"])
    row = next(r for r in read(export/"manifest.json")["files"] if r["variant"] == "base_open")
    file = (export/row["file"]).resolve()
    if not file.is_relative_to(export.resolve()) or sha(file) != handoff["psd_sha256"]:
        raise ValueError("The original neutral eye artwork must come from this approved PSD")
    return file


def eye_materials(project, doc, handoff):
    from psd_tools import PSDImage
    psd = PSDImage.open(source_psd(Path(project), handoff))
    source = {"iris": [], "white": []}
    for layer in psd.descendants():
        if layer.is_group() or not layer.is_visible():
            continue
        role = re.fullmatch(r"(iris|irides|eye_?white)(?:_(left|right|l|r))?", layer.name.strip().lower().replace(" ", "_"))
        if not role:
            continue
        image = Image.new("RGBA", psd.size)
        image.paste(layer.topil().convert("RGBA"), (layer.left, layer.top))
        signature = material(image)
        if signature:
            part = "white" if role[1].startswith("eye") else "iris"
            side = role[2][0].upper() if role[2] else None
            source[part].append((image, signature, side))
    if not source["iris"] or not source["white"]:
        return {}

    # The largest separated opaque iris components locate actual eyes in the
    # approved image; a mesh name or the producer's selected witness cannot do so.
    centers = []
    for image, signature, named in source["iris"]:
        alpha = np.asarray(image.getchannel("A"))
        components, count = label(alpha >= max(12, alpha.max()*.25))
        boxes = find_objects(components)
        areas = np.bincount(components.ravel(), minlength=count+1)[1:]
        for index in np.argsort(areas)[::-1]:
            if not areas[index] or areas[index] < .15*areas.max():
                break
            rows, columns = boxes[index]
            mask = components[rows, columns] == index+1
            y, x = np.nonzero(mask)
            weights = alpha[rows, columns][mask].astype(float)
            xy = [float(np.average(x+.5, weights=weights)+columns.start),
                  float(np.average(y+.5, weights=weights)+rows.start)]
            width = int(columns.stop-columns.start)
            if any(abs(p[0]-xy[0]) < max(width, w) for p,w,_,_ in centers):
                continue
            centers.append((xy, width, signature, named))
            if named:
                break
    if not 1 <= len(centers) <= 2:
        raise ValueError("Identify the visible iris components in the approved front PSD")
    centers.sort(key=lambda p:p[0][0])
    face = handoff["observed"]["face_box"]
    center_x = (face[0]+face[2])/2
    images = image_mapping(doc)
    matches = {}
    seen = {}
    for mesh, row in images.items():
        guid = row["model_image_guid"]
        if guid not in seen:
            seen[guid] = material(row["image"])
        fp = seen[guid]
        a,b,tx,c,d,ty = row["placement"]
        if not fp or [a,b,c,d] != [1,0,0,1] or row["optional_placement"] != [1,0,0,0,1,0]:
            continue
        box = tuple(v+s for v,s in zip(fp["box"],(tx,ty,tx,ty)))
        matches.setdefault((fp["rgba_sha256"],box), []).append(mesh)

    def locate(signatures, xy, role):
        candidates = []
        for fp in signatures:
            for mesh in matches.get((fp["rgba_sha256"],tuple(fp["box"])), []):
                try:
                    indices, weights = anchor(doc, mesh, xy)
                except ValueError:
                    continue
                candidates.append((mesh, indices.tolist(), weights.tolist()))
        if len(candidates) != 1:
            raise ValueError(f"Expected one registered {role} mesh under the visible iris at {xy}; found {len(candidates)}")
        mesh, indices, weights = candidates[0]
        return {"mesh":mesh, "vertices":indices, "weights":weights}

    sides = {}
    for index,(xy,width,iris,explicit) in enumerate(centers):
        side = ("R","L")[index] if len(centers)==2 else explicit or ("R" if xy[0]<center_x else "L")
        whites = [fp for _,fp,named in source["white"] if named in (None,side)]
        sides[side] = {"source_xy":xy, "iris_width_px":width, "iris":locate([iris],xy,"iris"),
                       "white":locate(whites,xy,"ipsilateral sclera")}
    return sides


def setup(config, sides, handoff):
    if not sides:
        return
    poses = config["poses"]
    # Compare the same delivered head/body setting with the yaw mirrored as well
    # as the existing body-only opposite. A single submitted sign can't hide a fault.
    if "combined" in poses:
        mirror = dict(poses["combined"])
        mirror["ParamAngleX"] = -mirror["ParamAngleX"]
        yaw_limits = [poses[name]["ParamAngleX"] for name in ("yaw_minus","yaw_plus")]
        mirror["ParamAngleX"] = float(np.clip(mirror["ParamAngleX"], *yaw_limits))
        poses["combined_mirrored_yaw"] = mirror
    names = [n for n in poses if n == "neutral" or n.startswith(("yaw_","pitch_","corner_","combined"))]
    mesh = {s:{k:[m[k]["mesh"]] for k in ("iris","white")} for s,m in sides.items()}
    x,y,r,b = handoff["observed"]["face_box"]
    config["eye_attachment"] = {"sides":mesh,"poses":names,"camera":[(x+r)/2,(y+b)/2,max(r-x,b-y)*1.3]}
    config["geometry_meshes"] = sorted({*config.get("geometry_meshes",[]),
                                        *(m[k]["mesh"] for m in sides.values() for k in ("iris","white"))})


def assess(spec, sides, actual, geometry):
    if not sides:
        return {"status":"no_separate_iris_and_sclera_in_approved_psd"}, []
    failures, table = [], {}
    bounds = {p["id"]:p for p in actual["definitions"]}
    ppu = actual["canvas"]["pixels_per_unit"]
    def displaced(name, point):
        verts = np.asarray(geometry[name][point["mesh"]]).reshape(-1,2)
        return at(verts, (point["vertices"],np.asarray(point["weights"])))*[ppu,-ppu]
    for side, ref in sides.items():
        measurements = {}
        neutral = actual["poses"]["neutral"]["eye_attachment"][side]
        ratio0 = neutral["iris_to_sclera_area"]
        if not ratio0 or neutral["iris_visible_px"] < 12 or neutral["sclera_support_px"] < 24:
            failures.append(f"Eye {side}: the approved open-eye iris or ipsilateral sclera was not visible at neutral")
        offset = displaced("neutral",ref["iris"])-displaced("neutral",ref["white"])
        diameter = ref["iris_width_px"]
        for name in spec["eye_attachment"]["poses"]:
            pose = actual["poses"][name]
            values = pose["actual_parameters"]
            if any(abs(values[pid]-v) > 1e-4 for pid,v in spec["poses"][name].items()):
                raise ValueError("Head/eye controls did not reach the requested SDK pose: "+name)
            gaze = ("ParamEyeBallX","ParamEyeBallY","ParamEyeSpiral","ParamPupilSmall")
            open_id = "ParamEye"+side+"Open"
            if (any(pid in bounds and abs(values[pid])>.001 for pid in gaze)
                    or open_id in bounds and values[open_id] < bounds[open_id]["max"]-.1*(bounds[open_id]["max"]-bounds[open_id]["min"])):
                if not any(pid in spec["poses"][name] for pid in (*gaze,open_id)):
                    failures.append(f"Eye {side} {name}: centered gaze and an open ordinary iris must be present at the head pose defaults")
                measurements[name] = {"status":"intentional_gaze_or_non_open_eye"}
                continue
            pixels = pose["eye_attachment"][side]
            delta = displaced(name,ref["iris"])-displaced(name,ref["white"])-offset
            drift = float(np.linalg.norm(delta))
            retention = (pixels["iris_to_sclera_area"] or 0)/ratio0 if ratio0 else None
            leak = pixels["outside_fraction"] or 0
            measurements[name] = {**pixels, "iris_visible_ratio_vs_neutral":retention, "frame":pose["frame"]+".png",
                                  "iris_minus_sclera_delta_px":delta.tolist(), "relative_drift_px":drift}
            if (drift>max(2.5,.45*diameter) or leak>max(.23,(neutral["outside_fraction"] or 0)+.17)
                    or retention is not None and retention<.5 and drift>max(1.5,.16*diameter)):
                failures.append(f"Eye {side} {name}: neutral-gaze iris drift {drift:.2f} PSD px ({diameter}px iris), "
                                f"visible iris/sclera retains {100*(retention or 0):.1f}% of neutral, {100*leak:.1f}% outside the sclera")
        table[side] = {**ref, "poses":measurements}
    return {"status":"failed" if failures else "passed", "sides":table}, failures


def audit_head(project, model, runtime, out):
    """Early automatic check on the exact native export, before the blink/physics steps."""
    from native_rig_attachments import native_source, pose_grid
    h = project_handoff(project)
    moc = native_source(model, runtime, None)
    doc = ModelDocument(model)
    sides = eye_materials(project,doc,h)
    out.mkdir(parents=True,exist_ok=False)
    report = {"model_sha256":sha(model),"moc_sha256":moc,"model3_sha256":sha(runtime),"psd_sha256":h["psd_sha256"]}
    if sides:
        available = pose_grid(doc,None)
        poses = {k:v for k,v in available.items() if k=="neutral" or k.startswith(("yaw_","pitch_","corner_","combined"))}
        spec = {"poses":poses,"capture_sliders":False}
        setup(spec,sides,h)
        spec["camera_canvas"] = spec["eye_attachment"]["camera"]
        write(out/"poses.json",spec)
        probe(runtime,out/"poses.json",out/"playback")
        actual = read(out/"playback/runtime_result.json")
        if actual["nonfinite"] or actual["load_errors"]:
            raise ValueError("Official Cubism playback had nonfinite geometry or a resource failed to load")
        geometry = {k:read(out/"playback"/v["geometry_file"]) for k,v in actual["poses"].items()}
        measured, failures = assess(spec,sides,actual,geometry)
        report["sdk_receipt_sha256"] = sha(out/"playback/probe_receipt.json")
    else:
        measured, failures = assess({},sides,{}, {})
    report.update(eye_attachment=measured,failures=failures,status="failed" if failures else "passed")
    write(out/"eye_attachment.json",report)
    return report
