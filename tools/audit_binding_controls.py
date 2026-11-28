"""Verify native-front controls on the exported MOC with official Cubism Core/Framework.

Every axis is driven with motion and physics switched off in a fixed camera.
The renderer repeats each exposure with its intended drawables hidden to measure
their actual contribution under clipping and occlusion. Motion and physics are
then exercised separately on the unmodified, byte-identified delivery.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from cubism_attachment import points
from cubism_doc_api import ModelDocument
from cubism_sdk_probe import probe
from cubism_verify_source_layers import image_mapping
from frozen_docs import verify_frozen_docs
from indexed_expression_parts import import_size
from library_assets import LIBRARY, read_index
from native_rig_attachments import native_source
from psd_workflow import read, sha, write
from rigging_handoff import material, project_handoff


def texture_id(image):
    item = material(image)
    return item["rgba_sha256"] if item else None


def indexed_materials(canvas):
    signatures = {}
    index = read_index()
    for asset in index["assets"]:
        if asset["id"] not in ("cheek-blush-v1", "spiral-eye-v1", "mouth-art-v1"):
            continue
        root = LIBRARY / asset["path"]
        manifest = read(root / "manifest.json")
        for view in manifest["sets"]:
            if view["yaw"] or view["pitch"]:
                continue
            parts = view.get("parts_bottom_to_top", [])
            for state in view.get("states", {}).values():
                parts = [*parts, *(p for p in state["parts"] if p["representation"] == "raw")]
            for part in parts:
                path = root / part["png"]
                if sha(path) != (part.get("png_sha256") or part["sha256"]):
                    raise ValueError(f"Indexed expression artwork has changed: {path}")
                with Image.open(path) as source:
                    image = source.convert("RGBA")
                working = import_size(canvas, image.size)
                if working != image.size:
                    image = image.resize(working, Image.Resampling.LANCZOS)
                signatures[texture_id(image)] = part["slot"]
    return signatures


def material_groups(project, doc, handoff):
    """Match actual embedded pixels; do not accept an arbitrary drawable called 'brow'."""
    manifest = read(project / "artwork/layers.json")
    fingerprints = {}
    for layer in manifest["layers"]:
        path = (project / layer["source"]).resolve()
        if not path.is_relative_to(project) or sha(path) != layer["image_sha256"]:
            raise ValueError(f"Source no longer matches registered material {layer['slot']}")
        with Image.open(path) as image:
            fingerprints[texture_id(image.convert("RGBA"))] = layer["slot"]
    fingerprints.update(indexed_materials(handoff["canvas"]))
    for slot,material_record in (handoff.get("collar_planes") or {}).get("result",{}).items():
        fingerprints[material_record["rgba_sha256"]]=slot
    groups = {}
    records = {}
    seen = {}
    for mesh, row in image_mapping(doc).items():
        guid = row["model_image_guid"]
        if guid not in seen:
            seen[guid] = texture_id(row["image"])
        slot = fingerprints.get(seen[guid])
        if slot:
            groups.setdefault(slot, []).append(mesh)
            records[mesh] = {"slot": slot, "rgba_sha256": seen[guid]}
    for slot in ("brow", "lash", "iris", "eye_white", "handwear", "legwear", "footwear"):
        meshes = groups.get(slot, [])
        if len(meshes) == 2:
            # Character left is screen right. Split by the original PSD mesh,
            # independently of deformer names and the rig's current face pose.
            ordered = sorted(meshes, key=lambda m: float(np.median(points(doc, doc.source(m))[:, 0])))
            groups[slot+"_R"], groups[slot+"_L"] = [[m] for m in ordered]
    for side, long_name in (("L", "left"), ("R", "right")):
        for slot in ("brow", "lash", "iris", "eye_white", "handwear", "legwear", "footwear"):
            if slot+"_"+long_name in groups:
                groups.setdefault(slot+"_"+side, groups[slot+"_"+long_name])
        for mesh in groups.get("spiral_eye", []):
            if mesh.lower().endswith(("_"+side.lower(), "_"+long_name)):
                groups.setdefault("spiral_eye_"+side, []).append(mesh)
    return groups, records


def plan_controls(doc, handoff, groups, project):
    params = {pid: [float(doc.field(obj, key).text) for key in ("minValue", "defaultValue", "maxValue")]
              for pid, obj in doc.parameters.items()}
    width, height = handoff["canvas"]
    box = handoff["observed"]["face_box"]
    cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
    face = [cx, cy, max(box[2]-box[0], box[3]-box[1])*1.4]
    hair = [cx, cy+.25*face[2], max(face[2]*2, height*.32)]
    full = [width/2, height/2, max(width, height)*1.06]
    tests, rules, required = [], {}, set()
    source_rows={row["slot"]:row for row in read(project/"artwork/layers.json")["layers"]}
    def supports(slots):
        return any(slot in source_rows for slot in slots)
    def paired(slot):
        return ("split_x" in source_rows.get(slot,{}) or
                supports((slot+"_left",slot+"_right")) or slot+"_L" in groups and slot+"_R" in groups)

    def ids(slots):
        return list(dict.fromkeys(mesh for slot in slots for mesh in groups.get(slot, [])))

    def add(pid, sets, *, kind="movement", view=face, extra=(), context=None, required_here=True, isolated=True):
        if required_here:
            required.add(pid)
        if pid not in params:
            return
        context = {k:v for k,v in (context or {}).items() if k in params}
        targets = {label: ids(slots) for label,slots in sets.items()}
        minimum, default, maximum = params[pid]
        endpoints = [v for v in (minimum, maximum) if abs(v-default)>1e-7]
        values = sorted({*(float((default+v)/2) for v in endpoints), *endpoints})
        rules[pid] = {"kind": kind, "sets": targets, "bounds": params[pid], "endpoints": endpoints}
        tests.append({"parameter": pid, "camera": view, "groups": {k:v for k,v in targets.items() if v},
                      "allowed": list(dict.fromkeys([*ids(extra), *(i for meshes in targets.values() for i in meshes)])),
                      "values": values, "isolated": isolated, "context": context})

    eyes = sorted({s for s in groups if s in ("lash", "iris", "eye_white", "spiral_eye", "pupil")
                   or s.startswith(("lash_", "iris_", "eye_white_", "spiral_eye_", "pupil_"))})
    mouth_art = ["mouth_inner", "tongue", "teeth_upper", "lip_lower", "lip_upper"]
    garment = ["topwear", "skirt_front", "skirt_back", "bottomwear", "skirt", "outerwear_back"]
    has_eyes = supports(("iris","iris_left","iris_right","eye_white","eye_white_left","eye_white_right","lash"))
    for suffix in ("X","Y","Z"):
        add("ParamAngle"+suffix, {"head": ["face"]}, isolated=False)
        add("ParamBodyAngle"+suffix, {"torso": ["topwear"]}, view=full, isolated=False)
    add("ParamBreath", {"chest": ["topwear"]}, view=full, isolated=False)
    for side in ("L","R"):
        side_parts = [slot+"_"+side for slot in ("lash","iris","eye_white","spiral_eye","pupil")]
        add("ParamEye"+side+"Open", {"lid": ["lash_"+side]}, extra=side_parts, required_here=has_eyes)
        add("ParamEye"+side+"Smile", {"lid": ["lash_"+side]}, kind="lid_shape", extra=side_parts,
            context={"ParamEye"+side+"Open": .55}, required_here=has_eyes)
        for suffix, kind in (("X","x"),("Y","y"),("Angle","tilt"),("Form","arch")):
            add("ParamBrow"+side+suffix, {"brow": ["brow_"+side]}, kind=kind, required_here=supports(("brow","brow_left","brow_right")))
        for pid,slot in (("ParamArm","handwear"),("ParamLeg","legwear")):
            extra = ["footwear_"+side, "sock_back_"+side] if slot == "legwear" else ["held_object_"+side]
            add(pid+side, {slot:[slot+"_"+side]}, extra=extra, view=full, required_here=paired(slot))
    both_iris = {s:["iris_"+s, "pupil_"+s] for s in ("L","R")}
    for axis in ("X","Y"):
        add("ParamEyeBall"+axis, both_iris, kind=axis.lower(), extra=eyes, required_here=has_eyes)
    add("ParamPupilSmall", both_iris, kind="pupil", extra=eyes, required_here=has_eyes)
    add("ParamEyeSpiral", {side:["spiral_eye_"+side] for side in ("L","R")}, kind="switch", extra=eyes, required_here=has_eyes)
    add("ParamMouthOpenY", {"oral_cavity": ["mouth_inner"]}, extra=["mouth",*mouth_art])
    add("ParamMouthForm", {"mouth": ["mouth",*mouth_art]}, context={"ParamMouthOpenY":.55})
    add("ParamCheek", {side:["cheek_blush_"+side,"cheek_lines_"+side] for side in ("L","R")})
    hairs = ["hair_front", "hair_side", "hair_back", "rear_hair", "headwear"]
    add("ParamHairFront", {"fringe": ["hair_front"]}, view=hair, extra=hairs, required_here=supports(("hair_front",)))
    side_kind="movement" if groups.get("hair_side") else "outer_locks"
    add("ParamHairSide", {"side_locks": ["hair_side"] if groups.get("hair_side") else ["hair_front"]},
        kind=side_kind,view=hair,extra=hairs,required_here=supports(("hair_front","hair_side","hair_back","rear_hair")))
    add("ParamHairBack", {"long_hair": ["hair_back","rear_hair"]}, view=hair, extra=hairs, required_here=supports(("hair_back","rear_hair")))
    if handoff["hair_layout"]=="front_draped_twin_tails":
        for side in ("L","R"):
            add("ParamTwinTail"+side, {"strand":["hair_back"]}, view=hair, extra=hairs)
    add("ParamClothSway", {"garment": garment}, view=full, required_here=supports(garment))
    # Explicit mappings cover additional controls published by a particular model.
    path=project/"rigging/config/control_semantics.json"
    aliases=read(path) if path.is_file() else {}
    optional={"ParamEyeBallForm": ["iris"], "ParamShoulderY": ["topwear"], "ParamBaseX": ["topwear","legwear"],
              "ParamBaseY": ["topwear","legwear"], "ParamHairFluffy": hairs}
    for pid in params.keys()-rules.keys():
        slots = optional.get(pid) or aliases.get(pid)
        if isinstance(slots,list) and slots and all(isinstance(s,str) and s in groups for s in slots):
            add(pid,{"selected":slots},view=full,required_here=False,isolated=False)
    return tests, rules, sorted(required), sorted(params.keys()-rules.keys())


def combination_spec(doc, handoff, groups):
    # Use the same registered front for close-ups and the witnesses. Absolute
    # screen positions and imported IDs may differ between fresh productions.
    box=handoff["observed"]["face_box"]
    camera=[(box[0]+box[2])/2,(box[1]+box[3])/2,max(box[2]-box[0],box[3]-box[1])*1.28]
    poses,views={},{}
    eyes={f"{name}_{side}":groups.get(f"{slot}_{side}",[]) for side in ("L","R")
          for name,slot in (("iris","iris"),("white","eye_white"),("lid","lash"),("spiral","spiral_eye"))}
    mouth={slot:groups.get(slot,[]) for slot in ("mouth","mouth_inner","teeth_upper","tongue","lip_lower","lip_upper")}
    def pose(name,values,materials):
        if set(values)<=doc.parameters.keys():
            poses[name]=values
            views[name]={"camera":camera,"groups":{k:v for k,v in materials.items() if v}}
    def bound(pid,which):
        return float(doc.field(doc.parameters[pid],which+"Value").text)
    pose("neutral",{},eyes)
    for side,long_name in (("L","left"),("R","right")):
        opened="ParamEye"+side+"Open"
        pose("blink_"+long_name+"_half",{opened:.5},eyes)
        pose("blink_"+long_name+"_closed",{opened:0},eyes)
        pose("blink_"+long_name+"_return",{},eyes)
        pose("smile_"+long_name+"_closed",{opened:0,"ParamEye"+side+"Smile":1},eyes)
    pose("spiral",{"ParamEyeSpiral":1},eyes)
    pose("spiral_closed",{"ParamEyeSpiral":1,"ParamEyeLOpen":0,"ParamEyeROpen":0},eyes)
    pose("spiral_before",{"ParamEyeSpiral":.49},eyes)
    pose("spiral_after",{"ParamEyeSpiral":.51},eyes)
    for sign,side in ((-1,"left"),(1,"right")):
        if not {"ParamAngleX","ParamAngleY"}<=doc.parameters.keys():
            break
        xv=bound("ParamAngleX","min" if sign<0 else "max")
        yv=bound("ParamAngleY","max" if sign<0 else "min")
        for name in ("L","R"):
            pose("turn_"+side+"_blink_"+name,{"ParamAngleX":xv,"ParamEye"+name+"Open":0},eyes)
        combined={"ParamAngleX":xv*.8,"ParamAngleY":yv*.5,"ParamBreath":1,
                  "ParamEyeBallX":sign,"ParamEyeBallY":-sign}
        if "ParamBodyAngleZ" in doc.parameters:
            combined["ParamBodyAngleZ"]=bound("ParamBodyAngleZ","max" if sign<0 else "min")*.7
        pose("combined_expression_"+side,{**combined,"ParamEyeSpiral":1,"ParamEyeLOpen":.65},eyes)
        pose("pupil_gaze_"+side,{**combined,"ParamPupilSmall":1},eyes)
    for name,opened,form in (("mouth_closed",0,0),("mouth_small",.2,0),("mouth_mid",.55,0),
                             ("mouth_open",1,0),("mouth_smile",.55,1),("mouth_frown",.55,-1),
                             ("mouth_return",0,0)):
        pose(name,{"ParamMouthOpenY":opened,"ParamMouthForm":form},mouth)
    return poses,views


def group_response(kind, row, meshes, geometry):
    # A visible change of four 8-bit levels over at least a few output pixels
    # excludes nearly transparent triangles. Face controls are shot close up.
    if row["pixels"] < 4 or row["max_delta"] < 6:
        return False
    metrics = [geometry[mesh] for mesh in meshes]
    if kind == "x" or kind == "y":
        along, across = ("mean_dx","mean_dy") if kind=="x" else ("mean_dy","mean_dx")
        return any(abs(m[along]) > max(.08, .85*abs(m[across])) for m in metrics)
    if kind in ("tilt","arch"):
        return any(abs(m[kind]) > max(.08, .002*m["width"]) for m in metrics)
    if kind == "lid_shape":
        return any(max(abs(m["arch"]),abs(m["height_delta"]),abs(m["tilt"]))>.08 for m in metrics)
    if kind == "pupil":
        return any(m["max"]>.08 and m["radial_delta"]<-.025 and (m["boundary_p95"]<m["max"]*.6 or
                   mesh.lower().find("pupil")>=0) for mesh,m in zip(meshes,metrics))
    if kind == "outer_locks":
        return any(m["edge_p90"] > max(.08,m["center_p90"]*1.1) for m in metrics)
    return any(m["max"]>.04 or abs(m["opacity_after"]-m["opacity_before"])>.01 for m in metrics)


def assess(result, rules, required, unmapped):
    actual={v["id"]:v for v in result["definitions"]}
    failures=[f"{pid}: required control is absent from the exported MOC" for pid in required if pid not in actual]
    failures.extend(f"{pid}: map this published control to its registered PSD material slots in rigging/config/control_semantics.json" for pid in unmapped)
    controls={}
    for pid,rule in rules.items():
        record=result.get("control_tests",{}).get(pid)
        issues=[]
        if pid not in actual or not record:
            issues.append("official MOC has no measurements for this editable control")
        else:
            sdk=actual[pid]
            if not np.allclose([sdk["min"],sdk["default"],sdk["max"]],rule["bounds"],rtol=0,atol=1e-4):
                issues.append("CMO and MOC ranges differ")
            samples=record["samples"]
            for label,meshes in rule["sets"].items():
                if not meshes:
                    issues.append(f"missing registered artwork for {label}")
                    continue
                ends=[s for s in samples if any(abs(s["value"]-v)<1e-5 for v in rule["endpoints"])]
                for s in ends:
                    if not group_response(rule["kind"],s["groups"][label],meshes,s["geometry"]):
                        issues.append(f"{label} has no expected visible {rule['kind']} at {s['value']:g} ({s['frame']}.png)")
                if len(rule["endpoints"])==2 and rule["kind"] in ("x","y","tilt","arch") and len(ends)==2:
                    key={"x":"mean_dx","y":"mean_dy"}.get(rule["kind"],rule["kind"])
                    if not any(ends[0]["geometry"][m][key]*ends[1]["geometry"][m][key]<0 for m in meshes):
                        issues.append(f"the two {label} endpoints have the same direction")
            for s in samples:
                if any(abs(s["actual_parameters"][k]-v)>1e-4 for k,v in {**record["context"],pid:s["value"]}.items()):
                    issues.append("actual SDK parameter state differs from its fixed control context")
                if s["unexpected"]:
                    ids=", ".join(x["id"] for x in s["unexpected"][:5])
                    issues.append(f"{s['frame']}.png also drives unrelated geometry/opacity ({ids})")
                    break
        controls[pid]={"passed":not issues,"issues":issues,"measurement":record}
        failures.extend(f"{pid}: {issue}" for issue in issues)
    return controls,failures


def playback_checks(result, metadata, required):
    failures=[]
    if result.get("load_errors") or result.get("nonfinite") or result.get("flipped_triangles"):
        failures.append("SDK loading error, nonfinite coordinates or inverted triangles during playback")
    if result.get("source_pixels_modified") or result.get("texture_downsampled"):
        failures.append("The runtime did not replay the supplied full-resolution sources")
    refs=metadata["FileReferences"]
    groups={g["Name"]:g["Ids"] for g in metadata.get("Groups",[]) if g.get("Target")=="Parameter"}
    if {"ParamEyeLOpen","ParamEyeROpen"}-set(groups.get("EyeBlink",[])) or "ParamMouthOpenY" not in groups.get("LipSync",[]):
        failures.append("Bind both real eyelids in EyeBlink and the opening control in LipSync")
    idle=[m for m in result["motions"] if m["group"].lower()=="idle" and m["official_loop_enabled"] and
          len(m["samples"])>1 and m["samples"][-1]["time"]>=2*m["duration"] and
          "ParamBreath" in m["changed_parameters"] and m["geometry"]>.08]
    if not idle:
        failures.append("Official playback requires a visible looping idle breathing across two wrap points")
    physics=result.get("physics") or {}
    if any(p.startswith("ParamTwinTail") for p in required):
        if not {"ParamTwinTailL","ParamTwinTailR"}.issubset(physics.get("changed_output_parameters",[])):
            failures.append("Each independent twin-tail output must move under live head tracking physics")
    if "ParamClothSway" in required and not (any("ParamClothSway" in m["changed_parameters"] for m in idle) or
                                              "ParamClothSway" in physics.get("breath_only_outputs",[])):
        failures.append("Drive the hem with the breathing idle or live breath-input cloth physics")
    for category in ("expressions","motions"):
        declared = (len(refs.get("Expressions",[])) if category=="expressions" else
                    sum(map(len,refs.get("Motions",{}).values())))
        if len(result[category])!=declared or any(not r["loaded_by_official_framework"] for r in result[category]):
            failures.append(f"Official Framework could not play every declared {category} file")
    return failures


def check_combinations(result):
    poses=result["poses"]
    failures=[]
    def visible(pose,label):
        return poses.get(pose,{}).get("material_visibility",{}).get(label,{}).get("pixels",0)
    def hidden(pose,part,reference):
        now,base=visible(pose,part),visible(reference,part)
        if now>max(2,base*.004):
            failures.append(f"{pose}: {part} remains visible ({now} px, fully visible reference {base} px)")
    for side,long_name,other in (("L","left","R"),("R","right","L")):
        iris,white,lid,spiral=(name+"_"+side for name in ("iris","white","lid","spiral"))
        if not any(visible("neutral",p) for p in (white,lid,iris)):
            failures.append(f"neutral: no visible native {long_name} eye components")
            continue
        closed="blink_"+long_name+"_closed"
        for pose in (closed,"smile_"+long_name+"_closed","turn_left_blink_"+side,"turn_right_blink_"+side):
            if pose not in poses:
                continue
            for part in (iris,white):
                hidden(pose,part,"neutral")
            if visible(pose,lid)<4 or visible(pose,"iris_"+other)<4:
                failures.append(f"{pose}: keep the closed lid line and the other open iris visible")
        arc=poses.get(closed,{}).get("material_visibility",{}).get(lid,{}).get("arc_image_px")
        if arc is None or arc<=.45:
            failures.append(f"{closed}: the visible neutral closed lash does not form the upward-opening shallow arc ({arc} rendered pixels)")
        if "spiral" in poses:
            if visible("spiral",spiral)<4:
                failures.append(f"spiral: no visible indexed spiral in the {long_name} eye")
            hidden("spiral",iris,"neutral")
            hidden("neutral",spiral,"spiral")
            for part,reference in ((iris,"neutral"),(white,"neutral"),(spiral,"spiral")):
                hidden("spiral_closed",part,reference)
            for pose in ("spiral_before","spiral_after","combined_expression_left","combined_expression_right"):
                if pose not in poses:
                    continue
                if min(visible(pose,iris),visible(pose,spiral))>max(3,.03*min(visible("neutral",iris),visible("spiral",spiral))):
                    failures.append(f"{pose}: both the normal and spiral {long_name} eye are visible")
    if "mouth_open" in poses:
        if visible("mouth_closed","mouth")<4 or visible("mouth_open","mouth_inner")<4:
            failures.append("Closed mouth needs its original lip line and the open mouth its registered oral cavity")
        for part in ("mouth_inner","tongue","teeth_upper","lip_lower","lip_upper"):
            hidden("mouth_closed",part,"mouth_open")
        hidden("mouth_open","mouth","mouth_closed")
        areas=[visible(p,"mouth_inner") for p in ("mouth_closed","mouth_small","mouth_mid","mouth_open")]
        if not (areas[0]<=2 and 0<areas[1]<areas[2]<areas[3]):
            failures.append(f"Oral cavity does not open progressively in the registered close-up: {areas}")
    return failures


def arm_registration(doc,groups,result,folder):
    neutral=result["poses"]["neutral"]
    if not neutral.get("geometry_file"):
        return {},[]
    geometry=read(folder/neutral["geometry_file"])
    ppu=result["canvas"]["pixels_per_unit"]
    origin=result["canvas"]["origin"]
    checks,failures={},[]
    for mesh,coordinates in geometry.items():
        reference=points(doc,doc.source(mesh))
        actual=np.array(coordinates).reshape(-1,2)*[ppu,-ppu]+origin
        span=np.linalg.norm(np.ptp(reference,axis=0))
        distance=np.linalg.norm(actual-reference,axis=1)
        median,peak=float(np.median(distance)),float(np.max(distance))
        checks[mesh]={"vertices":len(distance),"median_offset_px":median,"max_offset_px":peak,
                      "source_span_px":float(span)}
        if peak>span*.05 and median>span*.02:
            failures.append(f"{mesh}: resting arm was repositioned relative to the registered PSD")
    return checks,failures


def audit_controls(project,model,runtime,out,receipt=None):
    project,model,runtime,out=(Path(p).resolve() for p in (project,model,runtime,out))
    snapshot=verify_frozen_docs()
    handoff=project_handoff(project)
    moc_hash=native_source(model,runtime,Path(receipt) if receipt else None)
    doc=ModelDocument(model)
    groups,records=material_groups(project,doc,handoff)
    tests,rules,required,unmapped=plan_controls(doc,handoff,groups,project)
    out.mkdir(parents=True,exist_ok=False)
    poses,views=combination_spec(doc,handoff,groups)
    spec={"capture_sliders":False,"poses":poses,"control_visibility":views,"control_tests":tests,
          "geometry_meshes":groups.get("handwear",[])}
    write(out/"spec.json",spec)
    probe(runtime,out/"spec.json",out/"playback")
    output=read(out/"playback/runtime_result.json")
    controls,failures=assess(output,rules,required,unmapped)
    failures.extend(playback_checks(output,read(runtime),required))
    failures.extend(check_combinations(output))
    arms,arm_failures=arm_registration(doc,groups,output,out/"playback")
    failures.extend(arm_failures)
    proof=out/"playback/probe_receipt.json"
    report={"schema":"native-binding-controls/1","status":"failed" if failures else "passed",
            "model_sha256":sha(model),"moc_sha256":moc_hash,"model3_sha256":sha(runtime),"psd_sha256":handoff["psd_sha256"],
            "frozen_bundle_sha256":snapshot["bundle_sha256"],"sdk_receipt_sha256":sha(proof),
            "public_parameters":[r["id"] for r in output["definitions"]],"required_parameters":required,
            "registered_drawables":records,"controls":controls,"failures":failures,"neutral_arms":arms,
            "motion_files":[m["file"] for m in output["motions"]],"physics_file":(output.get("physics") or {}).get("file"),
            "runtime_result_sha256":sha(out/"playback/runtime_result.json"),"visual_acceptance":False}
    write(out/"controls.json",report)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("project","model","runtime","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--receipt",type=Path)
    report=audit_controls(**vars(parser.parse_args()))
    print(json.dumps({k:report[k] for k in ("status","public_parameters","failures")},ensure_ascii=False))
