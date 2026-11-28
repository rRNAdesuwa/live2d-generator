"""Bind or check registered front-PSD attachments in the producer's own native-front run."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from bind_twin_tails import checked_file, run as bind_tails, similarity
from cubism_attachment import anchor, at, parents
from cubism_doc_api import ModelDocument
from cubism_sdk_probe import probe
from cubism_verify_source_layers import image_mapping
from frozen_docs import verify_frozen_docs
from hair_turn import strand_points
from review_eye_attachment import assess as assess_eyes, eye_materials, setup as setup_eyes
from review_hair_turn import measure_turn
from psd_workflow import read, sha, write
from rigging_handoff import material, project_handoff, register_psd


SIDES = ("viewer_left", "viewer_right")
TAIL_PARAMS = ("ParamTwinTailR", "ParamTwinTailL")


def registered_meshes(doc, handoff):
    images = image_mapping(doc)
    roles = {role: [] for role in handoff["materials"]}
    partition=handoff.get("collar_planes") or {}
    fingerprints = {}
    for identifier, item in images.items():
        guid = item["model_image_guid"]
        if guid not in fingerprints:
            fingerprints[guid] = material(item["image"])
        fp = fingerprints[guid]
        a,b,tx,c,d,ty = item["placement"]
        if not fp or [a,b,c,d]!=[1,0,0,1] or item["optional_placement"]!=[1,0,0,0,1,0]:
            continue
        box = [n+shift for n,shift in zip(fp["box"],(tx,ty,tx,ty))]
        for role, source in handoff["materials"].items():
            accepted=[source]
            if role=="shoulders" and source and source==partition.get("source",{}).get("topwear"):
                accepted.append(partition["result"]["topwear"])
            if any(s and fp["rgba_sha256"]==s["rgba_sha256"] and box==s["box"] for s in accepted):
                roles[role].append(identifier)
    return roles, images


def only(roles, role):
    matches = roles.get(role,[])
    if len(matches)!=1:
        raise ValueError(f"Expected one registered {role} drawable; found {matches}. Check the current PSD and native material mapping.")
    return matches[0]


def ancestors(graph, name):
    while name:
        yield name
        name = graph.get(name)


def tail_layout(doc, handoff, fringe_warp=None, swing=None):
    if handoff["hair_layout"]!="front_draped_twin_tails":
        raise ValueError("The shoulder-front twin-tail binder requires that layout in the selected front PSD")
    roles, images = registered_meshes(doc,handoff)
    hair,fringe = only(roles,"hair"),only(roles,"fringe")
    graphic = {doc.source_id(o) for o in doc.sources if o.tag=="CArtMeshSource"}
    points = handoff["anchors"]
    active_ties = roles.get("ties",[]) if any(points.get(s,{}).get("visible_tie") for s in SIDES) else []
    allowed = {hair,fringe,*active_ties}
    graph = parents(doc)
    candidates = []
    for node in ancestors(graph,graph[fringe]):
        obj = doc.source(node)
        if obj.tag!="CWarpDeformerSource":
            continue
        attached = {item for item in graphic if node in ancestors(graph,item)}
        keys = [key for key,_ in doc.forms(obj)]
        if attached<=allowed and (keys==[{}] or len(keys)==9 and all(set(k)=={"ParamAngleX","ParamAngleY"} for k in keys)):
            if graph[node] in ancestors(graph,hair) and all(node in ancestors(graph,tie) for tie in active_ties):
                candidates.append(node)
    if fringe_warp is None and candidates:
        # Prefer the branch controlling only the fringe and ties. Some PSDs
        # import all hair on one shared warp, which the binder can split itself.
        hair_ancestors=set(ancestors(graph,hair))
        fringe_warp=next((node for node in candidates if node not in hair_ancestors),candidates[-1])
    if fringe_warp not in candidates:
        raise ValueError("Group the registered fringe and its ties in a dedicated neutral or XY warp below the common head; keep other artwork outside that branch")
    for side in SIDES:
        if not points.get(side) or any(not points[side].get(k) for k in ("tie","tip","shoulder")):
            raise ValueError("Measure both knots, tips and ipsilateral shoulders in mapping.rigging.anchors")
    return {**points,"layout":handoff["hair_layout"],"artmesh":hair,"fringe":fringe,"fringe_warp":fringe_warp,
            "face":only(roles,"face"),"shoulder_mesh":only(roles,"shoulders"),
            "tie_mesh":next(iter(active_ties),None),
            "embedded_rgba_sha256":hashlib.sha256(images[hair]["image"].tobytes()).hexdigest(),
            "swing_degrees":swing if swing is not None else 2.5}


def bind(project, model, runtime, output, fringe_warp=None, swing=None):
    verify_frozen_docs()
    handoff = project_handoff(project)
    layout = tail_layout(ModelDocument(model),handoff,fringe_warp,swing)
    # run() requires a new output folder. The input spec lives in this project's stage config.
    settings = Path(project)/"rigging/config"
    tag = hashlib.sha256(json.dumps(layout,sort_keys=True).encode()).hexdigest()[:12]
    path = settings/f"twin_tails_{sha(model)[:12]}_{tag}.json"
    write(path,layout)
    return bind_tails(model,runtime,path,output)


def native_source(model, metadata, receipt):
    options = [metadata.parent/"export_receipt.json",model.parent/"sdk/export_receipt.json",
               model.parent/"native_export/export_receipt.json"]
    path = receipt or next((f for f in options if f.is_file()),None)
    if not path:
        raise ValueError("Supply the native export receipt for the editable model and the delivered moc3")
    export = read(path)
    refs = read(metadata)["FileReferences"]
    moc = checked_file(metadata.parent,refs["Moc"])
    exported = {r["sha256"] for r in export["outputs"]}
    digests = [sha(moc),*(sha(checked_file(metadata.parent,t)) for t in refs["Textures"])]
    if export["source_sha256"]!=sha(model) or not set(digests)<=exported:
        raise ValueError("Editable model, exported moc3 and atlas are different revisions")
    return digests[0]


def pose_grid(doc, combined):
    def limits(pid):
        obj = doc.parameters[pid]
        return [float(doc.field(obj,k).text) for k in ("minValue","maxValue")]
    xlo,xhi = limits("ParamAngleX")
    ylo,yhi = limits("ParamAngleY")
    zlo,zhi = limits("ParamAngleZ")
    states = {"neutral":{}}
    for label,pid,ends in (("yaw","ParamAngleX",(xlo,xhi)),("pitch","ParamAngleY",(ylo,yhi)),("roll","ParamAngleZ",(zlo,zhi))):
        for side,value in zip(("minus","plus"),ends):
            states[label+"_"+side] = {pid:value}
            states[label+"_"+side+"_half"] = {pid:value/2}
    for ix,iy in itertools.product(range(2),repeat=2):
        states[f"corner_{ix}{iy}"] = {"ParamAngleX":(xlo,xhi)[ix],"ParamAngleY":(ylo,yhi)[iy]}
    default = {"ParamAngleX":xhi,"ParamAngleY":yhi*2/3,"ParamAngleZ":zhi*.4}
    if "ParamBodyAngleZ" in doc.parameters:
        default["ParamBodyAngleZ"] = min(3,limits("ParamBodyAngleZ")[1])
    if "ParamBreath" in doc.parameters:
        default["ParamBreath"] = limits("ParamBreath")[1]
    states["combined"] = default if combined is None else dict(combined)
    if not states["combined"].get("ParamAngleX") or not states["combined"].get("ParamAngleY"):
        raise ValueError("The attachment combination needs nonzero head XY")
    if any(k.startswith(("ParamBrow","ParamEye","ParamHair","ParamTwinTail")) for k in states["combined"]):
        raise ValueError("Use the delivered combined head and body controls, with expression, gaze and physics outputs at their defaults")
    states["combined_opposite"] = dict(states["combined"])
    if "ParamBodyAngleZ" in states["combined_opposite"]:
        lo,hi = limits("ParamBodyAngleZ")
        states["combined_opposite"]["ParamBodyAngleZ"] = float(np.clip(-states["combined"]["ParamBodyAngleZ"],lo,hi))
    for name in ("combined","combined_opposite"):
        states[name+"_no_yaw"] = {**states[name],"ParamAngleX":0}
    return states


def make_samples(doc, handoff, phase):
    roles,images = registered_meshes(doc,handoff)
    face = only(roles,"face")
    samples, pairs, witnesses = {},[],[]
    def sample(role, xy):
        meshes = roles.get(role,[])
        if role=="brows":
            meshes = [*meshes,*roles.get("left_brow",[]),*roles.get("right_brow",[])]
        for mesh in meshes:
            try:
                indices,weights = anchor(doc,mesh,xy)
            except ValueError:
                continue
            name = (mesh,tuple(xy))
            samples[name] = (indices,weights)
            return name
        raise ValueError(f"No registered {role} mesh contains canvas point {xy}")
    def pair(label,group,first,second):
        pairs.append((label,group,first,second))
    marks = handoff["anchors"]
    for i,xy in enumerate(marks.get("fringe_landmarks",[])):
        if xy is None:
            raise ValueError("Register three visible forehead/fringe positions for this character")
        pair(f"fringe_{i}","fringe",sample("fringe",xy),sample("face",xy))
    upper = [sample("face", xy) for xy in (marks.get("fringe_landmarks") or marks.get("upper_face", []))]
    shape={"fringe":[a for _,group,a,_ in pairs if group=="fringe"],"strands":{},"shoulders":{},
           "shoulder_refs":[],"heading":upper[len(upper)//2] if upper else None}
    if handoff["hair_layout"]=="front_draped_twin_tails":
        for side in SIDES:
            part = marks[side]
            root = sample("hair",part["tie"])
            try:
                if part.get("visible_tie") is False:
                    raise ValueError("No separate visible tie at this position")
                tie = sample("ties",part["tie"])
            except ValueError:
                tie = None
            pair(side+"_root","root",root,tie)
            pair(side+"_tip","tip",sample("hair",part["tip"]),sample("shoulders",part["shoulder"]))
            item=images[root[0]]
            _,_,tx,_,_,ty=item["placement"]
            gap=marks["alpha_gap"]
            line=strand_points(item["image"],part["tie"],part["tip"],side,(gap[0]+gap[2])/2,(tx,ty))
            shape["strands"][side]=[sample("hair",p.tolist()) for p in line]
            shape["shoulders"][side]=sample("shoulders",part["shoulder"])
    if handoff["hair_layout"] in ("rear_curtain","mixed"):
        part = marks.get("rear")
        if not part:
            raise ValueError("Register anchors.rear with the observed root, tip and shoulder for the rear curtain")
        role = part.get("role","rear_hair" if roles.get("rear_hair") else "hair")
        pair("rear_root","root",sample(role,part["root"]),None)
        pair("rear_tip","rear_tip",sample(role,part["tip"]),sample("shoulders",part["shoulder"]))
        shape["strands"]["rear"]=[sample(role,part[k]) for k in ("root","mid","tip") if k in part]
        shape["shoulders"]["rear"]=sample("shoulders",part["shoulder"])
        for i,strand in enumerate(marks.get("front_strands",[])):
            role = strand.get("role","hair")
            pair(f"front_{i}_root","root",sample(role,strand["root"]),None)
            pair(f"front_{i}_tip","tip",sample(role,strand["tip"]),sample("shoulders",strand["shoulder"]))
    if phase=="final" and any(handoff["slots"].get(k) for k in ("brows","left_brow","right_brow")):
        for side in SIDES:
            brow = marks.get("brows",{}).get(side)
            if not brow:
                raise ValueError("Register both visible eyebrow landmarks or map the registered brow parts")
            for i,xy in enumerate(brow):
                pair(f"{side}_brow_{i}","brow",sample("brows",xy),sample("face",xy))
    if phase=="final" and handoff["neckwear_kind"]=="choker":
        for key,witness in handoff["neckwear_witnesses"].items():
            if "xy" not in witness:
                continue
            role=witness.get("role") or {"skin":"neck","band":"neckwear","front_collar":"shoulders"}[key]
            xy=witness["xy"]
            name=sample(role,xy)
            indices,weights=samples[name]
            witnesses.append({"label":key,"mesh":name[0],"vertices":indices.tolist(),"weights":weights.tolist()})
            if key=="band":
                pair("choker_to_neck","choker",name,sample("neck",xy))
    partition=handoff.get("collar_planes")
    if partition:
        neck=only(roles,"neck")
        garment=only(roles,"shoulders")
        other=[face,*roles.get("neckwear",[]),*roles.get("hair",[]),*roles.get("fringe",[])]
        shape["collar_meshes"]={"neck":neck,"front":garment,"occluders":other}
        def witness(label,role,xy,overlays):
            key=sample(role,xy)
            indices,weights=samples[key]
            witnesses.append({"label":label,"mesh":key[0],"vertices":indices.tolist(),
                              "weights":weights.tolist(),"overlays":overlays})
        for n,item in enumerate(partition["islands"]):
            for j,xy in enumerate(item["skin_witnesses"]):
                witness(f"under_chin_{n}_{j}","neck",xy,[garment,*other])
        for j,xy in enumerate(partition["front_collar_witnesses"]):
            witness(f"protected_collar_{j}","shoulders",xy,[neck,*other])
    shape["shoulder_refs"]=list(shape["shoulders"].values())
    return face,samples,pairs,witnesses,upper,shape


def evaluate(handoff, samples, pairs, poses, geometry, ppu, upper, check_neckwear, shape):
    def positions(name):
        indices,weights=samples[name]
        return {pose:at(np.asarray(meshes[name[0]]).reshape(-1,2), (indices,weights))*[ppu,-ppu]
                for pose,meshes in geometry.items()}
    tracked={key:positions(key) for key in samples}
    width=handoff["observed"]["face_box"][2]-handoff["observed"]["face_box"][0]
    budgets={k:max(1.5,width*q) for k,q in {"fringe":.035,"root":.03,"tip":.08,"rear_tip":.24,"brow":.035,"choker":.035}.items()}
    for group,value in handoff.get("tolerances_px",{}).items():
        if group not in budgets or not isinstance(value,(float,int)) or not np.isfinite(value) or value<=0:
            raise ValueError("Invalid PSD-registered material tolerance "+group)
        budgets[group]=value
    # A free end needs a lower bound and a direction, as well as a travel ceiling.
    if handoff["hair_layout"]=="front_draped_twin_tails":
        budgets["tip"]=max(budgets["tip"],.29*width)
    failures, result=[],{}
    for label,group,a,b in pairs:
        first=tracked[a]
        if b is not None:
            second=tracked[b]
        else:
            if len(upper)!=3:
                raise ValueError("Three registered upper-face points are required to track a skull root")
            rest=np.array([tracked[name]["neutral"] for name in upper])
            second={pose:similarity(rest,np.array([tracked[name][pose] for name in upper]),first["neutral"])
                    for pose in geometry}
        delta={name:first[name]-first["neutral"]-(second[name]-second["neutral"]) for name in geometry}
        regular={k:v for k,v in delta.items() if not k.startswith(("solo_","live_"))}
        worst=max(regular,key=lambda k:np.linalg.norm(regular[k]))
        peak=float(np.linalg.norm(regular[worst]))
        if peak>budgets[group]:
            failures.append(f"{label}: {peak:.2f} px at {worst} exceeds {budgets[group]:.2f} px")
        if group=="rear_tip" and upper:
            for name in ("yaw_minus","yaw_plus"):
                face_delta=np.mean([tracked[key][name][0]-tracked[key]["neutral"][0] for key in upper])-(second[name][0]-second["neutral"][0])
                if face_delta*delta[name][0]>=0 or abs(delta[name][0])<.25:
                    failures.append(f"{label}: no reverse parallax against the shoulder at {name}")
        result[label]={"material":a,"reference":b,"peak_px":peak,"budget_px":budgets[group],"worst_pose":worst,
                       "delta_px":{k:v.round(3).tolist() for k,v in delta.items()}}
    if handoff["hair_layout"]=="front_draped_twin_tails":
        for active,other in (SIDES,SIDES[::-1]):
            name="solo_"+active
            if name not in geometry:
                continue
            movement=lambda label:np.linalg.norm(result[label]["delta_px"][name])
            if (movement(active+"_tip")<=.5 or movement(other+"_tip")>.5 or
                    max(movement(active+"_root"),movement(other+"_root"))>.5):
                failures.append(f"{name}: verify a moving tip, a quiet opposite strand and fixed roots")
    if check_neckwear:
        for label,witness in handoff["neckwear_witnesses"].items():
            for name in witness.get("visible_in",[]):
                pixel=poses.get(name,{}).get("visibility",{}).get(label)
                if not pixel or not pixel.get("on_screen") or not pixel.get("changed_pixels"):
                    failures.append(f"{name}: hiding {label} has no visible contribution at the source-designated position")
    if "collar_meshes" in shape:
        statuses={}
        layers=shape["collar_meshes"]
        names=("neutral","yaw_minus","yaw_plus","pitch_minus","pitch_plus","corner_00","corner_01",
               "corner_10","corner_11","combined","combined_opposite")
        for name in names:
            actual=poses[name].get("visibility",{})
            fail=[]
            for label,witness in actual.items():
                skin=label.startswith("under_chin_")
                if not skin and not label.startswith("protected_collar_"):
                    continue
                if not witness.get("on_screen") or witness.get("rgba",[0,0,0,0])[3]<150:
                    fail.append(label+" has no opaque material in the opening")
                    continue
                if witness.get("center_delta",0)>=6:
                    continue
                values=witness.get("overlays",{})
                if any(values.get(m,{}).get("center_delta",0)>=6 for m in layers["occluders"]):
                    continue
                covering=layers["front"] if skin else layers["neck"]
                if values.get(covering,{}).get("center_delta",0)>=6:
                    fail.append(label+" is covered by "+covering)
            statuses[name]=fail
            if fail:
                failures.append(f"{name}: collar/neck occlusion: {', '.join(fail)}")
        result["collar_opening"]={"source":"registered transparent clothing component and native front collar",
                                  "pose_failures":statuses}
    shape_result={}
    if shape["heading"] and (shape["fringe"] or shape["strands"]):
        shape_result,shape_failures=measure_turn(tracked,shape,poses,width)
        failures.extend(shape_failures)
    return result,failures,shape_result


def audit(project, model, runtime, out, phase="final", receipt=None, combined=None):
    snapshot=verify_frozen_docs()
    handoff=project_handoff(project)
    plan = Path(project)/"raw/config/plan.json"
    if phase=="final" and combined is None and plan.is_file() and read(plan).get("rigging_handoff_schema"):
        raise ValueError("Provide this run's combined head/body values for the delivered runtime")
    if handoff["hair_layout"]=="needs_review" or phase=="final" and handoff["neckwear_kind"]=="needs_review":
        raise ValueError("Confirm the hair_layout and applicable neckwear_kind in the front PSD mapping before rigging")
    moc_hash=native_source(model,runtime,receipt)
    doc=ModelDocument(model)
    face,samples,pairs,witnesses,upper,shape=make_samples(doc,handoff,phase)
    states=pose_grid(doc,combined)
    missing=[]
    if handoff["hair_layout"]=="front_draped_twin_tails":
        for side,pid in zip(SIDES,TAIL_PARAMS):
            if pid in doc.parameters:
                states["solo_"+side]={pid:float(doc.field(doc.parameters[pid],"maxValue").text)}
            else:
                missing.append(f"Missing independent {side} tail output {pid}")
    box=handoff["observed"]["face_box"]
    points=[list(k[1]) for k in samples]+[box[:2],box[2:]]
    lo=np.min(points,axis=0); hi=np.max(points,axis=0)
    config={"poses":states,"geometry_meshes":sorted({face,*[k[0] for k in samples]}),
            "camera_canvas":[*((lo+hi)/2).tolist(),float(max(hi-lo)*1.55)],
            "capture_sliders":False,"visibility_samples":witnesses,"hair_turn_cycle":bool(shape["strands"])}
    eyes=eye_materials(project,doc,handoff)
    setup_eyes(config,eyes,handoff)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"poses.json",config)
    probe(runtime,out/"poses.json",out/"playback")
    actual=read(out/"playback/runtime_result.json")
    poses=actual["poses"]
    geometry={name:read(out/"playback"/row["geometry_file"]) for name,row in poses.items()}
    ppu=actual["canvas"]["pixels_per_unit"]
    metrics,failures,hair_turn=evaluate(handoff,samples,pairs,poses,geometry,ppu,upper,phase=="final",shape)
    eye_attachment,eye_failures=assess_eyes(config,eyes,actual,geometry)
    failures.extend(eye_failures)
    for name in ("yaw_minus","yaw_plus","pitch_minus","pitch_plus"):
        delta=np.asarray(geometry[name][face])-geometry["neutral"][face]
        if np.max(abs(delta))*ppu<1:
            failures.append("The face stayed at neutral during "+name)
    if actual["nonfinite"] or actual["load_errors"]:
        failures.append("SDK playback reported nonfinite geometry or a resource load error")
    if phase=="final" and handoff["hair_layout"]=="front_draped_twin_tails":
        outputs=(actual.get("physics") or {}).get("changed_output_parameters",[])
        missing.extend("No live physics response on "+pid for pid in TAIL_PARAMS if pid not in outputs)
    failures+=missing
    report={"schema":"native-attachment-audit/1","status":"failed" if failures else "within_measured_limits",
            "phase":phase,"model_sha256":sha(model),"moc_sha256":moc_hash,"model3_sha256":sha(runtime),
            "runtime":str(runtime.resolve()),"handoff_digest":hashlib.sha256(json.dumps(handoff,sort_keys=True).encode()).hexdigest(),
            "psd_sha256":handoff["psd_sha256"],"frozen_bundle_sha256":snapshot["bundle_sha256"],
            "sdk_receipt_sha256":sha(out/"playback/probe_receipt.json"),"hair_layout":handoff["hair_layout"],
            "measurements":metrics,"hair_turn":hair_turn,"eye_attachment":eye_attachment,
            "visibility":{k:v.get("visibility",{}) for k,v in poses.items()},
            "failures":failures,"visual_acceptance":False}
    write(out/"attachments.json",report)
    record=Path(project)/"rigging/config/attachment_audits"/(phase+"_"+report["model_sha256"]+".json")
    write(record,{"report":str((out/"attachments.json").resolve()),"sha256":sha(out/"attachments.json")})
    return report


def checked_audit(project, model, phase, delivered_runtime=None):
    current = project_handoff(project)
    digest = sha(model)
    index = Path(project)/"rigging/config/attachment_audits"/(phase+"_"+digest+".json")
    if not index.is_file():
        raise ValueError("Run the SDK attachment audit on this model and phase before submitting: "+phase)
    item=read(index)
    path=Path(item["report"])
    if sha(path)!=item["sha256"]:
        raise ValueError("Attachment report changed after playback")
    report=read(path)
    runtime=Path(delivered_runtime or report["runtime"]).resolve()
    capture=path.parent/"playback/probe_receipt.json"
    proof=read(capture)
    core=Path(__file__).resolve().parents[1]/".local/reference_study/official_mouths/web_sdk/live2dcubismcore.min.js"
    states=read(path.parent/"poses.json") if (path.parent/"poses.json").is_file() else {}
    if (proof.get("schema")!="official-cubism-probe/1"
            or proof.get("status")!="rendered_actual_official_Core_and_Framework"
            or proof.get("browser_returncode")!=0 or not proof.get("source_files_unchanged")
            or proof.get("model3_sha256")!=sha(runtime) or proof.get("core_sha256")!=sha(core)
            or not states or proof.get("spec_sha256")!=sha(path.parent/"poses.json")):
        raise ValueError("This checkout needs the actual SDK playback of the delivered moc3. Submit rig_attachments / audit to the project service; a CMO keyform report cannot validate runtime motion.")
    actual=read(capture.parent/"runtime_result.json")
    expected=set(states["poses"])
    if states.get("hair_turn_cycle"):
        expected.update(("live_minus_hold","live_plus_hold","live_settled"))
    if (actual.get("kind")!="generic_sdk_probe" or actual.get("status")!=proof["status"]
            or not expected or not expected<=actual.get("poses",{}).keys()
            or not proof.get("sdk_files") or not proof.get("images")
            or not report.get("moc_sha256")
            or current["hair_layout"]=="front_draped_twin_tails" and not expected<=report.get("hair_turn",{}).keys()):
        raise ValueError("Incomplete SDK turn or live hair samples. Re-run the native attachment audit on this revision.")
    measured=report.get("eye_attachment",{})
    eyes=states.get("eye_attachment",{})
    if (measured.get("status") not in ("passed","no_separate_iris_and_sclera_in_approved_psd") or
            bool(eyes)!=(measured["status"]=="passed") or eyes and
            (set(eyes["sides"])!=set(measured["sides"]) or
             any(set(eyes["poses"])!=set(row["poses"]) for row in measured["sides"].values()) or
             any(set(actual["poses"][name].get("eye_attachment",{}))!=set(eyes["sides"]) for name in eyes["poses"]))):
        raise ValueError("Re-run the attachment audit for this revision's open eyes, signed turns and combined poses")
    if (report["phase"]!=phase or report["model_sha256"]!=digest or report["model3_sha256"]!=sha(runtime)
            or report["frozen_bundle_sha256"]!=verify_frozen_docs()["bundle_sha256"]
            or report["handoff_digest"]!=hashlib.sha256(json.dumps(current,sort_keys=True).encode()).hexdigest()
            or sha(capture)!=report["sdk_receipt_sha256"]
            or any(sha(checked_file(runtime.parent,row["file"]))!=row["sha256"] for row in proof["sdk_files"])
            or any(sha(checked_file(capture.parent,row["file"]))!=row["sha256"] for row in proof["images"])):
        raise ValueError("The staged rig, runtime assets or source material roles have changed; repeat the actual playback")
    if report["status"]!="within_measured_limits" or report["failures"]:
        raise ValueError("Attachment regressions remain: "+" | ".join(report["failures"]))
    return {"report":str(path),"sha256":item["sha256"],"runtime":str(runtime)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("register","route","bind_tails","audit"))
    parser.add_argument("--project",type=Path,required=True)
    for flag in ("source","runtime","output","export-receipt","combined","psd","front","declaration"):
        parser.add_argument("--"+flag,type=Path)
    parser.add_argument("--phase",choices=("hair","final"),default="final")
    parser.add_argument("--fringe-warp")
    parser.add_argument("--swing-degrees",type=float)
    args=parser.parse_args()
    if args.action=="register":
        if not all((args.psd,args.front,args.declaration)):
            parser.error("register needs --psd, the aligned --front, and --declaration JSON")
        print(register_psd(args.project,args.psd,args.front,read(args.declaration)))
        return 0
    if args.action=="route":
        handoff=project_handoff(args.project)
        print(json.dumps({k:handoff[k] for k in ("hair_layout","neckwear_kind","observation","observed","anchors","neckwear_witnesses")},
                         ensure_ascii=False,indent=2))
        return int("needs_review" in (handoff["hair_layout"],handoff["neckwear_kind"]))
    if not all((args.source,args.runtime,args.output)):
        parser.error("--source, --runtime and a new --output directory are required")
    if args.action=="bind_tails":
        print(bind(args.project,args.source,args.runtime,args.output,args.fringe_warp,args.swing_degrees))
        return 0
    report=audit(args.project,args.source,args.runtime,args.output,args.phase,args.export_receipt,
                 read(args.combined) if args.combined else None)
    print(report["status"],args.output/"attachments.json",*report["failures"],sep="\n")
    return int(bool(report["failures"]))


if __name__=="__main__":
    raise SystemExit(main())
