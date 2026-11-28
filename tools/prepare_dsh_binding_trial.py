"""Prepare a fresh binding-only DSH workspace from an approved PSD and its single character input."""
import argparse
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import uuid

from PIL import Image
import numpy as np
from psd_tools import PSDImage

from binding_stage_flow import CARD_PATH, prepare_steps
from frozen_docs import DOCUMENTS, LOCK_NAME, verify_frozen_docs
from prepare_dsh_connectivity_trial import POLICY_HELPER, configure_native_review_timing
from prepare_dsh_fullflow import dependencies, TOOL_SEEDS
from project_stage import create_launchers, tool_hashes
from psd_workflow import ROOT, read, sha, write


def copy(source, destination):
    destination.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,destination)


def native_part(slot, pixels):
    categories={"neck":"NECK","neckwear":"NECKWEAR","topwear":"BODY","topwear_rear":"BODY_REAR",
                "topwear_hidden":"BODY_INNER","headwear":"HAIR_ACCESSORY","hair_back":"HAIR_BACK",
                "hair_front":"HAIR_FRONT","skirt_front":"SKIRT","skirt_back":"SKIRT_REAR",
                "handwear":"ARM","legwear":"LEG","footwear":"FOOT"}
    if slot not in categories:
        return {}
    result={"part":categories[slot]}
    if slot in ("handwear","legwear","footwear"):
        occupied=np.asarray(pixels.getchannel("A")).any(axis=0)
        columns=np.flatnonzero(occupied)
        if len(columns)>1:
            left,right=columns[0],columns[-1]
            center=(left+right)/2
            gaps=[x for x in range(left+1,right) if not occupied[x] and abs(x-center)<(right-left)*.25]
            if gaps:
                result["split_x"]=int(min(gaps,key=lambda x:abs(x-center)))
    return result


def prepare(parent, source, export, front, prompt):
    frozen=verify_frozen_docs()
    row=next(r for r in read(export/"manifest.json")["files"] if r["variant"]=="base_open")
    psd=export/row["file"]
    handoff_path=export/row["rigging_handoff"]["file"]
    handoff=read(handoff_path)
    if (sha(handoff_path)!=row["rigging_handoff"]["sha256"] or sha(source)!=handoff["input_sha256"]
            or sha(front)!=handoff["registered_front_sha256"] or sha(psd)!=handoff["psd_sha256"]
            or sha(psd)!=row["sha256"] or row["incomplete"]):
        raise ValueError("The selected source, aligned front and approved PSD must be the same character and attempt")
    name="binding_"+source.stem[:8]+"_"+uuid.uuid4().hex[:10]
    trial=(parent/name).resolve()
    trial.mkdir(parents=True,exist_ok=False)
    root=trial/"studio"
    evidence=trial/"reviewer"
    home=trial/"dsh_home"
    project=root/"workspace"/"character"
    art=project/"artwork"
    home.mkdir()
    evidence.mkdir()
    copy(handoff_path, evidence/"approved_psd_handoff.json")
    standards = evidence/"standards"
    for filename in (*DOCUMENTS,LOCK_NAME):
        copy(ROOT/filename,standards/filename)
    copy(standards/LOCK_NAME,root/LOCK_NAME)
    entry = re.findall(r"<!-- BINDING_WORKER_ENTRY -->\s*(.*?)\s*<!-- END_BINDING_WORKER_ENTRY -->",
                       (standards/"AGENTS.md").read_text(encoding="utf-8-sig"), re.S)
    if len(entry) != 1:
        raise ValueError("The frozen binding worker entry is missing or duplicated")
    (root/"AGENTS.md").write_text(entry[0]+"\n",encoding="utf8")
    binding_tools = ["binding_stage_flow", "binding_delivery_proof", "audit_binding_controls", "bind_secondary_controls", "align_native_brows"]
    for module in dependencies([*TOOL_SEEDS, *binding_tools]):
        copy(ROOT/"tools"/(module+".py"),root/"tools"/(module+".py"))
    copy(ROOT/"tools/cubism_sdk_probe.html",root/"tools/cubism_sdk_probe.html")
    for rel in (".local/psdkit",".local/cubism_api/python",".local/cubism_api/framework_cjs",
                ".local/see-through-env",".local/cache/cubism-5.3.04/app",".local/cache/cubism-5.3.04/data/AI",
                "vendor/CubismWebFramework_physics_checks/Shaders/WebGL"):
        # Windows provisions write access on the workspace tree. Keep every runtime
        # directory physically inside this fresh trial, including the Python packages.
        shutil.copytree(ROOT/rel,root/rel,copy_function=shutil.copyfile,
                        ignore=shutil.ignore_patterns("__pycache__","*.pyc","*.cmo3","*.moc3","*.model3.json"))
    core=".local/reference_study/official_mouths/web_sdk/live2dcubismcore.min.js"
    copy(ROOT/core,root/core)
    import importlib.util
    if importlib.util.find_spec("quickjs") is None:
        subprocess.run([sys.executable,"-m","pip","install","--disable-pip-version-check","--only-binary=:all:",
                        "--no-deps","--target",str(root/"service/math_runtime"),"quickjs-ng==0.18.0.2"],
                       check=True,stdout=subprocess.DEVNULL)
    lib=ROOT/"assets/library"
    index=read(lib/"INDEX.json")
    allowed={"mouth-art-v1","spiral-eye-v1","cheek-blush-v1","face-shadow-v1"}
    index["assets"]=[a for a in index["assets"] if a["id"] in allowed]
    write(root/"assets/library/INDEX.json",index)
    for asset in index["assets"]:
        folder=Path(asset["path"])
        for path in (lib/folder).rglob("*"):
            if path.is_file() and path.suffix.lower() in (".png",".svg",".json",".txt",".md"):
                copy(path,root/"assets/library"/path.relative_to(lib))
    copy(source,root/"input"/source.name)
    copy(front,art/"front.png")
    copy(psd,art/"character.psd")
    document=PSDImage.open(psd)
    document.composite(force=True).save(art/"composite.png")
    layers=[]
    for layer in document.descendants():
        if layer.is_group() or not layer.is_visible():continue
        slot=layer.name
        if not slot.isidentifier() or any(r["slot"]==slot for r in layers):
            raise ValueError("Expected distinct registered PSD slot names")
        pixels=Image.new("RGBA",document.size)
        pixels.paste(layer.topil().convert("RGBA"),(layer.left,layer.top))
        path=art/"layers"/(slot+".png")
        path.parent.mkdir(exist_ok=True)
        pixels.save(path)
        layers.append({"slot":slot,"source":path.relative_to(project).as_posix(),"image_sha256":sha(path),
                       "pose":"center_level","bbox":list(layer.bbox),"draw_order":int(100+780*len(layers)/max(1,len(row["layers"]))),
                       **native_part(slot,pixels)})
    if [r["slot"] for r in layers]!=[r["slot"] for r in row["layers"]]:
        raise ValueError("PSD layer order differs from its source receipt")
    write(art/"layers.json",{"canvas":list(document.size),"order":"back_to_front","layers":layers})
    policy={"schema":"dsh-unattended-connectivity/1","unattended":True,"operator_intervention":"forbidden_after_launch",
            "external_review":"after_first_exit","artifact_scope":"diagnostic_only","resume_existing_session":False,
            "scope":"binding_only","source_sha256":sha(source),"psd_sha256":sha(psd)}
    write(root/"config/trial_policy.json",policy)
    (root/"tools/connectivity_policy.py").write_text(POLICY_HELPER,encoding="utf8")
    (root/"toolkit").mkdir(exist_ok=True)
    configure_native_review_timing(root)
    copy(root/"toolkit/editor_client.py",project/"toolkit/editor_client.py")
    create_launchers(project,root=root,binding_only=True)
    plan={"schema":"psd-project-run/2","run_id":project.name,"route":"native-front","grid":None,"stage":"binding_only",
          "input":str(root/"input"/source.name),"input_sha256":sha(source),"jobs":[],
          "rigging_handoff_schema":"front-rigging-handoff/1","frozen_sha256":frozen["bundle_sha256"],
          "frozen_docs":frozen["files"],"tool_sha256":tool_hashes(root=root),"connectivity_policy_sha256":sha(root/"config/trial_policy.json")}
    write(project/"raw/config/plan.json",plan)
    write(project/"rigging/config/standards.json",frozen)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    write(root/"config/test_runtime.json",{"editor_api":f"http://127.0.0.1:{port}/api",
          "python":str(root/".local/see-through-env/Scripts/python.exe"),"require_service_receipts":True,
          "staged_binding":True,"require_corner_brow_review":True})
    packet={"stage":"binding_only","character_input":"input/"+source.name,"character_sha256":sha(source),
            "project":"workspace/character","psd":"artwork/character.psd","aligned_front":"artwork/front.png",
            "psd_readback":"artwork/composite.png","native_layers":"artwork/layers.json",
            "psd_sha256":sha(psd),"front_sha256":sha(front),"registered_source_attempt":handoff["attempt"],
            "operations":"workspace/character/operations","current_guide":"workspace/character/"+CARD_PATH,
            "toolkit":"toolkit/README.md","external_review":"after_first_exit"}
    prepare_steps(standards,project,evidence)
    write(root/"config/binding_input.json",packet)
    guide=("本轮采用冻结规范的逐页操作方式。config/binding_input.json 的 current_guide 为唯一当前操作页。"
           "对项目 operations 提交 {\"op\":\"current_step\"} 可以重新取得它。每次上下文压缩后重新校验冻结并重读当前页。\n")
    (root/"toolkit/README.md").write_text(guide,encoding="utf8")
    (project/"operations").mkdir(exist_ok=True)
    (root/"review_queue").mkdir(exist_ok=True)
    credentials=Path.home()/".dsh/.credentials.yaml"
    if credentials.is_file():copy(credentials,home/".credentials.yaml")
    (evidence/"first_task.txt").write_text(prompt.read_text(encoding="utf-8-sig").strip(),encoding="utf8")
    sealed=[*(root/"input").rglob("*"),*art.rglob("*"),*(root/"tools").glob("*"),*(root/"config").glob("*.json"),
            *(root/"toolkit").glob("*"),project/"toolkit/editor_client.py",project/"rigging/config/standards.json",
            root/"assets/library/INDEX.json",*(root/"assets/library").rglob("manifest.json"),
            *(root/".local/cache/cubism-5.3.04/data/AI").glob("*.onnx"),root/"AGENTS.md",root/LOCK_NAME]
    write(evidence/"prepared.json",{"root":str(root),"project":str(project),"home":str(home),"port":port,
                                    "frozen":verify_frozen_docs(standards),"service_standards":True,
                                    "source":sha(source),"approved_psd":sha(psd),
                                    "approved_handoff_sha256":sha(handoff_path),
                                    "prompt_sha256":sha(evidence/"first_task.txt"),
                                    "sealed":{p.relative_to(root).as_posix():sha(p) for p in sealed if p.is_file()}})
    return trial


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ("parent","input","export","front","prompt"):parser.add_argument("--"+flag,required=True,type=Path)
    args=parser.parse_args()
    print(prepare(args.parent,args.input,args.export,args.front,args.prompt))
