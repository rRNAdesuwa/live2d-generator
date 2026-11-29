"""Make a clean DSH full-flow test root with current tools and runtime dependencies.

Copies no generated character images, models, recipes, reviews or prior sessions.
"""
import argparse
import ast
import json
from pathlib import Path
import shutil
import subprocess
import csv
import io

from frozen_docs import verify_frozen_docs
from hf_spaces import endpoint
from psd_workflow import ROOT, sha, write


TOOL_SEEDS = '''frozen_docs psd_workflow project_stage run_seethrough hf_gradio_stage hf_zerogpu
cubism_doc_api cubism_authoring_ops cubism_native_hierarchy cubism_native_autoface_ops
cubism_native_body_ops cubism_live_editor_ops cubism_live_editor_api cubism_bootstrap
cubism_compact_mesh cubism_physics_import cubism_native_export cubism_model_capabilities
library_assets build_review_sheet bind_front_hair_turn bind_eyelids_gpt bind_mouth_v2 mouth_v2_artwork refine_head_hat fix_face_scalp
record_qwen_visual_review prepare_variant_review
subdivide_part_structural subdivide_native_part ds_trial_io
dsh_editor_client update_qwen_plan cubism_sdk_probe run_web_preview_check native_rig_attachments prepare_native_autoface'''.split()


def dependencies(names):
    pending, seen = list(names), set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        path = ROOT/'tools'/(name+'.py')
        if not path.is_file():
            raise FileNotFoundError(path)
        seen.add(name)
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        # Character-stage implementations imported by optional legacy branches
        # are not inputs to this blind test. All admitted native adapters are seeds.
        for node in tree.body:
            candidates = ([node.module.split('.')[0]] if isinstance(node, ast.ImportFrom) and node.module
                          else [item.name.split('.')[0] for item in node.names] if isinstance(node, ast.Import) else [])
            pending += [item for item in candidates if (ROOT/'tools'/(item+'.py')).is_file() and item not in seen]
    return sorted(seen)


def junction(dest, target):
    if not target.is_dir():
        raise FileNotFoundError(target)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Native Windows junction; no shell, deletion or global PATH change.
    command = "New-Item -ItemType Junction -Path '"+str(dest).replace("'", "''")+"' -Target '"+str(target).replace("'", "''")+"' | Out-Null"
    subprocess.run(['powershell.exe', '-NoProfile', '-Command', command], check=True, capture_output=True)


def grant_task_owner(task):
    task=task.resolve()
    if task.parent!=(ROOT/'workspace').resolve() or not task.is_dir():
        raise ValueError('Grant only the assigned task root, never a dependency or recursive tree')
    identity=subprocess.run(['whoami.exe','/user','/fo','csv','/nh'],check=True,capture_output=True,text=True).stdout
    sid=next(csv.reader(io.StringIO(identity.strip())))[1]
    if not sid.startswith('S-1-5-21-'):raise ValueError('Expected the current Windows user SID')
    result=subprocess.run(['icacls.exe',str(task),'/grant:r','*'+sid+':(F)'],check=True,capture_output=True,text=True)
    return {'scope':str(task),'principal':sid,'rights':'current-user FullControl on this root only','recursive':False,'dependency_acl_changed':False,'result':result.stdout.strip()}


def prepare(name, source):
    freeze = verify_frozen_docs(ROOT)
    if not name.replace('_', '').isalnum():
        raise ValueError('Portable unique name required')
    task = ROOT/'workspace'/name
    evidence = ROOT/'.local/dsh_fullflow_runs'/name
    if task.exists() or evidence.exists():
        raise FileExistsError('A new test root and DshHome are required')
    task.mkdir(parents=True)
    acl=grant_task_owner(task)
    evidence.mkdir(parents=True)
    records = []
    for file in ['AGENTS.md', 'TOOL.md', 'LAYER.md', 'RIGGING.md', 'FROZEN_DOCS.lock.json']:
        shutil.copyfile(ROOT/file, task/file)
    for folder in ['input', 'tools', 'scripts', 'config', 'workspace', 'review_queue', 'toolkit', '.local', 'assets/library']:
        (task/folder).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, task/'input'/source.name)
    for name in dependencies(TOOL_SEEDS):
        src = ROOT/'tools'/(name+'.py')
        dest = task/'tools'/src.name
        shutil.copyfile(src, dest)
        records.append({'file': 'tools/'+src.name, 'sha256': sha(dest)})
    shutil.copyfile(ROOT/'tools/dsh_editor_client.py', task/'toolkit/editor_client.py')
    shutil.copyfile(ROOT/'tools/cubism_sdk_probe.html',task/'tools/cubism_sdk_probe.html')
    shutil.copyfile(ROOT/'scripts/start-local-services.ps1', task/'scripts/start-local-services.ps1')
    qwen_space, split_space = endpoint('qwen'), endpoint('seethrough')
    inference_dirs = []
    if not qwen_space:
        inference_dirs += ['vendor/ComfyUI_qwen21_restored', '.local/comfy-qwen21-env']
    if not split_space or (ROOT/'vendor/see-through').is_dir():
        inference_dirs += ['vendor/see-through']
    if not split_space or (ROOT/'.local/cache/see-through-torch').is_dir():
        inference_dirs += ['.local/cache/see-through-torch']
    if not qwen_space or not split_space or (ROOT/'models').is_dir():
        inference_dirs += ['models']
    for rel in [*inference_dirs, '.local/see-through-env', '.local/cubism_api/python', '.local/psdkit',
                '.local/cache/cubism-5.3.04',
                '.local/cubism_api/framework_cjs', '.local/reference_study/official_mouths/web_sdk',
                'vendor/CubismWebFramework_physics_checks/Shaders/WebGL']:
        junction(task/rel, ROOT/rel)
    if not split_space or (ROOT/'.local/see-through-download-status.json').is_file():
        shutil.copyfile(ROOT/'.local/see-through-download-status.json', task/'.local/see-through-download-status.json')
    index = json.loads((ROOT/'assets/library/INDEX.json').read_text(encoding='utf-8'))
    # Preserve the complete central index and scopes, but physically expose only unbound art.
    shutil.copyfile(ROOT/'assets/library/INDEX.json', task/'assets/library/INDEX.json')
    allowed = {'mouth-art-v2', 'mouth-art-v1', 'spiral-eye-v1', 'cheek-blush-v1', 'face-shadow-v1'}
    for asset in index['assets']:
        if asset['id'] in allowed:
            shutil.copytree(ROOT/'assets/library'/asset['path'], task/'assets/library'/asset['path'])
    home = evidence/'dsh_home'
    home.mkdir()
    credentials = Path.home()/'.dsh/.credentials.yaml'
    if credentials.is_file():
        shutil.copyfile(credentials, home/'.credentials.yaml')
    write(task/'config/test_runtime.json', {
        'schema': 'dsh-fullflow-runtime/1', 'python': str(task/'.local/see-through-env/Scripts/python.exe'),
        'qwen_python': None if qwen_space else str(task/'.local/comfy-qwen21-env/Scripts/python.exe'),
        'qwen_source': None if qwen_space else str(task/'vendor/ComfyUI_qwen21_restored'),
        'editor_api': 'http://127.0.0.1:47849/api', 'comfy_api': qwen_space or 'http://127.0.0.1:47844',
        'seethrough_space': split_space or None,
        'frozen_snapshot': freeze, 'tool_manifest': records,
        'central_library_art_ids': sorted(allowed), 'production_outputs_present': False,
        'note': 'Dependency junctions provide software and weights only. Production decisions belong to DSH.'})
    write(evidence/'setup.json', {'task_root': str(task), 'evidence_root': str(evidence), 'dsh_home': str(home),
                                 'workspace_acl_preflight':acl,
                                 'input': {'file': str(task/'input'/source.name), 'sha256': sha(source)},
                                 'frozen_snapshot': freeze, 'tools': records})
    verify_frozen_docs(task)
    print(json.dumps({'task_root': str(task), 'evidence_root': str(evidence), 'tool_count': len(records)}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--input', required=True, type=Path)
    args = parser.parse_args()
    prepare(args.name, args.input.resolve())
