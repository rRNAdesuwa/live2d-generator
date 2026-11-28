"""Execute project-owned stage launchers without copying shared implementations."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import time
import uuid
from frozen_docs import verify_frozen_docs, generation_policy

ROOT = Path(__file__).resolve().parents[1]
NATIVE_FRONT = 'native-front'
DIRECTION_SWAP = 'direction-swap'
STAGES = {
    'base': ('raw/config', '01_generate_base.py', 'qwen', ['--stage', 'base']),
    'variants': ('raw/config', '02_generate_variants.py', 'qwen', ['--stage', 'variants']),
    'split': ('raw/splited/config', '03_split.py', 'split', []),
    'export': ('processed/config', '04_export_psd.py', 'export', []),
    'bind': ('rigging/config', '05_bind.py', None, []),
    'attachments': ('rigging/config', '06_attachments.py', None, []),
}


def tool_hashes(route=NATIVE_FRONT,root=ROOT):
    binding_tools = {
        NATIVE_FRONT: ['cubism_bootstrap.py', 'cubism_native_body_ops.py', 'cubism_native_autoface_ops.py',
                       'rigging_handoff.py', 'native_rig_attachments.py', 'bind_twin_tails.py', 'cubism_attachment.py',
                       'hair_turn.py','review_hair_turn.py',
                       'cubism_verify_source_layers.py', 'cubism_sdk_probe.py', 'cubism_sdk_probe.html'],
        DIRECTION_SWAP: ['bind_nine_view_rig.py', 'cubism_direction_blend.py', 'cubism_contour_keyforms.py'],
    }
    names = ['psd_workflow.py', 'project_stage.py', 'frozen_docs.py', 'run_seethrough.py', 'hf_spaces.py', *binding_tools[route]]
    return {name: hashlib.sha256((root/'tools'/name).read_bytes()).hexdigest() for name in names}


def create_launchers(project, route=NATIVE_FRONT,root=ROOT,binding_only=False):
    project = Path(project).resolve()
    for stage, (folder, filename, _, _) in STAGES.items():
        if binding_only and stage not in ('bind','attachments'):
            continue
        if stage=='attachments' and route!=NATIVE_FRONT:
            continue
        directory = project/folder
        directory.mkdir(parents=True, exist_ok=True)
        path = directory/filename
        content = (
            '"""Project stage launcher. Shared tool versions are checked before execution."""\n'
            'from pathlib import Path\nimport sys\n'
            f'ROOT = Path({str(root)!r})\nPROJECT = Path({str(project)!r})\n'
            'sys.path.insert(0, str(ROOT / "tools"))\n'
            'from project_stage import execute\n'
            'if __name__ == "__main__":\n'
            f'    raise SystemExit(execute(PROJECT, {stage!r}))\n')
        if path.exists():
            if path.read_text(encoding='utf-8') != content:
                raise ValueError('Refusing to overwrite a modified stage launcher: ' + str(path))
        else:
            path.write_text(content, encoding='utf-8')


def binding_command(project, plan):
    route = plan['route']
    if route == NATIVE_FRONT:
        parser = argparse.ArgumentParser(description='Import the reviewed front PSD as a static Cubism model. Continue with RIGGING section 2.')
        parser.add_argument('--psd', required=True, type=Path)
        parser.add_argument('--output', required=True, type=Path)
        args = parser.parse_args()
        source, output = args.psd.resolve(), args.output.resolve()
        if source.suffix.lower() != '.psd' or not source.is_file():
            parser.error('Use the reviewed front working PSD.')
        if not (source.is_relative_to(project) or source.is_relative_to(ROOT/'output/psd'/project.name)):
            parser.error('Use this project’s working PSD or PSD export.')
        if output.parent != project/'rigging' or not output.name.startswith('native_autoface_'):
            parser.error('Use a new rigging/native_autoface_<version> directory for the native face stages.')
        from rigging_handoff import project_handoff
        handoff = project_handoff(project,required=bool(plan.get("rigging_handoff_schema")))
        if handoff and (handoff["hair_layout"]=="needs_review" or handoff["neckwear_kind"]=="needs_review"):
            parser.error("Confirm mapping.rigging hair_layout and neckwear_kind before importing the working PSD. The register action can record a decision on the existing PSD.")
        if handoff and hashlib.sha256(source.read_bytes()).hexdigest()!=handoff["psd_sha256"]:
            parser.error("Register this working PSD against its aligned front before binding it")
        return [sys.executable, '-B', str(ROOT/'tools/cubism_bootstrap.py'), str(source),
                '--output-dir', str(output), '--name', 'FrontImported']

    if route != DIRECTION_SWAP:
        raise ValueError('Unknown binding route: ' + str(route))
    parser = argparse.ArgumentParser(description='Bind explicitly selected direction-swap materials.')
    parser.add_argument('--materials', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--resume-static')
    args = parser.parse_args()
    argv = [sys.executable, '-B', str(ROOT/'tools/bind_nine_view_rig.py'),
            '--materials', str(args.materials.resolve()), '--output', str(args.output.resolve())]
    if args.resume_static:
        argv += ['--resume-static', str(Path(args.resume_static).resolve())]
    return argv


def execute(project, stage):
    from psd_workflow import load_run
    project, plan = load_run(project)
    frozen = verify_frozen_docs()
    folder, _, command, extra = STAGES[stage]
    if stage == 'attachments':
        if plan['route'] != NATIVE_FRONT:
            raise ValueError('Registered front materials belong to the native-front route')
        argv = [sys.executable,'-B',str(ROOT/'tools/native_rig_attachments.py'),*sys.argv[1:],'--project',str(project)]
    elif stage == 'bind':
        argv = binding_command(project, plan)
        (project/folder/'motion_policy.json').write_text(
            json.dumps({'status': 'required_not_proof_of_applied_keyforms',
                        'policy': generation_policy()['motion'],
                        'frozen_bundle_sha256': frozen['bundle_sha256']}, ensure_ascii=False, indent=2)+'\n',
            encoding='utf-8')
    else:
        argv = [sys.executable, '-B', str(ROOT/'tools/psd_workflow.py'), command,
                '--run', str(project), *extra]
    receipt = project/folder/('launch_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+uuid.uuid4().hex[:8]+'.json')
    record = {'stage': 'native_psd_import' if stage == 'bind' and plan['route'] == NATIVE_FRONT else stage,
              'route': plan['route'], 'argv': argv, 'frozen_bundle_sha256': frozen['bundle_sha256'], 'status': 'started'}
    receipt.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    result = subprocess.run(argv, cwd=ROOT)
    record.update(status='completed' if result.returncode == 0 else 'failed', returncode=result.returncode)
    receipt.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return result.returncode
