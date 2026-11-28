"""Prepare one immutable, unattended connectivity trial before its fresh DSH session.

The user's test-only review timing override is confined to this new test copy.
Normal production tools and the four frozen documents are not changed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from prepare_dsh_fullflow import prepare
from psd_workflow import ROOT, read, sha, write


POLICY_HELPER = '''"""Explicit user-authorized diagnostic transit; never a quality approval."""
from pathlib import Path
import hashlib,json

ROOT=Path(__file__).resolve().parents[1]

def diagnostic_trial(project):
    project=Path(project).resolve()
    policy_path=ROOT/'config/trial_policy.json'
    if not policy_path.is_file(): return False
    policy=json.loads(policy_path.read_text(encoding='utf-8'))
    required={'schema':'dsh-unattended-connectivity/1','unattended':True,
              'operator_intervention':'forbidden_after_launch','external_review':'after_first_exit',
              'artifact_scope':'diagnostic_only','resume_existing_session':False}
    if any(policy.get(k)!=v for k,v in required.items()): raise ValueError('Invalid connectivity policy')
    if not project.is_relative_to(ROOT/'workspace'): raise ValueError('Wrong trial project')
    plan_path=project/'raw/config/plan.json'
    if plan_path.exists():
        plan=json.loads(plan_path.read_text(encoding='utf-8'))
        if plan.get('connectivity_policy_sha256')!=hashlib.sha256(policy_path.read_bytes()).hexdigest():
            raise ValueError('Connectivity policy changed after project creation; discard this trial')
    return True

def validate_plan(plan):
    policy=json.loads((ROOT/'config/trial_policy.json').read_text(encoding='utf-8'))
    contract=policy['production_contract']
    for key,value in contract['settings'].items():
        if key not in plan or plan[key]!=value:
            raise ValueError('Use the trial setting for '+key)
    sources=[{'id':row['id'],'kind':row['kind'],'yaw':row.get('yaw'),'pitch':row.get('pitch')} for row in plan['jobs']]
    if sources!=contract['source_jobs']:
        raise ValueError('This trial generates only the front base_open; capture turn tests from the native model.')
'''


def replace_once(path, before, after):
    text = path.read_text(encoding='utf-8-sig')
    if text.count(before) != 1:
        raise ValueError('The reviewed adapter boundary changed: '+str(path))
    path.write_text(text.replace(before, after), encoding='utf-8')


def configure_native_review_timing(task):
    face = task/'tools/cubism_native_autoface_ops.py'
    text = face.read_text(encoding='utf-8')
    start = text.index("            review_path=Path(cfg['cardinal_review']['path']).resolve()")
    finish = text.index("        else:\n            if phase=='motion':", start)
    prior = text[start:finish]
    replacement = ("            from connectivity_policy import diagnostic_trial\n"
                   "            if diagnostic_trial(project):\n"
                   "                save_json('connectivity_corner_transit.json',{'status':'diagnostic_transit_only','source_sha256':cfg['source_sha256'],'policy_sha256':hashlib.sha256((root/'config/trial_policy.json').read_bytes()).hexdigest(),'visual_acceptance':False,'external_review':'pending_after_first_exit'})\n"
                   "            else:\n" + ''.join('    '+line if line.strip() else line for line in prior.splitlines(keepends=True)))
    face.write_text(text[:start]+replacement+text[finish:], encoding='utf-8')
    client = task/'tools/dsh_editor_client.py'
    replace_once(client, "        if phase == 'corners':\n            review = (project/options['cardinal_review_file']).resolve()",
                 "        import sys\n        sys.path.insert(0,str(root/'tools'))\n        from connectivity_policy import diagnostic_trial\n        if phase == 'corners' and not diagnostic_trial(project):\n            review = (project/options['cardinal_review_file']).resolve()")
    replace_once(client, "    store(folder/'request.json', request)\n    store(root/'review_queue'/(token+'.json'), request)",
                 "    import sys\n    sys.path.insert(0,str(root/'tools'))\n    from connectivity_policy import diagnostic_trial\n    if diagnostic_trial(project):\n        request['status']='recorded_for_postrun_review'\n        request['visual_acceptance']=False\n        store(folder/'request.json',request)\n        store(root/'review_queue'/(token+'.json'),request)\n        return {'status':'recorded_for_postrun_review','request':str(folder/'request.json'),'visual_acceptance':False,'external_review':'after_first_exit','wait_for_operator':False}\n    store(folder/'request.json', request)\n    store(root/'review_queue'/(token+'.json'), request)")
    shutil.copyfile(client, task/'toolkit/editor_client.py')


def setup(name, source):
    prepare(name, source)
    task = ROOT/'workspace'/name
    evidence = ROOT/'.local/dsh_fullflow_runs'/name
    policy = {
        'schema': 'dsh-unattended-connectivity/1', 'unattended': True,
        'operator_intervention': 'forbidden_after_launch', 'external_review': 'after_first_exit',
        'artifact_scope': 'diagnostic_only', 'resume_existing_session': False,
        'operator_changes_require_fresh_session_and_workspace': True,
        'purpose': 'Test one conversation from original image through generation, split, PSD, rigging and export/playback; final quality review occurs after the first run ends.',
        'user_override': '你不应该中途拦截，我们要测试的是无人干预一次连通的能力。所以这个dsh会话作废了，需要你重新开始。每一次修改都必须更改文件然后完全重新开始，所以减少你的更改次数。这更多地是一个连通性测试而不是修改成果。',
        'user_stop_and_restart': '请你终止这一个dsh会话以及附带所有进程，重新开始',
        'no_artistic_pass_is_inferred': True,
        'production_source_integrity_and_motion_limits_still_apply': True,
        'operator_readonly_analysis_during_run':True,
        'operator_analysis_may_be_delivered_to_producer':False,
        'repeat_until_independent_success':True,
        'latest_user_goal':'更新一下目标，需要中途可以分析但不介入，反复重跑直到成功让dsh可以独立完成',
        'production_contract':{
            'settings':{'route':'native-front','grid':None,'qwen_steps':28,'st_resolution':1280,'st_steps':30,'seed':42},
            'source_jobs':[{'id':'base_open','kind':'base','yaw':0,'pitch':0}],
            'required_binding':['native whole-body hierarchy','native face cardinals then corners from the front PSD','head and hair turn with neck and collar attachment','body yaw/pitch/roll within MOTION_POLICY','breath','continuous independent left/right blink with visible closed eyelash','gaze, brows and visible library-backed expressions','generic mouth handoff','independent small arm and leg movements, skirt sway','hair physics','official Framework expression and all motion playback','editable CMO3 and complete model3 references','actual control sliders'],
            'proof':'PSD-registered shoulder-front versus rear strand and collar observations, current hair/final attachment reports from the delivered model (fringe, roots, tips, brows and applicable neckwear), actual neutral/endpoints/intermediate frames, visible expressions, official Framework motion playback, idle across two loop seams and physics response.',
            'no_scope_reduction_for_time_or_cost':True,
            'character_artwork_retry':'The producer may retry its own visible generation or modeling failures within this same live session using new versioned files; the operator may not help.'},
        'prior_trial': 'invalidated; no artifacts, prompts, recipes, reviews or session history supplied'}
    write(task/'config/trial_policy.json', policy)
    (task/'tools/connectivity_policy.py').write_text(POLICY_HELPER, encoding='utf-8')
    shutil.copyfile(ROOT/'tools/dsh_pipeline_io.py', task/'tools/dsh_pipeline_io.py')
    shutil.copytree(ROOT/'config/model-locks', task/'config/model-locks')
    shutil.copyfile(ROOT/'config/runtime-sources.json', task/'config/runtime-sources.json')
    flow = task/'tools/psd_workflow.py'
    replace_once(flow, "    plan['tool_sha256'] = tool_hashes(route)",
                 "    from connectivity_policy import diagnostic_trial, validate_plan\n"
                 "    if diagnostic_trial(run):\n"
                 "        validate_plan(plan)\n"
                 "        plan['connectivity_policy_sha256']=sha(ROOT/'config/trial_policy.json')\n"
                 "        plan['artifact_scope']='diagnostic_only'; plan['external_quality_review']='pending_after_first_exit'\n"
                 "    plan['tool_sha256'] = tool_hashes(route)")
    replace_once(flow, "    d,rec=completed_qwen(run,item); review=read(review_dir(run)/'review.json').get(item['id'],{})",
                 "    d,rec=completed_qwen(run,item)\n    from connectivity_policy import diagnostic_trial\n    if diagnostic_trial(run): return d,rec  # diagnostic processing only, no visual approval\n    review=read(review_dir(run)/'review.json').get(item['id'],{})")
    replace_once(flow,"    return run,plan\ndef job_dir", "    from connectivity_policy import diagnostic_trial,validate_plan\n    if diagnostic_trial(run): validate_plan(plan)\n    return run,plan\ndef job_dir")
    configure_native_review_timing(task)
    # The policy is an explicit test input. Keep the frozen documents byte-identical.
    readme = '''# Unattended connectivity trial runtime

Read `config/trial_policy.json` first. It records the user's explicit override for this run.
The four frozen documents remain the technical source and are byte-identical. In this test,
external stage approval is deferred until the first run exits. No operator feedback,
manual decisions, corrective messages, session resume or mid-run harness changes will occur.
Everything produced remains diagnostic, with external visual acceptance pending.

All character generation, material decisions, modeling and self-checks belong to this session.
Do not wait for operator decision.json files. `checkpoint` records evidence for post-run review,
and returns recorded_for_postrun_review; it never returns a fake passed verdict.
The native cardinal/corner engines are unchanged. The explicit diagnostic route permits
their sequential execution without inventing an ImageGen or artistic approval receipt.

Actual runtime paths are in config/test_runtime.json. The CLI tools are in tools and stage
entrypoints are created by psd_workflow.py new in workspace/<project>. The file transport is
already listening at root operations/ (generation/PSD) and, after new_project, at each project
operations/ (Cubism). Root operations support verify_frozen,new_project,qwen,split,export_psd,
update_qwen_plan,prepare_variant_review,review_sheet,checkpoint,library,attach_binding_transport.
It also supports image_info(images:[paths]), native_subdivide(project,variant,part) and clock.
Exact fields are in tools/dsh_pipeline_io.py. Cubism fields are in TOOL 5.1 and tools/ds_trial_io.py.
Use a unique request filename; inspect its .result.json. An inference wait is not a failed job.
Query the existing request and preserve prompt_id; never submit a duplicate because time passed.

The pipeline new_project operation creates the normal project, standards snapshot, and binds
the generic project file interface. Direct CLI new is also available; in that case attach the
binding transport explicitly before using project operations. Native client functions are in
toolkit/editor_client.py and copied into the project by the transport. Native rendering is real
Editor FBO capture; final model playback must use real SDK output.

Only unbound mouth art and generic expression PNG/SVGs are physically supplied from the central
library. The preserved INDEX includes unavailable historical rig paths and their original scopes;
do not use those rigs or any prior character recipe. Shared dependencies are software and weights.

For this trial new_project uses route=native-front, without grid or additional states.
Generate base_open, review it, then run SeeThrough at 1280/30 on the selected front attempt.
Before the PSD export, record variants.base_open.rigging in processed/config/mapping.json
from the aligned source and the actual front/shoulder and neck/collar overlaps (LAYER 5).
The project operation rig_attachments with action=route reads the registered PSD decision.
For shoulder-front twin tails, use action=bind_tails on the first hair pass, after facial XY,
with source, runtime and a new output directory. Follow the branch for visible rear hair or
mixed front/rear strands only where the registered drawing shows that material.
Import its layered PSD. Create the whole-body and facial deformers, generate and inspect
cardinals before corners, then connect hair, neck and body. Capture every angle and
intermediate pose from the same model. Use the front layers and indexed unbound art for
blink, gaze, brows and mouth. Bind the supported limb, cloth, physics and idle controls.
You may analyze actual outputs and fix your own failures autonomously, with new versioned
project scripts/configs and outputs. Do not finish merely because files exist. Complete
visible controls and actual playback. Budget is not a reason to drop body, hair or physics.
The operator may read logs and analyze outside your workspace, but no findings reach you.

Use the root operations/ and project operations/ host APIs for native tools and GPU jobs.
They run outside your workspace-write process boundary and are already listening. Do not
copy environments, models, vendor trees or create a runroot. Do not modify supplied tools,
documents or policy. Put your authored scripts and parameter specs in project stage config.
The host is a generic executor: it supplies no character decisions and no review verdict.
Project operation sdk_probe accepts source=<model3.json>, spec=<JSON>, output=<new folder>.
The spec accepts poses (name to parameter map), capture_sliders (default true), and
physics_seconds (4..12). It executes the official Core/Framework in a real headless browser,
captures every slider endpoint, all expressions, all motions and physics, and reports
responsive/unresponsive parameters and pixel differences. Read actual frames yourself;
successful loading alone does not imply visual quality. This API exists because Chromium
inside the worker sandbox may fail with Mojo access denied. Do not substitute a software
rasterizer for required final SDK playback.

Run project operation rig_attachments with action=audit, source=<current CMO3>,
runtime=<matching model3.json>, output=<new directory>, combined=<actual head/body values JSON>.
Use phase=hair before hair_body, then phase=final on the actual submission runtime. Inspect
the worst recorded pose on each side of the fringe, the tail roots and tips, brows relative
to their own side of the face, and the skin/band visibility at the collar. Submit the current
runtime path to checkpoint stage=final. A numerical result still needs the original frames.

For generic native branches use project operation native, action=native_body,
phase=create_branch, options={id,kind:'warp'|'rotation',targets:[actual IDs with one common
immediate parent],output_name:'New.cmo3',padding_fraction:0.06,bezier:[3,3]}. Create parents
before target animation. The Editor measures parent-local bounds and reparenting, rejects
neutral geometry shifts above 0.02 canvas units, and records a branch receipt. Rotation
also accepts pivot_fraction=[0..1,0..1] inside those measured bounds. Inspect the new saved
model with op=inspect,full=true before writing key grids. Its positions are parent-local;
they are often normalized near 0..1. Never add canvas-pixel offsets to those positions.
No guessed 1280-pixel rectangles below a normalized warp, no unsafe set_parent conversions.
Author motion proportional to measured local extents and verify actual SDK endpoint pixels.

Native body auto_deformers is required before the face workflow. Inspect native categories,
then give verified_categories with actual ArtMesh IDs where its classifier is visibly wrong.
Use each model's returned category deformer IDs, never assume historical Native_* IDs exist.
For op=edit or hierarchy generators, ctx.layers is optional and defaults to an empty list;
layers_registry may name your own current model layer registry. ctx.sources/full positions
come from the actual source. No previous character model or binding recipe is supplied.

For actual skirt front/back cloth use root native_subdivide with part='bottomwear' after
the registered split exists. It calls pinned native SeeThrough depth clustering and GPU
neural LaMa, preserving source hashes. Inspect the resulting clusters before mapping
source_kind='native_subdivision'. An upper/lower cut is not front/back. If the native
planes are unsuitable, retry generation/splitting yourself; do not relabel an arbitrary
partition as two depth planes. library/image_info/review_sheet and the binding transports
handle their native dependencies on the host; do not rebuild or copy the software stack.

Do not fabricate visual passes, model capabilities, files, commands, screenshots or playback.
Before your first exit, write project/submission/RESULT.json with status, project, input_sha256,
final_model (relative CMO3 path), final_sdk (relative model3 path), sdk_probe_receipt,
attachment_audits (the current hair and final report paths),
capability_map (each requested capability to actual parameter IDs and evidence paths),
delivery_manifest (all final files with bytes and SHA256), completed_stages and known_failures.
Use status='complete_pending_independent_review' only after all requested scope is present,
visible, self-reviewed and actually played. Otherwise use status='failed_diagnostic' and
list the concrete remaining failures. Keep the DSH goal/todos honest and include their files.
Record recoverable errors in the active stage, correct them and retry in this session.
Use current process, GPU, queue, log and artifact observations while calculations run.
'''
    (task/'toolkit/README.md').write_text(readme, encoding='utf-8')
    prompt = (ROOT/'config/dsh_native_front_prompt.txt').read_text(encoding='utf-8')
    initial_task = f'本轮工作区为 {task}，指定输入为 input/{source.name}。\n\n' + prompt
    (evidence/'first_task.txt').write_text(initial_task, encoding='utf-8')
    (evidence/'WORKLOG.md').write_text('# Unattended connectivity trial\n\nPrepared after the user invalidated the intervened 20261119 trial. Fresh workspace and DshHome; no resume controller and no stage reviewer process. All artifacts diagnostic until the first run ends and independent review is performed. Policy, tools and runtime files are recorded before launch. Operator modifications after launch invalidate this run and require a fresh session.\n', encoding='utf-8')
    tool_records = [{'path': str(path.relative_to(task)), 'sha256': sha(path)} for path in sorted((task/'tools').glob('*.py'))]
    runtime = read(task/'config/test_runtime.json')
    runtime['tool_manifest'] = tool_records
    runtime['trial_policy_sha256'] = sha(task/'config/trial_policy.json')
    runtime['external_review'] = 'after_first_exit'
    write(task/'config/test_runtime.json', runtime)
    for path in (task/'tools').glob('*.py'):
        compile(path.read_text(encoding='utf-8-sig'), str(path), 'exec')
    sealed=[]
    for relative in ['AGENTS.md','TOOL.md','LAYER.md','RIGGING.md','FROZEN_DOCS.lock.json','input','tools','toolkit','scripts','config']:
        p=task/relative
        for path in ([p] if p.is_file() else sorted(p.rglob('*'))):
            if path.is_file():sealed.append({'path':str(path.relative_to(task)),'bytes':path.stat().st_size,'sha256':sha(path)})
    write(evidence/'prepared_manifest.json', {
        'schema':'dsh-connectivity-prepared/1','task_root':str(task),'frozen_snapshot':runtime['frozen_snapshot'],
        'policy':{'path':str(task/'config/trial_policy.json'),'sha256':sha(task/'config/trial_policy.json')},
        'tools':tool_records,'sealed_files':sealed,'no_session_has_started':True,'no_resume_supervisor':True,
        'task':{'path':str(evidence/'first_task.txt'),'sha256':sha(evidence/'first_task.txt')}})
    print(json.dumps({'status':'prepared_before_first_launch','task_root':str(task),'evidence':str(evidence)},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',required=True)
    parser.add_argument('--input',type=Path,required=True)
    args=parser.parse_args()
    setup(args.name,args.input.resolve())
