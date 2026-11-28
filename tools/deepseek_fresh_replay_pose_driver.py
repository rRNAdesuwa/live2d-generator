"""Actual DS native arm-pose replay on the continuous fresh-character branch."""
from pathlib import Path
import argparse, copy, shutil, time
from deepseek_workflow_driver import ROOT, STRING, function, image_part, read, save, sha
from deepseek_bounded_tool_loop import run
from frozen_docs import verify_frozen_docs
from verify_fresh_replay_source import verify
from prepare_fresh_pose_arm_import import prepare
from bind_fresh_pose_arms import bind
from restore_fresh_pose_import_parent import restore
from audit_fresh_pose_arms import audit
from prepare_head_neck_depth_candidate import api
from capture_neck_roll_editor import open_model


TOOLS = [
    function('read_same_character_arm_frames', 'Inspect measured shoulder overlap, original parents and approved native pose sources after exact source comparison.', {}),
    function('import_and_bind_recorded_pose_arms', 'Natively import the three approved whole sleeve-arm branches, bind the recorded two-degree swing and restore the observed original root parent.', {}),
    function('render_pose_review', 'Render actual 52 Core states, three separate gesture motions and four expression presets; capture native Editor.', {}),
    function('record_pose_review', 'Give a concrete visual opinion about this new output; preserve uncertainty and existing defects.', {
        'decision': {'type': 'string', 'enum': ['candidate', 'reject', 'uncertain']},
        'shoulder_attachment': STRING, 'pose_readability': STRING, 'motion_naturalness': STRING,
        'head_neck_hair_clothing': STRING, 'visible_problems': {'type': 'array', 'items': STRING}, 'limitations': STRING})]


def main(project,complete=False):
    freeze = verify_frozen_docs(); rig = project/'rigging'
    branch='complete' if complete else 'replay'
    source = rig/f'native_hair_fresh_{branch}_v11/FreshHair.cmo3'
    approval_path = source.parent/'codex_secondary_review.json'; approval = read(approval_path)
    if not approval['pass_for_model'] or approval['model_sha256'] != sha(source) or approval['frozen_snapshot'] != freeze:
        raise ValueError('Current hair secondary review required')
    if read(rig/f'config/ds_fresh_{branch}_hair_v11/state.json')['status'] != 'reviewed_for_pose':
        raise ValueError('Previous DS replay stage incomplete')
    measurement_path = rig/'pose_measurement_v1/measurement.json'; original = read(measurement_path)
    reference = Path(original['source_model'])
    if original['frozen_snapshot'] != freeze or sha(reference) != original['source_model_sha256']:
        raise ValueError('Recorded measured source changed')
    proof = verify(reference, source)
    assets_path = rig/'config/fresh_pose_binding_assets.json'; assets = read(assets_path)
    if assets['frozen_snapshot'] != freeze or not assets['all_pose_sources_cleared_for_binding_trial']:
        raise ValueError('Approved pose sources required')
    recipe_path = rig/'config/ds_fresh_pose_binding_v12/binding_spec.json'; recipe = read(recipe_path)
    if recipe['frozen_snapshot'] != freeze or recipe['arm_sway_deg'] != 2 or recipe['poses'] != assets['poses']:
        raise ValueError('Recorded same-character pose recipe changed')
    session = rig/f'config/ds_fresh_{branch}_pose_v12'; session.mkdir(exist_ok=False)
    output = rig/f'native_pose_arms_fresh_{branch}_v12'
    save(session/'source_equivalence.json', proof)
    measured = copy.deepcopy(original); measured.update(source_model=str(source), source_model_sha256=sha(source))
    current_measurement = session/'measurement.json'; save(current_measurement, measured)
    save(session/'measurement_reuse.json', {
        'original': str(measurement_path), 'original_sha256': sha(measurement_path),
        'current': str(current_measurement), 'current_sha256': sha(current_measurement),
        'source_equivalence': proof, 'new_shoulder_measurement_run': False,
        'torso_and_arm_correspondences_recomputed_during_import': True, 'visual_approval_transferred': False})
    state = {'status': 'ready', 'frozen_snapshot': freeze, 'source': str(source), 'source_sha256': sha(source), 'user_acceptance': False}
    save(session/'state.json', state)
    implementation = ['deepseek_fresh_replay_pose_driver.py', 'prepare_fresh_pose_arm_import.py', 'measure_fresh_pose_arms.py',
                      'fresh_arm_correspondence.py', 'bind_fresh_pose_arms.py', 'bind_native_pose_arms.py', 'cubism_bootstrap.py',
                      'cubism_compact_mesh.py', 'restore_fresh_pose_import_parent.py', 'audit_fresh_pose_arms.py',
                      'verify_fresh_replay_source.py', 'deepseek_bounded_tool_loop.py']
    files = [{'path': str(ROOT/'tools'/n), 'sha256': sha(ROOT/'tools'/n)} for n in implementation]
    plan = {'frozen_snapshot': freeze, 'source': str(source), 'source_sha256': sha(source),
            'current_review': str(approval_path), 'current_review_sha256': sha(approval_path),
            'assets': str(assets_path), 'assets_sha256': sha(assets_path),
            'recorded_recipe': str(recipe_path), 'recorded_recipe_sha256': sha(recipe_path),
            'measurement': str(current_measurement), 'measurement_sha256': sha(current_measurement),
            'tools': files, 'visual_approval_transferred': False}
    save(session/'plan.json', plan)

    def execute(name, args):
        if verify_frozen_docs() != freeze or sha(source) != state['source_sha256']:
            raise ValueError('Source or frozen instructions changed')
        images = []
        if name == 'read_same_character_arm_frames':
            if state['status'] != 'ready': raise ValueError('Measurements already read')
            result = {'measurement': measured, 'approved_assets': assets, 'source_comparison': proof,
                      'scope': 'Same-character alpha-overlap proxies, not anatomical joint recovery; shoulders reused, torso registration recomputed.'}
            images = [{'label': 'Original same-character measured shoulder overlaps, red diagnostic circles only',
                       'path': str(measurement_path.with_name('shoulder_attachment_diagnostic.png'))}]
            state['status'] = 'measured'
        elif name == 'import_and_bind_recorded_pose_arms':
            if state['status'] != 'measured' or output.exists(): raise ValueError('Preserve existing candidate; no repeat import')
            spec = {'schema': 'fresh-arm-pose-import/1', 'scope': 'fresh_native_measured_pose_arms/1', 'frozen_snapshot': freeze,
                    'measurement': str(current_measurement), 'measurement_sha256': sha(current_measurement), 'output': str(output),
                    'poses': assets['poses'], 'author': 'DeepSeek actual replay tool call', 'tools': files,
                    'source_review': str(assets_path), 'source_review_sha256': sha(assets_path),
                    'recorded_recipe': str(recipe_path), 'recorded_recipe_sha256': sha(recipe_path), 'user_acceptance': False}
            import_spec = session/'import_spec.json'; save(import_spec, spec)
            state['status'] = 'importing'; save(session/'state.json', state)
            imported = prepare(import_spec)
            binding_spec = session/'binding_spec.json'
            save(binding_spec, dict(spec, import_spec_sha256=sha(import_spec), arm_sway_deg=recipe['arm_sway_deg'],
                                    selection_reason='Exact replay of the recorded same-character two-degree planar shoulder sway.'))
            state.update(status='binding', imported=imported['imported']); save(session/'state.json', state)
            initial = bind(binding_spec)
            state.update(status='restoring_observed_root_parent', pre_restore_model=initial['model'],
                         pre_restore_model_sha256=initial['model_sha256']); save(session/'state.json', state)
            restored = restore(output)
            result = dict(restored, source_measurement_reused_after_exact_comparison=True,
                          actual_pose_registration_recomputed=True, visual_approval_transferred=False)
            state.update(status='needs_render', model=restored['model'], model_sha256=restored['model_sha256'], folder=restored['folder'])
        elif name == 'render_pose_review':
            if state['status'] != 'needs_render': raise ValueError('New native model required')
            state['status'] = 'rendering'; save(session/'state.json', state)
            out, result = audit(Path(state['folder']), port=48966 if complete else 48950)
            images = [{'label': 'Actual new Core '+n+(' — five samples from each of THREE SEPARATE motions; not a pose-switch sequence' if n == 'motion_samples_contact' else ''),
                       'path': str(out/(n+'.png'))} for n in ['poses_contact', 'combined_contact', 'sway_contact', 'expressions_contact', 'motion_samples_contact']]
            images += [{'label': 'Actual full-resolution pose '+str(i), 'path': str(out/f'pose_{i*13:03d}_upper.png')} for i in range(4)]
            open_model(Path(state['model'])); captures = []
            for i, values in enumerate([{'ParamArmPose': 1, 'ParamArmR': 1}, {'ParamArmPose': 2, 'ParamArmR': -1},
                    {'ParamArmPose': 3, 'ParamArmL': 1, 'ParamArmR': -1, 'ParamAngleX': 30, 'ParamAngleY': -30, 'ParamBodyAngleZ': 10, 'ParamBreath': 1}]):
                actual = api({'op': 'extension', 'action': 'parameters', 'values': values, 'reset': True}); time.sleep(.35)
                cap = api({'op': 'extension', 'action': 'capture', 'name': 'fresh_replay_pose_'+str(time.time_ns())})
                for j, row in enumerate(cap['captures']):
                    dest = session/f'editor_{i}_{j}.png'; shutil.copy2(row['path'], dest)
                    images.append({'label': 'Actual native Editor parameter values '+str(values), 'path': str(dest)})
                captures.append({'parameters': actual, 'capture': cap})
            save(session/'editor_captures.json', captures); state['status'] = 'needs_review'
        elif name == 'record_pose_review':
            if state['status'] != 'needs_review': raise ValueError('New actual rendered images required')
            result = dict(args, model=state['model'], model_sha256=state['model_sha256'],
                          reviewer='DeepSeek actual direct image input', codex_secondary_review='pending', user_acceptance=False)
            save(session/'ds_review.json', result); state['status'] = 'needs_codex_secondary_review'
        else:
            raise ValueError('Unknown bounded operation')
        save(session/'state.json', state); return result, images

    status = api({'op': 'status'}); previous = Path(status['current']['file'])
    values = api({'op': 'extension', 'action': 'parameters', 'values': {}, 'reset': False})['values']
    frame = next(w for w in status['windows'] if w['title'].startswith('Live2D Cubism Editor'))
    prompt = ('继续实际DS来源的新头发v11，读取read_same_character_arm_frames，执行import_and_bind_recorded_pose_arms，再render_pose_review并record_pose_review。'
              '复用已经由你生成并逐层审核、Codex二审的三套原生完整袖臂；本次不重新生成。肩锚点只有在新旧源像素、几何、父级、关键形精确相同后复用；衣身配准和纹理对应本次实际重算。'
              '沿用已记录2度附加纸面肩摆，与原身体2.1度合成4.1度，禁止放大到出平面。原生导入已知会改变一个旧根父级，工具实际恢复并严格检查，不把此技术修复算新美术返工。'
              '0原站姿、1低位摆手、2挥手、3摊手，整条袖臂切换；不是独立肘腕骨架，不支持连续翻掌。ParamArmPose用整数或零淡入淡出表情；窄小数过渡仍可混合。'
              '52静态状态、183动作帧中只提供15个顺序采样，分为三段独立的手势动作，每段保持一个姿势，绝不是0到1到2到3切换视频。4份真实表情文件另测瞬时姿势切换。'
              '请具体看肩缝、胳膊形态、细指可辨性、衣服和头颈发是否改变。移动克制和硬肩缝可以判不确定，不因所有参数生效就自动通过。'
              '前发实际绘制顺序170、手臂80；不能凭小图猜前后关系相反。文件索引及参数值不等于角度。'
              '原有灰色刘海阴影、粗睫毛、嘴风格过渡、高领短颈、枕骨未测仍保留。候选不等于自然度验收或用户批准。')
    messages = [{'role': 'system', 'content': '仅用有界API与实际图像完成复现和独立审核，不使用DSH、子代理、界面输入或shell。'},
                {'role': 'user', 'content': [{'type': 'text', 'text': prompt}, image_part(source.parent/'hair_audit/neutral.png')]}]
    try:
        api({'op': 'extension', 'action': 'frame_size', 'width': 1600, 'height': 1000})
        run(session, plan, messages, TOOLS, execute, lambda: state['status'] == 'needs_codex_secondary_review', max_rounds=8)
    finally:
        open_model(previous); api({'op': 'extension', 'action': 'parameters', 'values': values, 'reset': True})
        api({'op': 'extension', 'action': 'frame_size', 'width': frame['width'], 'height': frame['height']})
        save(session/'restored_editor.json', {'file': str(previous), 'values': values, 'ui_input_used': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--project', required=True, type=Path)
    p.add_argument('--complete-lineage',action='store_true');args=p.parse_args()
    main(args.project.resolve(),complete=args.complete_lineage)
