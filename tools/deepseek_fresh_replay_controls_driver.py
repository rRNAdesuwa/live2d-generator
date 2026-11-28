"""Continue the actual DS replay through measured blink, body and cloth controls."""
from pathlib import Path
import argparse
import copy
import shutil
import time
from deepseek_workflow_driver import ROOT, STRING, function, image_part, read, save, sha
from deepseek_bounded_tool_loop import run
from frozen_docs import verify_frozen_docs
from verify_fresh_replay_source import verify
from bind_fresh_native_controls import bind
from audit_fresh_native_controls import main as audit
from prepare_head_neck_depth_candidate import api
from capture_neck_roll_editor import open_model


TOOLS = [function('bind_recorded_controls', 'On the actual replay source, reproduce the same-character final DS v7 control settings after source equivalence verification. This creates and exports a new model.', {}),
         function('render_and_capture_controls', 'Render actual blink, gaze, brows, head/body combinations and packaged breathing/clothing idle motion; capture the actual native Editor.', {}),
         function('record_control_review', 'Record a new visual review of supplied frames; do not transfer the historical review.',
                  {'decision': {'type': 'string', 'enum': ['candidate', 'reject', 'uncertain']},
                   'eyelids_and_gaze': STRING, 'brows': STRING, 'head_neck_hair': STRING,
                   'body_breath_clothes': STRING, 'intermediate_quality': STRING,
                   'visible_problems': {'type': 'array', 'items': STRING}, 'limitations': STRING})]


def main(project,complete=False):
    freeze = verify_frozen_docs(); rig = project / 'rigging'
    source = rig / ('native_autoface_fresh_complete_v4/FreshHeadBody_CleanFace.cmo3' if complete else 'native_autoface_fresh_replay_v4/FreshHeadBody_CleanFace.cmo3')
    source_review = source.parent / 'codex_secondary_review.json'
    approval = read(source_review)
    if not approval['pass_for_model'] or approval['model_sha256'] != sha(source) or approval['frozen_snapshot'] != freeze:
        raise ValueError('Current replay face secondary review required')
    prior_session = rig / ('config/ds_fresh_complete_face_v4' if complete else 'config/ds_fresh_replay_face_v4')
    if read(prior_session / 'state.json')['status'] != 'reviewed_for_controls':
        raise ValueError('DS face replay must have completed')
    recipe = rig / 'config/ds_fresh_controls_v7/controls_spec.json'
    original = read(recipe)
    if original['frozen_snapshot'] != freeze:
        raise ValueError('Recorded recipe uses different frozen requirements')
    proof = verify(Path(original['measurement']['model']), source)
    session = rig / ('config/ds_fresh_complete_controls_v7' if complete else 'config/ds_fresh_replay_controls_v7'); session.mkdir(exist_ok=False)
    output = rig / ('native_controls_fresh_complete_v7' if complete else 'native_controls_fresh_replay_v7')
    save(session / 'source_equivalence.json', proof)
    state = {'frozen_snapshot': freeze, 'status': 'ready', 'source_model': str(source),
             'source_sha256': sha(source), 'user_acceptance': False}
    save(session / 'state.json', state)
    plan = {'frozen_snapshot': freeze, 'source_model': str(source), 'source_sha256': sha(source),
            'recorded_recipe': str(recipe), 'recorded_recipe_sha256': sha(recipe),
            'current_secondary_review': str(source_review), 'current_secondary_review_sha256': sha(source_review),
            'source_equivalence': str(session / 'source_equivalence.json'),
            'recipe_settings': original['settings'], 'new_visual_repair_attempt': False,
            'tools': [{'path': str(ROOT / 'tools' / n), 'sha256': sha(ROOT / 'tools' / n)} for n in
                      ['deepseek_fresh_replay_controls_driver.py', 'bind_fresh_native_controls.py',
                       'audit_fresh_native_controls.py', 'verify_fresh_replay_source.py', 'deepseek_bounded_tool_loop.py']]}
    save(session / 'plan.json', plan)

    def execute(name, args):
        if verify_frozen_docs() != freeze or sha(source) != state['source_sha256']:
            raise ValueError('Source/frozen documents changed')
        images = []
        if name == 'bind_recorded_controls':
            if state['status'] != 'ready':
                raise ValueError('Do not repeat a native binding operation')
            state['status'] = 'binding'; save(session / 'state.json', state)
            cfg = copy.deepcopy(original)
            cfg['measurement'].update(model=str(source), model_sha256=sha(source))
            cfg.update(output=str(output), author='DeepSeek actual replay tool call',
                       implementation_sha256=sha(ROOT / 'tools/bind_fresh_native_controls.py'),
                       replay_recipe=str(recipe), replay_recipe_sha256=sha(recipe),
                       measurement_reuse_proof=str(session / 'source_equivalence.json'), user_acceptance=False)
            spec = session / 'controls_spec.json'; save(spec, cfg)
            result = bind(spec)
            state.update(status='needs_render', model=result['model'], model_sha256=result['model_sha256'])
            comparison = verify(rig / 'native_controls_fresh_v7/FreshControls.cmo3', Path(result['model']))
            save(output / 'same_character_reference_equivalence.json', comparison)
            result = {'model': result['model'], 'model_sha256': result['model_sha256'],
                      'reference_equivalence': comparison, 'visual_approval_transferred': False}
        elif name == 'render_and_capture_controls':
            if state['status'] != 'needs_render':
                raise ValueError('New saved model required')
            state['status'] = 'rendering'; save(session / 'state.json', state)
            out, result = audit(output, port=48958 if complete else 48942,
                                reference_capture=source.parent / 'dynamic_audit/runtime_result.json')
            for n in ['eyes_contact', 'gaze_contact', 'brows_contact', 'roll_contact', 'breath_contact',
                      'combined_contact', 'idle_contact', 'eye_0_0', 'eye_1_0', 'combined_2_2']:
                images.append({'label': 'Actual replay Core: ' + n, 'path': str(out / (n + '.png'))})
            open_model(Path(state['model'])); captures = []
            for i, values in enumerate([{'ParamEyeLOpen': 0, 'ParamEyeROpen': 0},
                    {'ParamAngleX': 30, 'ParamAngleY': -30, 'ParamAngleZ': 30, 'ParamBodyAngleZ': 10, 'ParamBreath': 1, 'ParamClothSway': 1}]):
                actual = api({'op': 'extension', 'action': 'parameters', 'values': values, 'reset': True})
                time.sleep(.35)
                cap = api({'op': 'extension', 'action': 'capture', 'name': 'fresh_replay_controls_' + str(time.time_ns())})
                for j, row in enumerate(cap['captures']):
                    dest = session / f'editor_{i}_{j}.png'; shutil.copy2(row['path'], dest)
                    images.append({'label': 'Actual native Editor; parameter values, not degrees: ' + str(values), 'path': str(dest)})
                captures.append({'parameters': actual, 'capture': cap})
            save(session / 'editor_captures.json', captures)
            state['status'] = 'needs_review'
        elif name == 'record_control_review':
            if state['status'] != 'needs_review':
                raise ValueError('Actual newly rendered images required')
            result = dict(args, model=state['model'], model_sha256=state['model_sha256'],
                          reviewer='DeepSeek actual direct image input', codex_secondary_review='pending',
                          anatomical_occiput_recovered=False, user_acceptance=False)
            save(session / 'ds_review.json', result)
            state['status'] = 'needs_codex_secondary_review'
        else:
            raise ValueError('Unknown bounded operation')
        save(session / 'state.json', state)
        return result, images

    status = api({'op': 'status'}); previous = Path(status['current']['file'])
    previous_values = api({'op': 'extension', 'action': 'parameters', 'values': {}, 'reset': False})['values']
    frame = next(w for w in status['windows'] if w['title'].startswith('Live2D Cubism Editor'))
    prompt = ('你已亲自从v3完成脸底替换并实际渲染，新分支已通过Codex本阶段二审。继续用新模型复现你自己的最终v7控制配方，'
              '不另做美术返工，不复制旧最终模型。工具已核对同角色26张嵌入图、全部关键形和父级一致，可复用当前角色测量。'
              '依次bind_recorded_controls、render_and_capture_controls，收到真实画面后record_control_review。'
              '眨眼、笑眼、眼球遮罩、眉毛、头Z、身体摆动、呼吸与服装待机都要有真实动作。'
              '头Z参数30对应头倾8度，身体Z参数10与头跟随合计2.1度；参数不是角度。'
              '上一轮你把文件名grid_60_0误读成60度，它实际是ParamAngleX=30、ParamAngleY=-30，请不要再次混淆。'
              '检查闭眼残瞳、笑眼是否硬直切边、发根脱离、颈衣领扭曲或裂口、衣服异常伸缩及中间模糊。'
              '灰色刘海阴影是已记录来源观感，不因该条重复重生成素材。数字零翻面不是自然度通过。'
              '126帧8.4秒待机由实际官方运行时播放，只给12个抽样帧，不声称观看了完整视频。'
              '尚未执行嘴、圈圈眼、瞳孔缩小、发梢物理、三套袖臂；这不是最终完整模型。'
              '如有缺陷如实记录，保留不确定；枕骨没有解剖实测，用户验收保持false。')
    messages = [{'role': 'system', 'content': '只使用有界API工具和实际图片，不用DSH、子代理或UI输入。'},
                {'role': 'user', 'content': [{'type': 'text', 'text': prompt}, image_part(source.parent / 'dynamic_audit/grid_30_30.png')]}]
    try:
        api({'op': 'extension', 'action': 'frame_size', 'width': 1600, 'height': 1000})
        run(session, plan, messages, TOOLS, execute,
            lambda: state['status'] == 'needs_codex_secondary_review', max_rounds=7)
    finally:
        open_model(previous)
        api({'op': 'extension', 'action': 'parameters', 'values': previous_values, 'reset': True})
        api({'op': 'extension', 'action': 'frame_size', 'width': frame['width'], 'height': frame['height']})
        save(session / 'restored_editor.json', {'file': str(previous), 'values': previous_values, 'ui_input_used': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--complete-lineage',action='store_true');args=parser.parse_args()
    main(args.project.resolve(),complete=args.complete_lineage)
