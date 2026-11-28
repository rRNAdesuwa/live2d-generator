"""DS imports indexed expressions and replays its final mouth recipe on the new branch."""
from pathlib import Path
import argparse
import copy
import shutil
import time
from deepseek_workflow_driver import ROOT, STRING, function, image_part, read, save, sha
from deepseek_bounded_tool_loop import run
from frozen_docs import verify_frozen_docs
from verify_fresh_replay_source import verify
from bind_fresh_native_expressions import prepare, bind
from repair_fresh_mouth_transition import repair
from align_fresh_mouth_contours import bind as align
from audit_fresh_native_expressions import main as audit
from review_fresh_expression_details import main as focused_audit
from prepare_head_neck_depth_candidate import api
from capture_neck_roll_editor import open_model


TOOLS = [function('bind_recorded_expressions', 'Natively import this character indexed expression assets, bind pupil/spiral/cheek controls, and execute the recorded final mouth recipe in new v8/v9/v10 folders. Historical failed intermediates are data, not newly approved outputs.', {}),
         function('render_expression_review', 'Render the actual new final expression model, play exported expression files, inspect mouth crossover/pupils/spiral with blink and gaze, and capture native Editor.', {}),
         function('record_expression_review', 'Review actual image pixels received from this run, with limitations stated.',
                  {'decision': {'type': 'string', 'enum': ['candidate', 'reject', 'uncertain']},
                   'mouth_transition': STRING, 'pupil_shrink': STRING, 'spiral_blink_gaze': STRING,
                   'cheek_and_style': STRING, 'head_neck_hair': STRING,
                   'visible_problems': {'type': 'array', 'items': STRING}, 'limitations': STRING})]


def main(project,complete=False):
    freeze = verify_frozen_docs(); rig = project / 'rigging'
    branch='complete' if complete else 'replay'
    source = rig / f'native_controls_fresh_{branch}_v7/FreshControls.cmo3'
    approval_path = source.parent / 'codex_secondary_review.json'; approval = read(approval_path)
    if not approval['pass_for_model'] or approval['model_sha256'] != sha(source) or approval['frozen_snapshot'] != freeze:
        raise ValueError('Current controls secondary review required')
    if read(rig / f'config/ds_fresh_{branch}_controls_v7/state.json')['status'] != 'reviewed_for_expressions':
        raise ValueError('Actual preceding DS stage must be complete')
    recipes = {8: rig / 'config/ds_fresh_expressions_v8/expression_spec.json',
               9: rig / 'config/ds_fresh_mouth_repair_v9/mouth_repair_spec.json',
               10: rig / 'config/ds_fresh_mouth_alignment_v10/spec.json'}
    original = {v: read(p) for v, p in recipes.items()}
    if any(v['frozen_snapshot'] != freeze for v in original.values()):
        raise ValueError('Recorded recipe freeze mismatch')
    proof = verify(Path(original[8]['measurement']['model']), source)
    session = rig / f'config/ds_fresh_{branch}_expressions_v10'; session.mkdir(exist_ok=False)
    outputs = {v: rig / f'native_expressions_fresh_{branch}_v{v}' for v in recipes}
    save(session / 'source_equivalence.json', proof)
    state = {'frozen_snapshot': freeze, 'status': 'ready', 'source_model': str(source),
             'source_sha256': sha(source), 'completed_native_steps': [], 'user_acceptance': False}
    save(session / 'state.json', state)
    plan = {'frozen_snapshot': freeze, 'source_model': str(source), 'source_sha256': sha(source),
            'recipes': [{'path': str(p), 'sha256': sha(p), 'step': v} for v, p in recipes.items()],
            'current_secondary_review': str(approval_path), 'current_secondary_review_sha256': sha(approval_path),
            'new_visual_repair_attempt': False, 'historical_rejections_rewritten': False,
            'tools': [{'path': str(ROOT / 'tools' / n), 'sha256': sha(ROOT / 'tools' / n)} for n in
                      ['deepseek_fresh_replay_expressions_driver.py', 'bind_fresh_native_expressions.py',
                       'repair_fresh_mouth_transition.py', 'align_fresh_mouth_contours.py',
                       'validate_fresh_recipe_replay.py', 'verify_fresh_replay_source.py',
                       'audit_fresh_native_expressions.py', 'review_fresh_expression_details.py', 'deepseek_bounded_tool_loop.py']]}
    save(session / 'plan.json', plan)

    def execute(name, args):
        if verify_frozen_docs() != freeze or sha(source) != state['source_sha256']:
            raise ValueError('Source/freeze changed')
        images = []
        if name == 'bind_recorded_expressions':
            if state['status'] != 'ready':
                raise ValueError('Do not repeat existing native steps; inspect retained state if a step failed')
            state['status'] = 'binding'; save(session / 'state.json', state)
            cfg = copy.deepcopy(original[8])
            cfg['measurement'].update(model=str(source), model_sha256=sha(source), materials=str(source.parent / 'materials_motion.json'))
            cfg.update(output=str(outputs[8]), selection_author='DeepSeek actual replay tool call',
                       implementation_sha256=sha(ROOT / 'tools/bind_fresh_native_expressions.py'),
                       recipe_reference=str(recipes[8]), recipe_reference_sha256=sha(recipes[8]),
                       measurement_reuse_proof=str(session / 'source_equivalence.json'), user_acceptance=False)
            spec = session / 'expression_v8_spec.json'; save(spec, cfg)
            prepare(spec); result = bind(spec)
            for version in [8, 9, 10]:
                if version != 8:
                    cfg = copy.deepcopy(original[version]); cfg.update(source=result['model'], source_sha256=result['model_sha256'],
                        output=str(outputs[version]), selection_author='DeepSeek actual recorded-recipe replay',
                        recorded_recipe_replay={'spec': str(recipes[version]), 'spec_sha256': sha(recipes[version])},
                        implementation_sha256=sha(ROOT / 'tools' / ('repair_fresh_mouth_transition.py' if version == 9 else 'align_fresh_mouth_contours.py')))
                    spec = session / f'expression_v{version}_spec.json'; save(spec, cfg)
                    result = repair(spec) if version == 9 else align(spec)
                comparison = verify(rig / f'native_expressions_fresh_v{version}/FreshExpressions.cmo3', Path(result['model']))
                save(outputs[version] / 'same_character_reference_equivalence.json', comparison)
                state['completed_native_steps'].append({'version': version, 'model': result['model'],
                    'model_sha256': result['model_sha256'], 'equivalence': str(outputs[version] / 'same_character_reference_equivalence.json'),
                    'new_visual_approval': False})
                save(session / 'state.json', state)
            state.update(status='needs_render', model=result['model'], model_sha256=result['model_sha256'])
            result = {'model': state['model'], 'model_sha256': state['model_sha256'],
                      'actual_native_steps': state['completed_native_steps'], 'visual_approval_transferred': False}
        elif name == 'render_expression_review':
            if state['status'] != 'needs_render':
                raise ValueError('New final expression model required')
            state['status'] = 'rendering'; save(session / 'state.json', state)
            out, broad = audit(outputs[10], port=48960 if complete else 48944)
            detail, fine = focused_audit(outputs[10], port=48962 if complete else 48946, crossover_motion=True)
            images = [{'label': 'Actual replay expression: ' + n, 'path': str(out / (n + '.png'))}
                      for n in ['pupil_contact', 'spiral_contact', 'cheek_contact', 'combined_contact',
                                'continuous_contact', 'pupil_100', 'spiral_1_100_30']]
            images += [{'label': 'Actual replay mouth/gaze detail: ' + n, 'path': str(detail / (n + '.png'))}
                       for n in ['mouth_detail', 'gaze_detail', 'crossover_detail']]
            open_model(Path(state['model'])); caps = []
            for i, values in enumerate([{'ParamMouthOpenY': .12},
                    {'ParamMouthOpenY': 1, 'ParamPupilSmall': 1},
                    {'ParamEyeSpiral': 1, 'ParamEyeLOpen': 1/3, 'ParamEyeROpen': 1/3, 'ParamEyeBallX': 1, 'ParamAngleX': 30}]):
                actual = api({'op': 'extension', 'action': 'parameters', 'values': values, 'reset': True}); time.sleep(.35)
                cap = api({'op': 'extension', 'action': 'capture', 'name': 'fresh_replay_expression_' + str(time.time_ns())})
                for j, row in enumerate(cap['captures']):
                    dest = session / f'editor_{i}_{j}.png'; shutil.copy2(row['path'], dest)
                    images.append({'label': 'Actual native Editor; parameter values, not degrees: ' + str(values), 'path': str(dest)})
                caps.append({'parameters': actual, 'capture': cap})
            save(session / 'editor_captures.json', caps)
            result = {'general_states': broad['states'], 'focused_states': fine['states'],
                      'working_controls': broad['working_controls'], 'pupil': broad['pupil'],
                      'closed_mouth_coverage': broad['closed_mouth_coverage'],
                      'flipped_triangles': broad['flipped_triangles'] + fine['flipped_triangles'],
                      'nonfinite': broad['nonfinite'] + fine['nonfinite'],
                      'expression_file_results': broad['expression_file_results'], 'visual_acceptance': False}
            state['status'] = 'needs_review'
        elif name == 'record_expression_review':
            if state['status'] != 'needs_review':
                raise ValueError('Actual rendered samples required')
            result = dict(args, model=state['model'], model_sha256=state['model_sha256'],
                          reviewer='DeepSeek actual direct image input', codex_secondary_review='pending', user_acceptance=False)
            save(session / 'ds_review.json', result); state['status'] = 'needs_codex_secondary_review'
        else:
            raise ValueError('Unknown bounded operation')
        save(session / 'state.json', state); return result, images

    status = api({'op': 'status'}); previous = Path(status['current']['file'])
    old_values = api({'op': 'extension', 'action': 'parameters', 'values': {}, 'reset': False})['values']
    frame = next(w for w in status['windows'] if w['title'].startswith('Live2D Cubism Editor'))
    prompt = ('继续你亲自复现的新v7分支。现在调用bind_recorded_expressions：真实原生导入库内通用嘴、圈圈眼与脸红，'
              '绑定当前角色测得的局部瞳孔缩小，并重放你原来v8→v9→v10的最终嘴型方案。'
              '这是相同源、相同配方的流程复现，不是第三次美术返修；中间v8/v9保留，不伪造新的拒绝或批准。'
              '已有两次嘴型美术返工上限不重置。工具只对精确匹配的同角色源允许执行原配方，其他源拒绝。'
              '随后render_expression_review，收到本次真实渲染后record_expression_review。'
              '重点检查0.05到0.18交接时旧灰嘴线与新红嘴是否错位/悬浮，闭嘴0仍是原生嘴线并遮住通用嘴；'
              '灰到红的风格变化已知，不能把它误报成图层脱离。瞳孔缩小应只影响中心区而非整只虹膜。'
              '圈圈眼0/1替换不与普通虹膜重叠，眼球四向和闭眼遮罩仍生效；微小位移目测不确定就保留不确定。'
              'DS上一阶段把衣袖运动归给ClothSway不准确，该参数只直接绑定上衣、前裙、后裙。'
              '文件索引不是角度；画面数值测量不是美术通过。两段连续运动只提供抽样，不声称逐帧看过视频。'
              '保留睫毛粗边、笑眼角硬、灰色刘海阴影与隐藏枕骨未校准等限制，不宣称最终交付。')
    messages = [{'role': 'system', 'content': '使用有界API和真实图像，不调用DSH、子代理或UI输入。'},
                {'role': 'user', 'content': [{'type': 'text', 'text': prompt}, image_part(source.parent / 'controls_audit/neutral.png')]}]
    try:
        api({'op': 'extension', 'action': 'frame_size', 'width': 1600, 'height': 1000})
        run(session, plan, messages, TOOLS, execute,
            lambda: state['status'] == 'needs_codex_secondary_review', max_rounds=7)
    finally:
        open_model(previous); api({'op': 'extension', 'action': 'parameters', 'values': old_values, 'reset': True})
        api({'op': 'extension', 'action': 'frame_size', 'width': frame['width'], 'height': frame['height']})
        save(session / 'restored_editor.json', {'file': str(previous), 'values': old_values, 'ui_input_used': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--complete-lineage',action='store_true');args=parser.parse_args()
    main(args.project.resolve(),complete=args.complete_lineage)
