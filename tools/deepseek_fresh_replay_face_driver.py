"""DS replays its reviewed face cleanup into its own v3 native model.

This closes an operator-provenance gap; it is not another visual repair attempt.
Earlier outputs and approvals remain historical, and this branch needs new review.
"""
from pathlib import Path
import argparse
from deepseek_workflow_driver import ROOT, STRING, function, image_part, read, save, sha
from deepseek_bounded_tool_loop import run
from frozen_docs import verify_frozen_docs
from replace_reviewed_native_face import main as replace_face
from verify_fresh_replay_source import verify
from audit_fresh_native_motion import main as audit


TOOLS = [
    function('apply_reviewed_face_cleanup', 'Apply this character reviewed native neural face cleanup to the DS-created v3 model, rebuild the native atlas and export into a new branch. No inference or new pixels.', {}),
    function('render_replayed_model', 'Render the newly produced model at keys, intermediate head/body combinations and 90 continuous samples. Return actual pixels and coordinates.', {}),
    function('record_visual_review', 'Review only the actual image samples received; mathematical preservation is not art acceptance.',
             {'decision': {'type': 'string', 'enum': ['candidate', 'reject', 'uncertain']},
              'face_cleanup': STRING, 'head_hair_neck': STRING, 'body_clothing': STRING,
              'intermediate_quality': STRING, 'visible_problems': {'type': 'array', 'items': STRING}, 'limitations': STRING})]


def main(project,complete=False):
    freeze = verify_frozen_docs()
    rig = project / 'rigging'
    session = rig / ('config/ds_fresh_complete_face_v4' if complete else 'config/ds_fresh_replay_face_v4')
    session.mkdir(exist_ok=False)
    output = rig / ('native_autoface_fresh_complete_v4' if complete else 'native_autoface_fresh_replay_v4')
    source = rig / ('native_autoface_fresh_complete_v3/FreshHeadBody.cmo3' if complete else 'native_autoface_fresh_v3/FreshHeadBody.cmo3')
    if complete:
        approval=read(source.parent/'codex_secondary_review.json')
        if not approval['pass_for_model'] or approval['model_sha256']!=sha(source) or approval['frozen_snapshot']!=freeze:
            raise ValueError('Current complete-lineage motion review required')
    reference = rig / 'native_autoface_fresh_v4/FreshHeadBody_CleanFace.cmo3'
    repair = project / 'raw/splited/base_open/a02/head_refine/r01/face_cleanup/a02'
    cleanup = read(repair / 'execution-receipt.json')
    state = {'frozen_snapshot': freeze, 'status': 'ready', 'source_model': str(source),
             'source_sha256': sha(source), 'user_acceptance': False}
    save(session / 'state.json', state)
    plan = {'frozen_snapshot': freeze, 'source_model': str(source), 'source_sha256': sha(source),
            'existing_recipe_reference': str(reference), 'reference_sha256': sha(reference),
            'repair_receipt': str(repair / 'execution-receipt.json'), 'repair_receipt_sha256': sha(repair / 'execution-receipt.json'),
            'purpose': 'Actual DS continuation from DS v3, closing the face atlas operation gap without relabeling the old Codex operation.',
            'new_visual_repair_attempt': False,
            'tools': [{'path': str(ROOT / 'tools' / n), 'sha256': sha(ROOT / 'tools' / n)} for n in
                      ['deepseek_fresh_replay_face_driver.py', 'replace_reviewed_native_face.py',
                       'verify_fresh_replay_source.py', 'cubism_refresh_native_atlas.py',
                       'audit_fresh_native_motion.py', 'deepseek_bounded_tool_loop.py']]}
    save(session / 'plan.json', plan)

    def execute(name, args):
        if verify_frozen_docs() != freeze or sha(source) != state['source_sha256']:
            raise ValueError('Frozen instructions or source changed')
        images = []
        if name == 'apply_reviewed_face_cleanup':
            if state['status'] != 'ready':
                raise ValueError('Do not repeat the replacement operation; preserve the existing output')
            state['status'] = 'applying'; save(session / 'state.json', state)
            result = replace_face(project, output=output, spec_path=session / 'face_replacement_spec.json',
                                  source_folder=source.parent if complete else None)
            state.update(model=result['model'], model_sha256=result['sha256'])
            comparison = verify(reference, Path(result['model']))
            save(output / 'same_character_reference_equivalence.json', comparison)
            result.update(reference_equivalence=comparison, visual_acceptance=False)
            state['status'] = 'needs_render'
        elif name == 'render_replayed_model':
            if state['status'] != 'needs_render':
                raise ValueError('A completed new native model is required')
            state['status'] = 'rendering'; save(session / 'state.json', state)
            out, result = audit(output, port=48956 if complete else 48940)
            images = [{'label': 'Actual newly replayed Core model: ' + n, 'path': str(out / (n + '.png'))}
                      for n in ['nine_keys', 'sixteen_intermediates', 'body_combined', 'grid_30_30', 'grid_60_0']]
            state['status'] = 'needs_review'
        elif name == 'record_visual_review':
            if state['status'] != 'needs_review':
                raise ValueError('New actual rendered images are required')
            result = dict(args, model=state['model'], model_sha256=state['model_sha256'],
                          reviewer='DeepSeek direct actual image input', user_acceptance=False,
                          codex_secondary_review='pending', anatomical_occiput_recovered=False)
            save(session / 'ds_review.json', result)
            state['status'] = 'needs_codex_secondary_review'
        else:
            raise ValueError('Unknown bounded operation')
        save(session / 'state.json', state)
        return result, images

    prompt = ('继续你已选图、生成、拆分、绑定的粉发白帽白裙角色。你已实际生成v3头身模型，'
              '并用原生LaMa完成脸底清理a02；该清理已有二审通过记录。此前将清理结果装回图集由Codex执行，'
              '所以那一条不能算你的独立复现。现在由你亲自调用有界工具，从你自己的v3重新完成这一步，'
              '保存新目录，不复制旧最终模型、不冒称是新一轮从零生成、不重新推理。先apply_reviewed_face_cleanup，'
              '再render_replayed_model，收到真实图像后record_visual_review。随后必须等待Codex二审。'
              '相同角色的精确来源、坐标与父级一致证明只允许重用已有测量，不转移旧视觉验收。'
              '检查脸上有无残留眉眼、发根空腔、头发与脸分离、颈部扭曲或硬折、衣服剧变、关键点之间模糊。'
              '当前没有做闭眼、张嘴、圈圈眼和手势，它们属于下一阶段；不能以存在滑条判定已绑定。'
              '这里只给你9个关键点、16个中间点、4个头身组合及两张完整分辨率帧，不能声称看完90帧视频。'
              '枕骨位置仍不是解剖实测。候选/拒绝/不确定如实记录，用户验收保持false。'
              '下面两图只是原生脸底输入与已清理输出，还不是当前模型的播放结果。')
    messages = [{'role': 'system', 'content': '直接调用有界工具并审核真实像素，不使用DSH、子代理、鼠标或键盘。'},
                {'role': 'user', 'content': [{'type': 'text', 'text': prompt},
                 {'type': 'text', 'text': 'Native face before cleanup'}, image_part(cleanup['source']),
                 {'type': 'text', 'text': 'Previously DS-cleaned native face'}, image_part(cleanup['output'])]}]
    if complete:
        messages[1]['content'].insert(0,{'type':'text','text':'本次起点是你重新静态导入并原生建立的新complete_v3，完整来源继续沿该分支。历史Codex导入和先前replay分支均不改写。文件grid索引需减30才是头XY参数，不是度数；参考配方只用于同角色已定行为的重放。'})
    run(session, plan, messages, TOOLS, execute,
        lambda: state['status'] == 'needs_codex_secondary_review', max_rounds=7)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--complete-lineage',action='store_true');args=parser.parse_args()
    main(args.project.resolve(),complete=args.complete_lineage)
