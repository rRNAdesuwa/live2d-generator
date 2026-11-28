"""Serial independent pose splits, each chosen and fully reviewed by direct DeepSeek."""
from pathlib import Path
import argparse
import json
from PIL import Image
from deepseek_native_split_driver import Stage, TOOLS, LAYER
from deepseek_workflow_driver import ROOT, STRING, function, image_part, read, save, sha
from deepseek_bounded_tool_loop import run
from frozen_docs import verify_frozen_docs


def main(project, plan_path):
    freeze = verify_frozen_docs()
    plan = read(plan_path)
    if plan['frozen_snapshot'] != freeze:
        raise ValueError('Frozen instructions changed')
    for tool in plan['tools']:
        if sha(tool['path']) != tool['sha256']:
            raise ValueError('Do not silently replay changed tool implementation')
    if [row['pose'] for row in plan['jobs']] != ['wave', 'sway_hand', 'palms_up']:
        raise ValueError('Expected all three separately authorized pose assets')
    tools = TOOLS[:-1] + [function('record_layer_audit',
        'Record all actual layers exactly once and separate arm readiness from unused-layer observations.',
        {'layers': {'type': 'array', 'items': LAYER}, 'head_and_hair_join_risks': STRING,
         'skirt_front_back_assessment': STRING, 'recommended_next_native_actions': STRING, 'summary': STRING,
         'arm_readiness': {'type': 'object', 'properties': {
             'ready_for_binding': {'type': 'boolean'}, 'shoulder_to_hand_continuity': STRING,
             'hand_and_cuff_quality': STRING, 'torso_contamination': STRING,
             'needs_native_subdivision': {'type': 'boolean'}, 'reason': STRING},
             'required': ['ready_for_binding', 'shoulder_to_hand_continuity', 'hand_and_cuff_quality',
                          'torso_contamination', 'needs_native_subdivision', 'reason'],
             'additionalProperties': False},
         'recommended_arm_layer_ids': {'type': 'array', 'items': STRING}})]
    rules = '\n\n'.join((ROOT / n).read_text(encoding='utf-8-sig') for n in ['AGENTS.md', 'TOOL.md', 'LAYER.md', 'RIGGING.md'])
    completed = []
    for job in plan['jobs']:
        approval = Path(job['approval'])
        if sha(approval) != job['approval_sha256']:
            raise ValueError('Actual source approval changed')
        stage = Stage(project, approval, stage_label=f"pose_{job['pose']}_a{job['attempt']:02d}")
        if stage.state['status'] == 'pending_codex_layer_secondary_review':
            review = read(stage.state['review'])
            if sha(review['layer_manifest']) != review['layer_manifest_sha256']:
                raise ValueError('Completed review evidence changed')
            completed.append({'pose': job['pose'], 'review': stage.state['review'], 'reused_completed': True})
            continue
        if stage.state['status'] not in ['head_crop_pending', 'head_crop_ready', 'native_layer_review_pending']:
            raise ValueError('Existing inference state must be resolved from saved PID/receipt, never restarted')
        message = ('继续你独立生成并审核的新角色姿态资产集。本图已通过你和Codex的手势检查。'
                   '此批用户只取袖臂/肘/袖口/手，不会替换已有头颈、身体、裙、腿和头发。'
                   '仍需每张完整图独立运行SeeThrough并逐一审核全部24层，未取材层如有问题如实记录，但不据此阻塞手臂。'
                   '第一步根据本图像素选择完整帽顶、头饰、耳、面部和下巴的紧凑head crop。头组不需要为了后发末端包含整个上半身。'
                   '先看实际crop再run_native_split；GPU串行由工具保证。拿到实际图层后，先完整观察每层，再调用inspect_layer_details查看g0/handwear和g0/topwear的黑白底原尺寸细节。'
                   '重点核对肩端、上臂、肘、袖口、手腕与五指连续，避免把头发或躯干误当手臂。'
                   '肩锁骨可以属于躯干，不能仅因手臂层没有锁骨判断肢。隐藏补全允许超出源图可见部分。'
                   '同一双臂RGBA可以用两个互不重叠ArtMesh，源PNG不用裁色；两臂同层不是失败。'
                   '仅实现整条袖臂姿势分支切换与肩端的小幅平面摆动，不声称独立肘关节或连续翻掌。'
                   '裙前后关系仍给观察，已有模型使用此前已审裙层，不会使用这次裙层。'
                   'record_layer_audit必须逐一列出真实24个ID、实际内容、问题和不确定性；arm_readiness只是候选意见，不等于绑定通过或用户验收。'
                   f"当前姿势{job['pose']}，原图尺寸{Image.open(stage.source).size}。")
        messages = [{'role': 'system', 'content': '直接执行有界工具，不使用DSH/子代理或shell。最新用户授权的独立姿态资产集适用。规范：\n' + rules},
                    {'role': 'user', 'content': [{'type': 'text', 'text': message}, image_part(stage.source)]}]
        if stage.state['status'] == 'native_layer_review_pending':
            records, images = stage.layer_evidence()
            parts = [{'type': 'text', 'text': '此前拆分已完成，只继续审核，不重复推理。' + json.dumps(records, ensure_ascii=False)}]
            for item in images:
                parts += [{'type': 'text', 'text': item['label']}, image_part(item['path'])]
            messages.append({'role': 'user', 'content': parts})
        run(stage.session, dict(plan, current_job=job, source_sha256=sha(stage.source)),
            messages, tools, stage.execute, lambda: stage.done, max_rounds=12)
        completed.append({'pose': job['pose'], 'review': stage.state['review'], 'reused_completed': False})
        save(plan_path.with_name(plan_path.stem + '_progress.json'),
             {'status': 'serial_pose_splits_in_progress', 'completed': completed, 'frozen_snapshot': freeze})
        print(json.dumps({'pose': job['pose'], 'status': 'all_native_layers_reviewed_pending_codex'}), flush=True)
    save(plan_path.with_name(plan_path.stem + '_progress.json'),
         {'status': 'all_pose_layers_awaiting_codex', 'completed': completed, 'frozen_snapshot': freeze,
          'user_acceptance': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', required=True, type=Path)
    p.add_argument('--plan', required=True, type=Path)
    a = p.parse_args()
    main(a.project.resolve(), a.plan.resolve())
