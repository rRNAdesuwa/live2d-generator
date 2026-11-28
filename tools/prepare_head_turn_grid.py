"""Initialize a 25-pose branch from a newly reviewed, unchanged Qwen front image."""
import argparse
import shutil
from pathlib import Path

from PIL import Image

from frozen_docs import generation_policy
from psd_workflow import ROOT, motion_prompt, new_run, read, resolution_prompt, sha, under, write


def file_record(path):
    return {'path': str(path), 'sha256': sha(path)}


def pose_prompt(item, common, eyes, size, motion):
    yaw, pitch = item['yaw'], item['pitch']
    yaw_limit = max(abs(value) for value in motion['head_yaw_grid_25'])
    pitch_limit = max(abs(value) for value in motion['head_pitch_grid_25'])
    if yaw:
        screen = '左' if yaw < 0 else '右'
        own = '右' if yaw < 0 else '左'
        amount = '大幅' if abs(yaw) == yaw_limit else '小幅'
        shape = ('清楚的浅三分之二侧脸，近侧脸颊和近耳在画面上更可见，远侧脸颊缩短且远耳藏入头发。'
                 if abs(yaw) == yaw_limit else '介于正面与浅三分之二侧脸，两耳露出量开始分化，远侧脸颊稍窄。')
        side = (f'头部在颈根向画面{screen}{amount}转（角色自身{own}方）。{shape}鼻梁、鼻尖和嘴心确实朝画面{screen}，'
                '远侧眼形按透视收窄，两眼仍睁开。颅顶、刘海根、下巴和帽檐都随侧脸改变轮廓。')
    else:
        side = '头部左右朝向保持正中，鼻尖对准领口中心，两侧脸颊宽度接近。'
    if pitch:
        amount = '大幅' if abs(pitch) == pitch_limit else '小幅'
        tilt = (f'在颈根向后转使头部{amount}抬起。鼻尖与嘴线随着脸部朝上，露出少量自然的鼻底和下颌底面，帽顶少露。'
                if pitch > 0 else
                f'在颈根向前转使头部{amount}低下。下巴向领口收，帽顶和鼻梁上面更可见，鼻底和下颌底面更少。')
    else:
        tilt = '头部保持平视高度。'
    return '\n'.join((
        '直接编辑参考图，输出同一张完整的全身立绘，只改变头部的朝向。' + side + tilt,
        '维持短颈和原领口位置，头在颈根作透视转向，禁止用画面内倾斜、平移或只移眼珠代替。'
        '眼线随头部透视，头不要向任一肩倾斜。保持一条纤细的自然闭嘴线，嘴唇和周围皮肤没有圈形边框。'
        '让帽檐、白绒球和缎带随头转动，保留粉发、灰紫虹膜、原有发束和衣装设计。'
        '保持同一取景、锐利细线及同一套光照，脸与颈比例稳定，下颌下面的颈线平顺连到蓝灰领口。'
        '深蓝灰蝴蝶结、肩线、浅蓝腰带、双手、裙摆、双腿和鞋底尽量对齐参考位置。',
        common, eyes, motion_prompt(motion), size,
    ))


def prepare(project, source_plan, base_image, annotation, review_path=None):
    policy = generation_policy()
    source = read(source_plan)
    base_receipt_path = base_image.with_name('qwen.json')
    base_receipt = read(base_receipt_path)
    if base_receipt['status'] != 'completed' or sha(base_image) != base_receipt['output_sha256']:
        raise ValueError('The neutral image differs from its original generation receipt')
    original_input = Path(source['input'])
    if sha(original_input) != source['input_sha256']:
        raise ValueError('The original project input changed')
    with Image.open(base_image) as image:
        if list(image.size) != source['generation_canvas']:
            raise ValueError('The neutral image has a different generation canvas')
    with Image.open(annotation) as image:
        image.verify()
    original_observations = None
    if review_path is not None:
        source_project = source_plan.parents[2]
        incoming = read(under(review_path, source_project/'processed/config'))
        if (incoming['original'] != file_record(base_image) or incoming['frozen_snapshot'] != policy['freeze']
                or incoming['imagegen']['output'] != file_record(annotation)
                or incoming['pass_for_direction_generation'] is not True or incoming['user_acceptance'] is not False):
            raise ValueError('Expected a reviewed front image matching this source and annotation')
        original_observations = incoming['observations']
    branch = new_run(original_input, 25, project, route='direction-swap', states=[])
    plan_path = branch/'raw/config/plan.json'
    plan = read(plan_path)
    if plan['generation_canvas'] != source['generation_canvas']:
        raise ValueError('The new plan estimated a different generation canvas')
    old_base = next(item for item in source['jobs'] if item['kind'] == 'base').copy()
    base = branch/'raw/generated/base_open'/base_image.parent.name
    base.mkdir(parents=True)
    old_base['attempt'] = int(base.name[1:])
    for name in ('qwen.png', 'qwen.json', 'workflow.json', 'history.json'):
        shutil.copy2(base_image.with_name(name), base/name)
    review_dir = branch/'processed/config'
    imagegen_output = review_dir/'front_imagegen_annotated.png'
    shutil.copy2(annotation, imagegen_output)
    review = {
        'schema': 'head-turn-grid-neutral-review/1',
        'frozen_snapshot': policy['freeze'],
        'neutral_image': file_record(base/'qwen.png'),
        'reference_source': file_record(base_image),
        'generation_receipt': file_record(base_receipt_path),
        'imagegen': {'tool': 'image_gen.imagegen', 'model_version': None,
                     'input': file_record(base_image), 'output': file_record(imagegen_output),
                     'output_basename': annotation.name},
        'original_frame_observations': original_observations or [
            '正脸、眼线水平、双眼清楚睁开，嘴部为自然闭合短线。',
            '原帧颈部从下颌两侧接到衣领，左右轮廓连续。',
            '帽顶、白绒球和缎带、粉色发梢、双手、前后裙缘与双鞋完整入画。',
            '原帧线条清楚。标注输出有轻微重绘，基准仍使用原始 Qwen 文件。',
        ],
        'stage': 'neutral_for_direction_generation',
        'status': 'accept_for_direction_generation', 'user_acceptance': False,
    }
    if review_path is not None:
        review['source_review'] = file_record(review_path)
    write(review_dir/'front_review.json', review)
    write(review_dir/'review.json', {
        'base_open': {'status': 'accept', 'sha256': sha(base/'qwen.png'),
                      'notes': '当前 ImageGen 标注和原图复核见 front_review.json。'}
    })
    poses = [item for item in plan['jobs'] if item['kind'] == 'pose']
    motion = policy['motion']
    expected = {(x, y) for x in motion['head_yaw_grid_25'] for y in motion['head_pitch_grid_25']}
    if {(item['yaw'], item['pitch']) for item in poses} != expected - {(0, 0)}:
        raise ValueError('Expected 24 distinct non-neutral poses')
    for item in poses:
        item['prompt'] = pose_prompt(item, policy['common'], policy['direction'],
                                     resolution_prompt(*plan['generation_canvas']), motion)
    plan.update(jobs=[old_base, *poses], continued_from=file_record(source_plan),
                neutral_source=file_record(base_image), neutral_review=file_record(review_dir/'front_review.json'),
                scope='head_turn_grid_only', yaw_convention='negative is screen left',
                preparation_tool=file_record(Path(__file__).resolve()))
    write(plan_path, plan)
    for item in plan['jobs']:
        (plan_path.parent/(item['id']+'_prompt.txt')).write_text(item['prompt'], encoding='utf-8')
    print(branch, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True)
    parser.add_argument('--source-plan', required=True, type=Path)
    parser.add_argument('--base-image', required=True, type=Path)
    parser.add_argument('--annotation', required=True, type=Path)
    parser.add_argument('--source-review', type=Path)
    args = parser.parse_args()
    prepare(args.project, args.source_plan.resolve(), args.base_image.resolve(), args.annotation.resolve(),
            args.source_review.resolve() if args.source_review else None)
