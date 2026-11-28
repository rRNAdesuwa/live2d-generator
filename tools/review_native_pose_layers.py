"""Send hash-bound native layer contact sheets and arm details to DeepSeek.

Compositing and crops are review evidence only. No asset pixels are rewritten.
The result is a model opinion, never automatic binding or user acceptance.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np
from PIL import Image, ImageDraw

from deepseek_visual_review import call
from frozen_docs import verify_frozen_docs

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def checker(size):
    yy, xx = np.indices((size[1], size[0]))
    shades = np.where((xx // 20 + yy // 20) % 2, 205, 230).astype(np.uint8)
    return Image.fromarray(np.repeat(shades[:, :, None], 3, axis=2)).convert('RGBA')


def composite(image, background):
    base = checker(image.size) if background == 'checker' else Image.new('RGBA', image.size, background)
    return Image.alpha_composite(base, image).convert('RGB')


def review(receipt_path, output, pose):
    freeze = verify_frozen_docs()
    deadline = time.monotonic() + 7200
    while not receipt_path.exists() or read(receipt_path).get('status') != 'completed':
        if time.monotonic() > deadline:
            raise TimeoutError('Known native split has not completed; no generation resubmitted')
        time.sleep(3)
    receipt = read(receipt_path)
    if receipt['frozen_snapshot'] != freeze or sha(receipt['input']) != receipt['input_sha256']:
        raise ValueError('Source image or frozen rules changed')
    if not output.resolve().is_relative_to(ROOT / 'workspace'):
        raise ValueError('Review output must remain inside workspace')
    output.mkdir(parents=True, exist_ok=False)
    records, images, provenance = [], [], []
    source = Path(receipt['input'])
    images.append({'label': pose + ': actual complete source image', 'path': str(source), 'sha256': sha(source)})
    for group in receipt['groups']:
        parts = group['parts']
        for part in parts:
            if sha(part['native_path']) != part['native_sha256']:
                raise ValueError('Native generated layer changed')
            records.append({'id': 'g' + str(group['group']) + '/' + part['tag'],
                            'source': part['native_path'], 'sha256': part['native_sha256'],
                            'source_kind': part['source_kind'], 'group_to_body': group['group_to_body']})
        for page in range((len(parts) + 7) // 8):
            sheet = Image.new('RGB', (1280, 704), '#e5e7ec')
            draw = ImageDraw.Draw(sheet)
            cells = []
            for cell, part in enumerate(parts[page * 8:page * 8 + 8]):
                original = Image.open(part['native_path']).convert('RGBA')
                preview = composite(original, 'checker').resize((320, 320), Image.Resampling.LANCZOS)
                x, y = (cell % 4) * 320, (cell // 4) * 352
                sheet.paste(preview, (x, y))
                label = 'g' + str(group['group']) + '/' + part['tag']
                draw.text((x + 6, y + 326), label, fill='black')
                cells.append({'id': label, 'source_sha256': part['native_sha256'], 'rect': [x, y, 320, 320]})
            path = output / ('group_' + str(group['group']) + '_page_' + str(page) + '.png')
            sheet.save(path)
            images.append({'label': 'Native generated layers: checkerboard means transparency; ' + path.stem,
                           'path': str(path), 'sha256': sha(path)})
            provenance.append({'image': str(path), 'sha256': sha(path), 'cells': cells,
                               'purpose': 'QA only; native full canvas reduced uniformly to 320 pixels'})
    arm = next(r for r in records if r['id'] == 'g0/handwear')
    original = Image.open(arm['source']).convert('RGBA')
    yy, xx = np.where(np.asarray(original)[:, :, 3] >= 16)
    if not len(xx):
        box = (0, 0, original.width, original.height)
    else:
        box = (max(0, int(xx.min()) - 16), max(0, int(yy.min()) - 16),
               min(original.width, int(xx.max()) + 17), min(original.height, int(yy.max()) + 17))
    for background in ['white', 'black']:
        path = output / ('arms_' + background + '.png')
        composite(original.crop(box), background).save(path)
        images.append({'label': 'g0/handwear actual RGBA on ' + background + '; unscaled crop; shoulder-to-fingers',
                       'path': str(path), 'sha256': sha(path)})
        provenance.append({'image': str(path), 'sha256': sha(path), 'source': arm['source'],
                           'source_sha256': arm['sha256'], 'crop_xyxy': list(box), 'resize': False,
                           'purpose': 'QA only; alpha threshold selects review framing, never edits the layer'})
    expected = [r['id'] for r in records]
    prompt = '''审核这些真正由 SeeThrough 独立生成的图层。第一张是本姿势完整源图，后面是原生 RGBA 在棋盘上的展示；黑/白两张是手臂原尺寸局部。不要把透明区域的隐藏 RGB 当作有色背景。不要因为文件名或层数而认定内容正确。
逐一列出给定的全部图层 ID，说明实际可见的内容、是否语义相符、明显粘连/缺件/其他器官残留，以及细节不足的 uncertainty。未使用的头部、裙子和腿也给观察记录，但本次只取手/袖/肘，非取材件不影响手臂候选。
重点：g0/handwear 是否包含完整肩上端、上臂、肘、袖口、手腕和手指；被源图遮住的部分是否生成了连续补全；是否粘入躯干/头发。g0/topwear 是否还带必须一起移动的上臂像素。合理的隐藏补全本来就会超出源图可见轮廓，不因此判失败；不要按颜色删灰片。
只看静态素材，不能声称通过了绑定、运动或用户验收。若怀疑连接但图像不足，明确 unknown，不能编造测量值。输出JSON: layers:[{id,observed_content,semantic_match:"yes|no|uncertain|not_applicable",visible_problem,uncertainty}], arm_readiness:{ready_for_binding:boolean,shoulder_to_hand_continuity,elbow_observation,hand_and_cuff_quality,torso_contamination,needs_native_subdivision,reason}, recommended_arm_layer_ids:[...]。所有 expected IDs 必须且只能各出现一次。
'''
    prompt += '\n本次绑定能力：同一张双臂 RGBA 可由左右两个互不重叠的 ArtMesh 使用，源 PNG 不裁切或改色；所以两臂共存于一张图不自动构成拆分失败。目标是切换整条袖臂姿势并围绕肩端作小幅平面摆动，暂不要求独立肘关节或翻掌。肩端应与躯干覆盖连接，锁骨可以属于躯干；仅凭没有把锁骨也画进手臂层不能判断肢。若仍怀疑实际连接，明确需要组合/运动证据，不把不确定性写成已证实的缺件。'
    prompt += '\nPose: ' + pose + '\nExpected IDs: ' + json.dumps(expected, ensure_ascii=False)
    spec = {'model': 'deepseek-flash', 'effort': 'high', 'max_tokens': 24000,
            'prompt': prompt, 'images': images, 'frozen_snapshot': freeze,
            'receipt': str(receipt_path), 'receipt_sha256': sha(receipt_path),
            'tool_sha256': sha(__file__), 'layer_sources': records}
    save(output / 'provenance.json', provenance)
    save(output / 'review_spec.json', spec)
    answer = call(output / 'review_spec.json', output / 'api')
    actual = [r['id'] for r in answer['layers']]
    if sorted(actual) != sorted(expected):
        raise ValueError('DeepSeek omitted, duplicated, or invented layer IDs; no approval')
    save(output / 'coverage.json', {'expected': expected, 'reviewed': actual,
                                  'complete_id_coverage': True, 'source_pixels_modified': False,
                                  'status': 'model_opinion_pending_codex_secondary_review',
                                  'user_acceptance': False})
    print(json.dumps({'review': str(output / 'api/answer.json'), 'layers_reviewed': len(actual),
                      'arm_opinion': answer['arm_readiness']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--pose', required=True)
    args = parser.parse_args()
    review(args.receipt.resolve(), args.output.resolve(), args.pose)
