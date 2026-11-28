"""Package the actual pose-arm run and prepare an image-only DeepSeek review."""
from pathlib import Path
import argparse
import hashlib
import json

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from package_head_motion_evidence import neutral


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main(folder):
    binding = read(folder / 'binding.json')
    data = read(folder / 'pose_audit/runtime_result.json')
    if data['model_sha256'] != sha(binding['model']) or data['kind'] != 'actual_native_pose_arms':
        raise ValueError('Pose capture is stale or incomplete')
    out = folder / 'evidence'
    out.mkdir(exist_ok=False)
    states = data['geometry']
    all_rows = states + [row for run in data['motion_runs'] for row in run['rows']]
    summary = {'model_sha256': data['model_sha256'], 'static_states': len(states),
               'actual_motion_frames': sum(run['frames'] for run in data['motion_runs']),
               'nonfinite': data['nonfinite'], 'flipped_triangles': data['flipped_triangles'],
               'max_shoulder_displacement_px': max(v for row in all_rows for v in row['shoulder_delta_px'].values()),
               'max_protected_displacement_px': {name: max(row['protected_delta_px'][name] for row in all_rows)
                                                   for name in states[0]['protected_delta_px']},
               'arm_motion_max_px': {}, 'visible_arm_count': sorted(set(len(row['visible']) for row in all_rows)),
               'raw_fractional_transition': data['raw_fractional_transition'],
               'visual_acceptance': False, 'user_acceptance': False}
    for row in all_rows:
        for name, value in row['arm_delta_px'].items():
            summary['arm_motion_max_px'][name] = max(value, summary['arm_motion_max_px'].get(name, 0))
    source_folder = Path(binding['source_model']).parent
    old = read(source_folder / 'joint_audit/runtime_result.json')
    if old['model_sha256'] != binding['source_model_sha256']:
        raise ValueError('Wrong source model comparison')
    reference = next(row for row in old['geometry'] if all(value == 0 for value in row['values'].values()))
    current = next(row for row in states if row['kind'] == 'pose_neutral' and row['pose'] == 0)
    absolute = {}
    for name in summary['max_protected_displacement_px']:
        a, b = np.asarray(current['meshes'][name]).reshape(-1, 2), np.asarray(reference['meshes'][name]).reshape(-1, 2)
        if a.shape != b.shape:
            raise ValueError('Protected mesh topology changed: ' + name)
        absolute[name] = float(np.max(np.linalg.norm(a-b, axis=1)) * 1280)
    summary['source_model_neutral_preservation_px'] = absolute
    images, provenance = [], []
    for kind, label, columns, width in [('pose_neutral', 'pose_overview', 2, 420), ('combined', 'combined_extremes', 4, 320)]:
        chosen = [row for row in states if row['kind'] == kind]
        sheet = Image.new('RGB', (columns * width, ((len(chosen)+columns-1)//columns) * (width+28)), '#dadde5')
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(chosen):
            source = folder / 'pose_audit' / (row['name'] + '_upper.png')
            full = neutral(source)
            target = out / (row['name'] + '_upper.png')
            full.save(target)
            x, y = (index % columns)*width, (index // columns)*(width+28)
            sheet.paste(full.resize((width, width), Image.Resampling.LANCZOS), (x, y))
            draw.text((x+6, y+width+7), 'pose ' + str(row['pose']) + ' / ' + row['name'], fill='black')
            images.append({'label': 'Actual Core render: pose ' + str(row['pose']) + ', ' + kind,
                           'path': str(target), 'sha256': sha(target)})
            provenance.append({'frame': row['name'], 'source': str(source), 'source_sha256': sha(source),
                               'evidence': str(target), 'background_only_composited': True})
        sheet.save(out / (label + '.png'))
    with imageio.get_writer(out / 'pose_gestures.mp4', fps=30, codec='libx264', quality=9, macro_block_size=16) as writer:
        for index, motion in enumerate(data['motion_runs']):
            for row in motion['rows']:
                source = folder / 'pose_audit' / ('gesture_' + str(index) + '_' + str(row['frame']).zfill(3) + '.png')
                writer.append_data(np.array(neutral(source)))
    save(out / 'provenance.json', provenance)
    save(folder / 'pose_verification.json', summary)
    save(out / 'review_spec.json', {'model': 'deepseek-flash', 'effort': 'high', 'max_tokens': 16000, 'images': images,
                                  'prompt': '这些是实际 Cubism Core 输出，不是原画或素材合成。姿势0双臂低位，1画面左手在胸前，2画面左手五指展开挥手，3双掌朝上。请逐组检查肩部/腋下/手腕是否有背景裂口、叠出额外手臂、袖口断开、手指残缺，及头发遮挡手掌是否明显不合理。combined是头和身体同时运动并叠加手臂小摆动的极值。只根据图片报告明确可见问题，遮住看不见就写不确定。不要把静态图称为已看完整视频，不声称测量坐标或通过用户验收。尤其不要根据预期姿势猜测缺件不存在。输出JSON {poses:[{pose,actual_pose,visible_defects,shoulder_connection,hand_and_hair_occlusion,opinion:"usable_candidate|reject|uncertain",confidence}],combined_observations,remaining_uncertainties}。此轮仅评估新增手臂；既有头颈解剖、眼睑和嘴风格仍未验收。'})
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    main(parser.parse_args().folder.resolve())
