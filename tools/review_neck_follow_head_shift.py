"""Check the actual neck compensation and package a blind visual comparison."""
from pathlib import Path
import argparse
import json
import numpy as np
from PIL import Image, ImageDraw
import imageio.v2 as imageio

from bind_neck_follow_head_shift import read, common_shift
from bind_neck_roll_transition import sha, save
from audit_head_neck_attachment import canvas
from package_head_motion_evidence import neutral


def review(folder):
    binding = read(folder / 'binding.json')
    old = Path(binding['source']).parent
    runs = [read(p / 'joint_audit/runtime_result.json') for p in [old, folder]]
    if runs[0]['model_sha256'] != binding['source_sha256'] or runs[1]['model_sha256'] != sha(binding['model']):
        raise ValueError('Capture provenance does not match models')
    top, bottom = np.array(binding['upper_indices']), np.array(binding['lower_indices'])
    local = np.array(binding['rest_mesh_common_parent'])
    protected = np.array((binding.get('collar_protection') or {}).get('protected_vertex_indices', []), dtype=int)
    candidate_version = int(folder.name.rsplit('_v', 1)[1])
    design = np.c_[local, np.ones(len(local))]
    roll = {float(k): v for k, v in binding['roll_angles'].items()}
    rows, maximum_other = [], {}
    for a, b in zip(runs[0]['geometry'], runs[1]['geometry'], strict=True):
        if a['name'] != b['name'] or a['values'] != b['values']:
            raise ValueError('Pose mismatch')
        before, after = canvas(a['meshes']['Native_neck']), canvas(b['meshes']['Native_neck'])
        frame = np.linalg.lstsq(design, before, rcond=None)[0]
        fit_error = float(np.max(abs(design @ frame - before)))
        if fit_error > .002:
            raise ValueError('Measured body frame is not affine')
        expected_common = common_shift(binding['correction_records'], roll, b['values'])
        expected_world = expected_common @ frame[:2]
        observed_world = after[top] - before[top]
        for name in a['meshes']:
            if name != 'Native_neck':
                delta = float(np.max(abs(canvas(a['meshes'][name]) - canvas(b['meshes'][name]))))
                maximum_other[name] = max(maximum_other.get(name, 0), delta)
        rows.append({'name': b['name'], 'kind': b['kind'], 'values': b['values'],
                     'parent_frame_fit_error_px': fit_error,
                     'existing_head_extra_shift_common': expected_common.tolist(),
                     'expected_top_shift_canvas': expected_world.tolist(),
                     'actual_top_shift_canvas': observed_world.mean(0).tolist(),
                     'unpaired_shift_before_px': float(np.linalg.norm(expected_world)),
                     'paired_shift_error_after_px': float(np.max(np.linalg.norm(observed_world - expected_world, axis=1))),
                     'neck_bottom_max_delta_px': float(np.max(np.linalg.norm(after[bottom] - before[bottom], axis=1))),
                     'protected_collar_max_delta_px': float(np.max(np.linalg.norm(after[protected] - before[protected], axis=1))) if len(protected) else None,
                     'neck_top_before_canvas': before[top].mean(0).tolist(),
                     'neck_top_after_canvas': after[top].mean(0).tolist()})
    textures = []
    for path in (folder / 'sdk').rglob('*.png'):
        matches = list((old / 'sdk').rglob(path.name))
        if len(matches) != 1:
            raise ValueError('Ambiguous atlas source')
        textures.append({'file': str(path), 'sha256': sha(path), 'unchanged': sha(path) == sha(matches[0])})
    report = {'schema': 'actual-neck-extra-shift-attachment-audit/1',
              'model_sha256': binding['model_sha256'], 'states': len(rows),
              'nonfinite': runs[1]['nonfinite'], 'flipped_triangles': runs[1]['flipped_triangles'],
              'non_neck_max_delta_px': maximum_other,
              'max_unpaired_shift_before_px': max(r['unpaired_shift_before_px'] for r in rows),
              'max_paired_shift_error_after_px': max(r['paired_shift_error_after_px'] for r in rows),
              'max_bottom_delta_px': max(r['neck_bottom_max_delta_px'] for r in rows),
              'max_protected_collar_delta_px': max(r['protected_collar_max_delta_px'] for r in rows) if len(protected) else None,
              'textures': textures, 'states_detail': rows,
              'claim_scope': 'Only the extra whole-head exposure translation now reaches the neck top. The existing native projection and assumed depth were not anatomically calibrated.',
              'anatomical_position_confirmed': False, 'user_acceptance': False}
    save(folder / 'coordinate_verification.json', report)
    if report['max_paired_shift_error_after_px'] > .025 or report['max_bottom_delta_px'] > .001:
        raise ValueError('Actual attachment error exceeds this experiment tolerance')
    if len(protected) and report['max_protected_collar_delta_px'] > .001:
        raise ValueError('The protected collar contact changed')
    if any(v > .001 for v in maximum_other.values()) or not all(t['unchanged'] for t in textures):
        raise ValueError('Unrelated model geometry or original textures changed')
    if runs[1]['nonfinite'] or runs[1]['flipped_triangles']:
        raise ValueError('Actual drawable geometry is invalid')
    evidence = folder / 'evidence'
    evidence.mkdir(exist_ok=False)
    continuous = max((i for i, r in enumerate(rows) if r['kind'] == 'continuous'), key=lambda i: rows[i]['unpaired_shift_before_px'])
    comparisons = [(20, [1, 0]), (2, [0, 1]), (35, [1, 0]), (continuous, [0, 1])]
    images, identities = [], []
    sheet = Image.new('RGB', (800, 1680), (218, 221, 229))
    draw = ImageDraw.Draw(sheet)
    for row, (idx, order) in enumerate(comparisons):
        for col, candidate in enumerate(order):
            label = f'P{row + 1}' + chr(65 + col)
            source = [old, folder][candidate] / f'joint_audit/neck_{idx:03d}.png'
            pic = neutral(source)
            dest = evidence / (label + '.png')
            pic.save(dest)
            images.append({'label': label, 'path': str(dest), 'sha256': sha(dest)})
            identities.append({'label': label, 'version': 18 if candidate == 0 else candidate_version,
                               'source': str(source), 'values': runs[candidate]['geometry'][idx]['values']})
            sheet.paste(pic.resize((400, 400), Image.Resampling.LANCZOS), (col * 400, row * 420))
            draw.text((col * 400 + 8, row * 420 + 403), label, fill=(20, 20, 30))
    sheet.save(evidence / 'neck_comparison.png')
    save(evidence / 'identity.json', identities)
    with imageio.get_writer(evidence / 'neck_motion.mp4', fps=15, codec='libx264', quality=9, macro_block_size=16) as writer:
        for idx in range(44, 104):
            writer.append_data(np.asarray(neutral(folder / f'joint_audit/neck_{idx:03d}.png')))
    save(evidence / 'review_spec.json', {'model': 'deepseek-flash', 'effort': 'high', 'max_tokens': 14000,
         'images': images, 'prompt': '请只根据实际图像比较四组同姿态 A/B 头颈连接，顺序已打乱。检查脖子歪斜、扭曲、下颌交界硬折、领口断裂、颈部压短或拉长。每组选择 A、B、same 或 uncertain，写清看见的具体差异；没有可辨差异时允许 same，不要猜测哪张是修复版。不要因为轮廓被头发遮挡就认定枕骨位置正确。只看图，没有向你提供坐标或视频。输出 JSON：pairs:[{pose,preferred,reason,visible_defects,confidence}],anatomical_pivot_confirmed,limitations。'})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    worst = max(range(len(rows)), key=lambda i: rows[i]['unpaired_shift_before_px'])
    a, b = [canvas(run['geometry'][worst]['meshes']['Native_neck']) for run in runs]
    fig, ax = plt.subplots(figsize=(6.8, 5.5))
    for pts, label, color in [(a, 'v18 neck', '#dc6a48'), (b, f'v{candidate_version} neck', '#2373a8')]:
        corners = np.array([pts[top[0]], pts[top[-1]], pts[bottom[-1]], pts[bottom[0]], pts[top[0]]])
        ax.plot(corners[:, 0], corners[:, 1], '-o', color=color, label=label, markersize=3)
    target = a[top].mean(0) + np.array(rows[worst]['expected_top_shift_canvas'])
    ax.scatter(*target, marker='x', s=110, color='#147d4e', label='Required top point from head shift')
    ax.annotate(f"Unpaired shift: {rows[worst]['unpaired_shift_before_px']:.2f} px", a[top].mean(0),
                xytext=(a[top].mean(0)[0], a[top].mean(0)[1] + 28), ha='center', arrowprops={'arrowstyle': '->'})
    ax.set_aspect('equal'); ax.invert_yaxis()
    ax.set(xlabel='Canvas X (px)', ylabel='Canvas Y (px)', title='Measured attachment correction; anatomy not inferred')
    ax.legend(loc='upper left', bbox_to_anchor=(0, -.13)); fig.tight_layout()
    fig.savefig(evidence / 'attachment_coordinates.png', dpi=150); plt.close(fig)
    print(json.dumps({k: v for k, v in report.items() if k not in ['textures', 'states_detail']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    review(parser.parse_args().folder.resolve())
