"""Compare one neck-only candidate against matching actual Core captures."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw
import imageio.v2 as imageio
from bind_neck_roll_transition import ROOT, sha, save
from package_head_motion_evidence import neutral


def read(path):
    return Path(path).read_text(encoding='utf-8')


def canvas(values):
    return (np.array(values).reshape(-1, 2) * [1, -1] + .5) * 1280


def main():
    rig = ROOT / 'workspace/single_front_native_20261113/rigging'
    old, new = rig / 'native_integrated_controls_v18', rig / 'native_neck_roll_transition_v20'
    binding = json.loads(read(new / 'binding.json'))
    runs = [json.loads(read(folder / 'joint_audit/runtime_result.json')) for folder in [old, new]]
    if runs[1]['model_sha256'] != sha(binding['model']) or runs[0]['model_sha256'] != binding['source_sha256']:
        raise ValueError('Capture/source mismatch')
    upper, lower = np.array(binding['upper_indices']), np.array(binding['lower_indices'])
    local = np.array(binding['rest_mesh_common_parent'])
    design = np.c_[local, np.ones(len(local))]
    rows, maximum_other = [], {}
    for a, b in zip(runs[0]['geometry'], runs[1]['geometry'], strict=True):
        if a['values'] != b['values'] or a['name'] != b['name']:
            raise ValueError('Pose mismatch')
        for name in a['meshes']:
            if name != 'Native_neck':
                delta = float(np.max(abs(canvas(a['meshes'][name]) - canvas(b['meshes'][name]))))
                maximum_other[name] = max(maximum_other.get(name, 0), delta)
        before, after = canvas(a['meshes']['Native_neck']), canvas(b['meshes']['Native_neck'])
        frame = np.linalg.lstsq(design, before, rcond=None)[0]
        residual = float(np.max(abs(design @ frame - before)))
        if residual > .002:
            raise ValueError('Body parent cannot be represented by the measured affine frame')
        current_local = (after - frame[2]) @ np.linalg.inv(frame[:2])
        edge = current_local[upper[-1]] - current_local[upper[0]]
        observed = float(np.rad2deg(np.arctan2(edge[1], edge[0])))
        z = b['values'].get('ParamAngleZ', 0)
        # Mesh keys interpolate positions. They do not interpolate a rotation angle.
        fraction = abs(z) / 30
        expected = np.rad2deg(np.arctan2(np.sign(z) * fraction * np.sin(np.deg2rad(10)),
                                       1 - fraction + fraction * np.cos(np.deg2rad(10))))
        rows.append({'state': b['name'], 'values': b['values'], 'body_frame_fit_error_px': residual,
                     'neck_top_center_delta_px': float(np.linalg.norm(after[upper].mean(0)-before[upper].mean(0))),
                     'neck_bottom_max_delta_px': float(np.max(np.linalg.norm(after[lower]-before[lower], axis=1))),
                     'neck_max_delta_px': float(np.max(np.linalg.norm(after-before, axis=1))),
                     'neck_upper_roll_deg_body_local': observed,
                     'expected_interpolated_roll_deg': float(expected), 'upper_roll_error_deg': abs(observed-expected)})
    textures = []
    for path in (new / 'sdk').rglob('*.png'):
        matches = list((old / 'sdk').rglob(path.name))
        if len(matches) != 1:
            raise ValueError('Ambiguous atlas page')
        textures.append({'file': str(path), 'sha256': sha(path), 'identical_to_source': sha(path) == sha(matches[0])})
    report = {'schema': 'actual-neck-roll-transition-comparison/1', 'model_sha256': binding['model_sha256'],
              'states': len(rows), 'nonfinite': runs[1]['nonfinite'], 'flipped_triangles': runs[1]['flipped_triangles'],
              'non_neck_max_delta_px': maximum_other,
              'max_top_center_delta_px': max(r['neck_top_center_delta_px'] for r in rows),
              'max_bottom_delta_px': max(r['neck_bottom_max_delta_px'] for r in rows),
              'max_upper_roll_error_deg': max(r['upper_roll_error_deg'] for r in rows),
              'max_zero_roll_neck_delta_px': max(r['neck_max_delta_px'] for r in rows if r['values'].get('ParamAngleZ',0)==0),
              'textures': textures, 'states_detail': rows, 'anatomical_position_confirmed': False,
              'note': 'Neck bends only with head Z; right-angle criterion remains applicable at Z=0, not to intentional roll bending.',
              'user_acceptance': False}
    save(new / 'coordinate_verification.json', report)
    evidence = new / 'evidence'
    evidence.mkdir(exist_ok=False)
    images, identities = [], []
    comparisons = [(27, [1, 0]), (35, [0, 1]), (59, [1, 0]), (12, [0, 1])]
    sheet = Image.new('RGB', (800, 4*420), (218,221,229))
    draw = ImageDraw.Draw(sheet)
    for row, (idx, order) in enumerate(comparisons):
        for col, candidate in enumerate(order):
            label = f'P{row+1}' + chr(65+col)
            source = [old, new][candidate] / f'joint_audit/neck_{idx:03d}.png'
            pic = neutral(source)
            dest = evidence / (label + '.png')
            pic.save(dest)
            images.append({'label':label, 'path':str(dest), 'sha256':sha(dest)})
            identities.append({'label':label, 'version':18 if candidate==0 else 20,
                               'source':str(source), 'values':runs[candidate]['geometry'][idx]['values']})
            sheet.paste(pic.resize((400,400),Image.Resampling.LANCZOS),(col*400,row*420))
            draw.text((col*400+8,row*420+403),label,fill=(20,20,30))
    sheet.save(evidence / 'neck_comparison.png')
    save(evidence / 'identity.json', identities)
    with imageio.get_writer(evidence / 'neck_motion.mp4', fps=15, codec='libx264', quality=9, macro_block_size=16) as writer:
        for idx in range(44,104):
            writer.append_data(np.asarray(neutral(new / f'joint_audit/neck_{idx:03d}.png')))
    save(evidence / 'review_spec.json', {'model':'deepseek-flash','effort':'high','max_tokens':16000,'images':images,
         'prompt':'请只根据实际图像比较四组同姿态 A/B 头颈连接。顺序随机，可能相同，不预设较新或某一侧较好。重点看颈部是否像歪斜纸柱，头颈交界是否尖锐折断，领口是否有空洞/穿帮，以及可见颈段的自然程度。每组选择 A、B、same 或 uncertain，写出可见依据；没有足够图像证据就明确 uncertain。不要把被头发遮挡当作证明枕骨连接正确，也不要声称已看视频或读取坐标。输出 JSON：pairs:[{pose,preferred,reason,defects,confidence}],anatomical_pivot_confirmed,remaining_concerns。'})
    print(json.dumps({k:v for k,v in report.items() if k not in ['states_detail','textures']},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
