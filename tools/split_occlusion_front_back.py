"""Split the skirt's front piece into the part that is in front of the legs and the part that
is behind them (the white frill ring's back edge), using the same direction's own parts.

Measurement, not a colour rule: SeeThrough parts overlap, and where the skirt piece and a leg
piece are both opaque the direction's own src_img shows exactly one surface. Cloth whose
colour is not that visible surface is cloth behind the legs. The mask is recorded, both
outputs are an exact partition of the input piece (union == parent, no pixel repainted), and
no other direction's pixels are used.
"""
from pathlib import Path
import argparse, datetime, hashlib, json, sys
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
MARGIN = 12 / 255.0
MIN_BLOB = 120
ALPHA_MIN = 8


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def main(a):
    run = Path(a.run).resolve()
    plan = read(run / 'raw/config/plan.json')
    item = next((i for i in plan['jobs'] if i['id'] == a.variant), None)
    if item is None:
        raise ValueError('Unknown variant id')
    split = run / 'raw/splited' / item['id'] / f"a{item['attempt']:02d}"
    q = split / 'qwen'
    derived = split / 'derived'
    parent_path = derived / 'skirt_front.png'
    if not parent_path.is_file():
        raise ValueError('Missing structural skirt front piece')
    out_dir = derived / 'occlusion'
    if out_dir.exists():
        raise ValueError('Occlusion split already exists')
    out_dir.mkdir(parents=True)
    load = lambda p: np.array(Image.open(p).convert('RGBA'), np.float32) / 255.0
    src = np.array(Image.open(q / 'src_img.png').convert('RGB'), np.float32) / 255.0
    front = load(parent_path)
    legwear = load(q / 'legwear.png')
    footwear = load(q / 'footwear.png')
    Fa = front[:, :, 3] > ALPHA_MIN / 255.0
    La = (legwear[:, :, 3] > ALPHA_MIN / 255.0) | (footwear[:, :, 3] > ALPHA_MIN / 255.0)
    both = Fa & La
    legs_rgb = np.where(legwear[:, :, 3:4] > 0.5, legwear[:, :, :3], footwear[:, :, :3])
    err_front = np.abs(front[:, :, :3] - src).mean(axis=2)
    err_legs = np.abs(legs_rgb - src).mean(axis=2)
    behind = both & (err_legs + MARGIN < err_front)
    lab, n = ndimage.label(behind, np.ones((3, 3)))
    keep = [i + 1 for i in range(n) if (lab == i + 1).sum() >= MIN_BLOB]
    behind = np.isin(lab, keep)
    if not behind.any():
        raise ValueError('No cloth measured behind the legs; refusing an empty back piece')
    parent = np.array(Image.open(parent_path).convert('RGBA'))
    outputs = []
    Fa_any = front[:, :, 3] > 0
    for role, mask, name in (('front', Fa_any & ~behind, 'skirt_front_visible'), ('back', behind, 'skirt_back_rim')):
        out = parent.copy()
        out[~mask] = 0
        p = out_dir / (name + '.png')
        Image.fromarray(out, 'RGBA').save(p)
        ys, xs = np.nonzero(out[:, :, 3] > 0)
        outputs.append({'role': role, 'source': name + '.png', 'sha256': sha(p), 'canvas': list(out.shape[1::-1]),
                        'area': int((out[:, :, 3] > ALPHA_MIN).sum()),
                        'bbox': [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]})
    mask_img = np.zeros((*behind.shape, 4), np.uint8)
    mask_img[behind] = [255, 255, 255, 255]
    mask_path = out_dir / 'mask_behind_legs.png'
    Image.fromarray(mask_img, 'RGBA').save(mask_path)
    # exact partition check
    union = np.zeros_like(parent[:, :, 3])
    covered = np.zeros(parent[:, :, 3].shape, bool)
    for o in outputs:
        arr = np.array(Image.open(out_dir / o['source']))
        covered |= arr[:, :, 3] > 0
        union = np.maximum(union, arr[:, :, 3])
    if not np.array_equal(union, parent[:, :, 3]):
        raise ValueError('Occlusion split does not reproduce the parent alpha exactly')
    payload = {
        'schema': 'occlusion-part-split/1',
        'created_at': datetime.datetime.now().astimezone().isoformat(),
        'variant': item['id'], 'attempt': item['attempt'], 'canvas': plan['st_resolution'],
        'method': 'measured_occlusion_split_against_same_direction_parts',
        'method_note': ('Where the skirt piece and a leg piece are both opaque, the direction src_img shows exactly one '
                        'surface; cloth whose colour is not that surface is behind the legs (the white frill ring back '
                        'edge). Exact partition of the parent piece; no pixel repainted, no colour deletion, no '
                        'cross-direction pixels, no painting or inpainting.'),
        'native_clustering_claim': False,
        'params': {'color_margin': MARGIN, 'min_blob': MIN_BLOB, 'alpha_min': ALPHA_MIN},
        'parent': {'source': parent_path.name, 'sha256': sha(parent_path),
                   'canvas': list(parent.shape[1::-1]), 'area': int(Fa.sum())},
        'evidence_inputs': {k: {'file': k + '.png', 'sha256': sha(q / (k + '.png'))}
                            for k in ('src_img', 'legwear', 'footwear')},
        'overlap_pixels_with_legs': int(both.sum()),
        'measured_behind_pixels': int(behind.sum()),
        'mask': mask_path.name, 'mask_sha256': sha(mask_path),
        'outputs': outputs,
    }
    (out_dir / 'occlusion-parts.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'variant': item['id'], 'behind_pixels': int(behind.sum()),
                      'front_area': outputs[0]['area'], 'back_area': outputs[1]['area']}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True)
    p.add_argument('--variant', required=True)
    try:
        code = main(p.parse_args())
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.exit(1)
    else:
        sys.exit(code)