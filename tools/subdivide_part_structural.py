"""Deterministic structural subdivision of a registered raw cloth part into the two
layers a skirt needs: the hip/front cloth and the hanging back cloth.

Method: per-row run connectivity of the parent part's own alpha, with the body axis taken
from the SAME direction's legwear+footwear masks. A run that contains the body axis is
front cloth; the remaining runs are candidate back cloth (the pieces that hang outside the
body silhouette, i.e. behind the legs). Candidate pieces are kept only when they are real
hanging panels (component height/area thresholds), so frill scallops are never cut off.

This is NOT SeeThrough depth/LaMa clustering and it never claims to be: the pixel set is
the parent part's own untouched pixels (RGB and alpha copied per pixel), the only thing
computed is a recorded partition mask. No colour keying, no painting, no inpainting, no
cross-direction borrowing, no resampling. Union of the children equals the parent alpha
exactly, so the composite is unchanged by construction.
"""
from pathlib import Path
import argparse, datetime, hashlib, json, sys
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
ALPHA_MIN = 8
MIN_RUN = 4
MIN_HEIGHT = 100
MIN_AREA = 800
MIN_LEG_AREA = 800
PARTS = {
    'bottomwear': {'back_name': 'skirt_back_panel', 'front_name': 'skirt_front'},
    'topwear': {'back_name': 'skirt_back_tail', 'front_name': 'top'},
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def clean(mask, min_area):
    lab, n = ndimage.label(mask, np.ones((3, 3)))
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    keep = [i + 1 for i in range(n) if sizes[i] >= min_area]
    return np.isin(lab, keep)


def row_runs(row, min_len=MIN_RUN):
    xs = np.nonzero(row)[0]
    if len(xs) == 0:
        return []
    runs = []
    start = prev = xs[0]
    for x in xs[1:]:
        if x > prev + 1:
            runs.append((int(start), int(prev)))
            start = x
        prev = x
    runs.append((int(start), int(prev)))
    return [r for r in runs if r[1] - r[0] + 1 >= min_len]


def body_axis(legs):
    h = legs.shape[0]
    cx = np.full(h, np.nan)
    for y in range(h):
        xs = np.nonzero(legs[y])[0]
        if len(xs):
            cx[y] = (xs.min() + xs.max()) / 2.0
    idx = np.arange(h)
    good = ~np.isnan(cx)
    if not good.any():
        raise ValueError('No leg pixels: cannot derive a body axis')
    return np.interp(idx, idx[good], cx[good]), int(idx[good].min())


def back_mask(parent_alpha, cx, y_start):
    h, w = parent_alpha.shape
    back = np.zeros_like(parent_alpha)
    for y in range(y_start, h):
        runs = row_runs(parent_alpha[y])
        if not runs:
            continue
        centre = cx[y]
        body_run = None
        for a, b in runs:
            if a - 2 <= centre <= b + 2:
                body_run = (a, b)
                break
        for a, b in runs:
            if body_run is not None and a >= body_run[0] - 1 and b <= body_run[1] + 1:
                continue
            back[y, a:b + 1] = True
    back &= parent_alpha
    lab, n = ndimage.label(back, np.ones((3, 3)))
    keep = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if len(ys) >= MIN_AREA and (ys.max() - ys.min() + 1) >= MIN_HEIGHT:
            keep.append(i)
    return np.isin(lab, keep) if keep else np.zeros_like(back)


def split_part(parent_path, back, out_dir, front_name, back_name):
    img = np.array(Image.open(parent_path).convert('RGBA'))
    alpha = img[:, :, 3]
    solid = alpha > 0
    front_solid = solid & ~back
    results = []
    for role, mask, name in (('front', front_solid, front_name), ('back', back.astype(bool), back_name)):
        if not mask.any():
            results.append({'role': role, 'name': name, 'empty': True})
            continue
        out = img.copy()
        out[~mask] = 0
        p = out_dir / (name + '.png')
        Image.fromarray(out, 'RGBA').save(p)
        ys, xs = np.nonzero(out[:, :, 3] > 0)
        results.append({'role': role, 'name': name, 'empty': False, 'file': p.name, 'sha256': sha(p),
                        'canvas': [int(img.shape[1]), int(img.shape[0])],
                        'area': int((out[:, :, 3] > ALPHA_MIN).sum()),
                        'bbox': [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]})
    union = np.zeros_like(alpha)
    covered = np.zeros(alpha.shape, bool)
    for r in results:
        if r['empty']:
            continue
        a = np.array(Image.open(out_dir / r['file']))[:, :, 3]
        covered |= (a > ALPHA_MIN)
        union = np.maximum(union, a)
    if not np.array_equal(union, alpha):
        raise ValueError('Derived union does not reproduce the parent alpha exactly')
    if np.any((front_solid & back)):
        raise ValueError('Derived children overlap')
    return results


def main(a):
    run = Path(a.run).resolve()
    if not run.is_relative_to(ROOT / 'workspace'):
        raise ValueError('Project must be under workspace')
    plan = read(run / 'raw/config/plan.json')
    item = next((i for i in plan['jobs'] if i['id'] == a.variant), None)
    if item is None:
        raise ValueError('Unknown variant id')
    split = run / 'raw/splited' / item['id'] / f"a{item['attempt']:02d}"
    qdir = split / 'qwen'
    registry = read(split / 'raw-parts.json')
    table = {p['source']: p for p in registry['parts']}
    legwear = np.array(Image.open(qdir / 'legwear.png').convert('RGBA'))[:, :, 3] > 32
    footwear = np.array(Image.open(qdir / 'footwear.png').convert('RGBA'))[:, :, 3] > 32
    legs = clean(legwear | footwear, MIN_LEG_AREA)
    cx, leg_top = body_axis(legs)
    y_start = max(0, leg_top - 40)
    out_dir = split / 'derived'
    if out_dir.exists():
        raise ValueError('Derived directory already exists: ' + str(out_dir))
    out_dir.mkdir(parents=True)
    payload = {
        'schema': 'structural-part-subdivision/1',
        'created_at': datetime.datetime.now().astimezone().isoformat(),
        'variant': item['id'], 'attempt': item['attempt'], 'canvas': plan['st_resolution'],
        'method': 'structural_row_run_split_by_body_axis',
        'method_class': 'structural_partition_of_native_pixels',
        'native_clustering_claim': False,
        'note': ('Partition of each parent part\'s own alpha using per-row run connectivity and the body axis of the same '
                 'direction. RGB/alpha copied per pixel; no colour keying, no painting, no inpainting, no resampling, '
                 'no cross-direction pixels. SeeThrough depth/LaMa clustering was tried separately and cannot separate '
                 'this cloth into front/back (near cloth vs far background plane).'),
        'params': {'alpha_min': ALPHA_MIN, 'min_run': MIN_RUN, 'min_component_height': MIN_HEIGHT,
                   'min_component_area': MIN_AREA, 'leg_mask_min_area': MIN_LEG_AREA,
                   'y_start_rule': 'leg_top - 40', 'y_start': y_start},
        'inputs': {name: {'file': name + '.png', 'sha256': sha(qdir / (name + '.png'))} for name in
                   ['legwear', 'footwear', 'bottomwear_depth', 'topwear_depth']},
        'parents': [],
    }
    for part, names in PARTS.items():
        parent_path = qdir / (part + '.png')
        entry = table.get(part + '.png')
        if entry is None:
            raise ValueError('Parent part not registered: ' + part)
        if sha(parent_path) != entry['sha256']:
            raise ValueError('Parent hash changed: ' + part)
        alpha = np.array(Image.open(parent_path).convert('RGBA'))[:, :, 3]
        back = back_mask(alpha > ALPHA_MIN, cx, y_start)
        mask_path = out_dir / ('mask_' + part + '_back.png')
        mask_img = np.zeros((alpha.shape[0], alpha.shape[1], 4), np.uint8)
        mask_img[back] = [255, 255, 255, 255]
        Image.fromarray(mask_img, 'RGBA').save(mask_path)
        children = split_part(parent_path, back, out_dir, names['front_name'], names['back_name'])
        payload['parents'].append({
            'source': part + '.png', 'sha256': entry['sha256'], 'canvas': entry['canvas'],
            'mask': mask_path.name, 'mask_sha256': sha(mask_path), 'back_area': int(back.sum()),
            'children': children})
    write_json(out_dir / 'derived-parts.json', payload)
    print(json.dumps({'variant': item['id'], 'derived': str(out_dir),
                      'children': [{c['name']: c.get('area', 0)} for p in payload['parents'] for c in p['children']]},
                     ensure_ascii=False))
    return 0


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True)
    p.add_argument('--variant', required=True)
    try:
        args = p.parse_args()
        code = main(args)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.exit(1)
    else:
        sys.exit(code)