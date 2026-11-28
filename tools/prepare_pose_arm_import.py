"""Import approved native pose arms into a retained model copy, without pixel edits."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

from frozen_docs import verify_frozen_docs

ROOT = Path(__file__).resolve().parents[1]
LANDMARKS = [('collar_join', 628, 288), ('chest_star', 627, 344), ('left_bust_seam', 590, 373)]
CHECKS = [('navel', 623, 459), ('right_bust_seam', 666, 373)]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def register(base_path, source_path):
    # Character-specific texture landmarks, not invented anatomical or bbox corners.
    base = cv2.cvtColor(np.array(Image.open(base_path).convert('RGB')), cv2.COLOR_RGB2GRAY)
    source = cv2.cvtColor(np.array(Image.open(source_path).convert('RGB')), cv2.COLOR_RGB2GRAY)
    rows = []
    radius, search = 13, 15
    for name, x, y in LANDMARKS + CHECKS:
        template = base[y-radius:y+radius+1, x-radius:x+radius+1]
        region = source[y-radius-search:y+radius+search+1, x-radius-search:x+radius+search+1]
        _, score, _, location = cv2.minMaxLoc(cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED))
        if score < .72:
            raise ValueError('Cannot measure the existing character landmark: ' + name)
        rows.append({'name': name, 'source': [x-search+location[0], y-search+location[1]],
                     'target': [x, y], 'normalized_correlation': score,
                     'used_for_fit': name in [p[0] for p in LANDMARKS]})
    matrix, target = [], []
    for row in rows[:3]:
        x, y = row['source']
        matrix.extend([[x, -y, 1, 0], [y, x, 0, 1]])
        target.extend(row['target'])
    a, b, tx, ty = np.linalg.lstsq(matrix, target, rcond=None)[0]
    transform = np.array([[a, b], [-b, a], [tx, ty]])
    for row in rows:
        mapped = np.r_[row['source'], 1] @ transform
        row['mapped'] = mapped.tolist()
        row['residual_px'] = float(np.linalg.norm(mapped - row['target']))
    scale, angle = float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)))
    if not .95 <= scale <= 1.05 or abs(angle) > 2 or max(r['residual_px'] for r in rows) > 3:
        raise ValueError('Pose cannot be registered with one bounded similarity transform')
    return {'source_to_base_body_affine': transform.tolist(), 'uniform_scale': scale,
            'rotation_deg': angle, 'landmarks': rows, 'source': str(source_path),
            'source_sha256': sha(source_path), 'target': str(base_path), 'target_sha256': sha(base_path),
            'scope': 'This character and these measured clothing features only; not a universal skeleton.'}


def arm_landmarks(arm_path, condition_path, side):
    """Measure texture landmarks against this pose's own native conditioning image."""
    arm = np.array(Image.open(arm_path).convert('RGBA'))
    condition = np.array(Image.open(condition_path).convert('RGBA'))
    mask = np.uint8(arm[:, :, 3] >= 128) * 255
    if side == 'LEFT':
        mask[:, :640] = 0
    else:
        mask[:, 640:] = 0
    sift = cv2.SIFT_create(nfeatures=3500, contrastThreshold=.015, edgeThreshold=8)
    ka, da = sift.detectAndCompute(cv2.cvtColor(arm[:, :, :3], cv2.COLOR_RGB2GRAY), mask)
    kb, db = sift.detectAndCompute(cv2.cvtColor(condition[:, :, :3], cv2.COLOR_RGB2GRAY), None)
    candidates = []
    for first, second in cv2.BFMatcher().knnMatch(da, db, k=2):
        source, target = np.array(ka[first.queryIdx].pt), np.array(kb[first.trainIdx].pt)
        if first.distance < .72 * second.distance and np.linalg.norm(source-target) < 12:
            if not any(np.linalg.norm(source-r[0]) < 2 for r in candidates):
                candidates.append((source, target))
    if len(candidates) < 4:
        raise ValueError('Fewer than four distinct actual arm landmarks: ' + side)
    source, target = np.array([r[0] for r in candidates]), np.array([r[1] for r in candidates])
    cv2.setRNGSeed(42)
    _, inliers = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC,
                                           ransacReprojThreshold=3, maxIters=2000, confidence=.99)
    source, target = source[inliers[:, 0] > 0], target[inliers[:, 0] > 0]
    if len(source) < 4:
        raise ValueError('Too few geometrically consistent arm landmarks')
    distances = np.linalg.norm(source[:, None, :] - source[None, :, :], axis=2)
    first, second = np.unravel_index(np.argmax(distances), distances.shape)
    edge = source[second] - source[first]
    areas = abs((source[:, 0]-source[first, 0])*edge[1] - (source[:, 1]-source[first, 1])*edge[0])
    third = int(np.argmax(areas))
    if areas[third] < 50:
        raise ValueError('Arm landmarks are nearly collinear')
    fit = [int(first), int(second), third]
    remaining = [i for i in range(len(source)) if i not in fit]
    check = max(remaining, key=lambda i: min(distances[i, j] for j in fit))
    rows, rhs = [], []
    for i in fit:
        x, y = source[i]
        rows += [[x, -y, 1, 0], [y, x, 0, 1]]
        rhs += target[i].tolist()
    a, b, tx, ty = np.linalg.lstsq(rows, rhs, rcond=None)[0]
    transform = np.array([[a, b], [-b, a], [tx, ty]])
    error = float(np.linalg.norm(np.r_[source[check], 1] @ transform - target[check]))
    if error > 4:
        raise ValueError('Independent arm landmark is inconsistent')
    landmarks = [{'native_point': source[i].tolist(), 'condition_point': target[i].tolist(),
                  'xy': np.rint(source[i]).astype(int).tolist(), 'label': 'native_ink_feature_' + str(i),
                  'role': 'fit_anchor' if i in fit else 'independent_check',
                  'description': 'Measured local ink/texture feature, not an anatomical joint'} for i in fit + [check]]
    return {'source': str(arm_path), 'source_sha256': sha(arm_path), 'side': side,
            'condition': str(condition_path), 'condition_sha256': sha(condition_path),
            'landmarks': landmarks, 'independent_residual_px': error,
            'measured_source_to_condition_similarity': transform.tolist(),
            'used_to_warp_pixels': False, 'used_for_binding_registration': False,
            'purpose': 'Verify own-pose source correspondence; torso landmarks register the shared body frame.'}


def main(spec_path):
    spec = read(spec_path)
    if spec.get('scope') != 'single_front_native_20261113_character_only':
        raise ValueError('This measured landmark template is character-specific')
    freeze = verify_frozen_docs()
    if spec['frozen_snapshot'] != freeze or spec['import_tool_sha256'] != sha(__file__):
        raise ValueError('Frozen rules or importer changed')
    source = Path(spec['source_model'])
    if sha(source) != spec['source_model_sha256']:
        raise ValueError('Source model changed')
    base = Path(spec['baseline_topwear'])
    if sha(base) != spec['baseline_topwear_sha256']:
        raise ValueError('Baseline registration layer changed')
    out = Path(spec['output'])
    if not out.resolve().is_relative_to(ROOT / 'workspace'):
        raise ValueError('Output must stay inside workspace')
    layers, entries, registration = [], [], []
    for pose in spec['poses']:
        review = read(pose['review'])
        if sha(pose['review']) != pose['review_sha256'] or not review['pass_for_binding_trial']:
            raise ValueError('Pose lacks a hash-bound secondary review for this trial')
        receipt_path = Path(pose['split_receipt'])
        receipt = read(receipt_path)
        if receipt['status'] != 'completed' or sha(receipt_path) != pose['split_receipt_sha256']:
            raise ValueError('Pose split is incomplete or changed')
        group = next(g for g in receipt['groups'] if g['group'] == 0)
        parts = {p['tag']: p for p in group['parts']}
        arm, torso = parts['handwear'], parts['topwear']
        for part in [arm, torso]:
            if sha(part['native_path']) != part['native_sha256']:
                raise ValueError('Native layer changed')
        reg = register(base, Path(torso['native_path']))
        reg['pose'] = pose['id']
        registration.append(reg)
        picture = Image.open(arm['native_path']).convert('RGBA')
        if picture.size != (1280, 1280):
            raise ValueError('Different native body canvas')
        alpha = np.array(picture)[:, :, 3]
        for side in ['LEFT', 'RIGHT']:
            selected = alpha >= 16
            if side == 'LEFT':
                selected[:, :640] = False
            else:
                selected[:, 640:] = False
            yy, xx = np.where(selected)
            if not len(xx):
                raise ValueError('Missing native pose arm')
            x0, y0 = max(640 if side == 'LEFT' else 0, int(xx.min())-3), max(0, int(yy.min())-3)
            x1, y1 = min(1280 if side == 'LEFT' else 640, int(xx.max())+4), min(1280, int(yy.max())+4)
            ident = 'Pose_' + pose['id'] + '_' + side
            anchors = arm_landmarks(Path(arm['native_path']), Path(arm['native_path']).with_name('conditioning_only.png'), side)
            layers.append({'name': ident, 'image': picture, 'visible': True})
            entries.append({'id': ident, 'pose': pose['id'], 'pose_value': pose['value'], 'side': side,
                            'source': arm['native_path'], 'source_sha256': arm['native_sha256'],
                            'source_kind': 'native_generated', 'native_split_receipt': str(receipt_path),
                            'native_split_receipt_sha256': sha(receipt_path),
                            'mesh_rect': [x0, y0, x1-x0, y1-y0],
                            'source_to_base_body_affine': reg['source_to_base_body_affine'],
                            'measured_landmarks': anchors,
                            'source_pixels_modified': False})
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'asset_import.json', {'spec': str(spec_path), 'spec_sha256': sha(spec_path),
                                    'frozen_snapshot': freeze, 'source_model': str(source),
                                    'source_model_sha256': sha(source), 'entries': entries,
                                    'registration': registration, 'source_pixels_modified': False,
                                    'import_psd_is_delivery': False})
    sys.path.insert(0, str(ROOT / '.local/psdkit'))
    from psd_builder import build_psd
    psd = out / 'pose_arms_import_layout.psd'
    build_psd(canvas_size=(1280, 1280), layers=layers, out_path=psd,
              crop_to_content=True, keep_channels=True, overwrite=False)
    from psd_tools import PSDImage
    reopened = PSDImage.open(psd)
    actual = [layer for layer in reopened.descendants() if not layer.is_group()]
    if [layer.name for layer in actual] != [layer['name'] for layer in layers]:
        raise ValueError('Native import layout layer order or names changed')
    roundtrip = []
    for layer, expected in zip(actual, layers, strict=True):
        if not layer.visible or layer.has_mask():
            raise ValueError('Import layout has a hidden layer or applied mask')
        canvas = Image.new('RGBA', (1280, 1280))
        canvas.paste(layer.topil().convert('RGBA'), (layer.left, layer.top))
        a, b = np.array(canvas), np.array(expected['image'])
        visible = (a[:, :, 3] > 0) | (b[:, :, 3] > 0)
        if not np.array_equal(a[:, :, 3], b[:, :, 3]) or not np.array_equal(a[:, :, :3][visible], b[:, :, :3][visible]):
            raise ValueError('Import PSD altered native visible pixels, alpha, or placement')
        roundtrip.append({'id': layer.name, 'bbox': list(layer.bbox), 'rgba_pixel_sha256': hashlib.sha256(a.tobytes()).hexdigest()})
    save(out / 'import_psd_roundtrip.json', {'psd': str(psd), 'sha256': sha(psd),
                                          'native_visible_rgba_and_alpha_unchanged': True,
                                          'layers': roundtrip, 'is_registered_delivery_psd': False})
    args = [sys.executable, '-B', str(ROOT / 'tools/cubism_bootstrap.py'), str(psd),
            '--template', str(source), '--output-dir', str(out / 'import'), '--name', 'PoseArmsImported',
            '--root-prefix', 'PoseArmsImport', '--atlas-size', '4096', '--no-auto-mesh',
            '--heap-gb', '8', '--timeout-seconds', '900']
    with (out / 'import_driver.log').open('x', encoding='utf-8') as stream:
        result = subprocess.run(args, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError('Native import failed; inspect its retained log, do not repeat generation')
    print(json.dumps({'imported': str(out / 'import/PoseArmsImported.cmo3'), 'arm_meshes': len(entries)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True, type=Path)
    main(parser.parse_args().spec.resolve())
