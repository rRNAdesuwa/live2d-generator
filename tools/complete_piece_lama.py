"""Complete a structurally subdivided back-skirt piece with SeeThrough's own bundled
neural LaMa inpainter, so the piece is real cloth from its waist attachment down instead
of a visible-pixel fragment cut off where the front cloth covered it.

Only the region hidden behind the front cloth (same direction) is inpainted; every pixel
that was already visible in the parent part is copied unchanged. Parent part, front part,
mask, native source and weight hashes are recorded, and the receipt proves the
"visible pixels untouched" invariant that the export gate re-checks.
"""
from pathlib import Path
import argparse, datetime, hashlib, json, os, sys, time, traceback

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
DILATE = 3


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def build_mask(piece_alpha, occluder_alpha, waist_y):
    """Per column: from the waist down to the piece's own top edge, only where the
    occluding front cloth actually covers the piece (i.e. cloth that is behind it)."""
    import numpy as np
    h, w = piece_alpha.shape
    mask = np.zeros((h, w), bool)
    cols = np.nonzero(piece_alpha.any(axis=0))[0]
    for x in cols:
        ys = np.nonzero(piece_alpha[:, x])[0]
        if len(ys) == 0:
            continue
        top = int(ys.min())
        lo = max(int(waist_y), 0)
        if top <= lo + 2:
            continue
        band = slice(lo, top)
        mask[band, x] = occluder_alpha[band, x]
    return mask


def worker(a):
    import numpy as np
    from PIL import Image

    run = a.run.resolve()
    if not run.is_relative_to(ROOT / 'workspace'):
        raise ValueError('Project must be under workspace')
    plan = read(run / 'raw/config/plan.json')
    item = next((i for i in plan['jobs'] if i['id'] == a.variant), None)
    if item is None:
        raise ValueError('Unknown variant id')
    split = run / 'raw/splited' / item['id'] / f"a{item['attempt']:02d}"
    qdir = split / 'qwen'
    ddir = split / 'derived'
    reg = read(ddir / 'derived-parts.json')
    parent_of = {}
    for parent in reg['parents']:
        for child in parent['children']:
            if not child.get('empty'):
                parent_of[child['name'] + '.png'] = parent['source']
    front_path = ddir / 'skirt_front.png'
    if not front_path.is_file():
        raise ValueError('Missing structural front skirt piece')
    back_pieces = [n for n in ('skirt_back_panel.png', 'skirt_back_tail.png') if (ddir / n).is_file()]
    if not back_pieces:
        raise ValueError('Missing structural back skirt piece')
    out_dir = split / 'completion'
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = out_dir / 'execution-receipt.json'
    started = time.monotonic()
    os.environ.update(
        TORCH_HOME=str(ROOT / '.local/cache/see-through-torch'),
        HF_HOME=str(ROOT / '.local/cache/see-through-hf'),
        OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8')
    sys.path[:0] = [str(ROOT / 'vendor/see-through/common'), str(ROOT / 'vendor/see-through')]
    import random
    import torch
    import cv2
    from annotators.lama_inpainter import apply_inpaint
    if not torch.cuda.is_available():
        raise ValueError('Neural GPU backend required')
    cv2.inpaint = lambda *x, **k: (_ for _ in ()).throw(RuntimeError('CPU cv2.inpaint fallback is forbidden'))
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    ckpt = ROOT / '.local/cache/see-through-torch/hub/checkpoints/lama_large_512px.ckpt'
    front = Image.open(front_path).convert('RGBA')
    F = np.array(front)[:, :, 3] > 0
    pieces = {n: Image.open(ddir / n).convert('RGBA') for n in back_pieces}
    arrays = {n: np.array(im).copy() for n, im in pieces.items()}
    alphas = {n: arrays[n][:, :, 3] > 0 for n in back_pieces}
    waist_y = int(np.nonzero(F.any(axis=1))[0].min())
    record = {
        'status': 'running', 'schema': 'lama-completed-piece/1',
        'started_at': datetime.datetime.now().astimezone().isoformat(),
        'variant': item['id'], 'attempt': item['attempt'], 'seed': SEED,
        'operation': 'Unmodified SeeThrough annotators.lama_inpainter.apply_inpaint (bundled neural LaMa, CUDA); cv2.inpaint blocked',
        'purpose': 'Make each back-skirt piece a complete cloth piece from the waist attachment down instead of a visible-pixel fragment; only the region hidden behind the front cloth is inpainted.',
        'front_piece': {'file': front_path.name, 'sha256': sha(front_path)},
        'waist_y': waist_y, 'dilate_kernel': DILATE,
        'upstream_commit': None, 'weights': {'path': str(ckpt), 'sha256': sha(ckpt)},
        'native_source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in [
            ROOT / 'vendor/see-through/common/utils/torchcv.py',
            ROOT / 'vendor/see-through/annotators/lama_inpainter/__init__.py']},
        'outputs': [],
    }
    receipt_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    try:
        for name in back_pieces:
            arr = arrays[name]
            piece_alpha = alphas[name]
            others = np.zeros_like(piece_alpha)
            others |= F
            for other in back_pieces:
                if other != name:
                    others |= alphas[other]
            mask = build_mask(piece_alpha, others, waist_y)
            mask_u8 = (mask.astype(np.uint8) * 255)
            element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * DILATE + 1, 2 * DILATE + 1), (DILATE, DILATE))
            mask_dil = cv2.dilate(mask_u8, element)
            parent_src = parent_of.get(name)
            if parent_src is None:
                raise ValueError('Cannot resolve the parent part of ' + name)
            parent_path = qdir / parent_src
            pimg = np.array(Image.open(parent_path).convert('RGBA'))
            alpha_f = pimg[:, :, 3:4] / 255.0
            rgb_mean = float(np.mean(pimg[:, :, :3][pimg[:, :, 3] > 0]))
            fill = np.array([255] * 3) if rgb_mean < 100 else np.array([0] * 3)
            inpaint_input = np.round(pimg[:, :, :3] * alpha_f + (1 - alpha_f) * fill).astype(np.uint8)
            print('LaMa completion for ' + name, flush=True)
            filled = np.asarray(apply_inpaint(inpaint_input, mask_dil))
            if filled.shape[:2] != arr.shape[:2]:
                raise ValueError('Inpainter changed the canvas shape')
            out = arr.copy()
            visible = arr[:, :, 3] > 0
            fill_region = (mask_dil > 0) & ~visible
            out[fill_region, :3] = filled[fill_region, :3]
            feather = cv2.GaussianBlur((mask_dil).astype(np.float32), (3, 3), 0.7) / 255.0
            out[fill_region, 3] = np.round(feather[fill_region] * 255).astype(np.uint8)
            if not np.array_equal(out[visible], arr[visible]):
                raise ValueError('Completion changed an already-visible pixel')
            new_alpha = (out[:, :, 3] > 0) & ~visible
            if np.any(new_alpha & ~(mask_dil > 0)):
                raise ValueError('Completion invented pixels outside the recorded mask')
            out_im = Image.fromarray(out, 'RGBA')
            out_name = name.replace('.png', '') + '_completed.png'
            out_path = out_dir / out_name
            out_im.save(out_path)
            mask_path = out_dir / ('mask_' + name.replace('.png', '') + '.png')
            Image.fromarray(mask_u8, 'L').save(mask_path)
            record['outputs'].append({
                'source': out_name, 'sha256': sha(out_path), 'canvas': list(out_im.size),
                'parent': parent_src, 'parent_sha256': sha(parent_path),
                'base_piece': name, 'base_piece_sha256': sha(ddir / name),
                'mask': mask_path.name, 'mask_sha256': sha(mask_path),
                'completed_pixels': int((out[:, :, 3] > 0).sum() - visible.sum()),
                'visible_pixels': int(visible.sum()),
                'invariant_visible_untouched': True,
            })
        record.update(status='completed_needs_visual_review',
                      source_unchanged=True, elapsed_seconds=time.monotonic() - started)
    except BaseException as exc:
        record.update(status='failed', error=str(exc))
        raise
    finally:
        receipt_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': record['status'], 'outputs': len(record['outputs']),
                      'completed_pixels': [o['completed_pixels'] for o in record['outputs']]}), flush=True)


def main(a):
    py = ROOT / '.local/see-through-env/Scripts/python.exe'
    if not py.is_file():
        raise ValueError('Pinned SeeThrough interpreter missing')
    command = [str(py), '-B', '-u', str(Path(__file__).resolve()), '--run', str(a.run.resolve()),
               '--variant', a.variant, '--worker']
    import subprocess
    log = a.run.resolve() / 'raw/splited' / a.variant / f"completion_driver.log"
    r = subprocess.run(command, capture_output=True, text=True, timeout=900)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(r.stdout + '\n--- STDERR ---\n' + r.stderr, encoding='utf-8')
    print(r.stdout.strip()[-600:])
    if r.returncode:
        print(r.stderr.strip()[-2000:], file=sys.stderr)
    return r.returncode


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--variant', required=True)
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    try:
        args = p.parse_args()
        code = worker(args) if args.worker else main(args)
    except BaseException:
        traceback.print_exc()
        sys.exit(1)
    else:
        sys.exit(code or 0)