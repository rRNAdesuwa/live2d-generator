"""Run pinned SeeThrough's native depth KMeans + GPU neural LaMa subdivision on one
registered raw part of a project variant, for parts the semantic split requires to be
two actual cloth layers (e.g. skirt front / skirt back).

Candidates only: the receipt records parent part/depth hashes, upstream commit, frozen
hash, native source hashes, neural weight hash and the exact native call. It never calls
further_extr/optimized, never imports the Qwen image as artwork, never uses the CPU
cv2.inpaint fallback, and never rewrites the raw part.
"""
from pathlib import Path
import argparse, datetime, hashlib, json, os, subprocess, sys, time, traceback
from frozen_docs import verify_frozen_docs

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {'bottomwear', 'topwear', 'handwear', 'back hair'}
SEED = 42


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def worker(a):
    run = a.run.resolve()
    if not run.is_relative_to(ROOT / 'workspace'):
        raise ValueError('Project must be under workspace')
    plan = read(run / 'raw/config/plan.json')
    item = next((i for i in plan['jobs'] if i['id'] == a.variant), None)
    if item is None:
        raise ValueError('Unknown variant id')
    if a.part not in ALLOWED:
        raise ValueError('Unsupported native subdivision target')
    split = run / 'raw/splited' / item['id'] / f"a{item['attempt']:02d}"
    source = split / 'qwen' / (a.part + '.png')
    depth = split / 'qwen' / (a.part + '_depth.png')
    registry = split / 'raw-parts.json'
    receipt = split / 'execution-receipt.json'
    for p in (source, depth, registry, receipt):
        if not p.is_file():
            raise ValueError('Missing required native input: ' + str(p))
    index = read(registry)
    entry = next((p for p in index['parts'] if p['source'] == source.name), None)
    if entry is None:
        raise ValueError('Part is not registered for this variant')
    if sha(source) != entry['sha256']:
        raise ValueError('Registered raw part hash changed')
    if sha(receipt) != index['seethrough_receipt_sha256']:
        raise ValueError('Parent SeeThrough receipt chain changed')
    rec = read(receipt)
    if rec.get('status') != 'completed' or rec.get('source_commit') != 'df019de5129d6c4b406587a14c3501669441a783':
        raise ValueError('Parent SeeThrough run is not a completed pinned run')
    frozen_snapshot = verify_frozen_docs(ROOT)
    if plan.get('frozen_sha256') != frozen_snapshot['bundle_sha256']:
        raise ValueError('Current project frozen document snapshot changed')
    commit = subprocess.run(['git', '-C', str(ROOT / 'vendor/see-through'), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True, check=True).stdout.strip()
    if commit != 'df019de5129d6c4b406587a14c3501669441a783':
        raise ValueError('Pinned upstream commit changed')
    out = split / 'subdivision' / a.part
    if out.exists():
        raise ValueError('Subdivision directory already exists; inspect or use a new path')
    out.mkdir(parents=True)
    started = time.monotonic()
    parent_sha, depth_sha = sha(source), sha(depth)
    record = {
        'status': 'running',
        'schema': 'native-part-subdivision/1',
        'started_at': datetime.datetime.now().astimezone().isoformat(),
        'variant': item['id'], 'attempt': item['attempt'], 'part': a.part,
        'parent_raw': str(source.relative_to(ROOT)), 'parent_raw_sha256': parent_sha,
        'parent_depth': str(depth.relative_to(ROOT)), 'parent_depth_sha256': depth_sha,
        'parent_receipt_sha256': sha(receipt), 'parent_qwen_sha256': sha(run / 'raw/generated' / item['id'] / f"a{item['attempt']:02d}" / 'qwen.png'),
        'upstream_commit': commit, 'current_frozen_sha256': frozen_snapshot['bundle_sha256'], 'frozen_snapshot': frozen_snapshot,
        'operation': 'Unmodified SeeThrough utils.io_utils.load_part + utils.torchcv.cluster_inpaint_part(inpaint=lama)',
        'user_requirement': {
            'bottomwear': 'Inspect distinct front and back skirt cloth against moving legs.',
            'topwear': 'Inspect the collar behind and in front of the neck independently during head motion.',
            'handwear': 'Inspect arm garment pieces for articulation.',
            'back hair': 'Inspect the back hair layers for separate motion.',
        }[a.part],
        'backend': 'Official bundled neural LaMa, CUDA; cv2.inpaint fallback explicitly blocked',
        'raw_unchanged_claim': False, 'optimized_used': False, 'input_image_pixel_pasting': False,
        'native_processing_notice': 'Native depth KMeans masks/edge smoothing and LaMa hole completion. Native LaMa may resize internally, restore shape and blend only inside its selected mask. Output is not a lossless raw subset.',
        'seed': SEED, 'admission': 'unreviewed_native_candidates',
    }
    rp = out / 'execution-receipt.json'
    try:
        rp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
        sys.dont_write_bytecode = True
        os.environ.update(
            TORCH_HOME=str(ROOT / '.local/cache/see-through-torch'),
            HF_HOME=str(ROOT / '.local/cache/see-through-hf'),
            OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8')
        sys.path[:0] = [str(ROOT / 'vendor/see-through/common'), str(ROOT / 'vendor/see-through')]
        import random
        import numpy as np
        import torch
        import cv2
        from PIL import Image
        from utils.io_utils import load_part
        from utils.torchcv import cluster_inpaint_part
        if not torch.cuda.is_available():
            raise ValueError('Neural GPU backend required')
        cv2.inpaint = lambda *x, **k: (_ for _ in ()).throw(RuntimeError('CPU cv2.inpaint fallback is forbidden'))
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.reset_peak_memory_stats()
        info = load_part(str(source), rotate=False)
        if not info:
            raise ValueError('Native loader returned no visible part')
        record['native_xyxy'] = np.asarray(info['xyxy']).tolist()
        record['runtime'] = {'torch': torch.__version__, 'device': torch.cuda.get_device_name(0)}
        print('Native depth/LaMa subdivision for ' + a.part, flush=True)
        results = cluster_inpaint_part(**info, inpaint='lama')
        outputs = []
        for i, r in enumerate(results):
            im = Image.fromarray(r['img'])
            pos = np.asarray(r.get('xyxy', info['xyxy']))[:2].tolist()
            full = Image.new('RGBA', (plan['st_resolution'], plan['st_resolution']))
            full.paste(im, (int(pos[0]), int(pos[1])))
            crop_path = out / f'cluster_{i}.png'
            full_path = out / f'cluster_{i}_full.png'
            im.save(crop_path); full.save(full_path)
            outputs.append({'cluster': i, 'crop': str(crop_path.relative_to(ROOT)), 'crop_sha256': sha(crop_path),
                            'full': str(full_path.relative_to(ROOT)), 'full_sha256': sha(full_path),
                            'position': [int(pos[0]), int(pos[1])], 'size': list(im.size),
                            'depth_median': float(r['depth_median']),
                            'nonempty': full.getchannel('A').getbbox() is not None,
                            'semantic_label': 'pending_visual_review'})
        if len(outputs) < 2:
            raise ValueError('Native subdivision returned a single cluster; cannot separate front/back')
        ckpt = ROOT / '.local/cache/see-through-torch/hub/checkpoints/lama_large_512px.ckpt'
        record['neural_weights'] = {'path': str(ckpt), 'sha256': sha(ckpt),
                                    'source_url': 'https://huggingface.co/dreMaz/AnimeMangaInpainting/resolve/main/lama_large_512px.ckpt'}
        record['official_source_sha256'] = {str(p.relative_to(ROOT)): sha(p) for p in [
            ROOT / 'vendor/see-through/common/utils/torchcv.py',
            ROOT / 'vendor/see-through/common/utils/io_utils.py',
            ROOT / 'vendor/see-through/annotators/lama_inpainter/__init__.py']}
        if sha(source) != parent_sha or sha(depth) != depth_sha or verify_frozen_docs(ROOT) != frozen_snapshot:
            raise ValueError('Input changed during run')
        record.update(status='native_candidates_generated_needs_visual_review', outputs=outputs,
                      source_unchanged=True, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
    except BaseException as e:
        record.update(status='failed', error=str(e))
        raise
    finally:
        record['elapsed_seconds'] = time.monotonic() - started
        rp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': record['status'], 'clusters': len(record.get('outputs', [])),
                      'elapsed_seconds': record['elapsed_seconds']}, ensure_ascii=False), flush=True)


def main(a):
    run = a.run.resolve()
    out = run / 'raw/splited'
    py = ROOT / '.local/see-through-env/Scripts/python.exe'
    if not py.is_file():
        raise ValueError('Pinned SeeThrough interpreter missing: ' + str(py))
    command = [str(py), '-B', '-X', 'faulthandler', '-u', str(Path(__file__).resolve()),
               '--run', str(run), '--variant', a.variant, '--part', a.part, '--worker']
    plan = read(run / 'raw/config/plan.json')
    item = next((i for i in plan['jobs'] if i['id'] == a.variant), None)
    if item is None:
        raise ValueError('Unknown variant id')
    split = run / 'raw/splited' / item['id'] / f"a{item['attempt']:02d}"
    log = split / ('subdivision_' + a.part + '_driver.log')
    driver = split / ('subdivision_' + a.part + '_driver.json')
    if log.exists() or driver.exists():
        raise ValueError('Supervisor files already exist')
    started = time.monotonic()
    state = {'status': 'running', 'command': command, 'started_at': datetime.datetime.now().astimezone().isoformat(),
             'log': str(log), 'timeout_seconds': 900}
    with driver.open('x', encoding='utf-8') as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    try:
        with log.open('x', encoding='utf-8') as h:
            rc = subprocess.run(command, stdout=h, stderr=subprocess.STDOUT, timeout=900).returncode
        state['worker_returncode'] = rc
        rp = split / 'subdivision' / a.part / 'execution-receipt.json'
        receipt = read(rp) if rp.is_file() else None
        ok = rc == 0 and receipt is not None and receipt.get('status') == 'native_candidates_generated_needs_visual_review'
        if not ok:
            state.update(status='failed', candidate_admitted=False)
            if receipt is not None and receipt.get('status') == 'running':
                receipt.update(status='failed_worker_terminated_before_completion', candidate_admitted=False)
                rp.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
            return rc or 1
        state.update(status='completed_candidates_require_review')
    finally:
        state['elapsed_seconds'] = time.monotonic() - started
        driver.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': state['status'], 'driver': str(driver)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--variant', required=True)
    p.add_argument('--part', required=True)
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    try:
        args = p.parse_args()
        if args.worker:
            worker(args); code = 0
        else:
            code = main(args)
    except BaseException:
        traceback.print_exc(); sys.exit(1)
    else:
        sys.exit(code)
