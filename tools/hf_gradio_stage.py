"""Project stage driver for the Gradio HF Spaces (Qwen generation, SeeThrough split).

The repository's psd_workflow.py can dispatch to a *ComfyUI-shaped* Space. The two
private Live2D Spaces are Gradio apps, so this driver reuses the same project plan,
attempt directories, receipts and validators while calling tools/hf_zerogpu.py.
No inference code is copied here; every request is made by the pinned transport.
"""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile, time
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from psd_workflow import (RAW_TAGS, approved, frozen, job_dir, load_run, read, sha,  # noqa: E402
                          split_dir, validate_st, write)
from hf_spaces import unpack_split, ST_REVISIONS  # noqa: E402

ST_COMMIT = 'df019de5129d6c4b406587a14c3501669441a783'
GRADIO_SPACES = {
    'qwen': 'https://rrnadesu-live2d-qwen-zerogpu.hf.space',
    'seethrough': 'https://rrnadesu-live2d-seethrough-zerogpu.hf.space',
}
SPACE_ENV = {'qwen': 'LIVE2D_HF_QWEN_SPACE', 'seethrough': 'LIVE2D_HF_SEETHROUGH_SPACE'}


def _max_attempts(plan):
    env_val = os.environ.get('LIVE2D_MAX_GEN_ATTEMPTS', '').strip()
    if env_val:
        try:
            return max(0, int(env_val))
        except ValueError:
            pass
    return max(0, int(plan.get('max_attempts', 0) or 0))


def count_qwen_attempts(run, exclude_dir=None):
    gen = run / 'raw/generated'
    if not gen.is_dir():
        return 0
    seen = set()
    for pattern in ('*/a*/qwen.json', '*/a*/qwen.png.request.json'):
        for p in gen.glob(pattern):
            parent = p.parent.resolve()
            if exclude_dir is not None and parent == exclude_dir.resolve():
                continue
            seen.add(parent)
    return len(seen)


def hf(stage):
    """Return the Gradio origin of a private Live2D Space (no ComfyUI surface)."""
    return os.environ.get(SPACE_ENV[stage], '').rstrip('/') or GRADIO_SPACES[stage]


def run_hf(argv, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('w', encoding='utf-8') as log:
        log.write('$ ' + ' '.join(str(a) for a in argv) + '\n')
        log.flush()
        proc = subprocess.run(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, text=True)
    if proc.returncode:
        raise SystemExit(f'HF transport exited {proc.returncode}; see {log_path}')


def base(project):
    run, plan = load_run(project)
    gen_mode = plan.get('gen_mode', 'default')
    ptype = ((plan.get('provider') or {}).get('type') or 'qwen-default').strip().lower()
    if gen_mode == 'direct' or ptype != 'qwen-default':
        from psd_workflow import qwen_batch
        qwen_batch(run, 'base')
        return 0
    jobs = [item for item in plan['jobs'] if item['kind'] == 'base']
    if len(jobs) != 1:
        raise SystemExit('This native-front plan must contain exactly one base job')
    item = jobs[0]
    d = job_dir(run, item)
    d.mkdir(parents=True, exist_ok=True)
    rp = d / 'qwen.json'
    reference = run / 'raw/config/qwen_reference.png'
    if sha(reference) != plan['reference_sha256']:
        raise SystemExit('Conditioning reference changed')
    cond_image = reference
    expected_cond_sha = plan['reference_sha256']
    steps = int(plan['qwen_steps'])
    seed = plan['seed'] + (item['attempt'] - 1) * 10000
    is_edit = False
    if item.get('edit_source'):
        cand = (run / item['edit_source']).resolve()
        if not cand.is_file():
            raise SystemExit(f"Edit source image missing: {cand}")
        cand_sha = sha(cand)
        if item.get('edit_source_sha256') and cand_sha != item['edit_source_sha256']:
            raise SystemExit('Edit source image SHA mismatch')
        cond_image = cand
        expected_cond_sha = cand_sha
        steps = int(item.get('edit_steps') or 20)
        seed = int(item.get('edit_seed', plan['seed']))
        is_edit = True
        print(f"[Image-Edit] 直接基于 {item['edit_source']} 进行局部图像编辑 (steps={steps}, seed={seed})，不从头重画", flush=True)
    if rp.exists():
        rec = read(rp)
        if rec.get('status') == 'completed' and (d / 'qwen.png').is_file() and sha(d / 'qwen.png') == rec.get('output_sha256'):
            print(item['id'] + ': reused verified HF Qwen result', flush=True)
            return 0
        raise SystemExit(item['id'] + ': existing attempt is incomplete; inspect it and use a new attempt')
    limit = _max_attempts(plan)
    if limit > 0 and (item['attempt'] > limit or count_qwen_attempts(run, exclude_dir=d) >= limit):
        raise SystemExit(f"{item['id']}: generation attempt limit reached (max_attempts={limit})")
    (d / 'prompt.txt').write_text(item['prompt'], encoding='utf-8')
    space_url = hf('qwen')
    started = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    from hf_l40s_manager import QWEN_SPACE_ID, hf_l40s_session
    keep_warm = os.environ.get('LIVE2D_HF_KEEP_WARM', '').strip().lower() in ('1', 'true', 'yes')
    with hf_l40s_session(QWEN_SPACE_ID, auto_pause=not keep_warm, log_fn=lambda m: print(m, flush=True)):
        run_hf([sys.executable, '-B', str(ROOT / 'tools/hf_zerogpu.py'), 'generate',
                '--reference', str(cond_image), '--prompt-file', str(d / 'prompt.txt'),
                '--steps', str(steps), '--seed', str(seed), '--output', str(d / 'qwen.png')],
               d / 'generate.log')
    receipt_path = d / 'qwen.png.receipt.json'
    if not (d / 'qwen.png').is_file() or not receipt_path.is_file():
        raise SystemExit(item['id'] + ': HF generation left no verified output')
    receipt = read(receipt_path)
    valid = {'service', 'model', 'revision', 'steps', 'seed', 'cfg', 'sampler', 'scheduler',
             'reference_resolution', 'width', 'height', 'gpu_work_seconds', 'event_id', 'request', 'output_sha256'}
    missing = valid - set(receipt)
    if missing:
        raise SystemExit(item['id'] + ': HF receipt lacks ' + ','.join(sorted(missing)))
    if receipt['request']['input_sha256'] != expected_cond_sha:
        raise SystemExit(item['id'] + ': HF receipt reference hash mismatch')
    if (receipt['steps'], receipt['seed']) != (steps, seed):
        raise SystemExit(item['id'] + ': HF receipt sampling parameters differ from the plan')
    if receipt['output_sha256'] != sha(d / 'qwen.png'):
        raise SystemExit(item['id'] + ': HF receipt output hash mismatch')
    with Image.open(d / 'qwen.png') as im:
        if im.format != 'PNG':
            raise SystemExit(item['id'] + ': expected a PNG')
        canvas = list(im.size)
        im.verify()
    rec = {'status': 'completed', 'backend': 'hf-gradio-qwen-edit' if is_edit else 'hf-gradio-qwen', 'space_url': space_url,
           'output_sha256': receipt['output_sha256'], 'receipt_sha256': sha(receipt_path),
           'reference_sha256': expected_cond_sha, 'edit_source': item.get('edit_source'),
           'edit_source_sha256': item.get('edit_source_sha256'), 'prompt_sha256': sha(d / 'prompt.txt'),
           'steps': receipt['steps'], 'seed': receipt['seed'], 'canvas': canvas,
           'remote_device': receipt['device'], 'event_id': receipt['event_id'],
           'gpu_work_seconds': receipt['gpu_work_seconds'], 'started_utc': started,
           'finished_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'model_revision': receipt['revision']}
    write(rp, rec)
    print(f"{item['id']}: HF Qwen complete canvas={canvas} sha={receipt['output_sha256'][:12]}; visual review pending", flush=True)
    return 0


def check_layers(raw_dir, resolution):
    colors = {}
    for tag in sorted(RAW_TAGS):
        color = raw_dir / (tag + '.png')
        if not color.is_file():
            continue
        depth = color.with_name(color.stem + '_depth.png')
        if not depth.is_file():
            raise SystemExit('Missing depth map for ' + color.name)
        with Image.open(color) as rgba, Image.open(depth) as dep:
            if (rgba.format != 'PNG' or rgba.mode != 'RGBA' or dep.format != 'PNG' or dep.mode != 'L'
                    or rgba.size != dep.size or rgba.size != (resolution, resolution)):
                raise SystemExit('Invalid raw layer/depth pair: ' + color.name)
            rgba.verify()
            dep.verify()
            colors[tag] = rgba.size
    if not colors:
        raise SystemExit('SeeThrough returned no native semantic layers')
    return colors


def split(project, retry=False):
    run, plan = load_run(project)
    for item in plan['jobs']:
        d, q = approved(run, item)
        dest = split_dir(run, item)
        receipt_path = dest / 'execution-receipt.json'
        if receipt_path.is_file():
            validate_st(plan, read(receipt_path), sha(d / 'qwen.png'))
            print(item['id'] + ': reused verified HF split', flush=True)
            continue
        if dest.exists() and any(dest.iterdir()):
            raise SystemExit(item['id'] + ': split attempt holds unverified output')
        archive = dest.parent / (dest.name + '.hf-native.zip')
        space_url = hf('seethrough')
        started = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        from hf_l40s_manager import SEETHROUGH_SPACE_ID, hf_l40s_session
        keep_warm = os.environ.get('LIVE2D_HF_KEEP_WARM', '').strip().lower() in ('1', 'true', 'yes')
        with hf_l40s_session(SEETHROUGH_SPACE_ID, auto_pause=not keep_warm, log_fn=lambda m: print(m, flush=True)):
            run_hf([sys.executable, '-B', str(ROOT / 'tools/hf_zerogpu.py'), 'split',
                    '--input', str(d / 'qwen.png'), '--resolution', str(plan['st_resolution']),
                    '--steps', str(plan['st_steps']), '--seed', str(plan['seed']),
                    '--output', str(archive)] + (['--retry'] if retry else []),
                   d / 'split.log')
        receipt = read(archive.with_name(archive.name + '.receipt.json'))
        validate_st(plan, receipt, sha(d / 'qwen.png'))
        if receipt.get('weight_revisions') != ST_REVISIONS:
            raise SystemExit(item['id'] + ': SeeThrough weight revisions differ from the pinned set')
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            scratch = Path(tmp) / 'received'
            unpack_split(archive, scratch)
            colors = check_layers(scratch / 'qwen', plan['st_resolution'])
            if read(scratch / 'qwen/info.json').get('resolution') not in (None, plan['st_resolution']):
                raise SystemExit(item['id'] + ': SeeThrough info resolution differs')
            if frozen() != plan['frozen_sha256']:
                raise SystemExit('Requirements changed while SeeThrough was running')
            receipt.update(backend='hf-gradio-seethrough', space_url=space_url,
                           archive_sha256=receipt.get('archive_sha256') or sha(archive),
                           frozen_docs=verify_snapshot(), frozen_docs_unchanged=True,
                           started_utc=started,
                           finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                           nonempty_layers=sorted(tag for tag in colors
                                                  if Image.open(scratch / 'qwen' / (tag + '.png')).getchannel('A').getbbox()))
            rec_path = scratch / 'execution-receipt.json'
            rec_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            if dest.exists():
                dest.rmdir()
            shutil.move(str(scratch), str(dest))
        parts = []
        for tag in sorted(RAW_TAGS):
            p = dest / 'qwen' / (tag + '.png')
            if p.exists():
                with Image.open(p) as im:
                    parts.append({'source': p.name, 'sha256': sha(p), 'canvas': list(im.size),
                                  'nonempty': im.getchannel('A').getbbox() is not None})
        write(dest / 'raw-parts.json', {'variant': item['id'], 'qwen_sha256': q['output_sha256'],
                                        'seethrough_receipt_sha256': sha(dest / 'execution-receipt.json'),
                                        'archive_sha256': receipt['archive_sha256'], 'parts': parts})
        print(item['id'] + f': HF SeeThrough complete ({len(parts)} layers, {len(receipt["nonempty_layers"])} nonempty)', flush=True)
    return 0


def verify_snapshot():
    from frozen_docs import verify_frozen_docs
    return verify_frozen_docs(ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('base', 'split'))
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--retry', action='store_true', help='resubmit after an explicit remote inference error')
    args = parser.parse_args()
    project = args.project.resolve()
    if args.stage == 'base':
        return base(project)
    return split(project, retry=args.retry)


if __name__ == '__main__':
    raise SystemExit(main())
