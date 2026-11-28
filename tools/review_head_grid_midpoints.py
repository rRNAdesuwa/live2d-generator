"""Ask DeepSeek to inspect actual final renders, only after nine-view binding.

This is a bounded image API call, not DSH or an agent delegation. It cannot
approve artwork or start new generation. A separate human/Codex review follows.
"""
from pathlib import Path
import argparse
import hashlib
import json
import random
import time

from PIL import Image

from deepseek_visual_review import call

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(runtime, output):
    runtime, output = Path(runtime).resolve(), Path(output).resolve()
    if not runtime.is_relative_to(ROOT / 'workspace') or not output.is_relative_to(ROOT / 'workspace'):
        raise ValueError('Project-local input and output required')
    output.mkdir(parents=True, exist_ok=False)
    save(output / 'stage.json', {'status': 'waiting_for_final_runtime_captures', 'runtime': str(runtime)})
    deadline = time.monotonic() + 4 * 3600
    while True:
        status = read(runtime / 'stage.json') if (runtime / 'stage.json').is_file() else {}
        if status.get('status') == 'captured_ready_for_final_visual_decision':
            break
        if status.get('status') == 'failed':
            raise RuntimeError('Runtime capture failed; no review submitted')
        if time.monotonic() > deadline:
            raise TimeoutError('Final captures not ready')
        time.sleep(10)
    result_path = runtime / 'frames/runtime_result.json'
    result = read(result_path)
    if result['authored_keys'] != 9 or result['non_key_positions'] != 16 or result['texture_downsampled']:
        raise ValueError('Need original-resolution 9-key / 16-intermediate renders')
    frames = list(result['frames'])
    random.Random(20261112).shuffle(frames)
    review_images = output / 'images'
    review_images.mkdir()
    index, images = [], []
    for n, frame in enumerate(frames, 1):
        label = f'I{n:02}'
        raw = runtime / 'frames' / (frame['name'] + '.png')
        picture = Image.open(raw).convert('RGBA')
        # A neutral presentation background only; native render pixels and scale
        # remain unchanged. These files are never used as model materials.
        background = Image.new('RGBA', picture.size, (218, 221, 229, 255))
        background.alpha_composite(picture)
        destination = review_images / (label + '.png')
        background.convert('RGB').save(destination)
        index.append({'label': label, 'frame': frame, 'raw_path': str(raw), 'raw_sha256': sha(raw),
                      'review_path': str(destination), 'review_sha256': sha(destination)})
        images.append({'label': label, 'path': str(destination), 'sha256': sha(destination)})
    by_xy = {(row['frame']['x'], row['frame']['y']): row['label'] for row in index}
    key_ids = [row['label'] for row in index if row['frame']['is_authored_key']]
    comparisons = []
    for row in index:
        f = row['frame']
        if f['is_authored_key']:
            continue
        xs = [f['x']] if f['x'] in (-30, 0, 30) else ([-30, 0] if f['x'] < 0 else [0, 30])
        ys = [f['y']] if f['y'] in (-20, 0, 20) else ([-20, 0] if f['y'] < 0 else [0, 20])
        comparisons.append({'intermediate': row['label'], 'surrounding_real_keys': [by_xy[(x, y)] for y in ys for x in xs]})
    prompt = (
        'Inspect these actual Cubism SDK renders at their original 1024-pixel resolution. '
        'The nine real source keyframes and sixteen interpolated positions are supplied as individual images. '
        'Assess ONLY the head and hair: clothes or absent body are irrelevant. '
        'All nine source images were generated, all nine were natively separated, and only then bound; '
        'this is the single final intermediate-position review. Filenames and expected directions are hidden. '
        'Examine each intermediate against its supplied surrounding real keys. Distinguish soft native line art '
        'from NEW doubled eyelashes, duplicated pupils, ghost contours, transparent seams, broken clipping, '
        'and geometric misalignment. Name the visible region and evidence; do not invent pixel measurements. '
        'Also report whether source keys themselves are too defective or too similar in pose to support a '
        'valid interpolation-density experiment. Do not assume a requested key represents a correct physical '
        'angle. A 25-key grid adds new rendered source views at these intermediate positions; it is not an '
        'automatic repair for incorrect source poses, layer registration, clipping, or compositing. '
        'Give a conditional recommendation, and make no claim to have run Cubism or generated images. '
        'Return concise JSON with keys: inspected_image_count; key_source_limitations (array of image IDs and '
        'visible evidence); intermediates (exactly 16 objects, each with image_id, reference_ids, '
        'new_blur_or_ghosting true/false/null, severity none/minor/major/uncertain, regions, evidence); '
        'worst_intermediate_ids; recommend_25 (yes/no/not_yet); reason; prerequisites; uncertainty. '
        'An uncertain result is not a pass. Real key image IDs: ' + json.dumps(key_ids) + '. '
        'Intermediate/reference associations: ' + json.dumps(comparisons) + '.'
    )
    save(output / 'index.json', {'runtime_result_sha256': sha(result_path), 'model_sha256': status['model_sha256'],
                                'presentation': 'neutral background only; no resampling', 'images': index})
    spec_path = output / 'spec.json'
    save(spec_path, {'model': 'deepseek-flash', 'effort': 'high', 'max_tokens': 32768,
                     'prompt': prompt, 'images': images})
    save(output / 'stage.json', {'status': 'reviewing_actual_final_renders', 'images': len(images)})
    print('All nine bound; submitting actual final key and midpoint image bytes to DeepSeek', flush=True)
    answer = call(spec_path, output / 'api')
    expected = {r['intermediate'] for r in comparisons}
    received = [r.get('image_id') for r in answer.get('intermediates', [])]
    complete = len(received) == 16 and set(received) == expected
    save(output / 'stage.json', {'status': 'deepseek_review_complete_pending_codex' if complete else 'incomplete_review_no_approval',
                                'model_sha256': status['model_sha256'], 'images': len(images),
                                'midpoint_coverage_complete': complete, 'user_acceptance': False,
                                'codex_second_review': 'pending'})
    print('DeepSeek final-frame review returned; Codex second review pending', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    run(args.runtime, args.output)
