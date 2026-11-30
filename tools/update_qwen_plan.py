"""Apply explicit, project-owned generation setup or rejected-attempt revisions.

Keep the previous plan, reference and prompts; never overwrite submitted requests.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import shutil

from PIL import Image, ImageOps

from psd_workflow import ROOT, job_dir, load_run, read, resolution_prompt, sha, write


def update(project, spec_path):
    project, plan = load_run(project)
    spec_path = spec_path.resolve()
    if not spec_path.is_relative_to(project / 'raw/config'):
        raise ValueError('Keep the revision specification in this project raw/config.')
    spec = read(spec_path)
    if spec.get('schema') != 'qwen-plan-revision/1' or not spec.get('reason'):
        raise ValueError('Expected an explicit revision and reason.')
    plan_path = project / 'raw/config/plan.json'
    old_sha = sha(plan_path)
    if spec.get('expected_plan_sha256') != old_sha:
        raise ValueError('The plan changed since this revision was prepared.')
    submitted = any((project / 'raw/generated').glob('*/a*/qwen.json'))
    draft = deepcopy(plan)
    canvas = spec.get('canvas')
    if canvas:
        if submitted:
            raise ValueError('Canvas and initial reference cannot change after submission.')
        width, height = canvas
        if any(type(v) is not int or v <= 0 or v % 32 for v in canvas):
            raise ValueError('Canvas dimensions must be positive multiples of 32.')
        old_size = plan['resolution_prompt']
        new_size = resolution_prompt(width, height)
        draft['generation_canvas'] = canvas
        draft['resolution_prompt'] = new_size
        draft['canvas_evidence']['explicit_fullbody_adjustment'] = {
            'canvas': canvas, 'reason': spec['reason'], 'initial_estimate': plan['generation_canvas']}
        for job in draft['jobs']:
            job['prompt'] = job['prompt'].replace(old_size, new_size)
    revisions = spec.get('jobs', {})
    unknown = set(revisions) - {job['id'] for job in draft['jobs']}
    if unknown:
        raise ValueError('Unknown jobs: ' + ','.join(sorted(unknown)))
    reviews = read(project / 'processed/config/review.json')
    for job in draft['jobs']:
        change = revisions.get(job['id'], {})
        if not change and not spec.get('append_all'):
            continue
        old = next(row for row in plan['jobs'] if row['id'] == job['id'])
        if (job_dir(project, old) / 'qwen.json').exists():
            if reviews.get(job['id'], {}).get('status') != 'reject':
                raise ValueError('Only a reviewed, rejected attempt can be revised: ' + job['id'])
            job['attempt'] += 1
            limit = int(plan.get('max_attempts', 0) or 0)
            if limit > 0 and job['attempt'] > limit:
                raise ValueError(f'Generation attempt limit reached (max_attempts={limit}).')
            if job_dir(project, job).exists():
                raise FileExistsError('The next attempt already exists.')
        job['prompt'] = (change.get('prefix', '') + change.get('prompt', job['prompt'])
                         + change.get('append', '') + spec.get('append_all', ''))
    history = project / 'raw/config/plan_revisions' / old_sha[:16]
    if history.exists():
        raise FileExistsError('This source plan already has a revision.')
    history.mkdir(parents=True)
    shutil.copyfile(plan_path, history / 'plan.json')
    shutil.copyfile(spec_path, history / 'revision.json')
    ref = project / 'raw/config/qwen_reference.png'
    if ref.is_file():
        shutil.copyfile(ref, history / 'qwen_reference.png')
    if canvas and plan.get('input'):
        original = ImageOps.exif_transpose(Image.open(plan['input'])).convert('RGBA')
        # Preserve the complete user reference; its lower legs are outside the input.
        original.thumbnail((int(width * .92), int(height * .92)), Image.Resampling.LANCZOS)
        picture = Image.new('RGBA', (width, height), 'white')
        picture.alpha_composite(original, ((width-original.width)//2, (height-original.height)//2))
        picture.convert('RGB').save(ref)
        draft['reference_sha256'] = sha(ref)
        draft['reference_source'] = {'kind': 'complete_input_equal_scale_and_padding',
                                     'input': plan['input'], 'input_sha256': plan['input_sha256'],
                                     'scaled_size': list(original.size), 'canvas': canvas}
    draft.setdefault('plan_revisions', []).append({
        'source_plan_sha256': old_sha, 'backup': str(history),
        'spec': str(spec_path), 'spec_sha256': sha(spec_path), 'reason': spec['reason']})
    write(plan_path, draft)
    for job in draft['jobs']:
        (project / 'raw/config' / (job['id']+'_prompt.txt')).write_text(job['prompt'], encoding='utf-8')
    write(history / 'result.json', {'status': 'applied', 'new_plan_sha256': sha(plan_path),
                                  'reference_sha256': sha(ref) if ref.is_file() else None, 'tool_sha256': sha(Path(__file__))})
    print('Applied explicit plan revision; prior evidence retained at ' + str(history))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('spec', type=Path)
    args = parser.parse_args()
    update(args.project, args.spec)
