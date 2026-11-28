"""Resume or submit explicit direction attempts after the current serial batch."""
import argparse
import hashlib
import json
import shutil
import time
import uuid
from pathlib import Path

from PIL import Image

from frozen_docs import verify_frozen_docs
from head_turn_attempts import approved_direction, completed_direction, direction_dir
from prepare_head_turn_grid import file_record
from psd_workflow import MODELS, ROOT, graph, load_run, read, request, sha, under, write


def cache_input(source, runtime, prefix):
    name = f'{prefix}_{sha(source)[:16]}.png'
    target = runtime/'input'/name
    if not target.is_file():
        shutil.copyfile(source, target)
    if sha(target) != sha(source):
        raise ValueError('Cached Qwen reference changed')
    return name


def run(project, spec_path, limit=None):
    project, plan = load_run(project)
    spec = read(spec_path)
    freeze = verify_frozen_docs()
    if spec['frozen_snapshot'] != freeze or plan['scope'] != 'head_turn_grid_only':
        raise ValueError('Expected current frozen 25-direction branch')
    if spec['tool'] != file_record(Path(__file__).resolve()):
        raise ValueError('Generation tool changed after the attempt was recorded')
    reference = approved_direction(project, plan['jobs'][0])[0]/'qwen.png'
    if spec['reference'] != file_record(reference):
        raise ValueError('Neutral reference changed')
    historical_plan = under(spec['plan']['path'], project/'raw/config')
    if historical_plan.is_file() and sha(historical_plan) == spec['plan']['sha256']:
        expected_plan = read(historical_plan)
    else:
        backup = project/'raw/config'/f'plan_before_rework_{spec["plan"]["sha256"][:12]}.json'
        if not backup.is_file() or sha(backup) != spec['plan']['sha256']:
            raise ValueError('Recorded source plan cannot be verified')
        expected_plan = read(backup)
    index = {job['id']: job for job in plan['jobs']}
    expected_jobs = {job['id']: job for job in expected_plan['jobs']}
    if len({row['id'] for row in spec['jobs']}) != len(spec['jobs']):
        raise ValueError('Duplicate direction attempt')
    runtime = ROOT/'.local/comfy-runtime'
    for row in spec['jobs'][:limit]:
        ident = row['id']
        item = index[ident]
        if (verify_frozen_docs() != freeze or item['kind'] != 'pose' or row['attempt'] != item['attempt']
                or item != expected_jobs[ident]):
            raise ValueError('The direction plan changed: ' + ident)
        main_reference = reference
        if 'edit_reference' in row:
            main_reference = under(row['edit_reference']['path'], project/'raw/generated')
            if file_record(main_reference) != row['edit_reference']:
                raise ValueError('Direction edit reference changed: ' + ident)
            if main_reference.name != 'qwen.png' or sha(main_reference) != read(main_reference.with_name('qwen.json'))['output_sha256']:
                raise ValueError('Expected an actual retained full-frame Qwen reference')
        ref_name = cache_input(main_reference, runtime, f'psd_{project.name}')
        folder = direction_dir(project, item)
        receipt_path = folder/'qwen.json'
        if receipt_path.is_file():
            receipt = read(receipt_path)
            if receipt['status'] == 'completed':
                completed_direction(project, item)
                continue
            if not receipt.get('prompt_id'):
                raise ValueError('Unknown submission; inspect the prior request before retrying')
            workflow = read(folder/'workflow.json')
            if hashlib.sha256(json.dumps(workflow, sort_keys=True).encode()).hexdigest() != receipt['graph_sha256']:
                raise ValueError('Submitted workflow changed: ' + ident)
        else:
            queue = request('/queue')
            if queue['queue_running'] or queue['queue_pending']:
                raise ValueError('The single GPU is still occupied; no overlapping prompt submitted')
            seed = row['seed']
            if type(seed) is not int or not 0 <= seed < 2**64:
                raise ValueError('Invalid Qwen seed')
            workflow = graph(ref_name, item['prompt'], plan['qwen_steps'], seed,
                             f'psd_{project.name}_{ident}_a{item["attempt"]}')
            if 'pose_guide' in row:
                guide = under(row['pose_guide']['path'], project/'raw/config/pose_guides')
                if file_record(guide) != row['pose_guide']:
                    raise ValueError('Pose guide changed: ' + ident)
                guide_name = cache_input(guide, runtime, 'head_turn_guide')
                workflow['11'] = {'class_type': 'LoadImage', 'inputs': {'image': guide_name}}
                workflow['6']['inputs']['images.image_2'] = ['11', 0]
            folder.mkdir(parents=True, exist_ok=False)
            receipt = {'status': 'submission_unknown', 'reference_sha256': sha(main_reference), 'models': MODELS,
                       'seed': seed, 'frozen_snapshot': freeze, 'spec': file_record(spec_path),
                       'graph_sha256': hashlib.sha256(json.dumps(workflow, sort_keys=True).encode()).hexdigest()}
            write(folder/'workflow.json', workflow)
            write(receipt_path, receipt)
            response = request('/prompt', {'prompt': workflow, 'client_id': str(uuid.uuid4())})
            receipt.update(status='submitted', prompt_id=response['prompt_id'])
            write(receipt_path, receipt)
        prompt_id = receipt['prompt_id']
        if receipt['reference_sha256'] != sha(main_reference) or workflow['6']['inputs']['prompt'] != item['prompt']:
            raise ValueError('Submitted request differs from the recorded source or pose: ' + ident)
        print(f'{ident}: {prompt_id}', flush=True)
        deadline = time.monotonic()+3600
        while True:
            result = request('/history/'+prompt_id).get(prompt_id)
            if result and result['status']['status_str'] == 'error':
                write(folder/'history.json', result)
                raise RuntimeError('Qwen reported an error for '+ident)
            if result and result['status']['completed']:
                break
            if time.monotonic() > deadline:
                raise TimeoutError('Check the existing prompt ID: '+prompt_id)
            time.sleep(3)
        info, = result['outputs']['9']['images']
        if info['type'] != 'output':
            raise ValueError('Expected a saved full-frame image')
        source = under(runtime/'output'/info.get('subfolder', '')/info['filename'], runtime/'output')
        output = folder/'qwen.png'
        with Image.open(source) as image:
            if list(image.size) != plan['generation_canvas']:
                raise ValueError('Direction output does not match the common canvas')
        if output.exists() and sha(output) != sha(source):
            raise ValueError('Attempt output already has different bytes')
        if not output.exists():
            shutil.copyfile(source, output)
        write(folder/'history.json', result)
        receipt.update(status='completed', actual_output=info, output_sha256=sha(output))
        write(receipt_path, receipt)
        print(f'{ident}: complete, visual review required', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('spec', type=Path)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    run(args.project.resolve(), args.spec.resolve(), args.limit)
