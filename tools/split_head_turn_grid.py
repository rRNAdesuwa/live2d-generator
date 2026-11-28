"""Serial native SeeThrough generation for reviewed 25-direction source frames."""
import argparse
import subprocess
import sys
from pathlib import Path

from frozen_docs import verify_frozen_docs
from head_turn_attempts import approved_direction, direction_dir
from prepare_head_turn_grid import file_record
from psd_workflow import ROOT, load_run, read, sha, under, write


def approved_frames(project, plan, gate_path, only):
    gate = read(gate_path)
    if gate.get('release_to_split') is not True or gate.get('user_acceptance') is not False:
        raise ValueError('The direction review must clear this stage for splitting')
    if gate.get('stage') != 'direction_generation' or gate.get('plan') != file_record(project/'raw/config/plan.json'):
        raise ValueError('Visual review must identify the actual current direction plan')
    if gate['frozen_snapshot'] != verify_frozen_docs():
        raise ValueError('Direction visual review uses a different frozen snapshot')
    if not gate['imagegen_outputs']:
        raise ValueError('ImageGen anomaly evidence is missing')
    for entry in gate['imagegen_outputs']:
        path = under(entry['path'], project/'processed/config')
        if sha(path) != entry['sha256']:
            raise ValueError('Direction anomaly evidence changed')
    outcomes = {item['id']: item for item in gate['original_frame_observations']}
    all_ids = {job['id'] for job in plan['jobs']}
    if only and (not set(only) <= all_ids or len(only) != len(set(only))):
        raise ValueError('Unknown or duplicated direction in batch selection')
    for job in plan['jobs']:
        if only and job['id'] not in only:
            continue
        folder, receipt = approved_direction(project, job)
        outcome = outcomes[job['id']]
        if (outcome['decision'] != 'accept_for_split' or outcome['original'] != file_record(folder/'qwen.png')
                or outcome['original']['sha256'] != receipt['output_sha256']):
            raise ValueError('Direction input did not clear the visual gate: ' + job['id'])
        yield job, folder/'qwen.png', outcome


def split_grid(project, gate_path, only=None):
    project, plan = load_run(project)
    freeze = verify_frozen_docs()
    if plan['grid'] != 25 or plan['scope'] != 'head_turn_grid_only':
        raise ValueError('Expected the current 25-direction plan')
    jobs = list(approved_frames(project, plan, gate_path, only))
    if len(jobs) != (len(only) if only else 25):
        raise ValueError('Expected all 25 reviewed original directions')
    out = project/'raw/splited/config/head_turn_grid'
    out.mkdir(parents=True, exist_ok=True)
    worker = ROOT/'tools/split_single_front_native.py'
    gate_record = file_record(gate_path)
    selected = [j['id'] for j,_,_ in jobs]
    receipt_path = out/('batch_'+gate_record['sha256'][:12]+'.json' if only else 'batch_receipt.json')
    receipt = {'schema': 'native-head-turn-grid-split/1', 'status': 'running', 'frozen_snapshot': freeze,
               'direction_gate': gate_record, 'tool': file_record(worker), 'selected': selected, 'poses': []}
    if receipt_path.exists():
        previous = read(receipt_path)
        for field in ('frozen_snapshot', 'direction_gate', 'tool'):
            if previous[field] != receipt[field]:
                raise ValueError('An earlier split batch uses different inputs: ' + field)
        if previous.get('selected', selected) != selected:
            raise ValueError('Resume the same direction selection for this review')
    weight_lock = ROOT/'.local/see-through-download-status.json'
    if read(weight_lock)['status'] != 'verified':
        raise ValueError('Native SeeThrough weights have not been verified')
    receipt['weights_verification'] = file_record(weight_lock)
    write(receipt_path, receipt)
    for job, image, review in jobs:
        if verify_frozen_docs() != freeze:
            raise ValueError('Frozen requirements changed during the split batch')
        attempt = f'a{job["attempt"]:02d}'
        name = job['id']+'_'+attempt
        target = direction_dir(project, job, 'splited')
        spec_path = out/(name+'_spec.json')
        review_path = out/(name+'_direction_gate.json')
        case_review = {'pass_for_split': True, 'observation': review,
                       'source_direction_gate': gate_record, 'user_acceptance': False}
        if review_path.exists():
            previous_review = read(review_path)
            if previous_review['observation']['original'] != review['original']:
                raise ValueError('Saved per-frame review refers to a different source: ' + name)
        if not review_path.exists():
            write(review_path, case_review)
        spec = {'input': str(image), 'input_sha256': sha(image), 'output': str(target),
                'review': str(review_path), 'frozen_snapshot': freeze, 'resolution': plan['st_resolution'],
                'steps': plan['st_steps'], 'seed': plan['seed'], 'head_crop_xyxy': review['head_crop_xyxy']}
        if spec_path.exists() and read(spec_path) != spec:
            raise ValueError('Saved native split specification changed: ' + name)
        if not spec_path.exists():
            write(spec_path, spec)
        result_path = target/'execution-receipt.json'
        if not target.exists():
            log = out/(name+'.log')
            print('SeeThrough: '+name, flush=True)
            with log.open('x', encoding='utf-8') as stream:
                subprocess.run([sys.executable, '-B', str(worker), '--spec', str(spec_path)], cwd=ROOT,
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
        result = read(result_path)
        if (result['status'] != 'completed' or result['input_sha256'] != spec['input_sha256']
                or result['frozen_snapshot'] != freeze or result['spec_sha256'] != sha(spec_path)
                or result['source_commit'] != 'df019de5129d6c4b406587a14c3501669441a783'):
            raise ValueError('Inspect the incomplete or changed split before retrying: ' + name)
        for group in result['groups']:
            for part in group['parts']:
                if sha(part['native_path']) != part['native_sha256']:
                    raise ValueError('Native part differs from its generation receipt: ' + name)
        depths = sorted((target/'qwen').glob('*_depth.png'))
        if not depths:
            raise ValueError('Native depth outputs are missing: ' + name)
        receipt['poses'].append({'id': job['id'], 'attempt': job['attempt'], 'yaw': job['yaw'], 'pitch': job['pitch'],
                                 'input': file_record(image), 'split': file_record(result_path),
                                 'depth': [file_record(path) for path in depths]})
        write(receipt_path, receipt)
    if verify_frozen_docs() != freeze:
        raise ValueError('Frozen requirements changed before split review')
    receipt.update(status='awaiting_visual_review', user_acceptance=False, release_to_binding=False)
    write(receipt_path, receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('review', type=Path)
    parser.add_argument('--only', nargs='+', help='Split a set of reviewed directions for the pilot binding')
    args = parser.parse_args()
    split_grid(args.project.resolve(), args.review.resolve(), args.only)
