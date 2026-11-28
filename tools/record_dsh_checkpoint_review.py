"""Record independent ImageGen plus original-frame findings for one exact DSH submission."""
import argparse
from pathlib import Path
import shutil

from frozen_docs import verify_frozen_docs
from psd_workflow import read, sha, write


def artifact(path):
    return {'path': str(path.resolve()), 'sha256': sha(path)}


def record(request_file, observations_file, annotation):
    request = read(request_file)
    folder = Path(request['decision']).parent
    if (folder/'decision.json').exists() or (folder/'review.json').exists():
        raise FileExistsError('Preserve the previous decision; submit a new version')
    freeze = verify_frozen_docs()
    if freeze != request['frozen_snapshot']:
        raise ValueError('The submitted frozen snapshot changed')
    source = Path(request['source'])
    if sha(source) != request['source_sha256']:
        raise ValueError('The submitted artifact changed')
    observations = read(observations_file)
    checks = observations['checks']
    if not checks or any(row.get('status') not in ('pass','fail','uncertain') or
                         not row.get('part') or not row.get('original_observation') for row in checks):
        raise ValueError('Actual original-frame checks are required')
    states = {row['status'] for row in checks}
    status = 'failed' if 'fail' in states else 'pending' if 'uncertain' in states else 'passed'
    inputs = []
    for index, item in enumerate(request['images']):
        path = Path(item['path'])
        if sha(path) != item['sha256']:
            raise ValueError('A submitted original frame changed')
        copied = folder/('imagegen_input_'+str(index)+path.suffix)
        shutil.copyfile(path, copied)
        inputs.append(artifact(copied))
    copied = folder/'imagegen_annotation.png'
    shutil.copyfile(annotation, copied)
    prompt = folder/'imagegen_prompt.txt'
    if not prompt.is_file() or not observations.get('marked_findings'):
        raise ValueError('Record the actual prompt and disposition of ImageGen markings')
    audit = {'schema': 'dsh-original-frame-review/1', 'model_sha256': sha(source),
             'source': artifact(source), 'frames': request['images'], 'checks': checks,
             'marked_findings': observations['marked_findings'], 'raw_frame_reviewed': True}
    write(folder/'audit.json', audit)
    report = {'schema': 'dsh-independent-checkpoint-review/1', 'stage': request['stage'],
              'status': status, 'model_sha256': sha(source), 'source': artifact(source),
              'frozen_snapshot': freeze, 'request': artifact(request_file),
              'audit': artifact(folder/'audit.json'),
              'imagegen': {'tool': 'image_gen.imagegen', 'model_version': None,
                           'returned_file_id': annotation.stem, 'returned_path': str(annotation),
                           'input': inputs[0], 'inputs': inputs, 'output': artifact(copied),
                           'prompt': artifact(prompt)},
              'raw_frame_reviewed': True, 'observations': observations, 'user_acceptance': False}
    write(folder/'review.json', report)
    project = next(parent for parent in source.parents if (parent/'raw/config/plan.json').is_file())
    candidates = observations.get('candidates', [])
    if candidates:
        plan = read(project/'raw/config/plan.json')
        jobs = {job['id']: job for job in plan['jobs']}
        index_path = project/'processed/config/review.json'
        index = read(index_path)
        for candidate in candidates:
            job = jobs[candidate['id']]
            path = project/'raw/generated'/job['id']/('a'+str(job['attempt']).zfill(2))/'qwen.png'
            if job['attempt'] != candidate['attempt'] or sha(path) != candidate['sha256']:
                raise ValueError('The generation candidate changed')
            verdict = candidate['status']
            if verdict not in ('accept','reject','pending'):
                raise ValueError('Invalid generation verdict')
            if status != 'passed' and verdict == 'accept' and candidate.get('checks') is None:
                raise ValueError('A partially passing batch needs per-candidate evidence')
            index[job['id']] = {'status': verdict, 'attempt': job['attempt'], 'sha256': sha(path),
                                'notes': candidate['notes'], 'receipt': artifact(folder/'review.json')}
        write(index_path, index)
    decision = {'stage': request['stage'], 'status': status, 'model_sha256': sha(source),
                'review_file': str((folder/'review.json').relative_to(project)),
                'review': artifact(folder/'review.json'), 'feedback': observations['feedback'],
                'user_acceptance': False}
    write(folder/'decision.json', decision)
    print(status+': '+observations['feedback'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request', type=Path)
    parser.add_argument('observations', type=Path)
    parser.add_argument('annotation', type=Path)
    args = parser.parse_args()
    record(args.request.resolve(), args.observations.resolve(), args.annotation.resolve())
