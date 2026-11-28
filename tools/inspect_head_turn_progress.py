"""Report source generation progress by saved attempt and actual Comfy prompt ID."""
import argparse
import json
from pathlib import Path

from head_turn_attempts import direction_dir
from psd_workflow import load_run, read, request, sha


def status(project):
    project, plan = load_run(project)
    current = {'completed': [], 'submitted': [], 'missing': [], 'other': []}
    first = []
    for job in plan['jobs']:
        folder = direction_dir(project, job)
        receipt_path = folder/'qwen.json'
        if not receipt_path.is_file():
            current['missing'].append(job['id'])
        else:
            receipt = read(receipt_path)
            state = receipt['status']
            if state == 'completed' and sha(folder/'qwen.png') == receipt['output_sha256']:
                current['completed'].append(job['id'])
            elif state == 'submitted':
                current['submitted'].append({'id': job['id'], 'prompt_id': receipt['prompt_id']})
            else:
                current['other'].append({'id': job['id'], 'status': state})
        initial = direction_dir(project, {**job, 'attempt': 1 if job['kind'] == 'pose' else job['attempt']})
        if (initial/'qwen.json').is_file():
            receipt = read(initial/'qwen.json')
            if receipt['status'] == 'completed' and sha(initial/'qwen.png') == receipt['output_sha256']:
                first.append(job['id'])
    queue = request('/queue')
    return {'project': str(project), 'expected': len(plan['jobs']), 'first_attempt_complete': len(first),
            'current_attempt_complete': len(current['completed']), 'state': current,
            'active_prompt_ids': [row[1] for row in queue.get('queue_running', [])],
            'queued_prompt_ids': [row[1] for row in queue.get('queue_pending', [])]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    print(json.dumps(status(parser.parse_args().project.resolve()), indent=2))
