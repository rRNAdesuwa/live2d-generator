"""Project-scoped access to retained 25-direction generation attempts."""
from psd_workflow import job_dir, read, sha, under


def direction_dir(project, job, stage='generated'):
    ident, attempt = job['id'], job['attempt']
    if stage not in ('generated', 'splited'):
        raise ValueError('Unknown direction stage')
    # Reuse the standard identifier and path validation. This branch keeps a
    # monotonically increasing attempt number so visual rework can continue.
    job_dir(project, {**job, 'attempt': 1})
    if type(attempt) is not int or attempt < 1:
        raise ValueError('Attempt must be a positive integer')
    return under(project/'raw'/stage/ident/f'a{attempt:02d}', project)


def completed_direction(project, job):
    folder = direction_dir(project, job)
    receipt = read(folder/'qwen.json')
    if receipt['status'] != 'completed' or sha(folder/'qwen.png') != receipt['output_sha256']:
        raise ValueError('Direction output is incomplete or changed: ' + job['id'])
    return folder, receipt


def approved_direction(project, job):
    folder, receipt = completed_direction(project, job)
    decision = read(project/'processed/config/review.json').get(job['id'], {})
    if decision.get('status') != 'accept' or decision.get('sha256') != receipt['output_sha256'] or not decision.get('notes'):
        raise ValueError('Direction visual review is missing, failed or stale: ' + job['id'])
    return folder, receipt
