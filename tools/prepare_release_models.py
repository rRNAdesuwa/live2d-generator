"""Verify the selected model against its release lock. --download fetches missing or changed files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LOCKS = {'qwen': 'qwen21.json', 'seethrough': 'seethrough.json', 'vision': 'vision.json'}


def matches(path, record):
    if not path.is_file() or path.stat().st_size != record['bytes']:
        return False
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == record['sha256']


def save_status(path, status, **details):
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        json.dump({'status': status, **details}, stream, ensure_ascii=False, indent=2)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def verify_groups(groups, download):
    checked = {}
    for group in groups:
        directory = (ROOT/group.get('directory', 'models')).resolve()
        if not directory.is_relative_to(ROOT):
            raise ValueError('Model directory is outside the project')
        for record in group['files']:
            path = (ROOT/record['path']).resolve()
            remote_name = path.relative_to(directory).as_posix()
            print(record['path'], flush=True)
            if not matches(path, record):
                if not download:
                    raise ValueError('Missing or changed model file: ' + record['path'])
                from huggingface_hub import hf_hub_download
                hf_hub_download(group['repository'], remote_name, revision=group['revision'],
                                local_dir=directory, force_download=path.exists())
                if not matches(path, record):
                    raise ValueError('Size or SHA-256 mismatch after download: ' + record['path'])
            checked[record['path']] = {'bytes': record['bytes'], 'sha256': record['sha256'], 'status': 'verified'}
    return checked


def prepare(stage, download):
    from filelock import FileLock
    lock_path = ROOT/'config/model-locks'/LOCKS[stage]
    lock = json.loads(lock_path.read_text(encoding='utf-8-sig'))
    groups = lock['groups'] if 'groups' in lock else [lock]
    local = ROOT/'.local'
    local.mkdir(exist_ok=True)
    receipt = local/'see-through-download-status.json' if stage == 'seethrough' else None
    with FileLock(local/(stage+'-model-install.lock')):
        if receipt:
            save_status(receipt, 'verifying')
        try:
            checked = verify_groups(groups, download)
        except (Exception, KeyboardInterrupt):
            if receipt:
                save_status(receipt, 'incomplete')
            raise
        if receipt:
            save_status(receipt, 'verified', files=checked,
                        model_lock_sha256=hashlib.sha256(lock_path.read_bytes()).hexdigest())
        print(f'{stage}: verified {len(checked)} files, {sum(f["bytes"] for f in checked.values())} bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=LOCKS)
    parser.add_argument('--download', action='store_true', help='Download locked files from Hugging Face')
    args = parser.parse_args()
    prepare(args.stage, args.download)
