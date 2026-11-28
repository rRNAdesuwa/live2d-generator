"""User-operated document freezing. Default is read-only verification.

Agents may use --file/--all only for an explicit current user freeze request.
Document bytes, permissions and other document lock entries are never repaired.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse
import hashlib
import json
import os
import shutil
import uuid

from frozen_docs import DOCUMENTS, LOCK_NAME, ROOT, verify_frozen_docs


def freeze(selected, root=ROOT):
    root = Path(root).resolve()
    lock_path = root/LOCK_NAME
    before_lock = lock_path.read_bytes()
    lock = json.loads(before_lock.decode('utf-8-sig'))
    entries = lock.get('files', [])
    if lock.get('schema') != 'live2d-frozen-docs/1' or len(entries) != len(DOCUMENTS) or {r.get('file') for r in entries} != set(DOCUMENTS):
        raise ValueError('Invalid four-document lock; refusing to replace it.')
    indexed = {r['file']: r for r in entries}
    selected = set(selected)
    if not selected or not selected <= set(DOCUMENTS):
        raise ValueError('Select only the four documented workflow files.')
    saved = {name: (root/name).read_bytes() for name in DOCUMENTS}
    for name, data in saved.items():
        digest = hashlib.sha256(data).hexdigest()
        if name not in selected:
            if indexed[name].get('sha256') != digest or indexed[name].get('bytes') != len(data):
                raise ValueError(name + ' also changed. It was not selected; no lock entries were changed.')
        else:
            indexed[name].update(sha256=digest, bytes=len(data))
    if lock_path.read_bytes() != before_lock or any((root/name).read_bytes() != data for name, data in saved.items()):
        raise ValueError('Files changed while freezing. Save your edits and retry.')
    stamp = datetime.now(timezone(timedelta(hours=9)))
    backup_dir = root/'.local/backups'
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = backup_dir/('FROZEN_DOCS.lock.user-'+stamp.strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex+'.json')
    shutil.copy2(lock_path, backup)
    lock['locked_at'] = stamp.isoformat(timespec='seconds')
    temporary = lock_path.with_name(lock_path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temporary.write_text(json.dumps(lock, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        if lock_path.read_bytes() != before_lock or any((root/name).read_bytes() != data for name, data in saved.items()):
            raise ValueError('Files changed before committing the lock; nothing was frozen.')
        os.replace(temporary, lock_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    result = verify_frozen_docs(root)
    return {'status': 'frozen', 'selected': sorted(selected), 'backup': str(backup), **result}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--file', choices=DOCUMENTS)
    selection.add_argument('--all', action='store_true', help='Explicitly freeze all four current documents.')
    args = parser.parse_args()
    try:
        result = freeze(DOCUMENTS if args.all else [args.file]) if (args.all or args.file) else {'status': 'frozen', **verify_frozen_docs()}
        print(json.dumps(result, ensure_ascii=True, indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(1, 'STOP: '+str(exc)+'\n')
