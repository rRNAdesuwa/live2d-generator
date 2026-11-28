"""Read-only verification of the four user-owned workflow documents."""
from pathlib import Path
import argparse
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ('AGENTS.md', 'TOOL.md', 'LAYER.md', 'RIGGING.md')
LOCK_NAME = 'FROZEN_DOCS.lock.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def document_root(root):
    """A staged native service reads the unchanged originals held by its own reviewer."""
    root = Path(root).resolve()
    configured = os.environ.get("CUBISM_BINDING_STANDARDS")
    if not configured or root != ROOT or root.name != "studio":
        return root
    originals = (root.parent / "reviewer" / "standards").resolve()
    if Path(configured).resolve() != originals or sha(root / LOCK_NAME) != sha(originals / LOCK_NAME):
        raise ValueError("The staged binding service and workspace must use the same original four-document lock.")
    return originals


def verify_frozen_docs(root=ROOT):
    root = document_root(root)
    lock_path = root / LOCK_NAME
    if not lock_path.is_file():
        raise ValueError('Four-document freeze lock is missing; user must freeze the documents.')
    lock = json.loads(lock_path.read_text(encoding='utf-8-sig'))
    if lock.get('schema') != 'live2d-frozen-docs/1':
        raise ValueError('Unknown four-document freeze schema.')
    records = lock.get('files', [])
    if len(records) != len(DOCUMENTS) or {r.get('file') for r in records} != set(DOCUMENTS):
        raise ValueError('Freeze lock must contain exactly AGENTS.md, TOOL.md, LAYER.md and RIGGING.md.')
    indexed = {r['file']: r for r in records}
    errors = []
    verified = []
    for name in DOCUMENTS:
        path = root / name
        if not path.is_file():
            errors.append(name + ': missing')
            continue
        data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != indexed[name].get('sha256') or len(data) != indexed[name].get('bytes'):
            errors.append(name + ': changed since freeze')
        verified.append({'file': name, 'sha256': actual, 'bytes': len(data)})
    if errors:
        raise ValueError('; '.join(errors) + '. Stop dependent work; user must manually re-freeze. Do not rewrite documents or lock.')
    # Independent of timestamp/owner/JSON whitespace: re-freezing unchanged text
    # does not invalidate an otherwise identical in-progress plan.
    canonical = '\n'.join(r['file'] + ':' + r['sha256'] for r in verified)
    return {'schema': lock['schema'], 'files': verified,
            'bundle_sha256': hashlib.sha256(canonical.encode('utf-8')).hexdigest()}


def generation_policy(root=ROOT):
    snapshot = verify_frozen_docs(root)
    text = (document_root(root) / 'LAYER.md').read_text(encoding='utf-8-sig')

    def block(name):
        start = '<!-- ' + name + '_BEGIN -->'
        end = '<!-- ' + name + '_END -->'
        if text.count(start) != 1 or text.count(end) != 1:
            raise ValueError('LAYER.md requires exactly one ' + name + ' block.')
        content = text.split(start, 1)[1].split(end, 1)[0].strip()
        if not content:
            raise ValueError('LAYER.md has an empty ' + name + ' block.')
        return content

    raw = block('MOTION_POLICY')
    if not raw.startswith('```json\n') or not raw.endswith('```'):
        raise ValueError('MOTION_POLICY must contain one fenced JSON object.')
    motion = json.loads(raw[len('```json\n'):-3].strip())
    if motion.get('schema') != 'live2d-motion-policy/1':
        raise ValueError('Unknown motion-policy schema.')
    for key in ('torso_yaw_max_deg', 'torso_pitch_max_deg', 'torso_roll_max_deg',
                'limb_extra_out_of_plane_max_deg', 'limb_total_out_of_plane_max_deg',
                'arm_in_plane_max_deg', 'leg_in_plane_max_deg'):
        value = motion.get(key)
        if type(value) not in (int, float) or not 0 <= value <= 10:
            raise ValueError('Invalid conservative motion bound: ' + key)
    expression_raw = block('GENERATION_EXPRESSIONS')
    if not expression_raw.startswith('```json\n') or not expression_raw.endswith('```'):
        raise ValueError('GENERATION_EXPRESSIONS must contain fenced JSON.')
    expressions = json.loads(expression_raw[len('```json\n'):-3].strip())
    if not isinstance(expressions, dict) or not expressions or not all(
            isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in expressions.items()):
        raise ValueError('Expression prompts must be a nonempty ID-to-text object.')
    for grid in (9, 25):
        for axis in ('yaw', 'pitch'):
            values = motion.get(f'head_{axis}_grid_{grid}')
            size = 3 if grid == 9 else 5
            if not isinstance(values, list) or len(values) != size or not all(
                    type(v) in (int, float) and -90 <= v <= 90 for v in values) or values != sorted(set(values)) or 0 not in values:
                raise ValueError('Invalid ordered head grid: ' + axis + '/' + str(grid))
    return {'freeze': snapshot, 'common': block('GENERATION_COMMON'),
            'base': block('GENERATION_BASE'), 'direction': block('GENERATION_DIRECTION'),
            'expressions': expressions, 'motion': motion}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    try:
        print(json.dumps({'status': 'frozen', **verify_frozen_docs(args.root)}, ensure_ascii=False, indent=2))
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.exit(1, 'STOP: ' + str(exc) + '\n')
