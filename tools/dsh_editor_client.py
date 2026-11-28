"""Project-scoped client for the existing CLI-only Cubism trial transport.

No character-specific geometry, prompts, parameter choices or verdicts live here.
"""
from pathlib import Path
import hashlib
import json
import time
import urllib.error
import urllib.request
import uuid


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def store(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    tmp.replace(path)


def runtime_root():
    folder = Path(__file__).resolve().parent
    for candidate in (folder.parent, folder.parent.parent.parent):
        if (candidate/'FROZEN_DOCS.lock.json').is_file() and (candidate/'tools/frozen_docs.py').is_file():
            return candidate
    raise ValueError('A frozen task root is required')


def project_for(source):
    root = runtime_root()
    source = Path(source).resolve()
    relative = source.relative_to(root/'workspace')
    project = root/'workspace'/relative.parts[0]
    if not (project/'raw/config/plan.json').is_file():
        raise ValueError('Expected an initialized project')
    return root, project, source


def call(body):
    config = read(runtime_root()/'config/test_runtime.json')
    request = urllib.request.Request(config['editor_api'], data=json.dumps(body).encode('utf-8'),
                                     headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read(5000).decode("utf8", errors="replace")
        try:
            detail=json.loads(detail).get("error", detail)
        except ValueError:
            pass
        raise RuntimeError(f"Cubism {error.code} on {body.get('action',body.get('op'))}: {detail}") from error
    if not result.get('ok'):
        raise RuntimeError(result.get('error', 'Editor operation failed'))
    return result['result']


def open_model(source):
    _, _, source = project_for(source)
    if source.suffix != '.cmo3' or not source.is_file():
        raise ValueError('Expected a saved CMO3 in this test')
    state = call({'op': 'status'})
    if Path((state.get('current') or {}).get('file') or '.').resolve() != source:
        call({'op': 'open', 'file': str(source)})
    for _ in range(100):
        state = call({'op': 'status'})
        if Path((state.get('current') or {}).get('file') or '.').resolve() == source:
            return state
        time.sleep(.3)
    raise TimeoutError('The requested saved model is not the current Editor document')


def native(source, action, phase, options=None):
    root, project, source = project_for(source)
    options = dict(options or {})
    freeze = read(project/'rigging/config/standards.json')
    if action not in ('native_body', 'native_autoface'):
        raise ValueError('Only documented native generators are supported')
    spec = {**options, 'phase': phase, 'source': str(source), 'source_sha256': sha(source),
            'frozen_snapshot': freeze}
    if action == 'native_autoface' and phase in ('cardinals', 'corners'):
        spec['schema'] = 'cubism-native-face-phase/1'
        spec['creation_receipt_sha256'] = sha(source.parent/'native_create_receipt.json')
        if phase == 'corners':
            review = (project/options['cardinal_review_file']).resolve()
            if not review.is_relative_to(project/'rigging/config'):
                raise ValueError('Cardinal review must belong to the current project config')
            spec['cardinal_review'] = {'path': str(review), 'sha256': sha(review)}
    path = project/'rigging/config/native_calls'/(uuid.uuid4().hex+'.json')
    store(path, spec)
    open_model(source)
    return call({'op': 'extension', 'action': action, 'phase': phase, 'spec': str(path)})


def checkpoint(stage, source, images, **details):
    root, project, source = project_for(source)
    if not source.is_file() or not images:
        raise ValueError('Submit current artifacts and actual original frames')
    if stage in ('hair_body','final') and read(project/'raw/config/plan.json').get('rigging_handoff_schema'):
        import sys
        sys.path.insert(0,str(root/'tools'))
        from native_rig_attachments import checked_audit
        runtime = None
        if stage=='final':
            if not details.get('runtime'):
                raise ValueError('Pass the delivered model3.json as runtime on the final checkpoint')
            runtime = (project/details['runtime']).resolve()
            if not runtime.is_relative_to(project):
                raise ValueError('The delivered runtime must belong to this project')
            details['runtime'] = str(runtime)
        details['attachments'] = checked_audit(project,source,'final' if stage=='final' else 'hair',runtime)
    frames = []
    for path in images:
        path = Path(path).resolve()
        if not path.is_relative_to(project) or not path.is_file():
            raise ValueError('Review frames must be real files of this project')
        frames.append({'path': str(path), 'sha256': sha(path)})
    token = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())+'_'+uuid.uuid4().hex[:10]
    folder = project/'rigging/config/checkpoints'/token
    request = {'schema': 'dsh-fullflow-checkpoint/1', 'stage': stage,
               'source': str(source), 'source_sha256': sha(source), 'images': frames,
               'details': details, 'status': 'waiting', 'decision': str(folder/'decision.json'),
               'frozen_snapshot': read(project/'rigging/config/standards.json')}
    store(folder/'request.json', request)
    store(root/'review_queue'/(token+'.json'), request)
    return {'status': 'waiting', 'decision': str(folder/'decision.json'), 'request': str(folder/'request.json')}


def operation(project, payload):
    """Write one uniquely named operation; inspect the matching result before dependencies."""
    project = Path(project).resolve()
    if project.parent != runtime_root()/'workspace':
        raise ValueError('Expected a direct test project')
    token = 'op_'+time.strftime('%Y%m%dT%H%M%S', time.gmtime())+'_'+uuid.uuid4().hex[:10]
    path = project/'operations'/(token+'.json')
    store(path, payload)
    return str(path.with_suffix('.result.json'))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request', type=Path, help='JSON with command and arguments')
    args = read(parser.parse_args().request)
    command = args.pop('command')
    if command not in ('call', 'open_model', 'native', 'checkpoint', 'operation'):
        raise ValueError('Unsupported documented client function')
    print(json.dumps(globals()[command](**args), ensure_ascii=False, indent=2))
