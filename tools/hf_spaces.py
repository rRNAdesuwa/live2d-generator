"""Transport for the two optional private Hugging Face Docker Spaces."""
import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import uuid
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

ST_COMMIT = 'df019de5129d6c4b406587a14c3501669441a783'
ST_REVISIONS = {
    'dreMaz/AnimeMangaInpainting': 'ff1a30bac3d13d942ebac7532ccecfba784207a3',
    'layerdifforg/seethroughv0.0.2_layerdiff3d': '4477e6ce529bc6a141732e1a55a4932176db3b89',
    'layerdifforg/seethroughv0.0.1_marigold': '4f4ffc46050b6feb764b628859968a26e76e6b6a',
}
SPACE_SETTINGS = {'qwen': 'LIVE2D_QWEN_SPACE', 'seethrough': 'LIVE2D_SEETHROUGH_SPACE'}


def endpoint(stage):
    value = os.getenv(SPACE_SETTINGS[stage], '').strip().rstrip('/')
    if not value:
        return ''
    url = urlsplit(value)
    local = url.hostname in ('127.0.0.1', 'localhost', '::1') and url.scheme == 'http'
    hosted = (url.hostname or '').endswith('.hf.space') and url.scheme == 'https' and url.port in (None, 443)
    if not (local or hosted) or url.username or url.password or url.path or url.query or url.fragment:
        raise ValueError(f'{SPACE_SETTINGS[stage]} expects the direct https://NAME.hf.space origin')
    return value


class Space:
    def __init__(self, stage):
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util import Retry
        self.url = endpoint(stage)
        if not self.url:
            raise ValueError('Set ' + SPACE_SETTINGS[stage])
        self.session = requests.Session()
        if self.url.startswith('https://'):
            token = os.getenv('HF_TOKEN')
            if not token:
                try:
                    from huggingface_hub import get_token
                    token = get_token()
                except ImportError:
                    pass
            if token:
                self.session.headers['Authorization'] = 'Bearer ' + token
        retry = Retry(total=4, backoff_factor=1, allowed_methods={'GET', 'HEAD'},
                      status_forcelist=(429, 502, 503, 504), raise_on_status=False)
        for scheme in ('https://', 'http://'):
            self.session.mount(scheme, HTTPAdapter(max_retries=retry))

    def call(self, method, path, **kwargs):
        response = self.session.request(method, self.url + path, timeout=(15, 120),
                                        allow_redirects=False, **kwargs)
        if response.is_redirect or not response.ok:
            response.close()
            raise RuntimeError(f'{method} {path}: HTTP {response.status_code} from {self.url}. '
                               'Check Space status, direct URL and private Space access.')
        return response

    def json(self, method, path, **kwargs):
        with self.call(method, path, **kwargs) as response:
            return response.json()

    def download(self, path, dest, limit, params=None):
        with self.call('GET', path, stream=True, params=params) as response, dest.open('wb') as target:
            count = 0
            for chunk in response.iter_content(1024 * 1024):
                count += len(chunk)
                if count > limit:
                    raise ValueError('Remote artifact exceeds its allowed size')
                target.write(chunk)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, record):
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        json.dump(record, stream, ensure_ascii=False, indent=2)
    try:
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def lock(path):
    from filelock import FileLock
    return FileLock(str(path))


def remote_qwen(space, folder, graph, graph_hash, source, models, *, extra_inputs=None, provenance=None, canvas=None):
    from PIL import Image
    rec_path = folder / 'qwen.json'
    source_hash = digest(source)
    # Both the resume marker and the Comfy ID exist locally before the submission.
    with lock(folder / '.qwen-hf.lock'):
        if rec_path.exists():
            rec = json.loads(rec_path.read_text(encoding='utf-8-sig'))
            if rec['graph_sha256'] != graph_hash or rec['reference_sha256'] != source_hash:
                raise ValueError('Different Qwen input or graph in this attempt')
            if rec['status'] == 'completed':
                if digest(folder/'qwen.png') != rec['output_sha256']:
                    raise ValueError('Completed Qwen image has changed')
                if canvas:
                    with Image.open(folder/'qwen.png') as im:
                        if list(im.size) != canvas:
                            raise ValueError('Wrong actual Qwen canvas')
                return
            if rec.get('space_url') != space.url or not rec.get('prompt_id'):
                raise ValueError('Resume Qwen with the original backend and attempt')
            if rec['status'] == 'failed':
                raise ValueError('Comfy marked this request failed; inspect history.json')
        else:
            stats = space.json('GET', '/system_stats')
            devices = [d['name'] for d in stats['devices'] if d.get('type') == 'cuda']
            if not devices:
                raise ValueError('Qwen Space has no CUDA device')
            inputs = {graph['5']['inputs']['image']: source, **(extra_inputs or {})}
            for name, image_path in inputs.items():
                with image_path.open('rb') as stream:
                    upload = space.json('POST', '/upload/image', files={'image': (name, stream, 'image/png')},
                                        data={'type': 'input', 'overwrite': 'true'})
                if (upload.get('name'), upload.get('subfolder', ''), upload.get('type')) != (name, '', 'input'):
                    raise ValueError('Comfy stored the reference under an unexpected name')
            rec = {**(provenance or {}), 'backend': 'hf-comfy', 'space_url': space.url, 'prompt_id': str(uuid.uuid4()),
                   'status': 'submission_unknown', 'reference_sha256': source_hash, 'graph_sha256': graph_hash,
                   'remote_runtime': {k: stats['system'].get(k) for k in ('comfyui_version','pytorch_version')},
                   'remote_devices': devices,
                   'models': models, 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
            save(folder/'workflow.json', graph)
            save(rec_path, rec)
            accepted = space.json('POST', '/prompt', json={'prompt': graph, 'prompt_id': rec['prompt_id']})
            if accepted.get('prompt_id') != rec['prompt_id']:
                raise ValueError('Comfy did not acknowledge the saved prompt ID')
            rec['status'] = 'submitted'
            save(rec_path, rec)
        job = rec['prompt_id']
        print(f'Qwen {space.url} prompt_id={job}', flush=True)
        while True:
            entry = space.json('GET', '/history/' + job).get(job)
            status = (entry or {}).get('status', {})
            if status.get('status_str') == 'error':
                save(folder/'history.json', entry)
                rec['status'] = 'failed'
                save(rec_path, rec)
                raise RuntimeError('Remote Comfy inference failed; see history.json')
            if status.get('completed'):
                break
            if not entry:
                queue = space.json('GET', '/queue')
                queued = any(len(row) > 1 and row[1] == job for key in ('queue_running', 'queue_pending')
                             for row in queue.get(key, []))
                if not queued:
                    # Job may have moved to history between the two reads.
                    if space.json('GET', '/history/' + job).get(job):
                        continue
                    raise RuntimeError(f'Comfy no longer has {job} in queue/history. Resume this attempt '
                                       'after checking the Space; a new attempt explicitly requests fresh inference.')
            time.sleep(3)
        images = entry.get('outputs', {}).get('9', {}).get('images', [])
        if len(images) != 1 or images[0].get('type') != 'output':
            raise ValueError('Expected one Comfy SaveImage output')
        image = images[0]
        if entry.get('prompt') and entry['prompt'][2] != graph:
            raise ValueError('Remote Comfy history points to a different workflow')
        target = folder/'qwen.png'
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            fetched = Path(tmp)/'qwen.png'
            space.download('/view', fetched, 128*1024**2,
                           {k: image[k] for k in ('type', 'filename', 'subfolder')})
            with Image.open(fetched) as im:
                if im.format != 'PNG':
                    raise ValueError('Expected a PNG from Comfy')
                if canvas and list(im.size) != canvas:
                    raise ValueError('Wrong actual Qwen canvas')
                im.verify()
            sha = digest(fetched)
            if target.exists() and digest(target) != sha:
                raise ValueError('A different image already exists in this attempt')
            os.replace(fetched, target)
        save(folder/'history.json', entry)
        rec.update(status='completed', output_sha256=sha, actual_output=image)
        save(rec_path, rec)


def unpack_split(archive, dest):
    # Only the native output tree is admitted. Never interpret caller-supplied paths.
    files = set()
    total = 0
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            name = info.filename
            if (len(files) >= 512 or name.lower() in files or
                    not (name in ('execution-receipt.json', 'inference.log') or
                         re.fullmatch(r'qwen/(?:optimized/)?[a-zA-Z0-9_ -]+\.(?:png|json)', name))):
                raise ValueError('Unexpected split archive member: ' + name)
            files.add(name.lower())
            total += info.file_size
            if total > 1024**3:
                raise ValueError('Split archive uncompressed size exceeds 1 GiB')
            target = dest/name
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open('xb') as out:
                shutil.copyfileobj(src, out)
    if not {'execution-receipt.json', 'qwen/info.json'} <= files or not any(
            name.startswith('qwen/') and name.count('/') == 1 and name.endswith('_depth.png') for name in files):
        raise ValueError('Split archive lacks the native receipt, layer metadata or depth maps')


def remote_split(space, src, dest, plan, snapshot, validate, raw_tags):
    from PIL import Image
    from frozen_docs import verify_frozen_docs
    source_hash = digest(src)
    settings = dict(resolution=plan['st_resolution'], steps=plan['st_steps'], seed=plan['seed'])
    identity = f"{source_hash}:{settings['resolution']}:{settings['steps']}:{settings['seed']}:{ST_COMMIT}"
    job = hashlib.sha256(identity.encode()).hexdigest()
    dest.parent.mkdir(parents=True, exist_ok=True)
    marker = dest.parent/('.' + dest.name + '.hf-job.json')
    with lock(dest.parent/('.' + dest.name + '.hf.lock')):
        if (dest/'execution-receipt.json').is_file():
            validate(plan, json.loads((dest/'execution-receipt.json').read_text(encoding='utf-8-sig')), source_hash)
            return
        if dest.exists() and any(dest.iterdir()):
            raise ValueError('SeeThrough attempt already contains unverified output')
        identity_record = {'job_id': job, 'space_url': space.url, 'input_sha256': source_hash, **settings}
        if marker.exists() and json.loads(marker.read_text(encoding='utf-8')) != identity_record:
            raise ValueError('Resume the same SeeThrough Space, input and settings')
        save(marker, identity_record)
        path = '/jobs/' + job
        with src.open('rb') as stream:
            state = space.json('PUT', path, params=settings, data=stream, headers={'Content-Type': 'image/png'})
        print(f'SeeThrough {space.url} job={job}', flush=True)
        while state.get('status') in ('queued', 'running'):
            time.sleep(3)
            state = space.json('GET', path)
        if state.get('status') != 'completed':
            raise RuntimeError('Remote SeeThrough: ' + str(state.get('error') or state))
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            scratch = Path(tmp)
            archive = scratch/'native.zip'
            space.download(path+'/result', archive, 768*1024**2)
            if digest(archive) != state.get('sha256'):
                raise ValueError('Downloaded native archive hash mismatch')
            output = scratch/'output'
            unpack_split(archive, output)
            rec_path = output/'execution-receipt.json'
            rec = json.loads(rec_path.read_text(encoding='utf-8'))
            validate(plan, rec, source_hash)
            if rec.get('job_id') != job or rec.get('weight_revisions') != ST_REVISIONS:
                raise ValueError('SeeThrough job or model revisions differ')
            raw = output/'qwen'
            colors = [raw/(tag + '.png') for tag in sorted(raw_tags) if (raw/(tag + '.png')).is_file()]
            if not colors:
                raise ValueError('SeeThrough returned no native semantic layers')
            for color in colors:
                depth = color.with_name(color.stem+'_depth.png')
                with Image.open(color) as rgba, Image.open(depth) as dep:
                    if (rgba.format != 'PNG' or rgba.mode != 'RGBA' or dep.format != 'PNG' or dep.mode != 'L'
                            or rgba.size != dep.size or rgba.size != (settings['resolution'],)*2):
                        raise ValueError('Invalid raw layer/depth pair: ' + color.name)
                    rgba.verify()
                    dep.verify()
            if verify_frozen_docs() != snapshot:
                raise ValueError('Document freeze changed during remote inference')
            rec.update(backend='hf-seethrough', space_url=space.url, archive_sha256=state['sha256'],
                       frozen_docs=snapshot, frozen_docs_unchanged=True)
            save(rec_path, rec)
            if dest.exists():
                dest.rmdir()  # Only an empty destination is replaceable.
            output.rename(dest)


def check(stage):
    space = Space(stage)
    if stage == 'qwen':
        stats = space.json('GET', '/system_stats')
        from psd_workflow import MODELS
        for node, pin, name in [('UNETLoader','unet_name',MODELS['unet']),
                                ('CLIPLoader','clip_name',MODELS['clip']), ('VAELoader','vae_name',MODELS['vae'])]:
            field = space.json('GET', '/object_info/' + node)[node]['input']['required'][pin]
            choices = field[0] if isinstance(field[0], list) else field[1]['options']
            if name not in choices:
                raise ValueError('Missing remote Qwen weight: ' + name)
        for node in ('TextEncodeQwenImage21', 'QwenImage21Cache'):
            if node not in space.json('GET', '/object_info/'+node):
                raise ValueError('Missing remote Comfy node: ' + node)
        devices = [d['name'] for d in stats['devices'] if d.get('type') == 'cuda']
        if not devices:
            raise ValueError('Qwen Space has no CUDA device')
    else:
        info = space.json('GET', '/health')
        if info.get('source_commit') != ST_COMMIT or info.get('weight_revisions') != ST_REVISIONS or not info.get('cuda'):
            raise ValueError('SeeThrough Space GPU or model identity mismatch')
        devices = [info['device']]
    print(json.dumps({'stage':stage, 'url':space.url, 'devices':devices}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=(*SPACE_SETTINGS, 'both'))
    args = parser.parse_args()
    for stage in (SPACE_SETTINGS if args.stage == 'both' else [args.stage]):
        check(stage)
