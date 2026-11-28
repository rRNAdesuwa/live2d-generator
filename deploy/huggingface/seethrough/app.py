"""Single-worker SeeThrough Space. Artifacts are scoped to image digest and settings."""
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from PIL import Image

SOURCE = Path('/opt/see-through')
WEIGHTS = Path('/opt/weights')
JOBS = Path(os.getenv('ST_JOBS_DIR', str(Path.home()/'jobs')))
COMMIT = 'df019de5129d6c4b406587a14c3501669441a783'
REVISIONS = {
    'dreMaz/AnimeMangaInpainting': 'ff1a30bac3d13d942ebac7532ccecfba784207a3',
    'layerdifforg/seethroughv0.0.2_layerdiff3d': '4477e6ce529bc6a141732e1a55a4932176db3b89',
    'layerdifforg/seethroughv0.0.1_marigold': '4f4ffc46050b6feb764b628859968a26e76e6b6a',
}
app = FastAPI(title='Live2D SeeThrough')
executor = ThreadPoolExecutor(max_workers=1)
guard = threading.Lock()
active = set()


def device():
    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


@app.get('/')
@app.get('/health')
def health():
    gpu = device()
    return {'service':'live2d-seethrough-v1', 'source_commit':COMMIT,
            'weight_revisions':REVISIONS, 'cuda':bool(gpu), 'device':gpu}


def job_dir(job_id):
    if not re.fullmatch('[a-f0-9]{64}', job_id):
        raise HTTPException(400, 'Invalid job ID')
    return JOBS/job_id


def set_state(folder, status, **fields):
    record = dict(job_id=folder.name, status=status, **fields)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=folder, delete=False) as f:
        json.dump(record, f)
    os.replace(f.name, folder/'state.json')
    return record


def read_state(folder):
    try:
        return json.loads((folder/'state.json').read_text(encoding='utf-8'))
    except FileNotFoundError:
        raise HTTPException(404, 'Job not found')


def execute(folder, source_hash, resolution, steps, seed):
    try:
        set_state(folder, 'running')
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            scratch = Path(tmp)
            out = scratch/'raw'
            out.mkdir()
            argv = [sys.executable, str(SOURCE/'inference/scripts/inference_psd.py'),
                    '--srcp', str(folder/'qwen.png'), '--save_dir', str(out),
                    '--repo_id_layerdiff', str(WEIGHTS/'layerdiff'), '--repo_id_depth', str(WEIGHTS/'depth'),
                    '--tblr_split','--group_offload','--resolution',str(resolution),
                    '--inference_steps',str(steps),'--seed',str(seed)]
            start = time.time()
            with (folder/'inference.log').open('wb') as log:
                subprocess.run(argv, cwd=SOURCE, stdout=log, stderr=subprocess.STDOUT, check=True)
            raw = out/'qwen'
            if not (raw/'info.json').is_file() or not any(raw.glob('*_depth.png')):
                raise RuntimeError('Native inference returned incomplete outputs')
            receipt = {'status':'completed', 'returncode':0, 'job_id':folder.name,
                       'input_sha256':source_hash, 'argv':argv, 'source_commit':COMMIT,
                       'weight_revisions':REVISIONS, 'elapsed_seconds':time.time()-start}
            (out/'execution-receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
            result = scratch/'result.zip'
            with zipfile.ZipFile(result, 'w', zipfile.ZIP_STORED) as archive:
                archive.write(folder/'inference.log', 'inference.log')
                for path in sorted(out.rglob('*')):
                    if path.is_file():
                        archive.write(path, path.relative_to(out).as_posix())
            with result.open('rb') as f:
                sha = hashlib.file_digest(f, 'sha256').hexdigest()
            os.replace(result, folder/'result.zip')
            set_state(folder, 'completed', sha256=sha)
    except Exception as exc:
        message = str(exc)
        log = folder/'inference.log'
        if log.is_file():
            with log.open('rb') as stream:
                stream.seek(max(0, log.stat().st_size - 2048))
                message += '\n' + stream.read().decode('utf-8', errors='replace')
        set_state(folder, 'failed', error=message)
    finally:
        with guard:
            active.discard(folder.name)


@app.put('/jobs/{job_id}')
async def submit(job_id: str, request: Request, resolution: int = Query(ge=32,le=2048),
                 steps: int = Query(ge=1,le=100), seed: int = Query(ge=0,le=2**32-1)):
    folder = job_dir(job_id)
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > 48*1024**2:
            raise HTTPException(413, 'PNG is too large')
        payload.extend(chunk)
    sha = hashlib.sha256(payload).hexdigest()
    key = hashlib.sha256(f'{sha}:{resolution}:{steps}:{seed}:{COMMIT}'.encode()).hexdigest()
    if key != job_id or resolution % 8:
        raise HTTPException(400, 'Request digest or resolution is invalid')
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format != 'PNG' or image.width*image.height > 16_777_216:
                raise ValueError('Expected a character PNG up to 16 megapixels')
            image.verify()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, 'Invalid character PNG') from exc
    with guard:
        if job_id in active or ((folder/'state.json').exists() and read_state(folder)['status']=='completed'
                                and (folder/'result.zip').exists()):
            return read_state(folder)
        if not device():
            raise HTTPException(503, 'Assign NVIDIA GPU hardware to this Space')
        folder.mkdir(parents=True, exist_ok=True)
        (folder/'qwen.png').write_bytes(payload)
        queued = set_state(folder, 'queued')
        active.add(job_id)
        executor.submit(execute, folder, sha, resolution, steps, seed)
        return queued


@app.get('/jobs/{job_id}')
def status(job_id: str):
    folder = job_dir(job_id)
    with guard:
        current = read_state(folder)
        if current['status'] in ('queued','running') and job_id not in active:
            return {'job_id':job_id, 'status':'interrupted', 'error':'Worker restarted; repeat the same PUT'}
        return current


@app.get('/jobs/{job_id}/result')
def result(job_id: str):
    folder = job_dir(job_id)
    if read_state(folder)['status'] != 'completed':
        raise HTTPException(409, 'Result is not ready')
    return FileResponse(folder/'result.zip', media_type='application/zip', filename='native.zip')
