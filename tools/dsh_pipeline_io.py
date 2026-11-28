"""Bounded file transport for the production CLIs before and after PSD creation.

Runs the existing tools with DSH-authored arguments. No arbitrary shell or Python
execution, character prompt decisions, geometry decisions, or review verdicts.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import importlib
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.request

from frozen_docs import verify_frozen_docs
from hf_spaces import endpoint
from psd_workflow import ROOT, NATIVE_FRONT, load_run, new_run, qwen_batch, split_batch, export_psds, read, write, sha


class Pipeline:
    def __init__(self, evidence):
        self.evidence = evidence.resolve()
        self.evidence.mkdir(parents=True, exist_ok=True)
        self.queue = ROOT/'operations'
        self.queue.mkdir(exist_ok=True)
        self.freeze = verify_frozen_docs(ROOT)
        self.binders = {}

    def path(self, name, root=ROOT):
        path = (ROOT/name).resolve()
        if not path.is_relative_to(root) or not path.exists():
            raise ValueError('Expected an existing file or folder inside the assigned scope')
        return path

    def project(self, name):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', name):
            raise ValueError('Expected one project name')
        project, _ = load_run(ROOT/'workspace'/name)
        return project

    def stage_file(self,job,project):
        source=self.path(job['source']);dest=(project/job['output']).resolve()
        if not dest.is_relative_to(project) or dest.relative_to(project).parts[0] not in ('rigging','processed','captures','submission'):
            raise ValueError('Stage into the current project only')
        if dest.exists():raise FileExistsError(dest)
        if source.suffix.lower() not in ('.psd','.png','.json','.svg','.cmo3','.moc3') or dest.suffix.lower()!=source.suffix.lower():
            raise ValueError('Keep an admitted artifact and its extension')
        asset=None
        if source.is_relative_to(project):pass
        elif source.is_relative_to(ROOT/'output/psd'/project.name):pass
        elif source.is_relative_to(ROOT/'assets/library'):
            allowed=read(ROOT/'config/test_runtime.json')['central_library_art_ids']
            asset=next((a for a in read(ROOT/'assets/library/INDEX.json')['assets'] if a['id']==job.get('asset_id') and a['id'] in allowed),None)
            if not asset or not source.is_relative_to((ROOT/'assets/library'/asset['path']).resolve()):
                raise ValueError('Choose one supplied unbound library asset by its indexed ID')
        else:raise ValueError('Use this project, its current PSD exports or indexed unbound library art')
        digest=sha(source)
        if digest!=job['sha256']:raise ValueError('Source SHA differs from the producer request')
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
        if sha(dest)!=digest:raise RuntimeError('Staged bytes differ')
        return {'file':str(dest),'source':str(source),'sha256':digest,'bytes':dest.stat().st_size,
                'asset':asset,'source_pixels_modified':False}

    def attach(self, project):
        standards = project/'rigging/config/standards.json'
        if standards.exists() and read(standards) != self.freeze:
            raise ValueError('A different standards snapshot already exists')
        write(standards, self.freeze)
        client = project/'toolkit/editor_client.py'
        client.parent.mkdir(exist_ok=True)
        source = ROOT/'toolkit/editor_client.py'
        if client.exists() and sha(client) != sha(source):
            raise ValueError('Keep the earlier client version')
        if not client.exists():
            shutil.copyfile(source, client)
        if project.name not in self.binders or self.binders[project.name].poll() is not None:
            folder = self.evidence/'binding_transport'/project.name
            folder.mkdir(parents=True, exist_ok=True)
            log = (folder/'server.log').open('a', encoding='utf-8')
            proc = subprocess.Popen([sys.executable, '-X', 'utf8', '-B', str(ROOT/'tools/ds_trial_io.py'),
                                     str(project), str(folder/'operations')], cwd=ROOT, stdout=log, stderr=log,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
            self.binders[project.name] = proc
            log.close()
            return {'status': 'binding_transport_started', 'pid': proc.pid}
        return {'status': 'binding_transport_running', 'pid': self.binders[project.name].pid}

    def dispatch(self, job):
        if verify_frozen_docs(ROOT) != self.freeze:
            raise ValueError('Frozen requirements changed during this run')
        op = job['op']
        if op == 'clock':
            return {'unix':time.time(),'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
        if op == 'verify_frozen':
            return {'status': 'frozen', 'snapshot': self.freeze}
        if op == 'new_project':
            source = self.path(job['input'], ROOT/'input')
            grid = job.get('grid')
            if isinstance(grid, str) and grid in ('9', '25'):
                grid = int(grid)
            project = new_run(source, grid, job['project'],
                              route=job.get('route', NATIVE_FRONT), states=job.get('states'))
            return {'project': str(project), 'plan': str(project/'raw/config/plan.json'),
                    'transport': self.attach(project)}
        if op == 'library':
            from library_assets import mouth, expression, read_index
            kind = job['command']
            if kind == 'list':
                return read_index()
            if kind == 'mouth':
                return mouth(job['kind'], int(job.get('yaw', 0)), int(job.get('pitch', 0)), job.get('state', 'wide'))
            if kind == 'expression':
                return expression(job['asset'], int(job.get('yaw', 0)), int(job.get('pitch', 0)))
            raise ValueError('Unknown library command')
        if op == 'review_sheet':
            from build_review_sheet import build
            spec = self.path(job['spec'], ROOT/'workspace')
            build(spec)
            return {'sheet': str(spec.parent/'sheet.png'), 'manifest': str(spec.parent/'sheet.json')}
        if op == 'checkpoint':
            from dsh_editor_client import checkpoint
            details = dict(job.get('details', {}))
            if job.get('runtime'):
                details['runtime'] = str(self.path(job['runtime'], ROOT/'workspace'))
            return checkpoint(job['stage'], self.path(job['source'], ROOT/'workspace'),
                              [self.path(path, ROOT/'workspace') for path in job['images']], **details)
        if op == 'image_info':
            from PIL import Image
            info=[]
            if len(job['images'])>128:raise ValueError('At most 128 image paths')
            for name in job['images']:
                path=self.path(name)
                if not any(path.is_relative_to(ROOT/folder) for folder in ('input','workspace','assets/library')):
                    raise ValueError('Use assigned images or library art')
                with Image.open(path) as image:
                    import numpy as np
                    alpha=np.array(image.convert('RGBA').getchannel('A'));ys,xs=np.nonzero(alpha)
                    points=[]
                    if len(xs):
                        picks=np.unique(np.linspace(0,len(xs)-1,min(12,len(xs)),dtype=int))
                        points=[[int(xs[i]),int(ys[i])] for i in picks]
                    info.append({'file':str(path),'size':list(image.size),'mode':image.mode,'alpha_bbox':image.convert('RGBA').getchannel('A').getbbox(),
                                 'opaque_points':points,'nonzero_alpha_pixels':len(xs),'sha256':sha(path)})
            return info
        project = self.project(job['project'])
        if op == 'stage_file':
            return self.stage_file(job,project)
        if op == 'attach_binding_transport':
            return self.attach(project)
        if op == 'qwen':
            count = qwen_batch(project, job['stage'], job.get('only'))
            return {'status': 'completed_inference_only' if count else 'no_planned_images',
                    'stage': job['stage'], 'job_count': count}
        if op == 'split':
            # One GPU, serialized inference. Comfy's native unload API releases
            # Qwen weights before SeeThrough starts; inference settings remain
            # exactly those recorded in the project contract.
            if not endpoint('qwen') and not endpoint('seethrough'):
                req=urllib.request.Request('http://127.0.0.1:47844/free',
                    data=b'{"unload_models":true,"free_memory":true}',headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=30) as response:
                    if response.status!=200:raise RuntimeError('Comfy native unload failed')
            split_batch(project)
            return {'status': 'completed_native_splits_only'}
        if op == 'export_psd':
            export_psds(project)
            export=read(project/'processed/export_manifest.json');folder=Path(export['output']).resolve()
            target=project/'processed/psd'/folder.name
            if target.exists():raise FileExistsError(target)
            shutil.copytree(folder,target)
            copies=[]
            for path in folder.iterdir():
                if path.is_file():
                    if sha(path)!=sha(target/path.name):raise RuntimeError('PSD staging changed bytes')
                    copies.append({'file':str(target/path.name),'sha256':sha(path),'bytes':path.stat().st_size})
            return {'status': 'written_read_back_and_staged_psds', 'manifest': str(project/'processed/export_manifest.json'),
                    'project_psd_folder':str(target),'files':copies,'staged_manifest':str(target/'manifest.json')}
        if op == 'update_qwen_plan':
            from update_qwen_plan import update
            update(project, self.path(job['spec'], project/'raw/config'))
            return {'status': 'explicit_plan_revision_applied', 'plan_sha256': sha(project/'raw/config/plan.json')}
        if op == 'prepare_variant_review':
            from prepare_variant_review import prepare
            prepare(project, self.path(job['selection'], project/'raw/config/reviews'))
            return {'status': 'review_sheet_prepared'}
        if op == 'native_subdivide':
            from subdivide_native_part import ALLOWED
            if job['part'] not in ALLOWED:raise ValueError('Unsupported native subdivision part')
            argv=[sys.executable,'-X','utf8','-B',str(ROOT/'tools/subdivide_native_part.py'),'--run',str(project),'--variant',job['variant'],'--part',job['part']]
            process=subprocess.run(argv,cwd=ROOT,timeout=1800)
            if process.returncode:raise RuntimeError('Native subdivision failed; inspect the exact operation log and project receipt')
            return {'status':'native_subdivision_candidates_only','variant':job['variant'],'part':job['part']}
        raise ValueError('Unsupported production operation: '+str(op))

    def serve(self):
        while not (self.evidence/'STOP').exists():
            for path in sorted(self.queue.glob('*.json')):
                if not re.fullmatch('[A-Za-z0-9_]+.json', path.name):
                    continue
                result = path.with_suffix('.result.json')
                if result.exists():
                    continue
                try:
                    job = read(path)
                except (OSError, ValueError):
                    continue
                folder = self.evidence/path.stem
                folder.mkdir(exist_ok=True)
                stamp = {'op': job.get('op'), 'request_sha256': sha(path), 'started_at_unix': time.time()}
                write(folder/'started.json', stamp)
                try:
                    with (folder/'execution.log').open('w', encoding='utf-8') as log:
                        with redirect_stdout(log), redirect_stderr(log):
                            data = self.dispatch(job)
                    answer = {**stamp, 'status': 'ok', 'data': data}
                except Exception as exc:
                    answer = {**stamp, 'status': 'error', 'error': type(exc).__name__+': '+str(exc)}
                answer['ended_at_unix'] = time.time()
                write(result, answer)
                write(folder/'receipt.json', {**answer, 'response_sha256': sha(result)})
            time.sleep(.4)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    Pipeline(parser.parse_args().evidence).serve()
