"""CPU-only transport regression: real HTTP and worker, synthetic inference output."""
import importlib.util
import io
import json
import os
from contextlib import ExitStack, contextmanager, redirect_stdout
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import zipfile

from fastapi import FastAPI, Request
from fastapi.responses import Response
from PIL import Image
import uvicorn

import hf_spaces
import psd_workflow as flow
import run_pose_generation as poses

spec = importlib.util.spec_from_file_location('split_space_test', flow.ROOT/'deploy/huggingface/seethrough/app.py')
split = importlib.util.module_from_spec(spec)
spec.loader.exec_module(split)


@contextmanager
def serve(app):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        cfg = uvicorn.Config(app, log_level='error', lifespan='off', ws='none')
        server = uvicorn.Server(cfg)
        th = threading.Thread(target=server.run, kwargs={'sockets':[sock]}, daemon=True)
        th.start()
        try:
            for _ in range(300):
                if server.started:
                    break
                time.sleep(.01)
            if not server.started:
                raise RuntimeError('Local test server failed to start')
            yield 'http://127.0.0.1:' + str(sock.getsockname()[1])
        finally:
            server.should_exit = True
            th.join(10)


class TransportTest(unittest.TestCase):
    def test_project_entrypoints_and_resume(self):
        calls = {'qwen':0}
        images, histories = {}, {}
        comfy = FastAPI()

        @comfy.get('/system_stats')
        def stats():
            return {'devices':[{'name':'fixture', 'type':'cuda'}], 'system':{}}

        @comfy.get('/object_info/{node}')
        def node_info(node: str):
            fields = {
                'UNETLoader': {'unet_name': [[flow.MODELS['unet']]]},
                'CLIPLoader': {'clip_name': ['COMBO', {'options':[flow.MODELS['clip']]}]},
                'VAELoader': {'vae_name': [[flow.MODELS['vae']]]},
                'TextEncodeQwenImage21': {}, 'QwenImage21Cache': {},
            }
            return {node:{'input':{'required':fields[node]}}}

        @comfy.post('/upload/image')
        async def upload(request: Request):
            async with request.form() as form:
                item = form['image']
                images[item.filename] = await item.read()
                return {'type':'input','subfolder':'','name':item.filename}

        @comfy.post('/prompt')
        async def submit(request: Request):
            record = await request.json()
            calls['qwen'] += 1
            key, graph = record['prompt_id'], record['prompt']
            desc = {'type':'output', 'subfolder':'', 'filename':'fixture.png'}
            images['fixture.png'] = images[graph['5']['inputs']['image']]
            histories[key] = {'status':{'completed':True}, 'prompt':[0,key,graph],
                              'outputs':{'9':{'images':[desc]}}}
            return {'prompt_id':key}

        @comfy.get('/history/{key}')
        def history(key: str):
            return {key:histories[key]} if key in histories else {}

        @comfy.get('/view')
        def view(filename: str):
            return Response(images[filename], media_type='image/png')

        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            root = Path(temp)
            # Invoke the real Space runner against a Python fixture with native filenames.
            vendor = root/'vendor'
            worker = vendor/'inference/scripts/inference_psd.py'
            worker.parent.mkdir(parents=True)
            worker.write_text(
                "from pathlib import Path\nimport sys\nfrom PIL import Image\n"
                "def flag(k): return sys.argv[sys.argv.index(k)+1]\n"
                "dest=Path(flag('--save_dir'))/'qwen'; dest.mkdir()\n"
                "n=int(flag('--resolution'))\n"
                "Image.new('RGBA',(n,n),(99,71,80,255)).save(dest/'face.png')\n"
                "Image.new('L',(n,n),100).save(dest/'face_depth.png')\n"
                "(dest/'info.json').write_text('{}')\n"
                "with (Path(__file__).parents[2]/'calls').open('a') as f: f.write('1')\n",
                encoding='utf-8')
            stack.enter_context(patch.object(split, 'SOURCE', vendor))
            stack.enter_context(patch.object(split, 'JOBS', root/'cloud_jobs'))
            stack.enter_context(patch.object(split, 'device', return_value='fixture'))
            stack.enter_context(patch.object(flow, 'RUNS', root/'projects'))
            qurl = stack.enter_context(serve(comfy))
            surl = stack.enter_context(serve(split.app))
            stack.enter_context(patch.dict(os.environ, LIVE2D_QWEN_SPACE=qurl, LIVE2D_SEETHROUGH_SPACE=surl))
            stack.enter_context(redirect_stdout(io.StringIO()))
            hf_spaces.check('qwen')
            hf_spaces.check('seethrough')
            source = root/'example.png'
            Image.new('RGB',(160,192),'#609e95').save(source)
            project = flow.new_run(source, project='independent_spaces')
            flow.qwen_batch(project,'base')
            item = flow.read(project/'raw/config/plan.json')['jobs'][0]
            artifact = flow.job_dir(project,item)
            receipt = flow.read(artifact/'qwen.json')
            self.assertEqual(receipt['space_url'], qurl)
            # A lost submission response is recovered by querying the saved Comfy ID.
            receipt['status'] = 'submission_unknown'
            flow.write(artifact/'qwen.json',receipt)
            flow.qwen_batch(project,'base')
            self.assertEqual(calls['qwen'],1)
            with self.assertRaisesRegex(ValueError,'visual review'):
                flow.split_batch(project)
            flow.write(flow.review_dir(project)/'review.json',
                       {'base_open':{'status':'accept','sha256':receipt['output_sha256'],'notes':'synthetic fixture'}})
            flow.split_batch(project)
            raw = flow.split_dir(project,item)
            result = flow.read(raw/'execution-receipt.json')
            self.assertEqual(result['input_sha256'], receipt['output_sha256'])
            self.assertEqual(result['weight_revisions'], hf_spaces.ST_REVISIONS)
            self.assertEqual(result['space_url'], surl)
            self.assertEqual(flow.read(raw/'raw-parts.json')['parts'][0]['source'], 'face.png')
            self.assertTrue((raw/'qwen/face_depth.png').is_file())
            # A missing client download can be fetched twice without a second inference.
            space = hf_spaces.Space('seethrough')
            with (artifact/'qwen.png').open('rb') as img:
                again = space.json('PUT', '/jobs/'+result['job_id'],data=img,
                                   params={'resolution':1280,'steps':30,'seed':42})
            self.assertEqual(again['sha256'],result['archive_sha256'])
            flow.split_batch(project)
            self.assertEqual((vendor/'calls').read_text(), '1')
            (raw/'qwen/face.png').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'changed'):
                flow.split_batch(project)

            cfg = project/'raw/config'
            reference = cfg/'qwen_reference.png'
            freeze = flow.verify_frozen_docs()
            with Image.open(reference) as im:
                canvas = list(im.size)
            request = {'reference': str(reference), 'reference_sha256': flow.sha(reference),
                       'frozen_snapshot': freeze, 'canvas': canvas, 'ids':['guided']}
            flow.write(cfg/'request.json', request)
            guide = cfg/'pose_guides'/'guide.png'
            guide.parent.mkdir()
            Image.new('RGB',(32,32),'white').save(guide)
            job = {'id':'guided', 'attempt':1, 'prompt':'pose', 'pose_reference':str(guide),
                   'pose_reference_sha256':flow.sha(guide), 'pose_reference_first':True}
            plan = {**request, 'jobs':[job], 'seed':42, 'steps':28, 'tool_sha256':flow.sha(poses.__file__),
                    'graph_implementation_sha256':flow.sha(flow.__file__)}
            plan_path = cfg/'fixture-guided.json'
            flow.write(plan_path, plan)
            poses.main(project,plan_path)
            guided = flow.read(flow.job_dir(project,job)/'qwen.json')
            second_graph = histories[guided['prompt_id']]['prompt'][2]
            self.assertEqual(images[second_graph['11']['inputs']['image']],guide.read_bytes())
            self.assertEqual(guided['pose_reference']['sha256'],flow.sha(guide))
            self.assertEqual(calls['qwen'],2)

    def test_remote_origin_and_archive(self):
        with patch.dict(os.environ, LIVE2D_QWEN_SPACE='https://example.com'):
            with self.assertRaises(ValueError):
                hf_spaces.endpoint('qwen')
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with zipfile.ZipFile(root/'bad.zip','w') as z:
                z.writestr('../escape','x')
            with self.assertRaisesRegex(ValueError,'Unexpected'):
                hf_spaces.unpack_split(root/'bad.zip',root/'received')
            self.assertFalse((root/'escape').exists())


if __name__ == '__main__':
    unittest.main()
