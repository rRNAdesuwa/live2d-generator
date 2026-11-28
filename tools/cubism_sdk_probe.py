"""Bounded, character-independent official Core/Framework playback and captures.

Call from the predeclared host transport when a sandbox cannot launch Chromium.
The caller supplies a model3, optional poses and an output folder, never code.
No model, texture or motion is edited. A rendered result is not visual approval.
"""
import argparse
import base64
import hashlib
import http.server
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
from urllib.parse import unquote

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def validate_control_tests(tests):
    if not isinstance(tests,list) or len(tests)>96:
        raise ValueError('Use up to 96 independent control tests')
    ids=set()
    def identifiers(values):
        return isinstance(values,list) and len(values)<=128 and all(
            isinstance(v,str) and 0<len(v)<=128 for v in values)
    def numeric(values):
        return all(type(v) in (int,float) and math.isfinite(v) for v in values)
    for test in tests:
        if not isinstance(test,dict) or set(test)!={'parameter','camera','groups','allowed','values','context','isolated'}:
            raise ValueError('Invalid named control test fields')
        pid=test['parameter']
        if not isinstance(pid,str) or not pid or pid in ids:
            raise ValueError('Control test parameter IDs must be unique')
        ids.add(pid)
        if (not isinstance(test['camera'],list) or len(test['camera'])!=3 or
                not numeric(test['camera']) or test['camera'][2]<=0):
            raise ValueError('A control camera needs canvas X/Y and positive viewport height')
        groups=test['groups']
        if (not isinstance(groups,dict) or len(groups)>8 or
                any(not isinstance(k,str) or not identifiers(v) or not v for k,v in groups.items())):
            raise ValueError('Use up to eight named non-empty drawable groups per control test')
        if (not identifiers(test['allowed']) or not isinstance(test['context'],dict) or
                pid in test['context'] or len(test['context'])>16 or not numeric(test['context'].values())
                or not isinstance(test['values'],list) or not 1<=len(test['values'])<=8
                or not numeric(test['values']) or type(test['isolated']) is not bool):
            raise ValueError('Control tests require a fixed context and bounded parameter samples')


def framework_bundle(root):
    modules=[]
    for path in sorted(root.rglob('*.js')):
        modules.append(json.dumps(path.relative_to(root).as_posix()[:-3])+':function(module,exports,require){\n'+path.read_text(encoding='utf-8')+'\n}')
    if not modules:raise FileNotFoundError('Official Framework compiled modules missing: '+str(root))
    return ('const mods={'+',\n'.join(modules)+'};const cache={};function req(n){'
            'n=n.replace(/\\.js$/, "");if(cache[n])return cache[n].exports;const m=cache[n]={exports:{}};'
            'if(!mods[n])throw Error("Missing module "+n);mods[n](m,m.exports,q=>{if(!q.startsWith("."))return req(q);'
            'const a=n.split("/");a.pop();for(const s of q.split("/")){if(s==="..")a.pop();else if(s!==".")a.push(s);}'
            'return req(a.join("/"));});return m.exports;}').encode()


def probe(metadata,spec,out):
    metadata,spec,out=metadata.resolve(),spec.resolve(),out.resolve()
    if metadata.suffix!='.json' or not metadata.name.endswith('.model3.json'):raise ValueError('Expected model3 metadata')
    config=read(spec)
    if set(config)-{'poses','capture_sliders','physics_seconds','capture_idle','geometry_meshes','camera_canvas','visibility_samples','hair_turn_cycle','control_tests','control_visibility','eye_attachment'}:raise ValueError('Unknown SDK probe options')
    if 'eye_attachment' in config:
        eyes = config['eye_attachment']
        if (not isinstance(eyes,dict) or set(eyes)-{'poses','sides','camera'} or not isinstance(eyes.get('poses'),list)
                or not eyes['poses'] or not set(eyes['poses'])<=config.get('poses',{}).keys()
                or not isinstance(eyes.get('sides'),dict) or not 1<=len(eyes['sides'])<=2 or set(eyes['sides'])-{'L','R'}):
            raise ValueError('Eye attachment checks require same-side, registered materials and explicit poses')
        if 'camera' in eyes and (not isinstance(eyes['camera'],list) or len(eyes['camera'])!=3 or
                not all(isinstance(v,(int,float)) and math.isfinite(v) for v in eyes['camera']) or eyes['camera'][2]<=0):
            raise ValueError('Eye camera must be [center_x, center_y, height] in PSD units')
        for side in eyes['sides'].values():
            if (not isinstance(side,dict) or set(side)!={'iris','white'} or any(
                    not isinstance(ids,list) or not 1<=len(ids)<=12
                    or not all(isinstance(i,str) and 0<len(i)<=128 for i in ids) for ids in side.values())):
                raise ValueError('Select the iris and sclera drawables for each eye')
    if 'control_tests' in config:
        validate_control_tests(config['control_tests'])
    if 'control_visibility' in config:
        visibility=config['control_visibility']
        if not isinstance(visibility,dict) or len(visibility)>96 or set(visibility)-config.get('poses',{}).keys():
            raise ValueError('Control material visibility must name existing poses')
        for view in visibility.values():
            if not isinstance(view,dict) or set(view)!={'camera','groups'}:
                raise ValueError('Material visibility requires a camera and registered groups')
        validate_control_tests([{'parameter':name,'values':[0],'context':{},'isolated':False,'allowed':[],**view}
                                for name,view in visibility.items()])
    if not isinstance(config.get('hair_turn_cycle',False),bool):
        raise ValueError('hair_turn_cycle must be boolean')
    camera=config.get('camera_canvas')
    if camera is not None and (not isinstance(camera,list) or len(camera)!=3 or
            not all(isinstance(v,(int,float)) and math.isfinite(v) for v in camera) or camera[2]<=0):
        raise ValueError('camera_canvas must be [center_x,center_y,height] in PSD pixels')
    samples=config.get('visibility_samples',[])
    if not isinstance(samples,list) or len(samples)>64:
        raise ValueError('Use up to 64 material visibility samples')
    for sample in samples:
        if (not isinstance(sample,dict) or not isinstance(sample.get('mesh'),str) or
                not isinstance(sample.get('label'),str) or not re.fullmatch(r'[A-Za-z0-9_]+',sample['label']) or
                len(sample.get('vertices',[]))!=3 or not all(type(i) is int and i>=0 for i in sample['vertices']) or
                len(sample.get('weights',[]))!=3 or not all(isinstance(w,(int,float)) and -1e-5<=w<=1.00001 for w in sample['weights']) or
                abs(sum(sample['weights'])-1)>1e-4 or not isinstance(sample.get('overlays',[]),list) or
                len(sample.get('overlays',[]))>12 or any(not isinstance(k,str) or not k for k in sample.get('overlays',[]))):
            raise ValueError('Invalid drawable material sample')
    meshes=config.get('geometry_meshes',[])
    if not isinstance(meshes,list) or len(meshes)>64 or any(not isinstance(m,str) or not m or len(m)>128 for m in meshes) or len(set(meshes))!=len(meshes):
        raise ValueError('Expected a list of up to 64 distinct drawable IDs')
    if not isinstance(config.get('capture_idle',False),bool):raise ValueError('capture_idle must be boolean')
    if len(config.get('poses',{}))>128:raise ValueError('At most 128 explicit poses')
    out.mkdir(parents=True,exist_ok=False)
    sdk=metadata.parent;refs=read(metadata)['FileReferences'];referenced=[refs['Moc'],*refs['Textures']]
    referenced += [x['File'] for x in refs.get('Expressions',[])]
    referenced += [x['File'] for files in refs.get('Motions',{}).values() for x in files]
    referenced += [x['Sound'] for files in refs.get('Motions',{}).values() for x in files if x.get('Sound')]
    referenced += [refs[k] for k in ('Physics','Pose','DisplayInfo','UserData') if refs.get(k)]
    records=[]
    for name in sorted(set(referenced)):
        path=(sdk/name).resolve()
        if not path.is_relative_to(sdk) or not path.is_file():raise ValueError('Missing or out-of-scope SDK reference: '+name)
        records.append({'file':name,'sha256':sha(path)})
    core=ROOT/'.local/reference_study/official_mouths/web_sdk/live2dcubismcore.min.js'
    compiled=ROOT/'.local/cubism_api/framework_cjs'
    shaders=(ROOT/'vendor/CubismWebFramework_physics_checks/Shaders/WebGL').resolve()
    page=Path(__file__).with_suffix('.html').read_bytes();bundle=framework_bundle(compiled)
    (out/'probe.html').write_bytes(page);write(out/'probe_spec.json',config)
    evidence_lock=threading.Lock()
    def store_once(path, data):
        # A transient loopback reset can lose the ACK after the complete PNG or
        # geometry is committed. Only the same payload may repeat that POST.
        with evidence_lock:
            try:
                with path.open('xb') as target:target.write(data)
            except FileExistsError:
                return data==path.read_bytes()
            return True
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def handle(self):
            try:super().handle()
            except ConnectionResetError:
                if not (out/'runtime_result.json').is_file():raise
        def log_message(self,*args):pass
        def do_GET(self):
            url=unquote(self.path.split('?')[0]);data=None;kind='application/octet-stream'
            fixed={'/':(page,'text/html'),'/core.js':(core.read_bytes(),'application/javascript'),
                   '/framework.js':(bundle,'application/javascript'),'/model.json':(metadata.read_bytes(),'application/json'),
                   '/spec.json':(json.dumps(config).encode(),'application/json')}
            if url in fixed:data,kind=fixed[url]
            else:
                for prefix,folder in (('/sdk/',sdk),('/shaders/',shaders)):
                    if not url.startswith(prefix):continue
                    path=(folder/url[len(prefix):]).resolve()
                    if path.is_relative_to(folder) and path.is_file():data=path.read_bytes();kind=mimetypes.guess_type(path)[0] or kind
            if data is None:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_POST(self):
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<24*1024*1024:self.send_error(413);return
            payload=self.rfile.read(size)
            if self.path=='/result':
                data=json.dumps(json.loads(payload),ensure_ascii=False,allow_nan=False,indent=2).encode('utf-8')+b'\n'
                saved=store_once(out/'runtime_result.json',data)
            elif meshes and re.fullmatch(r'/geometry/pose_[0-9]{3}\.json',self.path):
                frame=json.loads(payload)
                if not isinstance(frame,dict) or set(frame)!=set(meshes):self.send_error(400);return
                data=json.dumps(frame,allow_nan=False,separators=(',',':')).encode()
                saved=store_once(out/('geometry_'+Path(self.path).name),data)
            elif re.fullmatch(r'/capture/[A-Za-z0-9_]+\.png',self.path):
                path=out/Path(self.path).name;image=base64.b64decode(payload,validate=True)
                saved=store_once(path,image)
            else:self.send_error(400);return
            if not saved:self.send_error(409,'A different capture already uses this name');return
            self.send_response(200);self.send_header('Content-Length','2');self.end_headers();self.wfile.write(b'ok')
    server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));debug_port=sock.getsockname()[1]
    try:
        runner=os.environ.get('CUBISM_TRIAL_RUNNER') or str(ROOT/'tools/run_web_preview_check.py')
        argv=[sys.executable,'-X','utf8','-B',runner,'--url','http://127.0.0.1:'+str(server.server_port),
              '--output',str(out/'browser'),'--debug-port',str(debug_port),'--compact-result','--expected-kind','generic_sdk_probe','--timeout-seconds','300']
        with (out/'browser.log').open('w',encoding='utf-8') as log:run=subprocess.run(argv,stdout=log,stderr=log,timeout=330)
    finally:server.shutdown();server.server_close();thread.join(timeout=5)
    result=read(out/'runtime_result.json') if (out/'runtime_result.json').exists() else None
    from PIL import Image,ImageChops
    baseline=Image.open(out/'neutral.png').convert('RGBA') if (out/'neutral.png').exists() else None
    images=[]
    for path in sorted(out.glob('*.png')):
        with Image.open(path) as image:
            rgba=image.convert('RGBA');delta=ImageChops.difference(rgba,baseline) if baseline is not None else None
            visible_delta=None
            if delta is not None:
                # Include RGB changes with identical alpha; RGBA.getbbox alone
                # can hide them because it examines the alpha channel.
                visible_delta=delta.convert('RGB').getbbox() or delta.getchannel('A').getbbox()
            images.append({'file':path.name,'sha256':sha(path),'rgba_sha256':hashlib.sha256(rgba.tobytes()).hexdigest(),
                           'different_from_neutral':visible_delta is not None,'difference_bbox':visible_delta})
    unchanged=all(sha(sdk/r['file'])==r['sha256'] for r in records)
    record={'schema':'official-cubism-probe/1','status':result.get('status') if result else 'browser_failed',
            'browser_returncode':run.returncode,'model3_sha256':sha(metadata),'sdk_files':records,'source_files_unchanged':unchanged,
            'core_sha256':sha(core),'framework_sha256':hashlib.sha256(bundle).hexdigest(),
            'page_sha256':hashlib.sha256(page).hexdigest(),'spec_sha256':sha(spec),
            'runtime_result':str(out/'runtime_result.json'),'images':images,'visual_acceptance':False,
            'host_transport':'predeclared generic API; all poses, material and binding decisions belong to producer'}
    write(out/'probe_receipt.json',record)
    if run.returncode or not result or not unchanged or result.get('status')!='rendered_actual_official_Core_and_Framework':
        raise RuntimeError('Official SDK probe failed; inspect '+str(out/'probe_receipt.json'))
    return {'receipt':str(out/'probe_receipt.json'),'runtime_result':str(out/'runtime_result.json'),
            'responsive_parameters':result['responsive_parameters'],'unresponsive_parameters':result['unresponsive_parameters'],
            'load_errors':result['load_errors'],'nonfinite':result['nonfinite'],'flipped_triangles':result['flipped_triangles'],
            'expressions':[{**row,'different_from_neutral':next((v['different_from_neutral'] for v in images if v['file']==row['frame']+'.png'),None)} for row in result['expressions']],
            'motions':[{**{k:v for k,v in row.items() if k!='samples'},'samples_count':len(row['samples'])} for row in result['motions']],
            'physics':{k:v for k,v in result['physics'].items() if k!='samples'} if result['physics'] else None,
            'source_files_unchanged':unchanged,'visual_acceptance':False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(probe(a.model,a.spec,a.output),ensure_ascii=False))
