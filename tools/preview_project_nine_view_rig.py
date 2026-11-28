"""Render this project's own exported model with the official Cubism Core and Framework.

Serves a local page that loads the exported moc3 and textures, drives this
project's own parameter set, captures the official WebGL framebuffer for every
nine-view node plus interpolated turn steps, and writes the measured result.
No desktop input, model change or source-image mutation.
"""
from pathlib import Path
import argparse, base64, hashlib, http.server, json, mimetypes, re

ROOT = Path(__file__).resolve().parents[1]
HTML = '''<!doctype html><meta charset="utf-8"><title>purple_02 official Core/Framework preview</title>
<style>body{margin:0;background:#cdd1d7}canvas{display:block;margin:auto}</style>
<canvas id="view" width="720" height="720"></canvas><pre id="status">Loading actual MOC3...</pre>
<script src="/core.js"></script><script src="/framework.js"></script><script>
window.result={status:'loading'};
async function main(){
await new Promise(r=>setTimeout(r,500));
const metadata=await(await fetch('/model.json')).json(),materials=await(await fetch('/materials.json')).json();
const FW=req('live2dcubismframework').CubismFramework;FW.startUp();FW.initialize(256*1024*1024);
const canvas=document.querySelector('canvas'),gl=canvas.getContext('webgl2',{alpha:true,premultipliedAlpha:true,preserveDrawingBuffer:true});
if(!gl)throw Error('WebGL2 unavailable');
const buffer=await(await fetch('/sdk/'+metadata.FileReferences.Moc)).arrayBuffer();
const moc=req('model/cubismmoc').CubismMoc.create(buffer),model=moc.createModel();
const R=req('rendering/cubismrenderer_webgl').CubismRenderer_WebGL,renderer=new R();renderer.initialize(model);
renderer.setRenderTargetSize(720,720);renderer.startUp(gl);renderer.setIsPremultipliedAlpha(true);
const shader=req('rendering/cubismshader_webgl').CubismShaderManager_WebGL.getInstance().getShader(gl);
shader.setShaderPath('/shaders/');shader.generateShaders();
for(let i=0;!shader._isShaderLoaded&&i<200;i++)await new Promise(r=>setTimeout(r,50));
if(!shader._isShaderLoaded)throw Error('Official shader initialization failed');
for(let i=0;i<metadata.FileReferences.Textures.length;i++){
 const blob=await(await fetch('/sdk/'+metadata.FileReferences.Textures[i])).blob();
 const image=await createImageBitmap(blob,{resizeWidth:1024,resizeHeight:1024,resizeQuality:'high',premultiplyAlpha:'premultiply'});
 const tex=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,tex);gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL,true);
 gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,image);
 gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
 gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
 renderer.bindTexture(i,tex);image.close();
}
const matrix=new(req('math/cubismmatrix44').CubismMatrix44)();matrix.scale(1.88,1.88);renderer.setMvpMatrix(matrix);
const core=model.getModel(),p=core.parameters,d=core.drawables,indices=Object.fromEntries(d.ids.map((id,i)=>[id,i]));
const baseline=new Map();let states=0,wrong=0,nonfinite=0;const nodes=[],motions=[];
function evaluate(values){p.values.set(p.defaultValues);for(const [id,v]of Object.entries(values)){const k=p.ids.indexOf(id);if(k<0)throw Error('Missing parameter '+id);p.values[k]=v;}
 model.update();states++;
 for(let i=0;i<d.count;i++)if(d.opacities[i]>1e-6){for(const v of d.vertexPositions[i])if(!Number.isFinite(v))nonfinite++;}}
function draw(){gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,720,720);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);
 renderer.setRenderState(null,[0,0,720,720]);renderer.drawModel();gl.finish();if(gl.getError())throw Error('WebGL draw error');}
async function capture(name){draw();await fetch('/capture/'+name+'.png',{method:'POST',body:canvas.toDataURL('image/png').split(',')[1]});}
for(const pose of materials.poses){
 const values={ParamAngleX:pose.yaw,ParamAngleY:pose.pitch};evaluate(values);
 const active=materials.layers.filter(r=>d.opacities[indices[r.artmesh_id]]>1e-6);
 const wrongIds=active.filter(r=>r.pose!==pose.id).map(r=>r.artmesh_id);wrong+=wrongIds.length;
 if(active.length!==materials.layers.filter(r=>r.pose===pose.id).length)throw Error('Missing same-view source at node');
 for(const r of active){const i=indices[r.artmesh_id];baseline.set(r.artmesh_id,Array.from(d.vertexPositions[i]));}
 nodes.push({pose:pose.id,values,active:active.length,wrong_direction_sources:wrongIds.length});
 await capture(pose.id);
}
const controls=[{name:'body',values:{ParamBodyAngleX:3,ParamBodyAngleZ:3,ParamBreath:1}},
 {name:'arm',values:{ParamArm:-1}},
 {name:'hair_skirt',values:{ParamHairFront:1,ParamHairBack:-1,ParamSkirt:1}},
 {name:'head_z',values:{ParamAngleZ:10}},
 {name:'gaze',values:{ParamEyeBallX:1,ParamEyeBallY:-1}}];
for(const control of controls){
 evaluate(control.values);let moved=0;
 for(const r of materials.layers.filter(r=>r.pose==='base_open')){const i=indices[r.artmesh_id],b=baseline.get(r.artmesh_id),a=d.vertexPositions[i];
  if(a.some((v,k)=>Math.abs(v-b[k])>1e-6))moved++;}
 if(!moved)throw Error('Control did not move any own-view part: '+control.name);
 motions.push({control:control.name,moving_parts:moved});await capture('control_'+control.name);
}
for(let n=0;n<25;n++){const x=-30+60*n/24;evaluate({ParamAngleX:x,ParamAngleY:0});await capture('turn_'+String(n).padStart(2,'0'));}
evaluate({});draw();
window.result={status:'rendered_actual_official_Core_and_Framework',nodes,controls:motions,states,wrong_direction_sources:wrong,
 nonfinite,drawables:d.count,offscreens:core.offscreens.count,preview_texture_max_size:1024,production_texture_scale:1,ui_input_calls:0};
if(wrong||nonfinite)throw Error('Actual model routing or geometry failed');
await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});
document.querySelector('#status').textContent=JSON.stringify(window.result,null,2);
}
main().catch(async e=>{window.result={status:'failed',error:String(e),stack:e.stack};
document.querySelector('#status').textContent=e.stack;await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});});
</script>'''


def serve(sdk, materials, out, port, html=None, texture_notice=None):
    out.mkdir(parents=True, exist_ok=False)
    compiled = ROOT / '.local/cubism_api/framework_cjs'
    modules = []
    for path in compiled.rglob('*.js'):
        name = path.relative_to(compiled).as_posix()[:-3]
        modules.append(json.dumps(name) + ':function(module,exports,require){\n'
                       + path.read_text(encoding='utf-8') + '\n}')
    bundle = ('const mods={' + ',\n'.join(modules) + '};const cache={};function req(n){'
              'n=n.replace(/\\.js$/, "");if(cache[n])return cache[n].exports;const m=cache[n]={exports:{}};'
              'if(!mods[n])throw Error("Missing module "+n);mods[n](m,m.exports,q=>{if(!q.startsWith("."))return req(q);'
              'const a=n.split("/");a.pop();for(const s of q.split("/")){if(s==="..")a.pop();else if(s!==".")a.push(s);}'
              'return req(a.join("/"));});return m.exports;}')
    core = ROOT / '.local/reference_study/official_mouths/web_sdk/live2dcubismcore.min.js'
    model_files = list(sdk.glob('*.model3.json'))
    assert len(model_files) == 1, 'Exactly one exported model3 file is expected'

    log_path = out / 'requests.log'

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            url = self.path.split('?')[0]
            with log_path.open('a', encoding='utf-8') as handle:
                handle.write('GET ' + url + chr(10))
            if url == '/':
                data, kind = (html if html is not None else HTML).encode(), 'text/html'
            elif url == '/framework.js':
                data, kind = bundle.encode(), 'application/javascript'
            elif url == '/core.js':
                data, kind = core.read_bytes(), 'application/javascript'
            elif url == '/model.json':
                data, kind = model_files[0].read_bytes(), 'application/json'
            elif url == '/materials.json':
                data, kind = materials.read_bytes(), 'application/json'
            elif url.startswith('/shaders/'):
                root = ROOT / 'vendor/CubismWebFramework_physics_checks/Shaders/WebGL'
                path = (root / url[len('/shaders/'):]).resolve()
                if not path.is_relative_to(root) or not path.is_file():
                    self.send_error(404)
                    return
                data, kind = path.read_bytes(), 'text/plain'
            elif url.startswith('/sdk/'):
                path = (sdk / url[5:]).resolve()
                if not path.is_relative_to(sdk) or not path.is_file():
                    self.send_error(404)
                    return
                data, kind = path.read_bytes(), mimetypes.guess_type(path)[0] or 'application/octet-stream'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            payload = self.rfile.read(int(self.headers['Content-Length']))
            if self.path == '/result':
                value = json.loads(payload)
                (out / 'runtime_result.json').write_text(
                    json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
                print(json.dumps({k: value[k] for k in value if k not in ('nodes','geometry','motion','mesh_info','meshInfo','samples','frames','textures','rows','rest_hair','trials','physics','spec','poses','playback')}, ensure_ascii=False), flush=True)
            elif re.fullmatch(r'/capture/[A-Za-z0-9_]+\.png', self.path):
                image_bytes=base64.b64decode(payload, validate=True)
                image_path=out / Path(self.path).name
                if image_path.exists():
                    if image_path.read_bytes()!=image_bytes:
                        self.send_error(409, 'Capture already exists with different pixels')
                        return
                else:
                    with image_path.open('xb') as handle:
                        handle.write(image_bytes)
            else:
                self.send_error(400)
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'ok')

    (out / 'preview_identity.json').write_text(json.dumps({
        'sdk': str(sdk), 'materials': str(materials),
        'core_sha256': hashlib.sha256(core.read_bytes()).hexdigest(),
        'renderer_html_sha256': hashlib.sha256((html if html is not None else HTML).encode()).hexdigest(),
        'framework': 'Pinned unmodified official Framework d4da0aa07e47d2c1e4f5fa7ea6047861ea5e5d0b',
        'texture_notice': texture_notice or 'Only this preview upload is reduced to 1024; native exported textures stay 4096.',
        'url': 'http://127.0.0.1:%d/' % port}, indent=2), encoding='utf-8')
    print('Preview API http://127.0.0.1:%d/' % port, flush=True)
    http.server.ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk', required=True, type=Path)
    parser.add_argument('--materials', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--port', type=int, default=47850)
    a = parser.parse_args()
    serve(a.sdk.resolve(), a.materials.resolve(), a.output.resolve(), a.port)
