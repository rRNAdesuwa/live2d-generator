"""Serve a local official-Framework API preview; writes only its own captures.

No desktop input, model generation, or source-image mutation. Preview textures
are capped at 1024 pixels in WebGL to bound verification memory; exported SDK
textures remain their original unit-scale 4096 pixels.
"""
from pathlib import Path
import argparse,base64,hashlib,http.server,json,mimetypes,re

ROOT=Path(__file__).resolve().parents[1]
HTML='''<!doctype html><meta charset="utf-8"><title>Nine-view Cubism API preview</title>
<style>body{margin:0;background:#cdd1d7}canvas{display:block;margin:auto}</style>
<canvas id="view" width="720" height="720"></canvas><pre id="status">Loading actual MOC3…</pre>
<script src="/core.js"></script><script src="/framework.js"></script><script>
window.result={status:'loading'};
async function main(){
await new Promise(r=>setTimeout(r,500));
const metadata=await(await fetch('/model.json')).json(),materials=await(await fetch('/materials.json')).json();
const FW=req('live2dcubismframework').CubismFramework;FW.startUp();FW.initialize(256*1024*1024);
const canvas=document.querySelector('canvas'),gl=canvas.getContext('webgl2',{alpha:true,premultipliedAlpha:true,preserveDrawingBuffer:true});if(!gl)throw Error('WebGL2 unavailable');
const buffer=await(await fetch('/sdk/'+metadata.FileReferences.Moc)).arrayBuffer();
const moc=req('model/cubismmoc').CubismMoc.create(buffer),model=moc.createModel();
const R=req('rendering/cubismrenderer_webgl').CubismRenderer_WebGL,renderer=new R();renderer.initialize(model);renderer.setRenderTargetSize(720,720);renderer.startUp(gl);renderer.setIsPremultipliedAlpha(true);
const shader=req('rendering/cubismshader_webgl').CubismShaderManager_WebGL.getInstance().getShader(gl);shader.setShaderPath('/shaders/');shader.generateShaders();
for(let i=0;!shader._isShaderLoaded&&i<200;i++)await new Promise(r=>setTimeout(r,50));if(!shader._isShaderLoaded)throw Error('Official shader initialization failed');
for(let i=0;i<metadata.FileReferences.Textures.length;i++){
 const blob=await(await fetch('/sdk/'+metadata.FileReferences.Textures[i])).blob();
 // ImageBitmap ignores UNPACK_PREMULTIPLY_ALPHA_WEBGL during texture upload;
 // request premultiplication when decoding the bitmap instead.
 const image=await createImageBitmap(blob,{resizeWidth:1024,resizeHeight:1024,resizeQuality:'high',premultiplyAlpha:'premultiply'});
 const tex=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,tex);gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL,true);
 gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,image);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);renderer.bindTexture(i,tex);image.close();
}
const matrix=new(req('math/cubismmatrix44').CubismMatrix44)();matrix.scale(1.88,1.88);renderer.setMvpMatrix(matrix);
const core=model.getModel(),p=core.parameters,d=core.drawables,indices=Object.fromEntries(d.ids.map((id,i)=>[id,i]));
const baseline=new Map();let states=0,wrong=0,nonfinite=0,flips=0;const nodes=[],motions=[];
function evaluate(values){p.values.set(p.defaultValues);for(const [id,v]of Object.entries(values)){const k=p.ids.indexOf(id);if(k<0)throw Error('Missing parameter '+id);p.values[k]=v;}model.update();states++;for(let i=0;i<d.count;i++)if(d.opacities[i]>1e-6){for(const v of d.vertexPositions[i])if(!Number.isFinite(v))nonfinite++;} }
function draw(){gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,720,720);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);renderer.setRenderState(null,[0,0,720,720]);renderer.drawModel();gl.finish();if(gl.getError())throw Error('WebGL draw error');}
async function capture(name){draw();await fetch('/capture/'+name+'.png',{method:'POST',body:canvas.toDataURL('image/png').split(',')[1]});}
for(const pose of materials.poses){
 const values={ParamAngleX:pose.yaw,ParamAngleY:pose.pitch};evaluate(values);
 const active=materials.layers.filter(r=>d.opacities[indices[r.artmesh_id]]>1e-6);
 const wrongIds=active.filter(r=>r.pose!==pose.id).map(r=>r.artmesh_id);wrong+=wrongIds.length;
 if(active.length!==materials.layers.filter(r=>r.pose===pose.id).length)throw Error('Missing same-view source at node');
 for(const r of active){const i=indices[r.artmesh_id];baseline.set(r.artmesh_id,Array.from(d.vertexPositions[i]));}
 nodes.push({pose:pose.id,values,active:active.length,wrong_direction_sources:wrongIds.length});await capture(pose.id);
}
const names=['body','arms','legs','wings','hair_skirt','head_z','gaze_brows'];
const controls=[{ParamBodyAngleX:8,ParamBodyAngleY:5,ParamBodyAngleZ:8,ParamBreath:1},
 {ParamArmR:1,ParamArmL:-1,ParamElbowR:.7,ParamElbowL:-.7},
 {ParamLegR:.7,ParamLegL:-.7}, {ParamWingR:1,ParamWingL:-1},
 {ParamHairFront:1,ParamHairSide:-1,ParamHairBack:1,ParamTail:-1,ParamSkirt:1},
 {ParamAngleZ:24}, {ParamEyeBallX:.7,ParamEyeBallY:.5,ParamBrowLY:.6,ParamBrowRY:-.6,ParamBrowLAngle:.4,ParamBrowRAngle:-.4}];
for(let n=0;n<controls.length;n++){evaluate(controls[n]);let moved=0;for(const r of materials.layers.filter(r=>r.pose==='base_open')){const i=indices[r.artmesh_id],b=baseline.get(r.artmesh_id),a=d.vertexPositions[i];if(a.some((v,k)=>Math.abs(v-b[k])>1e-6))moved++;}if(!moved)throw Error('Control did not move any own-view part: '+names[n]);motions.push({control:names[n],moving_parts:moved});await capture('control_'+names[n]);}
for(let n=0;n<25;n++){const x=-30+60*n/24;evaluate({ParamAngleX:x,ParamAngleY:0});await capture('turn_'+String(n).padStart(2,'0'));}
evaluate({});draw();
window.setPose=values=>{evaluate(values);draw();};
window.result={status:'rendered_actual_official_Core_and_Framework',nodes,controls:motions,states,wrong_direction_sources:wrong,nonfinite,drawables:d.count,offscreens:core.offscreens.count,preview_texture_max_size:1024,production_texture_scale:1,ui_input_calls:0};
if(wrong||nonfinite)throw Error('Actual model routing or geometry failed');
await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});document.querySelector('#status').textContent=JSON.stringify(window.result,null,2);
}
main().catch(async e=>{window.result={status:'failed',error:String(e),stack:e.stack};document.querySelector('#status').textContent=e.stack;await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});});
</script>'''

def serve(sdk,materials,out,port):
    out.mkdir(parents=True,exist_ok=False)
    compiled=ROOT/'.local/cubism_api/framework_cjs'
    modules=[]
    for p in compiled.rglob('*.js'):
        name=p.relative_to(compiled).as_posix()[:-3]
        modules.append(json.dumps(name)+':function(module,exports,require){\n'+p.read_text(encoding='utf-8')+'\n}')
    bundle='const mods={'+',\n'.join(modules)+'};const cache={};function req(n){n=n.replace(/\\.js$/, "");if(cache[n])return cache[n].exports;const m=cache[n]={exports:{}};if(!mods[n])throw Error("Missing module "+n);mods[n](m,m.exports,q=>{if(!q.startsWith("."))return req(q);const a=n.split("/");a.pop();for(const s of q.split("/")){if(s==="..")a.pop();else if(s!==".")a.push(s);}return req(a.join("/"));});return m.exports;}'
    core=ROOT/'.local/reference_study/official_mouths/web_sdk/live2dcubismcore.min.js'
    model=list(sdk.glob('*.model3.json'));assert len(model)==1
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            url=self.path.split('?')[0]
            if url=='/':data=HTML.encode();kind='text/html'
            elif url=='/framework.js':data=bundle.encode();kind='application/javascript'
            elif url=='/core.js':data=core.read_bytes();kind='application/javascript'
            elif url=='/model.json':data=model[0].read_bytes();kind='application/json'
            elif url=='/materials.json':data=materials.read_bytes();kind='application/json'
            elif url.startswith('/shaders/'):
                root=ROOT/'vendor/CubismWebFramework_physics_checks/Shaders/WebGL';path=(root/url[len('/shaders/'):]).resolve()
                if not path.is_relative_to(root) or not path.is_file():self.send_error(404);return
                data=path.read_bytes();kind='text/plain'
            elif url.startswith('/sdk/'):
                path=(sdk/url[5:]).resolve()
                if not path.is_relative_to(sdk) or not path.is_file():self.send_error(404);return
                data=path.read_bytes();kind=mimetypes.guess_type(path)[0] or 'application/octet-stream'
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_POST(self):
            payload=self.rfile.read(int(self.headers['Content-Length']))
            if self.path=='/result':
                value=json.loads(payload);(out/'runtime_result.json').write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(value,ensure_ascii=False),flush=True)
            elif re.fullmatch(r'/capture/[A-Za-z0-9_]+\.png',self.path):
                with (out/Path(self.path).name).open('xb') as f:f.write(base64.b64decode(payload,validate=True))
            else:self.send_error(400);return
            self.send_response(200);self.end_headers();self.wfile.write(b'ok')
    (out/'preview_identity.json').write_text(json.dumps({'sdk':str(sdk),'materials':str(materials),
        'core_sha256':hashlib.sha256(core.read_bytes()).hexdigest(),'framework':'Pinned unmodified official Framework d4da0aa07e47d2c1e4f5fa7ea6047861ea5e5d0b',
        'texture_notice':'Only preview uploads are reduced to 1024. Native exported textures and model remain unchanged.',
        'url':f'http://127.0.0.1:{port}/'},indent=2),encoding='utf-8')
    print('Preview API http://127.0.0.1:'+str(port),flush=True)
    http.server.ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sdk',required=True,type=Path);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--port',type=int,default=47848)
    a=p.parse_args();serve(a.sdk.resolve(),a.materials.resolve(),a.output.resolve(),a.port)
