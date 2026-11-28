"""Render 9 real keys and 16 non-key positions with original SDK textures."""
from pathlib import Path
import argparse
from preview_project_nine_view_rig import serve

HTML='''<!doctype html><meta charset="utf-8"><title>九向头部 · 中间位置</title>
<style>body{margin:0;background:#d9dce4;font:14px sans-serif;color:#202534}main{display:flex;gap:20px;align-items:start;justify-content:center;padding:16px}canvas{width:min(80vw,860px);height:auto;background:repeating-conic-gradient(#e7e8ed 0% 25%,#d6d8df 0% 50%) 50% / 24px 24px}aside{width:240px}input{width:220px}pre{white-space:pre-wrap;font-size:12px}</style>
<main><canvas id="view" width="1024" height="1024"></canvas><aside><h2>九向头部</h2><p>原始纹理。16个中间位置由九个关键点插值。</p><label>左右转头 <output id="xv">0</output><input id="x" type="range" min="-30" max="30" step="0.1" value="0"></label><label>抬头／低头 <output id="yv">0</output><input id="y" type="range" min="-20" max="20" step="0.1" value="0"></label><pre id="status">正在载入…</pre></aside></main>
<script src="/core.js"></script><script src="/framework.js"></script><script>
window.result={status:'loading'};
async function main(){
 const metadata=await(await fetch('/model.json')).json(),materials=await(await fetch('/materials.json')).json();
 const FW=req('live2dcubismframework').CubismFramework;FW.startUp();FW.initialize(256*1024*1024);
 const canvas=document.querySelector('#view'),gl=canvas.getContext('webgl2',{alpha:true,premultipliedAlpha:true,preserveDrawingBuffer:true});if(!gl)throw Error('WebGL2 unavailable');
 const data=await(await fetch('/sdk/'+metadata.FileReferences.Moc)).arrayBuffer();
 const moc=req('model/cubismmoc').CubismMoc.create(data),model=moc.createModel();
 const renderer=new(req('rendering/cubismrenderer_webgl').CubismRenderer_WebGL)();renderer.initialize(model);renderer.setRenderTargetSize(1024,1024);renderer.startUp(gl);renderer.setIsPremultipliedAlpha(true);
 const shader=req('rendering/cubismshader_webgl').CubismShaderManager_WebGL.getInstance().getShader(gl);shader.setShaderPath('/shaders/');shader.generateShaders();
 for(let i=0;!shader._isShaderLoaded&&i<200;i++)await new Promise(r=>setTimeout(r,50));if(!shader._isShaderLoaded)throw Error('Shaders unavailable');
 const textures=[];
 for(let i=0;i<metadata.FileReferences.Textures.length;i++){
  const blob=await(await fetch('/sdk/'+metadata.FileReferences.Textures[i])).blob();
  const image=await createImageBitmap(blob,{premultiplyAlpha:'premultiply'});
  if(Math.max(image.width,image.height)>gl.getParameter(gl.MAX_TEXTURE_SIZE))throw Error('Native texture exceeds device capability; no silent downsampling');
  textures.push({file:metadata.FileReferences.Textures[i],width:image.width,height:image.height,scale:1});
  const tex=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,tex);gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL,true);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,image);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);renderer.bindTexture(i,tex);image.close();
 }
 const matrix=new(req('math/cubismmatrix44').CubismMatrix44)();matrix.scale(1.88,1.88);renderer.setMvpMatrix(matrix);
 const core=model.getModel(),p=core.parameters,d=core.drawables,di=Object.fromEntries(d.ids.map((id,i)=>[id,i]));
 for(const row of materials.layers)if(!(row.artmesh_id in di))throw Error('Missing native drawable '+row.artmesh_id);
 let states=0,nonfinite=0,wrong=0;const frames=[];
 function evaluate(x,y){p.values.set(p.defaultValues);for(const [id,v]of [['ParamAngleX',x],['ParamAngleY',y]]){const idx=p.ids.indexOf(id);if(idx<0)throw Error('Missing '+id);p.values[idx]=v;}model.update();states++;
  for(let i=0;i<d.count;i++)if(d.opacities[i]>1e-6)for(const v of d.vertexPositions[i])if(!Number.isFinite(v))nonfinite++;
 }
 function draw(){gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,1024,1024);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);renderer.setRenderState(null,[0,0,1024,1024]);renderer.drawModel();gl.finish();const e=gl.getError();if(e)throw Error('WebGL error '+e);}
 const axis=v=>(v<0?'m':'p')+Math.abs(v),audit=new URLSearchParams(location.search).has('audit');
 if(audit)for(const y of [20,10,0,-10,-20])for(const x of [-30,-15,0,15,30]){
  evaluate(x,y);const node=materials.poses.find(v=>v.yaw===x&&v.pitch===y);
  const active=materials.layers.filter(r=>d.opacities[di[r.artmesh_id]]>1e-6);
  if(node){const bad=active.filter(r=>r.pose!==node.id).length;wrong+=bad;const expected=materials.layers.filter(r=>r.pose===node.id).length;if(bad||active.length!==expected)throw Error('Wrong or missing source at true key');}
  draw();const name='x_'+axis(x)+'_y_'+axis(y);
  await fetch('/capture/'+name+'.png',{method:'POST',body:canvas.toDataURL('image/png').split(',')[1]});
  frames.push({name,x,y,is_authored_key:!!node,active_sources:active.map(r=>({id:r.artmesh_id,pose:r.pose,slot:r.slot,opacity:d.opacities[di[r.artmesh_id]]}))});
 }
 window.setHeadValues=(x,y)=>{evaluate(x,y);draw();document.querySelector('#xv').value=x;document.querySelector('#yv').value=y;};
 for(const id of ['x','y'])document.querySelector('#'+id).addEventListener('input',()=>window.setHeadValues(+document.querySelector('#x').value,+document.querySelector('#y').value));
 window.setHeadValues(0,0);
 window.result={status:'rendered_actual_official_Core_and_Framework',states,authored_keys:frames.filter(f=>f.is_authored_key).length,non_key_positions:frames.filter(f=>!f.is_authored_key).length,frames,textures,nonfinite,wrong_direction_sources:wrong,source_pixels_modified:false,texture_downsampled:false,visual_acceptance:false,purpose:'Assess actual 9-key interpolation before any 25-view generation',ui_input_calls:0};
 if(audit)await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});
 document.querySelector('#status').textContent='原始纹理已载入，可拖动控制条查看。';
}
main().catch(async e=>{window.result={status:'failed',error:String(e),stack:e.stack};document.querySelector('#status').textContent=e.stack;await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});});
</script>'''

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sdk',required=True,type=Path);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--port',type=int,default=47858)
    a=p.parse_args();serve(a.sdk.resolve(),a.materials.resolve(),a.output.resolve(),a.port,html=HTML,texture_notice='Original native SDK texture dimensions, scale 1; no preview downsampling. 9 keys and 16 interpolated non-key positions.')
