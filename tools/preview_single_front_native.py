"""Actual Core preview of the fresh single-front native head/body experiment."""
from pathlib import Path
import argparse
from preview_head_hair_xy import HTML as HAIR_HTML
from preview_project_nine_view_rig import serve

CONTROLS='''<p><label><input id="linkbody" type="checkbox" checked style="width:auto">身体轻微跟随</label></p><label>身体左右 <input id="bx" type="range" min="-10" max="10" step="0.1" value="0"></label><label>身体前后 <input id="by" type="range" min="-10" max="10" step="0.1" value="0"></label><p><button id="show_head">查看头部</button> <button id="show_full">查看全身</button></p>'''
SETUP=r'''
 let bodyX=0,bodyY=0;
 if(materials.body_follows_head_in_model){const link=document.querySelector('#linkbody');link.checked=false;link.disabled=true;link.parentElement.append('（已内置于模型）');}
 window.setCharacterValues=(x,y,bx,by)=>{
  p.values.set(p.defaultValues);
  for(const [id,v]of [['ParamAngleX',x],['ParamAngleY',y],['ParamBodyAngleX',bx],['ParamBodyAngleY',by]]){const idx=p.ids.indexOf(id);if(idx<0)throw Error('Missing '+id);p.values[idx]=v;}
  model.update();draw();bodyX=bx;bodyY=by;
  for(const [id,v]of [['x',x],['y',y],['bx',bx],['by',by]])document.querySelector('#'+id).value=v;
  document.querySelector('#xv').value=x.toFixed(1);document.querySelector('#yv').value=y.toFixed(1);
 };
 window.setHeadValues=(x,y)=>{const linked=document.querySelector('#linkbody').checked;window.setCharacterValues(x,y,linked?x/30*8:bodyX,linked?y/30*5:bodyY);};
 for(const id of ['bx','by'])document.querySelector('#'+id).oninput=()=>{document.querySelector('#linkbody').checked=false;window.setCharacterValues(+document.querySelector('#x').value,+document.querySelector('#y').value,+document.querySelector('#bx').value,+document.querySelector('#by').value);};
 function view(head){const m=matrix.getArray();m[0]=m[5]=head?5.5:1.88;m[12]=m[13]=0;if(head){const focus=materials.head_focus||[640,210];m[12]=-5.5*(focus[0]/1280-.5);m[13]=-5.5*(.5-focus[1]/1280);}renderer.setMvpMatrix(matrix);draw();}
 document.querySelector('#show_head').onclick=()=>view(true);document.querySelector('#show_full').onclick=()=>view(false);
 if(new URLSearchParams(location.search).has('head'))view(true);
 window.captureAttachmentGeometry=async()=>{
  const names=['Native_face','Native_neck','Native_hair_front','Native_hair_back'],states=[];
  for(const y of [-30,0,30])for(const x of [-30,0,30]){
   window.setCharacterValues(x,y,0,0);
   states.push({x,y,meshes:Object.fromEntries(names.map(id=>{const k=d.ids.indexOf(id);if(k<0)throw Error('Missing attachment mesh '+id);return [id,Array.from(d.vertexPositions[k])];}))});
  }
  window.setCharacterValues(0,0,0,0);
  const result={status:'rendered_actual_official_Core_and_Framework',kind:'actual_attachment_geometry',states:states.length,geometry:states,model_sha256:materials.model_sha256,coordinate_system:'Core model coordinates; exported pixels_per_unit 1280 and centered canvas'};
  await fetch('/result',{method:'POST',body:JSON.stringify(result)});window.result=result;return result;
 };
 if(new URLSearchParams(location.search).has('geometry')){window.result={status:'loading'};window.captureAttachmentGeometry();}
 window.captureBodyStates=async()=>{
  const states=[];for(const axis of ['X','Y'])for(const value of [-10,-5,0,5,10]){
   const bx=axis==='X'?value:0,by=axis==='Y'?value:0;window.setCharacterValues(0,0,bx,by);
   const name='body_'+axis+'_'+(value<0?'m':'p')+Math.abs(value);
   await fetch('/capture/'+name+'.png',{method:'POST',body:canvas.toDataURL('image/png').split(',')[1]});states.push({name,bx,by});
  }
  const result={status:'rendered_actual_official_Core_and_Framework',kind:'native_body_rotation',states:states.length,frames:states,texture_downsampled:false};
  await fetch('/result',{method:'POST',body:JSON.stringify(result)});window.result=result;return result;
 };
 if(new URLSearchParams(location.search).has('body')){window.result={status:'loading'};window.captureBodyStates();}
'''
HTML=HAIR_HTML.replace('头部与头发转动','头部与身体转动').replace('<pre id="status">',CONTROLS+'<pre id="status">').replace(' let animationId=0,animationStart=0;',SETUP+'\n let animationId=0,animationStart=0;')
HTML=HTML.replace('samples.push({name,x,y});','samples.push({name,x,y,body_x:bodyX,body_y:bodyY});').replace("kind:'continuous_head_hair_motion'","kind:'continuous_native_head_body_motion'")
HTML=HTML.replace('samples=[];let flipped=0,invalid=0;','samples=[],motionDeltas={};let flipped=0,invalid=0;')
HTML=HTML.replace('const v=d.vertexPositions[m],idx=d.indices[m];','const v=d.vertexPositions[m],idx=d.indices[m];let maxDelta=0;for(let k=0;k<v.length;k+=2)maxDelta=Math.max(maxDelta,Math.hypot(v[k]-base[m][k],v[k+1]-base[m][k+1])*1280);motionDeltas[d.ids[m]]=Math.max(motionDeltas[d.ids[m]]||0,maxDelta);')
HTML=HTML.replace('flipped_triangles:flipped,nonfinite:invalid,texture_downsampled:false','flipped_triangles:flipped,nonfinite:invalid,max_vertex_delta_canvas:motionDeltas,body_follows_head_in_model:!!materials.body_follows_head_in_model,texture_downsampled:false')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sdk',required=True,type=Path);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--port',type=int,default=47870)
    a=p.parse_args();serve(a.sdk.resolve(),a.materials.resolve(),a.output.resolve(),a.port,html=HTML,texture_notice='Actual Cubism Core render; original native-resolution textures, separate head and body parameters.')
