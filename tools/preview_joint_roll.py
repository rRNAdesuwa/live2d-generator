"""Actual Core head XYZ/body combination checks for the shared rotation pivot."""
from pathlib import Path
import argparse
from preview_head_neck_attachment import HTML as BASE_HTML
from preview_project_nine_view_rig import serve

EXTRA=r'''
 window.setRollPose=values=>{
  p.values.set(p.defaultValues);
  for(const [id,value]of Object.entries(values)){const k=p.ids.indexOf(id);if(k<0)throw Error('Missing '+id);p.values[k]=value;}
  model.update();draw();
 };
 window.captureRollAudit=async()=>{
  const names=['Native_face','Native_neck','Native_topwear','Native_hair_front','Native_hair_back','Native_footwear_LEFT','Native_footwear_RIGHT'];
  const info=Object.fromEntries(names.map(id=>{const k=d.ids.indexOf(id);return [id,{indices:Array.from(d.indices[k]),uvs:Array.from(d.vertexUvs[k]),texture_index:d.textureIndices[k]}];}));
  const samples=[];
  for(const z of [0,-30,30])for(const y of [-30,0,30])for(const x of [-30,0,30])samples.push({kind:z===0?'xy_preservation':'xyz_grid',x,y,z,bx:0,by:0,bz:0});
  for(const z of [-15,15])samples.push({kind:'nonkey_roll',x:0,y:0,z,bx:0,by:0,bz:0});
  for(const z of [-30,30])for(const y of [-30,30])for(const x of [-30,30])for(const sign of [-1,1])samples.push({kind:'combined_body',x,y,z,bx:sign*10,by:sign*10,bz:sign*10});
  for(let i=0;i<120;i++){const t=i/120*2*Math.PI;samples.push({kind:'continuous',frame:i,x:30*Math.sin(t),y:20*Math.sin(2*t),z:30*Math.sin(t+.7),bx:0,by:0,bz:0});}
  const states=[];let nonfinite=0,flipped=0;
  window.setRollPose({});const rest=d.vertexPositions.map(v=>Array.from(v));
  const area=(v,a,b,c)=>(v[2*b]-v[2*a])*(v[2*c+1]-v[2*a+1])-(v[2*b+1]-v[2*a+1])*(v[2*c]-v[2*a]);
  for(let i=0;i<samples.length;i++){
   const s=samples[i];window.setRollPose({ParamAngleX:s.x,ParamAngleY:s.y,ParamAngleZ:s.z,ParamBodyAngleX:s.bx,ParamBodyAngleY:s.by,ParamBodyAngleZ:s.bz});
   for(let k=0;k<d.count;k++){
    const v=d.vertexPositions[k],ix=d.indices[k];for(const q of v)if(!Number.isFinite(q))nonfinite++;
    for(let n=0;n<ix.length;n+=3)if(area(rest[k],ix[n],ix[n+1],ix[n+2])*area(v,ix[n],ix[n+1],ix[n+2])<-1e-12)flipped++;
   }
   const meshes=Object.fromEntries(names.map(id=>[id,Array.from(d.vertexPositions[d.ids.indexOf(id)])]));
   const name=s.kind==='continuous'?'motion_'+String(s.frame).padStart(3,'0'):'roll_'+String(i).padStart(3,'0');
   view(true);await fetch('/capture/'+name+'_head.png',{method:'POST',body:canvas.toDataURL('image/png').split(',')[1]});
   if(s.kind==='continuous'||s.kind==='combined_body'){
    view(false);await fetch('/capture/'+name+'_full.png',{method:'POST',body:canvas.toDataURL('image/png').split(',')[1]});
   }
   states.push({...s,name,meshes});
  }
  window.setRollPose({});view(true);
  const result={status:'rendered_actual_official_Core_and_Framework',kind:'shared_joint_xyz_body_audit',model_sha256:materials.model_sha256,states:states.length,mesh_info:info,geometry:states,textures,nonfinite,flipped_triangles:flipped,coordinate_system:'Core model coordinates; 1280 pixels/unit centered canvas',visual_acceptance:false};
  await fetch('/result',{method:'POST',body:JSON.stringify(result)});window.result=result;return result;
 };
 if(new URLSearchParams(location.search).has('rollaudit')){window.result={status:'loading'};await window.captureRollAudit();}
'''
HTML=BASE_HTML.replace(' let animationId=0,animationStart=0;',EXTRA+'\n let animationId=0,animationStart=0;')
HTML=HTML.replace('<pre id="status">','<label>头部侧倾 <input id="hz" type="range" min="-30" max="30" step="0.1" value="0"></label><label>身体侧倾 <input id="bz" type="range" min="-10" max="10" step="0.1" value="0"></label><pre id="status">')
HTML=HTML.replace('model.update();draw();bodyX=bx;bodyY=by;',"for(const [id,el]of [['ParamAngleZ','hz'],['ParamBodyAngleZ','bz']])p.values[p.ids.indexOf(id)]=+document.querySelector('#'+el).value;model.update();draw();bodyX=bx;bodyY=by;")
HTML=HTML.replace("for(const id of ['bx','by'])","for(const id of ['bx','by','hz','bz'])")
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sdk',required=True,type=Path);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--port',required=True,type=int)
    a=p.parse_args();serve(a.sdk.resolve(),a.materials.resolve(),a.output.resolve(),a.port,html=HTML,texture_notice='Actual Core head XYZ and body composition, original atlas textures.')
