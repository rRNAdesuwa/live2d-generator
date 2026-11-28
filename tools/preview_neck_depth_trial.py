"""Render neck attachment using real Core coordinates, not a drawn joint proxy."""
from pathlib import Path
import argparse
from preview_joint_roll import HTML as BASE_HTML
from preview_project_nine_view_rig import serve

EXTRA=r'''
 let neckIsolation=false;
 function neckView(){const m=matrix.getArray();const scale=10.5;m[0]=m[5]=scale;m[12]=-scale*(629/1280-.5);m[13]=-scale*(.5-245/1280);renderer.setMvpMatrix(matrix);draw();}
 window.captureNeckDepth=async()=>{
  const names=['Native_face','Native_neck','Native_topwear','Native_hair_front','Native_hair_back','Native_footwear_LEFT','Native_footwear_RIGHT'];
  const info=Object.fromEntries(names.map(id=>{const k=d.ids.indexOf(id);return [id,{indices:Array.from(d.indices[k]),uvs:Array.from(d.vertexUvs[k]),texture_index:d.textureIndices[k]}];}));
  const samples=[];
  for(const y of [-30,-15,0,15,30])for(const x of [-30,-15,0,15,30])samples.push({kind:'xy_grid',values:{ParamAngleX:x,ParamAngleY:y}});
  for(const z of [-30,30])for(const x of [-30,30])for(const y of [-30,30])for(const sign of [-1,1])samples.push({kind:'combined_body',values:{ParamAngleX:x,ParamAngleY:y,ParamAngleZ:z,ParamBodyAngleX:sign*10,ParamBodyAngleY:sign*10,ParamBodyAngleZ:sign*10,ParamBreath:1}});
  for(const x of [-30,0,30])samples.push({kind:'isolated',values:{ParamAngleX:x}});
  for(let i=0;i<60;i++){const t=i/60*2*Math.PI;samples.push({kind:'continuous',frame:i,values:{ParamAngleX:30*Math.sin(t),ParamAngleY:20*Math.sin(2*t),ParamAngleZ:15*Math.sin(t+.7),ParamBreath:.5-.5*Math.cos(2*t)}});}
  window.setRollPose({});const rest=d.vertexPositions.map(v=>Array.from(v));
  const area=(v,a,b,c)=>(v[2*b]-v[2*a])*(v[2*c+1]-v[2*a+1])-(v[2*b+1]-v[2*a+1])*(v[2*c]-v[2*a]);
  const states=[];let nonfinite=0,flipped=0;
  async function capture(name){const response=await fetch('/capture/'+name+'.png',{method:'POST',body:canvas.toDataURL('image/png').split(',')[1]});await response.text();if(!response.ok)throw Error('Capture '+response.status);}
  for(let i=0;i<samples.length;i++){
   const s=samples[i];neckIsolation=s.kind==='isolated';window.setRollPose(s.values);
   for(let k=0;k<d.count;k++){const v=d.vertexPositions[k],ix=d.indices[k];for(const q of v)if(!Number.isFinite(q))nonfinite++;for(let n=0;n<ix.length;n+=3)if(area(rest[k],ix[n],ix[n+1],ix[n+2])*area(v,ix[n],ix[n+1],ix[n+2])<-1e-12)flipped++;}
   const name='neck_'+String(i).padStart(3,'0');neckView();await capture(name);
   if(s.kind==='combined_body'||s.kind==='continuous'){view(false);await capture(name+'_full');}
   states.push({...s,name,meshes:Object.fromEntries(names.map(id=>[id,Array.from(d.vertexPositions[d.ids.indexOf(id)])]))});
   await new Promise(r=>setTimeout(r,25));
  }
  neckIsolation=false;window.setRollPose({});neckView();
  const result={status:'rendered_actual_official_Core_and_Framework',kind:'neck_depth_trial',model_sha256:materials.model_sha256,states:states.length,mesh_info:info,geometry:states,textures,nonfinite,flipped_triangles:flipped,visual_acceptance:false,anatomical_occiput_verified:false};
  const response=await fetch('/result',{method:'POST',body:JSON.stringify(result)});await response.text();if(!response.ok)throw Error('Result save');window.result=result;return result;
 };
 if(new URLSearchParams(location.search).has('neckdepth')){window.result={status:'loading'};await window.captureNeckDepth();}
'''
HTML=BASE_HTML.replace(' let animationId=0,animationStart=0;',EXTRA+'\n let animationId=0,animationStart=0;')
# Use a window property: draw() is invoked before the inserted audit block initializes.
HTML=HTML.replace('let neckIsolation=false;','window.neckIsolation=false;').replace("neckIsolation=s.kind", "window.neckIsolation=s.kind").replace('neckIsolation=false;window.setRollPose', 'window.neckIsolation=false;window.setRollPose')
HTML=HTML.replace("if(new URLSearchParams(location.search).has('isolate'))for", "if(window.neckIsolation||new URLSearchParams(location.search).has('isolate'))for")
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sdk',required=True,type=Path);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--port',required=True,type=int)
    a=p.parse_args();serve(a.sdk.resolve(),a.materials.resolve(),a.output.resolve(),a.port,html=HTML,texture_notice='Actual Core neck-depth trial, unchanged source textures. Depth is an assumed value, not anatomical reconstruction.')
