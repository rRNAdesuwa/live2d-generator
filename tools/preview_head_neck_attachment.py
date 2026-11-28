"""Measure actual exported geometry at head/body combinations and intermediate turns."""
from pathlib import Path
import argparse
from preview_single_front_native import HTML as BASE_HTML
from preview_project_nine_view_rig import serve

EXTRA=r'''
 window.captureJointAudit=async()=>{
  const names=['Native_face','Native_neck','Native_topwear','Native_hair_front','Native_hair_back','Native_footwear_LEFT','Native_footwear_RIGHT'];
  const info=Object.fromEntries(names.map(id=>{const k=d.ids.indexOf(id);return [id,{indices:Array.from(d.indices[k]),uvs:Array.from(d.vertexUvs[k]),texture_index:d.textureIndices[k]}];}));
  const samples=[];
  const isolated=new URLSearchParams(location.search).has('isolate');
  const keys=isolated?[-30,0,30]:[-30,-15,0,15,30];
  for(const y of keys)for(const x of keys)samples.push({kind:'xy_grid',x,y,bx:0,by:0,bz:0});
  if(!isolated){
   for(const y of [-30,30])for(const x of [-30,30])for(const sign of [-1,1])samples.push({kind:'combined_body',x,y,bx:sign*10,by:sign*10,bz:sign*10});
   for(let i=0;i<120;i++){const t=i/120*2*Math.PI;samples.push({kind:'continuous',x:30*Math.sin(t),y:20*Math.sin(2*t),bx:0,by:0,bz:0});}
  }
  const states=[];
  for(let i=0;i<samples.length;i++){
   const s=samples[i];window.setCharacterValues(s.x,s.y,s.bx,s.by);
   const iz=p.ids.indexOf('ParamBodyAngleZ');if(iz>=0)p.values[iz]=s.bz;model.update();draw();
   const meshes=Object.fromEntries(names.map(id=>[id,Array.from(d.vertexPositions[d.ids.indexOf(id)])]));
   const name='joint_'+String(i).padStart(3,'0');
   if(s.kind!=='continuous'||(i-33)%10===0)await fetch('/capture/'+name+'.png',{method:'POST',body:canvas.toDataURL('image/png').split(',')[1]});
   states.push({...s,name,meshes});
  }
  window.setCharacterValues(0,0,0,0);
  const result={status:'rendered_actual_official_Core_and_Framework',kind:'head_neck_joint_audit',diagnostic_hidden_hair:isolated,model_sha256:materials.model_sha256,states:states.length,mesh_info:info,geometry:states,textures,coordinate_system:'Core model coordinates; 1280 pixels/unit centered canvas',visual_acceptance:false};
  await fetch('/result',{method:'POST',body:JSON.stringify(result)});window.result=result;return result;
 };
 if(new URLSearchParams(location.search).has('jointaudit')){window.result={status:'loading'};await window.captureJointAudit();}
'''
HTML=BASE_HTML.replace(' let animationId=0,animationStart=0;',EXTRA+'\n let animationId=0,animationStart=0;')
HTML=HTML.replace('renderer.drawModel();',r'''const hidden=[];
 if(new URLSearchParams(location.search).has('isolate'))for(let k=0;k<d.count;k++)if(/Native_(hair_|headwear|ears_|ear_accessory)/.test(d.ids[k])){hidden.push([k,d.opacities[k]]);d.opacities[k]=0;}
 renderer.drawModel();for(const [k,value]of hidden)d.opacities[k]=value;''')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sdk',required=True,type=Path);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--port',required=True,type=int)
    a=p.parse_args();serve(a.sdk.resolve(),a.materials.resolve(),a.output.resolve(),a.port,html=HTML,texture_notice='Actual Core geometry and native-resolution textures; shared-joint diagnostic.')
