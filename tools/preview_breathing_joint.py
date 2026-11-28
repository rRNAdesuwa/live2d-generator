"""Play the exported Cubism idle motion and audit coupled breathing geometry."""
from pathlib import Path
import argparse
from preview_joint_roll import HTML as BASE_HTML
from preview_project_nine_view_rig import serve

EXTRA=r'''
 if(new URLSearchParams(location.search).has('breathaudit'))window.result={status:'loading'};
 const idleFile=metadata.FileReferences.Motions.Idle[0].File;
 const idleData=await(await fetch('/sdk/'+idleFile)).arrayBuffer();
 const idleSha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',idleData))).map(x=>x.toString(16).padStart(2,'0')).join('');
 const Motion=req('motion/cubismmotion').CubismMotion,Queue=req('motion/cubismmotionqueuemanager').CubismMotionQueueManager;
 function makeIdle(){const motion=Motion.create(idleData,idleData.byteLength,null,null,true);if(!motion)throw Error('Native motion parse failed');motion.setEffectIds([],[]);motion.setLoop(true);motion.setLoopFadeIn(false);const queue=new Queue();queue.startMotion(motion,false,0);return {motion,queue};}
 const idle=makeIdle();let idleAnimation=0,idleStart=0;
 document.querySelector('#play_idle').onclick=()=>{cancelAnimationFrame(idleAnimation);idleStart=performance.now();const player=makeIdle();const tick=now=>{p.values.set(p.defaultValues);player.queue.doUpdateMotion(model,(now-idleStart)/1000);model.update();draw();idleAnimation=requestAnimationFrame(tick);};idleAnimation=requestAnimationFrame(tick);};
 document.querySelector('#stop_idle').onclick=()=>cancelAnimationFrame(idleAnimation);
 window.captureBreathAudit=async()=>{
  const names=['Native_face','Native_neck','Native_topwear','Native_skirt_front','Native_skirt_back','Native_hair_front','Native_hair_back','Native_footwear_LEFT','Native_footwear_RIGHT'];
  const info=Object.fromEntries(names.map(id=>{const k=d.ids.indexOf(id);return [id,{indices:Array.from(d.indices[k]),uvs:Array.from(d.vertexUvs[k]),texture_index:d.textureIndices[k]}];}));
  const query=new URLSearchParams(location.search),seamOnly=query.has('seamonly');
  const samples=[],idleOnly=query.has('idleonly')||seamOnly;
  if(idleOnly)samples.push({kind:'neutral_preservation',x:0,y:0,z:0,bx:0,by:0,bz:0,breath:0,cloth:0});
  if(!idleOnly){
  for(const y of [-30,0,30])for(const x of [-30,0,30])samples.push({kind:'neutral_preservation',x,y,z:0,bx:0,by:0,bz:0,breath:0,cloth:0});
  for(const breath of [0,.5,1])for(const cloth of [-1,0,1])samples.push({kind:'breath_controls',x:0,y:0,z:0,bx:0,by:0,bz:0,breath,cloth});
  for(const x of [-30,30])for(const y of [-30,30])for(const z of [-30,30])for(const sign of [-1,1])samples.push({kind:'combined_body',x,y,z,bx:10*sign,by:10*sign,bz:10*sign,breath:1,cloth:sign});
  }
  for(let frame=0;frame<(seamOnly?25:126);frame++)samples.push({kind:'idle_motion',frame,time:(seamOnly?7.8:0)+frame/15,x:0,y:0,z:0,bx:0,by:0,bz:0,breath:0,cloth:0});
  if(seamOnly)idle.queue.doUpdateMotion(model,0);
  window.setRollPose({});const base=d.vertexPositions.map(v=>Array.from(v));
  const area=(v,a,b,c)=>(v[2*b]-v[2*a])*(v[2*c+1]-v[2*a+1])-(v[2*b+1]-v[2*a+1])*(v[2*c]-v[2*a]);
  const states=[];let nonfinite=0,flipped=0;
  for(let i=0;i<samples.length;i++){
   const s=samples[i];window.setRollPose({ParamAngleX:s.x,ParamAngleY:s.y,ParamAngleZ:s.z,ParamBodyAngleX:s.bx,ParamBodyAngleY:s.by,ParamBodyAngleZ:s.bz,ParamBreath:s.breath,ParamClothSway:s.cloth});
   if(s.kind==='idle_motion'){
    idle.queue.doUpdateMotion(model,s.time);model.update();draw();
    s.breath=p.values[p.ids.indexOf('ParamBreath')];s.cloth=p.values[p.ids.indexOf('ParamClothSway')];s.bz=p.values[p.ids.indexOf('ParamBodyAngleZ')];
   }
   for(let k=0;k<d.count;k++){const v=d.vertexPositions[k],ix=d.indices[k];for(const q of v)if(!Number.isFinite(q))nonfinite++;for(let n=0;n<ix.length;n+=3)if(area(base[k],ix[n],ix[n+1],ix[n+2])*area(v,ix[n],ix[n+1],ix[n+2])<-1e-12)flipped++;}
   const meshes=Object.fromEntries(names.map(id=>[id,Array.from(d.vertexPositions[d.ids.indexOf(id)])]));
   const name=s.kind==='idle_motion'?'idle_'+String(s.frame).padStart(3,'0'):'breath_'+String(i).padStart(3,'0');
   view(true);await fetch('/capture/'+name+'_head.png',{method:'POST',body:canvas.toDataURL('image/png').split(',')[1]});
   view(false);await fetch('/capture/'+name+'_full.png',{method:'POST',body:canvas.toDataURL('image/png').split(',')[1]});
   states.push({...s,name,meshes});
  }
  window.setRollPose({});view(false);
  const result={status:'rendered_actual_official_Core_and_Framework',kind:'actual_native_idle_breath_and_attachment',model_sha256:materials.model_sha256,states:states.length,mesh_info:info,geometry:states,textures,nonfinite,flipped_triangles:flipped,idle_motion_source:idleFile,idle_motion_sha256:idleSha,idle_playback_engine:'Official CubismMotion and CubismMotionQueueManager; no hand-written sine override',coordinate_system:'Core model coordinates; 1280 pixels/unit centered canvas',visual_acceptance:false};
  await fetch('/result',{method:'POST',body:JSON.stringify(result)});window.result=result;return result;
 };
 if(new URLSearchParams(location.search).has('breathaudit')){window.result={status:'loading'};await window.captureBreathAudit();}
'''
HTML=BASE_HTML.replace(' let animationId=0,animationStart=0;',EXTRA+'\n let animationId=0,animationStart=0;')
HTML=HTML.replace('<pre id="status">','<label>呼吸 <input id="breath" type="range" min="0" max="1" step="0.01" value="0"></label><label>服装轻摆 <input id="cloth" type="range" min="-1" max="1" step="0.01" value="0"></label><p><button id="play_idle">播放呼吸待机</button> <button id="stop_idle">停止待机</button></p><pre id="status">')
HTML=HTML.replace("[['ParamAngleZ','hz'],['ParamBodyAngleZ','bz']]","[['ParamAngleZ','hz'],['ParamBodyAngleZ','bz'],['ParamBreath','breath'],['ParamClothSway','cloth']]")
HTML=HTML.replace("['bx','by','hz','bz']","['bx','by','hz','bz','breath','cloth']")
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sdk',required=True,type=Path);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--port',required=True,type=int)
    a=p.parse_args();serve(a.sdk.resolve(),a.materials.resolve(),a.output.resolve(),a.port,html=HTML,texture_notice='Official Cubism idle-motion playback with shared head/neck/body breathing.')
