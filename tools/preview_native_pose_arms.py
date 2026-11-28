"""Render pose switches, intermediate arm swings and exported gesture motions."""
from pathlib import Path
import argparse
import json

from preview_native_secondary import HTML as BASE_HTML
from preview_project_nine_view_rig import serve

EXTRA = r'''
 const underlyingPoseSetter=window.setRollPose;
 window.setRollPose=values=>{const v={...values};if('ParamArmPose'in v)v.ParamArmPose=Math.max(0,Math.min(3,Math.round(v.ParamArmPose)));underlyingPoseSetter(v);};
 function upperView(){const m=matrix.getArray();m[0]=m[5]=3.5;m[12]=0;m[13]=-3.5*(.5-370/1280);renderer.setMvpMatrix(matrix);draw();}
 for(const [id,el]of [['ParamArmPose','arm_pose'],['ParamArmL','arm_l'],['ParamArmR','arm_r']])document.querySelector('#'+el).oninput=()=>{
  p.values[p.ids.indexOf(id)]=id==='ParamArmPose'?Math.round(+document.querySelector('#'+el).value):+document.querySelector('#'+el).value;model.update();upperView();
 };
 window.capturePoseArms=async()=>{
  const motionOnly=new URLSearchParams(location.search).has('motionaudit');
  const protectedIds=['Native_face','Native_neck','Native_topwear','Native_hair_front','Native_hair_back','Native_footwear_LEFT','Native_footwear_RIGHT'];
  const armIds=poseBindings.records.map(r=>r.id),lookup=Object.fromEntries(poseBindings.records.map(r=>[r.id,r]));
  const meshInfo=Object.fromEntries([...armIds,'Native_topwear'].map(id=>{const k=d.ids.indexOf(id);if(k<0)throw Error('Missing mesh '+id);return[id,{indices:Array.from(d.indices[k]),uvs:Array.from(d.vertexUvs[k]),texture_index:d.textureIndices[k]}];}));
  window.setRollPose({});const rest=d.vertexPositions.map(v=>Array.from(v));
  const area=(v,a,b,c)=>(v[2*b]-v[2*a])*(v[2*c+1]-v[2*a+1])-(v[2*b+1]-v[2*a+1])*(v[2*c]-v[2*a]);
  const positions=ids=>Object.fromEntries(ids.map(id=>[id,Array.from(d.vertexPositions[d.ids.indexOf(id)])]));
  const delta=(a,b,indices=null)=>{let maximum=0;for(const i of indices||Array.from({length:a.length/2},(_,i)=>i))maximum=Math.max(maximum,Math.hypot(a[2*i]-b[2*i],a[2*i+1]-b[2*i+1])*1280);return maximum;};
  const states=[];let nonfinite=0,flipped=0;const samples=[];
  for(const pose of [0,1,2,3]){
   samples.push({kind:'pose_neutral',values:{ParamArmPose:pose}});
   for(const control of ['ParamArmL','ParamArmR'])for(const value of [-1,-.5,.5,1])samples.push({kind:'arm_swing',values:{ParamArmPose:pose,[control]:value}});
   for(const sign of [-1,1])samples.push({kind:'combined',values:{ParamArmPose:pose,ParamArmL:sign,ParamArmR:-sign,ParamAngleX:30*sign,ParamAngleY:-30*sign,ParamAngleZ:30*sign,ParamBodyAngleX:10*sign,ParamBodyAngleY:-10*sign,ParamBodyAngleZ:10*sign,ParamBreath:1,ParamClothSway:sign}});
   for(const [x,y]of [[-15,15],[15,-15]])samples.push({kind:'head_intermediate',values:{ParamArmPose:pose,ParamAngleX:x,ParamAngleY:y}});
  }
  function measure(values){
   const pose=Math.round(values.ParamArmPose||0);window.setRollPose({...values,ParamArmL:0,ParamArmR:0});const base=positions([...protectedIds,...armIds]);
   window.setRollPose(values);
   for(let k=0;k<d.count;k++){const v=d.vertexPositions[k],ix=d.indices[k];for(const q of v)if(!Number.isFinite(q))nonfinite++;for(let n=0;n<ix.length;n+=3)if(area(rest[k],ix[n],ix[n+1],ix[n+2])*area(v,ix[n],ix[n+1],ix[n+2])<-1e-12)flipped++;}
   const visible=armIds.filter(id=>d.opacities[d.ids.indexOf(id)]>.001),active=armIds.filter(id=>lookup[id].pose_value===pose);
   if(visible.length!==2||visible.some(id=>!active.includes(id)))throw Error('Pose branches not exclusive: '+JSON.stringify({pose,visible}));
   return {pose,visible,opacity:Object.fromEntries(armIds.map(id=>[id,d.opacities[d.ids.indexOf(id)]])),
    protected_delta_px:Object.fromEntries(protectedIds.map(id=>[id,delta(d.vertexPositions[d.ids.indexOf(id)],base[id])])),
    shoulder_delta_px:Object.fromEntries(active.map(id=>[id,delta(d.vertexPositions[d.ids.indexOf(id)],base[id],lookup[id].protected_vertex_indices)])),
    arm_delta_px:Object.fromEntries(active.map(id=>[id,delta(d.vertexPositions[d.ids.indexOf(id)],base[id])]))};
  }
  for(let i=0;i<(motionOnly?0:samples.length);i++){
   const s=samples[i],metrics=measure(s.values),name='pose_'+String(i).padStart(3,'0');
   upperView();await eyeCapture(name+'_upper');if(s.kind==='pose_neutral'||s.kind==='combined'){view(false);await eyeCapture(name+'_full');}
   states.push({...s,name,...metrics,meshes:positions([...armIds,'Native_topwear',...protectedIds.filter(id=>id!=='Native_topwear')])});
  }
  const MC=req('motion/cubismmotion').CubismMotion,Q=req('motion/cubismmotionqueuemanager').CubismMotionQueueManager,motionRuns=[];
  for(const [index,entry]of metadata.FileReferences.Motions.Gestures.entries()){
   const bytes=await(await fetch('/sdk/'+entry.File)).arrayBuffer(),motion=MC.create(bytes,bytes.byteLength,null,null,true),queue=new Q();
   if(!motion)throw Error('Cannot parse exported gesture motion');motion.setEffectIds([],[]);motion.setLoop(true);motion.setLoopFadeIn(false);queue.startMotion(motion,false,0);
   const duration=[2,1.6,2.4][index],rows=[];
   for(let frame=0;frame<=Math.round(duration*30);frame++){
    const t=frame/30;window.setRollPose({});queue.doUpdateMotion(model,t);model.update();
    const values=Object.fromEntries(['ParamArmPose','ParamArmL','ParamArmR'].map(id=>[id,p.values[p.ids.indexOf(id)]]));
    if(Math.abs(values.ParamArmPose-(index+1))>1e-6)throw Error('Gesture visited a different arm pose: '+JSON.stringify({index,frame,values}));
    const metrics=measure(values),name='gesture_'+index+'_'+String(frame).padStart(3,'0');upperView();await eyeCapture(name);
    rows.push({frame,time:t,values,...metrics});
   }
   motionRuns.push({file:entry.File,frames:rows.length,duration,rows,expected_pose:index+1,engine:'Official CubismMotion and CubismMotionQueueManager'});
  }
  // Demonstrate the bounded limitation instead of hiding fractional raw Editor interpolation.
  window.setRollPose({});p.values[p.ids.indexOf('ParamArmPose')]=.4995;model.update();
  const rawFractional={value:.4995,opacity:Object.fromEntries(armIds.map(id=>[id,d.opacities[d.ids.indexOf(id)]])),supported_for_playback:false};
  window.setRollPose({});upperView();
  const result={status:'rendered_actual_official_Core_and_Framework',kind:motionOnly?'actual_native_pose_gestures':'actual_native_pose_arms',model_sha256:materials.model_sha256,
   states:states.length,geometry:states,motion_runs:motionRuns,mesh_info:meshInfo,textures,nonfinite,flipped_triangles:flipped,
   pose_snap_before_Core:true,raw_fractional_transition:rawFractional,texture_downsampled:false,visual_acceptance:false};
  const response=await fetch('/result',{method:'POST',body:JSON.stringify(result)});await response.text();if(!response.ok)throw Error('Save failed');window.result=result;return result;
 };
 if(['poseaudit','motionaudit'].some(key=>new URLSearchParams(location.search).has(key))){window.result={status:'loading'};await window.capturePoseArms();}
'''

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk', required=True, type=Path)
    parser.add_argument('--materials', required=True, type=Path)
    parser.add_argument('--binding-spec', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--port', required=True, type=int)
    args = parser.parse_args()
    spec = json.loads(args.binding_spec.read_text(encoding='utf-8'))
    extra = 'const poseBindings=' + json.dumps(spec) + ';\n' + EXTRA
    html = BASE_HTML.replace(' let animationId=0,animationStart=0;', extra + '\n let animationId=0,animationStart=0;')
    controls = '<label>手臂姿势 <input id="arm_pose" type="range" min="0" max="3" step="1" value="0"></label>'
    controls += ''.join('<label>' + label + '<input id="' + element + '" type="range" min="-1" max="1" step="0.01" value="0"></label>'
                        for label, element in [('左臂摆动', 'arm_l'), ('右臂摆动', 'arm_r')])
    html = html.replace('<pre id="status">', controls + '<pre id="status">')
    serve(args.sdk.resolve(), args.materials.resolve(), args.output.resolve(), args.port, html=html,
          texture_notice='Native pose branches. Integer pose presets; continuous small arm swings. Original atlas resolution.')
