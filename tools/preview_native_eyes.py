"""Render real eyelid, clipped iris, and coupled-head states with official Core."""
from pathlib import Path
import argparse
from preview_breathing_joint import HTML as BASE_HTML
from preview_project_nine_view_rig import serve

EXTRA=r'''
 const eyeControlIds=[['ParamEyeLOpen','eye_l'],['ParamEyeROpen','eye_r'],['ParamEyeLSmile','smile_l'],['ParamEyeRSmile','smile_r'],['ParamEyeBallX','gaze_x'],['ParamEyeBallY','gaze_y']];
 for(const [pid,el]of eyeControlIds)document.querySelector('#'+el).oninput=()=>{p.values[p.ids.indexOf(pid)]=+document.querySelector('#'+el).value;model.update();draw();};
 const Blink=req('effect/cubismeyeblink').CubismEyeBlink;
 function makeBlink(){const blink=Blink.create();blink.setParameterIds(['ParamEyeLOpen','ParamEyeROpen'].map(id=>FW.getIdManager().getId(id)));blink.setBlinkingInterval(3);blink.setBlinkingSetting(.12,.05,.20);return blink;}
 let blinkAnimation=0;
 document.querySelector('#play_blink').onclick=()=>{cancelAnimationFrame(blinkAnimation);const blink=makeBlink(),player=makeIdle();let last=performance.now(),start=last;const tick=now=>{p.values.set(p.defaultValues);player.queue.doUpdateMotion(model,(now-start)/1000);blink.updateParameters(model,Math.min(.05,(now-last)/1000));last=now;model.update();draw();blinkAnimation=requestAnimationFrame(tick);};blinkAnimation=requestAnimationFrame(tick);};
 document.querySelector('#stop_blink').onclick=()=>cancelAnimationFrame(blinkAnimation);
 function eyeView(){const m=matrix.getArray();m[0]=m[5]=20;m[12]=-20*(627/1280-.5);m[13]=-20*(.5-211/1280);renderer.setMvpMatrix(matrix);draw();}
 document.querySelector('#show_eyes').onclick=eyeView;
 async function eyeCapture(name){const body=canvas.toDataURL('image/png').split(',')[1];for(let attempt=0;attempt<3;attempt++){try{const response=await fetch('/capture/'+name+'.png',{method:'POST',body});await response.text();if(!response.ok)throw Error('Capture HTTP '+response.status);return;}catch(error){if(attempt===2)throw error;await new Promise(r=>setTimeout(r,150));}}}
 window.captureEyeAudit=async()=>{
  const names=['Native_face','Native_neck','Native_topwear','Native_hair_front','Native_hair_back','Native_footwear_LEFT','Native_footwear_RIGHT',...['LEFT','RIGHT'].flatMap(s=>['Native_lash_'+s,'Native_eye_white_'+s,'Native_iris_'+s])];
  const info=Object.fromEntries(names.map(id=>{const k=d.ids.indexOf(id);return [id,{indices:Array.from(d.indices[k]),uvs:Array.from(d.vertexUvs[k]),texture_index:d.textureIndices[k]}];}));
  const samples=[];const sample=(kind,values,extra={})=>samples.push({kind,values,...extra});
  for(const y of [-30,0,30])for(const x of [-30,0,30])sample('preservation',{ParamAngleX:x,ParamAngleY:y});
  for(const v of [1,.85,2/3,.5,1/3,.16,.06,.03,0])sample('blink_symmetric',{ParamEyeLOpen:v,ParamEyeROpen:v});
  for(const side of ['L','R'])for(const v of [.5,0])sample('wink',{['ParamEye'+side+'Open']:v});
  for(const s of [0,.5,1])for(const o of [1,.5,0])sample('smile',{ParamEyeLSmile:s,ParamEyeRSmile:s,ParamEyeLOpen:o,ParamEyeROpen:o});
  for(const y of [-1,0,1])for(const x of [-1,0,1])for(const o of [1,.5])sample('gaze',{ParamEyeBallX:x,ParamEyeBallY:y,ParamEyeLOpen:o,ParamEyeROpen:o});
  for(const x of [-30,30])for(const y of [-30,30])for(const z of [-30,30])for(const o of [0,.4,1])sample('combined',{ParamAngleX:x,ParamAngleY:y,ParamAngleZ:z,ParamBodyAngleX:x/3,ParamBodyAngleY:y/3,ParamBodyAngleZ:z/3,ParamBreath:1,ParamClothSway:.7,ParamEyeLOpen:o,ParamEyeROpen:o,ParamEyeBallX:x/30,ParamEyeBallY:y/30});
  for(let frame=0;frame<60;frame++){const t=frame/30,phase=t%1,o=phase<.12?1-phase/.12:phase<.17?0:phase<.37?(phase-.17)/.2:1;sample('continuous',{ParamEyeLOpen:o,ParamEyeROpen:o,ParamAngleX:25*Math.sin(t*Math.PI),ParamAngleY:15*Math.sin(2*t*Math.PI),ParamAngleZ:20*Math.sin(t*Math.PI/2),ParamBreath:.5},{frame,time:t});}
  window.setRollPose({});const base=d.vertexPositions.map(v=>Array.from(v));
  const area=(v,a,b,c)=>(v[2*b]-v[2*a])*(v[2*c+1]-v[2*a+1])-(v[2*b+1]-v[2*a+1])*(v[2*c]-v[2*a]);
  const states=[];let nonfinite=0,flipped=0;
  for(let i=0;i<samples.length;i++){
   const s=samples[i];window.setRollPose(s.values);
   for(let k=0;k<d.count;k++){const v=d.vertexPositions[k],ix=d.indices[k];for(const q of v)if(!Number.isFinite(q))nonfinite++;for(let n=0;n<ix.length;n+=3)if(area(base[k],ix[n],ix[n+1],ix[n+2])*area(v,ix[n],ix[n+1],ix[n+2])<-1e-12)flipped++;}
   const meshes=Object.fromEntries(names.map(id=>[id,Array.from(d.vertexPositions[d.ids.indexOf(id)])]));
   const opacities=Object.fromEntries(names.map(id=>[id,d.opacities[d.ids.indexOf(id)]]));
   const name=s.kind==='continuous'?'eye_motion_'+String(s.frame).padStart(3,'0'):'eye_'+String(i).padStart(3,'0');
   eyeView();await eyeCapture(name+'_eyes');
   if(s.kind==='combined'||s.kind==='continuous'||s.kind==='blink_symmetric'){view(true);await eyeCapture(name+'_head');}
   states.push({...s,name,meshes,opacities,x:s.values.ParamAngleX||0,y:s.values.ParamAngleY||0,z:s.values.ParamAngleZ||0});
   await new Promise(r=>setTimeout(r,30));
  }
  // Exercise the real SDK effect independently; do not claim the deterministic samples are the effect.
  const automatic=makeBlink();automatic.setBlinkingInterval(.5);const automaticValues=[];
  for(let i=0;i<36;i++){p.values.set(p.defaultValues);automatic.updateParameters(model,1/60);model.update();automaticValues.push({time:i/60,left:p.values[p.ids.indexOf('ParamEyeLOpen')],right:p.values[p.ids.indexOf('ParamEyeROpen')]});}
  window.setRollPose({});view(true);
  const result={status:'rendered_actual_official_Core_and_Framework',kind:'native_eye_binding_audit',model_sha256:materials.model_sha256,states:states.length,mesh_info:info,geometry:states,textures,nonfinite,flipped_triangles:flipped,automatic_blink_engine:'Official CubismEyeBlink; interval .5 for bounded exercise, .12 close / .05 hold / .20 reopen seconds',automatic_blink_values:automaticValues,source_pixels_modified:false,visual_acceptance:false};
  await fetch('/result',{method:'POST',body:JSON.stringify(result)});window.result=result;return result;
 };
 if(new URLSearchParams(location.search).has('eyeaudit')){window.result={status:'loading'};await window.captureEyeAudit();}
'''
HTML=BASE_HTML.replace("has('breathaudit'))window.result={status:'loading'};","has('breathaudit')||new URLSearchParams(location.search).has('eyeaudit'))window.result={status:'loading'};")
HTML=HTML.replace(' let animationId=0,animationStart=0;',EXTRA+'\n let animationId=0,animationStart=0;')
controls=''.join('<label>'+label+' <input id="'+el+'" type="range" min="'+str(lo)+'" max="1" step="0.01" value="'+str(default)+'"></label>' for label,el,lo,default in [('左眼开合','eye_l',0,1),('右眼开合','eye_r',0,1),('左眼笑意','smile_l',0,0),('右眼笑意','smile_r',0,0),('视线左右','gaze_x',-1,0),('视线上下','gaze_y',-1,0)])
HTML=HTML.replace('<pre id="status">',controls+'<p><button id="show_eyes">眼部近景</button><button id="play_blink">自动眨眼与呼吸</button><button id="stop_blink">停止</button></p><pre id="status">')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sdk',required=True,type=Path);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--port',required=True,type=int);a=p.parse_args()
    serve(a.sdk.resolve(),a.materials.resolve(),a.output.resolve(),a.port,html=HTML,texture_notice='Original atlas, actual Core eyelid geometry and iris masks; official automatic blinking and breathing.')
