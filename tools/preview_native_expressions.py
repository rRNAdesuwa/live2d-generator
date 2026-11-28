"""Actual Core verification of mouth occlusion, brows, pupil contraction and eye replacement."""
from pathlib import Path
import argparse
from preview_native_eyes import HTML as BASE_HTML
from preview_project_nine_view_rig import serve

EXTRA=r'''
 const facialControls=[['ParamMouthOpenY','mouth_open'],['ParamMouthForm','mouth_form'],['ParamCheek','cheek'],['ParamPupilSmall','pupil_small'],['ParamEyeSpiral','eye_spiral'],...['L','R'].flatMap(s=>['X','Y','Angle','Form'].map(a=>['ParamBrow'+s+a,'brow_'+s+'_'+a]))];
 const applyFacialUI=()=>{for(const [pid,el]of [...eyeControlIds,...facialControls])p.values[p.ids.indexOf(pid)]=+document.querySelector('#'+el).value;};
 for(const [pid,el]of facialControls)document.querySelector('#'+el).oninput=()=>{p.values[p.ids.indexOf(pid)]=+document.querySelector('#'+el).value;model.update();draw();};
 const previousSetCharacter=window.setCharacterValues;window.setCharacterValues=(x,y,bx,by)=>{previousSetCharacter(x,y,bx,by);applyFacialUI();model.update();draw();};
 document.querySelector('#play_blink').onclick=()=>{cancelAnimationFrame(blinkAnimation);const blink=makeBlink(),player=makeIdle();let last=performance.now(),start=last;const tick=now=>{p.values.set(p.defaultValues);applyFacialUI();player.queue.doUpdateMotion(model,(now-start)/1000);blink.updateParameters(model,Math.min(.05,(now-last)/1000));last=now;model.update();draw();blinkAnimation=requestAnimationFrame(tick);};blinkAnimation=requestAnimationFrame(tick);};
 window.captureExpressionAudit=async()=>{
  const names=['Native_face','Native_neck','Native_topwear','Native_hair_front','Native_hair_back','Native_footwear_LEFT','Native_footwear_RIGHT','Native_mouth','Native_brow_LEFT','Native_brow_RIGHT',...['LEFT','RIGHT'].flatMap(s=>['Native_lash_'+s,'Native_eye_white_'+s,'Native_iris_'+s,'Generic_spiral_'+s]),'Generic_mouth_inner','Generic_tongue','Generic_teeth_upper','Generic_lip_lower','Generic_lip_upper','Generic_cheek_blush_L','Generic_cheek_blush_R'];
  const info=Object.fromEntries(names.map(id=>{const k=d.ids.indexOf(id);if(k<0)throw Error('Missing drawable '+id);return [id,{indices:Array.from(d.indices[k]),uvs:Array.from(d.vertexUvs[k]),texture_index:d.textureIndices[k]}];}));
  const samples=[];const sample=(kind,values,extra={})=>samples.push({kind,values,...extra});
  for(const y of [-30,0,30])for(const x of [-30,0,30])sample('preservation',{ParamAngleX:x,ParamAngleY:y});
  for(const form of [-1,0,1])for(const o of [0,.03,.049,.0495,.05,.065,.08,.14,.35,.75,1])sample('mouth',{ParamMouthOpenY:o,ParamMouthForm:form});
  for(const side of ['L','R'])for(const axis of ['X','Y','Angle','Form'])for(const v of [-1,1])sample('brow',{['ParamBrow'+side+axis]:v});
  for(const v of [-1,1])sample('brow_combined',Object.fromEntries(['L','R'].flatMap(s=>['X','Y','Angle','Form'].map(a=>['ParamBrow'+s+a,v]))));
  for(const small of [0,.25,.5,.75,1])sample('pupil',{ParamPupilSmall:small});
  for(const x of [-1,1])for(const y of [-1,1])sample('pupil_gaze',{ParamPupilSmall:1,ParamEyeBallX:x,ParamEyeBallY:y});
  for(const v of [0,.5,1])sample('cheek',{ParamCheek:v});
  for(const spiral of [0,1])for(const opened of [0,.5,1])for(const x of [-20,0,20])sample('spiral',{ParamEyeSpiral:spiral,ParamEyeLOpen:opened,ParamEyeROpen:opened,ParamAngleX:x});
  for(const x of [-30,30])for(const y of [-30,30])for(const z of [-30,30])for(const spiral of [0,1])sample('combined',{ParamAngleX:x,ParamAngleY:y,ParamAngleZ:z,ParamBodyAngleX:x/3,ParamBodyAngleY:y/3,ParamBodyAngleZ:z/3,ParamBreath:1,ParamClothSway:.7,ParamMouthOpenY:.65,ParamMouthForm:1,ParamPupilSmall:1,ParamEyeSpiral:spiral,ParamCheek:1,ParamBrowLY:.5,ParamBrowRY:.5});
  for(let frame=0;frame<90;frame++){const t=frame/30,open=.5-.5*Math.cos(t*2*Math.PI),phase=t%1,eye=phase<.12?1-phase/.12:phase<.17?0:phase<.37?(phase-.17)/.20:1;sample('continuous',{ParamAngleX:20*Math.sin(t*2*Math.PI/3),ParamAngleY:10*Math.sin(t*2*Math.PI/1.5),ParamAngleZ:15*Math.sin(t*2*Math.PI/3),ParamMouthOpenY:open,ParamMouthForm:.5,ParamEyeLOpen:eye,ParamEyeROpen:eye,ParamPupilSmall:frame>45?1:0,ParamEyeSpiral:frame>=60?1:0,ParamCheek:.5,ParamBreath:open},{frame,time:t});}
  window.setRollPose({});const base=d.vertexPositions.map(v=>Array.from(v));
  const area=(v,a,b,c)=>(v[2*b]-v[2*a])*(v[2*c+1]-v[2*a+1])-(v[2*b+1]-v[2*a+1])*(v[2*c]-v[2*a]);
  const states=[];let nonfinite=0,flipped=0;
  for(let i=0;i<samples.length;i++){
   const s=samples[i];window.setRollPose(s.values);
   for(let k=0;k<d.count;k++){const v=d.vertexPositions[k],ix=d.indices[k];for(const q of v)if(!Number.isFinite(q))nonfinite++;for(let n=0;n<ix.length;n+=3)if(area(base[k],ix[n],ix[n+1],ix[n+2])*area(v,ix[n],ix[n+1],ix[n+2])<-1e-12)flipped++;}
   const meshes=Object.fromEntries(names.map(id=>[id,Array.from(d.vertexPositions[d.ids.indexOf(id)])]));
   const opacities=Object.fromEntries(names.map(id=>[id,d.opacities[d.ids.indexOf(id)]]));const nativeOrders=model.getRenderOrders();const orders=Object.fromEntries(names.map(id=>[id,nativeOrders[d.ids.indexOf(id)]]));
   const name=s.kind==='continuous'?'expression_motion_'+String(s.frame).padStart(3,'0'):'expression_'+String(i).padStart(3,'0');
   eyeView();await eyeCapture(name+'_face');
   if(s.kind==='combined'||s.kind==='continuous'){view(true);await eyeCapture(name+'_head');}
   states.push({...s,name,meshes,opacities,render_orders:orders,x:s.values.ParamAngleX||0,y:s.values.ParamAngleY||0,z:s.values.ParamAngleZ||0,bx:s.values.ParamBodyAngleX||0,by:s.values.ParamBodyAngleY||0,bz:s.values.ParamBodyAngleZ||0});
   await new Promise(r=>setTimeout(r,30));
  }
  window.setRollPose({});view(true);
  const result={status:'rendered_actual_official_Core_and_Framework',kind:'native_expression_audit',model_sha256:materials.model_sha256,states:states.length,mesh_info:info,geometry:states,textures,nonfinite,flipped_triangles:flipped,source_pixels_modified:false,visual_acceptance:false};
  await fetch('/result',{method:'POST',body:JSON.stringify(result)});window.result=result;return result;
 };
 if(new URLSearchParams(location.search).has('expressionaudit')){window.result={status:'loading'};await window.captureExpressionAudit();}
'''
HTML=BASE_HTML.replace("has('eyeaudit'))window.result=","has('eyeaudit')||new URLSearchParams(location.search).has('expressionaudit'))window.result=")
HTML=HTML.replace(' let animationId=0,animationStart=0;',EXTRA+'\n let animationId=0,animationStart=0;')
control_defs=[('张嘴','mouth_open',0,1,.01),('嘴角','mouth_form',-1,1,.01),('腮红','cheek',0,1,.01),('瞳孔缩小','pupil_small',0,1,.01),('圈圈眼','eye_spiral',0,1,1)]
for side,label in [('L','左眉'),('R','右眉')]:
    for axis,title in [('X','左右'),('Y','高低'),('Angle','角度'),('Form','弯曲')]:control_defs.append((label+title,'brow_'+side+'_'+axis,-1,1,.01))
controls=''.join('<label>'+label+' <input id="'+el+'" type="range" min="'+str(lo)+'" max="'+str(hi)+'" step="'+str(step)+'" value="0"></label>' for label,el,lo,hi,step in control_defs)
HTML=HTML.replace('<pre id="status">',controls+'<pre id="status">')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sdk',required=True,type=Path);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--port',required=True,type=int);a=p.parse_args()
    serve(a.sdk.resolve(),a.materials.resolve(),a.output.resolve(),a.port,html=HTML,texture_notice='Actual Core expressions and unchanged character textures; indexed generic mouth, cheek, spiral art.')
