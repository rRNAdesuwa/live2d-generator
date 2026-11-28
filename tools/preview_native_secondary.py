"""Verify all current controls and actual Cubism hair physics in one bounded run."""
from pathlib import Path
import argparse
from preview_native_expressions import HTML as BASE_HTML
from preview_project_nine_view_rig import serve

SETUP=r'''
 const physicsFile=metadata.FileReferences.Physics;if(!physicsFile)throw Error('Missing exported native physics');
 const physicsBytes=await(await fetch('/sdk/'+physicsFile)).arrayBuffer();
 const Physics=req('physics/cubismphysics').CubismPhysics;
 function makePhysics(){const physics=Physics.create(physicsBytes,physicsBytes.byteLength);if(!physics)throw Error('Physics parse failed');return physics;}
 const hairControls=[['ParamHairFront','hair_front'],['ParamHairSide','hair_side'],['ParamHairBack','hair_back']];
 for(const [pid,el]of hairControls)document.querySelector('#'+el).oninput=()=>{p.values[p.ids.indexOf(pid)]=+document.querySelector('#'+el).value;model.update();draw();};
 let hairAnimation=0;
 document.querySelector('#play_hair').onclick=()=>{cancelAnimationFrame(hairAnimation);const phy=makePhysics(),blink=makeBlink(),player=makeIdle();window.setRollPose({});phy.stabilization(model);let last=performance.now(),start=last;const tick=now=>{const t=(now-start)/1000;window.setRollPose({ParamAngleX:25*Math.sin(t*2*Math.PI/4),ParamAngleY:12*Math.sin(t*2*Math.PI/6),ParamAngleZ:15*Math.sin(t*2*Math.PI/4+.5)});applyFacialUI();player.queue.doUpdateMotion(model,t);blink.updateParameters(model,Math.min(.05,(now-last)/1000));phy.evaluate(model,Math.min(.05,(now-last)/1000));last=now;model.update();draw();hairAnimation=requestAnimationFrame(tick);};hairAnimation=requestAnimationFrame(tick);};
 document.querySelector('#stop_hair').onclick=()=>cancelAnimationFrame(hairAnimation);
'''
HTML=BASE_HTML.replace(' window.captureExpressionAudit=async()=>{',SETUP+'\n window.captureExpressionAudit=async()=>{')
HTML=HTML.replace("  for(let frame=0;frame<90;frame++){",r'''
  for(const pid of ['ParamHairFront','ParamHairSide','ParamHairBack'])for(const value of [-1,1])sample('hair_control',{[pid]:value});
  for(const front of [-1,1])for(const side of [-1,1])for(const back of [-1,1])sample('hair_extreme',{ParamHairFront:front,ParamHairSide:side,ParamHairBack:back,ParamAngleX:30,ParamAngleY:-30,ParamAngleZ:30,ParamBreath:1});
  for(let frame=0;frame<120;frame++){const t=frame/30;sample('physics',{ParamAngleX:t<3?25*Math.sin(t*2*Math.PI/3):0,ParamAngleY:t<3?12*Math.sin(t*2*Math.PI/3):0,ParamAngleZ:t<3?15*Math.sin(t*2*Math.PI/3):0,ParamMouthOpenY:.4,ParamMouthForm:.5,ParamBreath:.5},{frame,time:t});}
  for(let frame=0;frame<90;frame++){''')
HTML=HTML.replace('  const states=[];let nonfinite=0,flipped=0;\n  for(let i=0;i<samples.length;i++){',"  const states=[];let nonfinite=0,flipped=0;const actualPhysics=makePhysics();window.setRollPose({});actualPhysics.stabilization(model);\n  for(let i=0;i<samples.length;i++){")
HTML=HTML.replace('   const s=samples[i];window.setRollPose(s.values);',"   const s=samples[i];window.setRollPose(s.values);if(s.kind==='physics'){actualPhysics.evaluate(model,1/30);model.update();draw();s.physical_values=Object.fromEntries(hairControls.map(([pid])=>[pid,p.values[p.ids.indexOf(pid)]]));}")
HTML=HTML.replace("const name=s.kind==='continuous'?'expression_motion_'", "const name=s.kind==='physics'?'hair_motion_'+String(s.frame).padStart(3,'0'):s.kind==='continuous'?'expression_motion_'")
HTML=HTML.replace("if(s.kind==='combined'||s.kind==='continuous'){view(true)","if(s.kind==='combined'||s.kind==='continuous'||s.kind==='physics'||s.kind==='hair_extreme'||s.kind==='hair_control'){view(true)")
HTML=HTML.replace("kind:'native_expression_audit'","kind:'native_expression_and_actual_physics_audit',physics_file:physicsFile,physics_engine:'Official CubismPhysics.evaluate at 30 FPS; native exported physics3'")
controls=''.join('<label>'+label+' <input id="'+el+'" type="range" min="-1" max="1" step="0.01" value="0"></label>' for label,el in [('刘海摆动','hair_front'),('侧发摆动','hair_side'),('后发摆动','hair_back')])
HTML=HTML.replace('<pre id="status">',controls+'<p><button id="play_hair">播放头发跟随</button><button id="stop_hair">停止转头演示</button></p><pre id="status">')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sdk',required=True,type=Path);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--port',required=True,type=int);a=p.parse_args()
    serve(a.sdk.resolve(),a.materials.resolve(),a.output.resolve(),a.port,html=HTML,texture_notice='Actual Core, all bound controls, and exported native CubismPhysics hair follow.')
