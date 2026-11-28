"""Measure real official physics state before selecting new native settings."""
from pathlib import Path
import argparse
from preview_native_secondary import HTML as BASE_HTML
from preview_project_nine_view_rig import serve

EXTRA=r'''
 window.measurePhysicsTrials=async()=>{
  const original=JSON.parse(new TextDecoder().decode(physicsBytes));
  const candidates=[{id:'baseline'},
    {id:'reaction_085',mobility:[.9,.85],delay:[.85,.9],acceleration:[1,1]},
    {id:'soft_090',mobility:[.94,.9],delay:[.9,.95],acceleration:[.7,.65]},
    {id:'first_pendulum',mobility:[.9,.85],delay:[.85,.9],acceleration:[1,1],vertex:1}];
  const calibrate=new URLSearchParams(location.search).has('calibrate');
  if(calibrate)candidates.splice(0,candidates.length,{id:'layered_inertia',layered:true});
  const trials=[];
  for(const candidate of candidates){
   const spec=structuredClone(original);
   if(candidate.mobility)for(const setting of spec.PhysicsSettings){
    for(let k=1;k<setting.Vertices.length;k++){const v=setting.Vertices[k];v.Mobility=candidate.mobility[k-1];v.Delay=candidate.delay[k-1];v.Acceleration=candidate.acceleration[k-1];}
    if(candidate.vertex)setting.Output[0].VertexIndex=candidate.vertex;
   }
   if(candidate.layered)for(let i=0;i<3;i++){
    const s=spec.PhysicsSettings[i],radii=[[6,8],[10,13],[14,18]][i];
    s.Output[0].Scale=1;s.Output[0].VertexIndex=i===0?1:2;
    for(let k=1;k<3;k++){const v=s.Vertices[k];v.Mobility=[.9,.92,.94][i]-(k-1)*.02;v.Delay=.85+i*.05+(k-1)*.05;v.Acceleration=[1,.85,.7][i];v.Radius=radii[k-1];v.Position.Y=radii.slice(0,k).reduce((a,b)=>a+b,0);}
   }
   const encoded=new TextEncoder().encode(JSON.stringify(spec)),phy=Physics.create(encoded.buffer,encoded.length);
   p.values.set(p.defaultValues);phy.stabilization(model);const rows=[];
   for(let frame=0;frame<(calibrate?1800:480);frame++){
    const t=frame/60;let x=t<3?25*Math.sin(t*2*Math.PI/3):0,z=t<3?15*Math.sin(t*2*Math.PI/3):0;
    if(calibrate&&t>=8&&t<13){x=t<9?30:t<10?-30:0;z=t<9?-30:t<10?30:0;}
    if(calibrate&&t>=16&&t<24){x=30*Math.sin((t-16)*2*Math.PI/1.5);z=30*Math.sin((t-16)*2*Math.PI/2);}
    p.values.set(p.defaultValues);p.values[p.ids.indexOf('ParamAngleX')]=x;p.values[p.ids.indexOf('ParamAngleZ')]=z;phy.evaluate(model,1/60);
    rows.push({frame,time:t,x,z,output:hairControls.map(([id])=>p.values[p.ids.indexOf(id)]),particles:frame%30===0?phy._physicsRig.particles.map(q=>({x:q.position.x,y:q.position.y,vx:q.velocity.x,vy:q.velocity.y})):undefined});
   }
   trials.push({id:candidate.id,spec,rows,parsed:phy._physicsRig.particles.map(q=>({mobility:q.mobility,delay:q.delay,acceleration:q.acceleration,radius:q.radius}))});
  }
  const result={status:'rendered_actual_official_Core_and_Framework',kind:'official_physics_parameter_experiment',model_sha256:materials.model_sha256,states:trials.reduce((n,t)=>n+t.rows.length,0),trials,physics_file:physicsFile,visual_acceptance:false};
  const response=await fetch('/result',{method:'POST',body:JSON.stringify(result)});await response.text();if(!response.ok)throw Error('Save failed');window.result=result;return result;
 };
 if(new URLSearchParams(location.search).has('physics_trials')){window.result={status:'loading'};await window.measurePhysicsTrials();}
'''
HTML=BASE_HTML.replace(' let animationId=0,animationStart=0;',EXTRA+'\n let animationId=0,animationStart=0;')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sdk',required=True,type=Path);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--port',required=True,type=int);a=p.parse_args()
    serve(a.sdk.resolve(),a.materials.resolve(),a.output.resolve(),a.port,html=HTML,texture_notice='Official physics numerical experiment on actual model parameters; no source art modified.')
