"""Capture only the changed physics motion and compare protected geometry each frame."""
from pathlib import Path
import argparse,json
import numpy as np
from cubism_doc_api import ModelDocument
from preview_native_secondary import HTML as BASE_HTML
from preview_project_nine_view_rig import serve

EXTRA=r'''
 window.captureInertiaMotion=async()=>{
  const phy=makePhysics();window.setRollPose({});phy.stabilization(model);const rows=[];
  const hairIds=['Native_hair_front','Native_hair_back'],protectedIds=['Native_face','Native_neck','Native_topwear'];
  const area=(v,a,b,c)=>(v[2*b]-v[2*a])*(v[2*c+1]-v[2*a+1])-(v[2*b+1]-v[2*a+1])*(v[2*c]-v[2*a]);
  const rest=d.vertexPositions.map(v=>Array.from(v));let flipped=0,nonfinite=0;
  for(let frame=0;frame<240;frame++){
   const t=frame/30,values={ParamAngleX:t<3?25*Math.sin(t*2*Math.PI/3):0,ParamAngleY:t<3?12*Math.sin(t*2*Math.PI/3):0,ParamAngleZ:t<3?15*Math.sin(t*2*Math.PI/3):0};
   window.setRollPose(values);const staticPositions=d.vertexPositions.map(v=>Array.from(v));phy.evaluate(model,1/30);model.update();draw();
   const output=Object.fromEntries(hairControls.map(([id])=>[id,p.values[p.ids.indexOf(id)]]));
   const delta=id=>{const k=d.ids.indexOf(id),a=d.vertexPositions[k],b=staticPositions[k];let m=0;for(let q=0;q<a.length;q+=2)m=Math.max(m,Math.hypot(a[q]-b[q],a[q+1]-b[q+1])*1280);return m;};
   const roots={};for(const id of hairIds){const k=d.ids.indexOf(id),a=d.vertexPositions[k],b=staticPositions[k];roots[id]=Math.max(...rootIndices[id].map(n=>Math.hypot(a[2*n]-b[2*n],a[2*n+1]-b[2*n+1])*1280));}
   for(let k=0;k<d.count;k++){const v=d.vertexPositions[k],ix=d.indices[k];for(const q of v)if(!Number.isFinite(q))nonfinite++;for(let n=0;n<ix.length;n+=3)if(area(rest[k],ix[n],ix[n+1],ix[n+2])*area(v,ix[n],ix[n+1],ix[n+2])<-1e-12)flipped++;}
   const name='inertia_'+String(frame).padStart(3,'0');view(true);await eyeCapture(name+'_head');if(frame%30===0){view(false);await eyeCapture(name+'_full');}
   rows.push({frame,time:t,values,output,hair_delta_px:Object.fromEntries(hairIds.map(id=>[id,delta(id)])),protected_delta_px:Object.fromEntries(protectedIds.map(id=>[id,delta(id)])),root_delta_px:roots});
  }
  window.setRollPose({});view(true);const result={status:'rendered_actual_official_Core_and_Framework',kind:'actual_hair_inertia_motion',model_sha256:materials.model_sha256,states:rows.length,frames:rows,nonfinite,flipped_triangles:flipped,visual_acceptance:false};
  const response=await fetch('/result',{method:'POST',body:JSON.stringify(result)});await response.text();if(!response.ok)throw Error('Save failed');window.result=result;return result;
 };
 if(new URLSearchParams(location.search).has('inertia')){window.result={status:'loading'};await window.captureInertiaMotion();}
'''

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sdk',required=True,type=Path);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--port',required=True,type=int);a=p.parse_args()
    m=json.loads(a.materials.read_text(encoding='utf-8'));d=ModelDocument(m['model']);roots={}
    for ident,y in [('Native_hair_front',135),('Native_hair_back',175)]:
        xy=np.fromstring(d.field(d.source(ident),'positions').text,sep=' ').reshape(-1,2);roots[ident]=np.where(xy[:,1]<=y)[0].tolist()
        if not roots[ident]:raise ValueError('No source hair root vertices')
    extra='const rootIndices='+json.dumps(roots)+';\n'+EXTRA
    html=BASE_HTML.replace(' let animationId=0,animationStart=0;',extra+'\n let animationId=0,animationStart=0;')
    serve(a.sdk.resolve(),a.materials.resolve(),a.output.resolve(),a.port,html=html,texture_notice='Actual native physics. Input stops at 3 seconds; remaining 5 seconds show settling. Source face/neck and root positions compared each frame.')
