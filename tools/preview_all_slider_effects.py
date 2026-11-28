"""Render every actual exported parameter at both ends under useful conditions."""
from pathlib import Path
import argparse
from preview_integrated_controls import HTML as BASE_HTML
from preview_project_nine_view_rig import serve

EXTRA=r'''
 window.captureAllSliders=async()=>{
  const rows=[];
  for(let k=0;k<p.count;k++){
   const id=p.ids[k],context={};if(id==='ParamMouthForm')context.ParamMouthOpenY=.65;
   if(id==='ParamEyeLSmile')context.ParamEyeLOpen=.4;if(id==='ParamEyeRSmile')context.ParamEyeROpen=.4;
   window.setRollPose(context);const before=d.vertexPositions.map(v=>Array.from(v)),opacities=Array.from(d.opacities),orders=Array.from(model.getRenderOrders());
   const prefix='slider_'+String(k).padStart(2,'0');eyeView();await eyeCapture(prefix+'_base_face');view(false);await eyeCapture(prefix+'_base_full');
   const variants=[];
   for(const [label,value]of [['min',p.minimumValues[k]],['max',p.maximumValues[k]]]){
    window.setRollPose({...context,[id]:value});let maxGeometry=0,maxOpacity=0,maxOrder=0;const affected=[];
    for(let m=0;m<d.count;m++){
     let delta=0;const v=d.vertexPositions[m];for(let n=0;n<v.length;n+=2)delta=Math.max(delta,Math.hypot(v[n]-before[m][n],v[n+1]-before[m][n+1])*1280);
     const opacity=Math.abs(d.opacities[m]-opacities[m]);const order=Math.abs(model.getRenderOrders()[m]-orders[m]);
     if(delta>.0005||opacity>.0001||order>0)affected.push({id:d.ids[m],max_geometry_px:delta,opacity_delta:opacity,order_delta:order});maxGeometry=Math.max(maxGeometry,delta);maxOpacity=Math.max(maxOpacity,opacity);maxOrder=Math.max(maxOrder,order);
    }
    eyeView();await eyeCapture(prefix+'_'+label+'_face');view(false);await eyeCapture(prefix+'_'+label+'_full');
    variants.push({label,value,max_geometry_px:maxGeometry,max_opacity_delta:maxOpacity,max_order_delta:maxOrder,affected});
   }
   rows.push({parameter:id,context,prefix,variants});
  }
  window.setRollPose({});view(true);
  const result={status:'rendered_actual_official_Core_and_Framework',kind:'all_parameters_actual_pixel_effect',model_sha256:materials.model_sha256,states:rows.length*3,parameters:rows,visual_acceptance:false};const response=await fetch('/result',{method:'POST',body:JSON.stringify(result)});await response.text();if(!response.ok)throw Error('Result save');window.result=result;return result;
 };
 if(new URLSearchParams(location.search).has('sliders')){window.result={status:'loading'};await window.captureAllSliders();}
'''
HTML=BASE_HTML.replace(' let animationId=0,animationStart=0;',EXTRA+'\n let animationId=0,animationStart=0;')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sdk',required=True,type=Path);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--port',required=True,type=int);a=p.parse_args()
    serve(a.sdk.resolve(),a.materials.resolve(),a.output.resolve(),a.port,html=HTML,texture_notice='Each exported control is rendered independently; mouth shape and eye smile use their documented active contexts.')
