"""One actual-Core run covering integrated controls, hair physics and neck limits."""
from pathlib import Path
import argparse
from preview_native_secondary import HTML as BASE_HTML
from preview_project_nine_view_rig import serve

SAMPLES=r'''
  for(const z of [-30,0,30])for(const y of [-30,0,30])for(const x of [-30,0,30])sample('neck_key',{ParamAngleX:x,ParamAngleY:y,ParamAngleZ:z});
  for(const y of [-30,-15,0,15,30])for(const x of [-30,-15,0,15,30])if(Math.abs(x)===15||Math.abs(y)===15)sample('neck_mid',{ParamAngleX:x,ParamAngleY:y});
  for(const z of [-15,15]){sample('neck_mid',{ParamAngleZ:z});for(const x of [-15,15])for(const y of [-15,15])sample('neck_mid',{ParamAngleX:x,ParamAngleY:y,ParamAngleZ:z});}
  for(const z of [-30,30])for(const y of [-30,30])for(const x of [-30,30])for(const sign of [-1,1])sample('neck_body',{ParamAngleX:x,ParamAngleY:y,ParamAngleZ:z,ParamBodyAngleX:sign*10,ParamBodyAngleY:sign*10,ParamBodyAngleZ:sign*10,ParamBreath:1});
'''
HTML=BASE_HTML.replace('  for(let frame=0;frame<90;frame++){',SAMPLES+'\n  for(let frame=0;frame<90;frame++){')
HTML=HTML.replace(' window.captureExpressionAudit=async()=>{'," function neckDiagnosticView(){const m=matrix.getArray(),scale=10.5;m[0]=m[5]=scale;m[12]=-scale*(629/1280-.5);m[13]=-scale*(.5-245/1280);renderer.setMvpMatrix(matrix);draw();}\n window.captureExpressionAudit=async()=>{")
HTML=HTML.replace("   eyeView();await eyeCapture(name+'_face');", "   eyeView();await eyeCapture(name+'_face');\n   if(s.kind.startsWith('neck_')||s.kind==='preservation'||s.kind==='combined'){neckDiagnosticView();await eyeCapture(name+'_neck');}\n   if(s.kind==='neck_body'){view(false);await eyeCapture(name+'_full');}")
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sdk',required=True,type=Path);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--port',required=True,type=int);a=p.parse_args()
    serve(a.sdk.resolve(),a.materials.resolve(),a.output.resolve(),a.port,html=HTML,texture_notice='Actual exported Cubism model: integrated expressions, breathing, native hair physics and coordinate-constrained head/neck motion.')
