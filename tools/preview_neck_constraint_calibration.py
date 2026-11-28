"""Collect only the 27 native XYZ keys needed by the neck-exposure solver."""
from pathlib import Path
import argparse
from preview_neck_depth_trial import HTML as BASE_HTML
from preview_project_nine_view_rig import serve

begin="  const samples=[];\n  for(const y of [-30,-15,0,15,30])"
start=BASE_HTML.index(begin)
end=BASE_HTML.index('  window.setRollPose({});const rest=',start)
CALIBRATION='''  const samples=[];
  for(const z of [-30,0,30])for(const y of [-30,0,30])for(const x of [-30,0,30])samples.push({kind:'xyz_calibration',values:{ParamAngleX:x,ParamAngleY:y,ParamAngleZ:z}});
'''
HTML=BASE_HTML[:start]+CALIBRATION+BASE_HTML[end:]
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sdk',required=True,type=Path);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--port',required=True,type=int)
    a=p.parse_args();serve(a.sdk.resolve(),a.materials.resolve(),a.output.resolve(),a.port,html=HTML,texture_notice='Actual native XYZ calibration; no new textures or generative images.')
