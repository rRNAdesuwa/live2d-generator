"""Prepare unchanged key grids for Cubism's own 3D rotation expression."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs

def main(project,folder,config,head_angles,head_offset):
    freeze=verify_frozen_docs();out=project/'rigging'/folder
    source=out/'NativeAutoFace_Bound.cmo3';d=ModelDocument(source)
    objects=[{'id':'NativeBodyXY','parameters':['ParamBodyAngleX','ParamBodyAngleY'],'pivot':[640,640],'angle_limits':[3,2],'z_offset':80,'perspective':0},
             {'id':'NativeHeadXY','parameters':['ParamAngleX','ParamAngleY'],'pivot':[625,180],'angle_limits':head_angles,'z_offset':head_offset,'perspective':0}]
    for row in objects:
        s=d.source(row['id']);existing=d.forms(s)
        if len(existing)!=1:raise ValueError('Expected unanimated common root')
        points=np.fromstring(d.field(existing[0][1],'positions').text,sep=' ').reshape(-1,2).tolist()
        px,py=row['parameters'];limit=10 if px.startswith('ParamBody') else 30
        keys=[-limit,0,limit]
        forms=[{'parameters':{px:x,py:y},'template_parameters':{},'positions':points} for y in keys for x in keys]
        d.apply({'op':'set_keyform_grid','target':row['id'],'space':'parent_local','keys':{px:keys,py:keys},'forms':forms})
    dest=out/'NativeRotation_Keys.cmo3';d.write_new(dest)
    cfg={'schema':'native-3d-rotation-experiment/1','frozen_snapshot':freeze,'source':str(dest.resolve()),'source_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'source_face_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'objects':objects,'output_name':'NativeHeadBody_3D.cmo3','depth_assumptions':'A common plane with a specified offset; no measured or reconstructed anatomical 3D depth.','user_acceptance':False}
    spec=project/'rigging/config'/config
    if spec.exists():raise FileExistsError(spec)
    spec.write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'prepared':str(dest),'spec':str(spec)}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);p.add_argument('--folder',default='native_autoface_full_v2');p.add_argument('--config',default='04_native_rotation_v1.json');p.add_argument('--head-angles',nargs=2,type=float,default=[12,8]);p.add_argument('--head-offset',type=float,default=70);a=p.parse_args();main(a.project.resolve(),a.folder,a.config,a.head_angles,a.head_offset)
