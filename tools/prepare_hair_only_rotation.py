"""Add native hair-only rotation keys while retaining the prior face/body rig."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs

def main(project):
    freeze=verify_frozen_docs();out=project/'rigging/native_autoface_full_v4'
    source=out/'NativeHairOnly_Static.cmo3';d=ModelDocument(source);target='NativeHairOnlyXY';s=d.source(target);old=d.forms(s)
    if len(old)!=1:raise ValueError('Expected static hair root')
    points=np.fromstring(d.field(old[0][1],'positions').text,sep=' ').reshape(-1,2).tolist();keys=[-30,0,30]
    d.apply({'op':'set_keyform_grid','target':target,'space':'parent_local','keys':{'ParamAngleX':keys,'ParamAngleY':keys},'forms':[{'parameters':{'ParamAngleX':x,'ParamAngleY':y},'template_parameters':{},'positions':points} for y in keys for x in keys]})
    dest=out/'NativeHairOnly_Keys.cmo3';d.write_new(dest)
    spec={'frozen_snapshot':freeze,'source':str(dest),'source_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'objects':[{'id':target,'parameters':['ParamAngleX','ParamAngleY'],'pivot':[625,180],'angle_limits':[24,15],'z_offset':70,'perspective':0}],'output_name':'NativeHairOnly_04.cmo3','face_and_body_baseline':str(out.parent/'native_autoface_full_v2/NativeHeadBody_3D.cmo3'),'user_acceptance':False}
    sp=project/'rigging/config/07_hair_only_rotation.json'
    if sp.exists():raise FileExistsError(sp)
    sp.write_text(json.dumps(spec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps({'prepared':str(dest),'spec':str(sp)}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);a=p.parse_args();main(a.project.resolve())
