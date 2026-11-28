"""User-directed rectangular neck repair and equal whole-head translation."""
from pathlib import Path
import argparse,json,hashlib,math,subprocess,sys
import numpy as np
from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def points(d,f):return np.fromstring(d.field(f,'positions').text,sep=' ').reshape(-1,2)
def run(args,log):
    with log.open('x',encoding='utf-8') as f:r=subprocess.run([sys.executable,'-B',*[str(v) for v in args]],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError('Native operation failed: '+str(log))
def main(project):
    freeze=verify_frozen_docs();rig=project/'rigging';old=rig/'native_neck_body_v5';source=old/'NeckBody_Coupled_05.cmo3';out=rig/'native_neck_rect_v6';out.mkdir(exist_ok=False)
    d=ModelDocument(source);neck=d.source('Warp5');head=d.source('NativeHeadXY');neck_parent=d.resolve(d.named(neck,'targetDeformerGuid','CDeformerGuid')).get('uuid')
    rotation=d.source('Rotation2');rotation_parent=d.resolve(d.named(rotation,'targetDeformerGuid','CDeformerGuid')).get('uuid')
    if rotation_parent!=neck_parent:raise ValueError('Neck/head frames no longer share the verified parent')
    rf=d.forms(rotation)
    if len(rf)!=1:raise ValueError('Expected the verified static head rotation frame')
    angle=math.radians(float(rf[0][1].get('angle')));scale=float(rf[0][1].get('scale'))
    if rf[0][1].get('isReflectX')!='false' or rf[0][1].get('isReflectY')!='false' or not scale>0:raise ValueError('Unverified reflected/zero head frame')
    nforms=d.forms(neck);rest=next(points(d,f) for k,f in nforms if all(v==0 for v in k.values()));top=np.where(np.isclose(rest[:,1],rest[:,1].min(),atol=.001))[0];bottom=np.where(np.isclose(rest[:,1],rest[:,1].max(),atol=.001))[0]
    u=(rest[:,0]-rest[:,0].min())/np.ptp(rest[:,0]);v=(rest[:,1]-rest[:,1].min())/np.ptp(rest[:,1]);head_forms={tuple(sorted(k.items())):(k,f) for k,f in d.forms(head)};records=[]
    for params,f in nforms:
        current=points(d,f);lo,hi=float(current[bottom,0].min()),float(current[bottom,0].max());ty,by=float(current[top,1].mean()),float(current[bottom,1].mean());dx=(lo+hi)/2-float(current[top,0].mean())
        if hi<=lo or by<=ty:raise ValueError('Invalid rectangular neck bounds')
        rect=np.c_[lo+u*(hi-lo),ty+v*(by-ty)]
        d.apply({'op':'set_form_positions','target':'Warp5','parameters':params,'space':'parent_local','positions':rect.tolist()})
        hp,hf=head_forms[tuple(sorted(params.items()))];translation=np.array([dx*math.cos(angle),-dx*math.sin(angle)])/scale
        moved=points(d,hf)+translation
        d.apply({'op':'set_form_positions','target':'NativeHeadXY','parameters':hp,'space':'parent_local','positions':moved.tolist()})
        records.append({'parameters':params,'neck_top_before':current[top].tolist(),'neck_bottom_before':current[bottom].tolist(),'neck_top_after':rect[top].tolist(),'neck_bottom_after':rect[bottom].tolist(),'neck_top_translation_in_neck_parent':[dx,0],'whole_head_translation_in_head_parent':translation.tolist(),'neck_rect':[lo,ty,hi-lo,by-ty],'all_neck_rows_linear':True})
    save(rig/'config/09_rectify_neck_same_head_shift.json',{'source':str(source),'source_sha256':sha(source),'frozen_snapshot':freeze,'output':str(out),'method':'Align neck upper edge horizontally to lower edge; regrid a rectangle; apply identical parent-space translation to the whole head','user_instruction':'Restore rectangular neck by moving its upper edge, and move the whole head skeleton the same distance','records':records,'user_acceptance':False})
    authored=out/'NeckRect_Authored.cmo3';d.write_new(authored);save(out/'save_spec.json',{'operations':[]});final=out/'NeckRect_HeadAligned_06.cmo3'
    run([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',out/'save_spec.json','--output',final,'--heap-gb',8,'--timeout-seconds',900],out/'save_driver.log')
    run([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'export_driver.log')
    m=json.loads((old/'materials_motion.json').read_text());m.update(model=str(final),model_sha256=sha(final));save(out/'materials_motion.json',m)
    save(out/'binding.json',{'status':'rectified_neck_pending_actual_visual_review','source':str(source),'source_sha256':sha(source),'model':str(final),'model_sha256':sha(final),'frozen_snapshot':freeze,'rectification':records,'face_hair_local_keyforms_changed':False,'body_coupling_retained':True,'source_pixels_modified':False,'user_acceptance':False})
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen content changed')
    print(json.dumps({'model':str(final),'neck_rectangles':len(records),'whole_head_translated_same_distance':True}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);a=p.parse_args();main(a.project.resolve())
