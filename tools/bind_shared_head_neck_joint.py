"""Rebase the native whole-head motion around a measured shared head/neck joint.

The neck stays in its rest shape under the existing body carrier. Only a uniform
translation is added to each head-container key; the local face/hair keyforms and
native rotation Jacobian are preserved. This is a 2D attachment constraint.
"""
from pathlib import Path
import argparse, hashlib, json, subprocess, sys
import numpy as np
from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def points(d,f):return np.fromstring(d.field(f,'positions').text,sep=' ').reshape(-1,2)
def zero(d,s):return next(f for p,f in d.forms(s) if all(v==0 for v in p.values()))
def run(args,log):
    with log.open('x',encoding='utf-8') as stream:
        result=subprocess.run([sys.executable,'-B',*[str(v) for v in args]],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('Native save/export failed: '+str(log))

def main(project):
    freeze=verify_frozen_docs();rig=project/'rigging'
    measurement_path=rig/'head_neck_joint_measurement/measurement.json'
    measurement=json.loads(measurement_path.read_text())
    source=Path(measurement['source_model'])
    if measurement['source_model_sha256']!=sha(source) or measurement['frozen_snapshot']!=freeze:
        raise ValueError('Stale source or frozen snapshot')
    out=rig/'native_shared_joint_v7'
    if out.exists() and any(out.iterdir()):raise FileExistsError('Refuse to overwrite an existing experiment')
    doc=ModelDocument(source);head=doc.source('NativeHeadXY');neck=doc.source('Warp5')
    neck_parent=doc.resolve(doc.named(neck,'targetDeformerGuid','CDeformerGuid')).get('uuid')
    rotation=doc.source('Rotation2')
    if doc.resolve(doc.named(rotation,'targetDeformerGuid','CDeformerGuid')).get('uuid')!=neck_parent:
        raise ValueError('Head/neck no longer have the measured common ancestor')
    if doc.resolve(doc.named(head,'targetDeformerGuid','CDeformerGuid')).get('uuid')!=doc.source_guid(rotation).get('uuid'):
        raise ValueError('Head is not under the verified static rotation')
    rest=points(doc,zero(doc,head));design=np.c_[rest,np.ones(len(rest))]
    joint=np.array(measurement['joint_in_head_parent']);joint_h=np.r_[joint,1.]
    neck_rest=points(doc,zero(doc,neck));records=[]
    for parameters,form in doc.forms(head):
        current=points(doc,form)
        transform=np.linalg.lstsq(design,current,rcond=None)[0]
        residual=float(np.max(abs(design@transform-current)))
        if residual>.001:
            raise ValueError('Head key is not the measured affine native-3D plane; cannot use affine joint evaluation')
        before=joint_h@transform;delta=joint-before
        moved=current+delta
        doc.apply({'op':'set_form_positions','target':'NativeHeadXY','parameters':parameters,'space':'parent_local','positions':moved.tolist()})
        records.append({'parameters':parameters,'native_affine_fit_error_local':residual,'joint_before':before.tolist(),'joint_target':joint.tolist(),'head_parent_translation':delta.tolist(),'joint_after':(before+delta).tolist()})
    for parameters,form in doc.forms(neck):
        doc.apply({'op':'set_form_positions','target':'Warp5','parameters':parameters,'space':'parent_local','positions':neck_rest.tolist()})
    spec={'schema':'shared-head-neck-joint/1','source':str(source),'source_sha256':sha(source),'frozen_snapshot':freeze,
        'measurement':str(measurement_path),'measurement_sha256':sha(measurement_path),'output':str(out),
        'method':'T_head_new(q) = T_head_old(q) + (joint - T_head_old(joint)); restore neck rest form. Both share body ancestor.',
        'joint_canvas':measurement['joint_canvas'],'anatomical_occiput_recovered':False,
        'head_internal_face_hair_forms_changed':False,'body_coupling_retained':True,'source_pixels_modified':False,
        'records':records,'user_acceptance':False}
    out.mkdir(exist_ok=True)
    save(rig/'config/10_shared_head_neck_joint.json',spec)
    authored=out/'SharedJoint_Authored.cmo3';doc.write_new(authored)
    save(out/'save_spec.json',{'operations':[]});final=out/'SharedJoint_HeadBody_07.cmo3'
    run([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',out/'save_spec.json','--output',final,'--heap-gb',8,'--timeout-seconds',900],out/'save_driver.log')
    run([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'export_driver.log')
    mats=json.loads((source.parent/'materials_motion.json').read_text());mats.update(model=str(final),model_sha256=sha(final),head_neck_joint_canvas=measurement['joint_canvas'])
    save(out/'materials_motion.json',mats)
    save(out/'binding.json',dict(spec,status='shared_joint_native_saved_pending_actual_visual_review',model=str(final),model_sha256=sha(final)))
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen docs changed')
    print(json.dumps({'model':str(final),'joint_canvas':measurement['joint_canvas'],'keys':len(records),'max_translation':max(float(np.linalg.norm(v['head_parent_translation'])) for v in records)}))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('project',type=Path);args=parser.parse_args();main(args.project.resolve())
