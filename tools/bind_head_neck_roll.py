"""Make the measured shared attachment the actual head rotation pivot.

Preserve all zero-roll XY results, activate ParamAngleZ, and keep the total
body-roll allocation at 3 degrees including independent and coupled controls.
"""
from pathlib import Path
import argparse, hashlib, json, subprocess, sys
import numpy as np
from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def pts(d,f):return np.fromstring(d.field(f,'positions').text,sep=' ').reshape(-1,2)
def run(args,log):
    with log.open('x',encoding='utf-8') as stream:r=subprocess.run([sys.executable,'-B',*[str(v) for v in args]],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError('Native operation failed: '+str(log))

def main(project):
    freeze=verify_frozen_docs();rig=project/'rigging';old=rig/'native_shared_joint_v7';source=old/'SharedJoint_HeadBody_07.cmo3'
    data=json.loads((rig/'head_neck_joint_measurement/measurement.json').read_text())
    source_binding=json.loads((old/'binding.json').read_text())
    if source_binding['model_sha256']!=sha(source) or source_binding['frozen_snapshot']!=freeze:raise ValueError('Stale source/freeze')
    d=ModelDocument(source);rotation=d.source('Rotation2');head=d.source('NativeHeadXY')
    children=[]
    for s in d.sources:
        ref=d.named(s,'targetDeformerGuid','CDeformerGuid')
        if ref is not None and d.resolve(ref).get('uuid')==d.source_guid(rotation).get('uuid'):children.append(d.source_id(s))
    if children!=['NativeHeadXY']:raise ValueError('Unsupported direct head children: '+str(children))
    forms=d.forms(rotation)
    if len(forms)!=1 or forms[0][0]:raise ValueError('Head rotation is already keyed')
    rf=forms[0][1];angle=float(rf.get('angle'));origin=[float(rf.get('originX')),float(rf.get('originY'))]
    if abs(float(rf.get('scale'))-1)>1e-7:raise ValueError('Unexpected head scale')
    offset=np.array(data['joint_in_head_parent']);new_origin=data['joint_in_neck_parent']
    for params,form in d.forms(head):
        d.apply({'op':'set_form_positions','target':'NativeHeadXY','parameters':params,'space':'parent_local','positions':(pts(d,form)-offset).tolist()})
    d.apply({'op':'set_keyform_grid','target':'Rotation2','keys':{'ParamAngleZ':[-30,0,30]},'forms':[
        {'parameters':{'ParamAngleZ':v},'template_parameters':{},'values':{'angle':angle+10*v/30,'originX':new_origin[0],'originY':new_origin[1],'scale':1,'isReflectX':False,'isReflectY':False}} for v in [-30,0,30]]})
    sway=d.source('NativeBodySwayZ');base=next(pts(d,f) for p,f in d.forms(sway) if p['ParamBodyAngleZ']==0)*1280
    t=np.clip((base[:,1]-420)/430,0,1);weight=1-t*t*(3-2*t)
    def roll(angle_deg):
        a=np.deg2rad(angle_deg);v=base-[640,640];rotated=v@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])+[640,640]
        return (base+(rotated-base)*weight[:,None])/1280
    d.apply({'op':'set_keyform_grid','target':'NativeBodySwayZ','space':'parent_local','keys':{'ParamBodyAngleZ':[-10,0,10],'ParamAngleZ':[-30,0,30]},'forms':[
        {'parameters':{'ParamBodyAngleZ':b,'ParamAngleZ':h},'template_parameters':{'ParamBodyAngleZ':0},'positions':roll(2*b/10+.3*h/30).tolist()} for h in [-30,0,30] for b in [-10,0,10]]})
    out=rig/'native_joint_roll_v8';out.mkdir(exist_ok=False)
    spec={'schema':'shared-joint-native-roll/1','frozen_snapshot':freeze,'source':str(source),'source_sha256':sha(source),'output':str(out),
        'joint_canvas':data['joint_canvas'],'head_rotation_old_origin':origin,'head_rotation_new_origin':new_origin,
        'head_child_coordinate_rebase':(-offset).tolist(),'neutral_and_all_xy_zero_roll_preserved':True,
        'head_roll':{'parameter':'ParamAngleZ','keys':[-30,0,30],'actual_degrees':[-10,0,10]},
        'body_roll_allocation':{'head_x_follow_deg':.7,'head_z_follow_deg':.3,'manual_body_z_deg':2.,'max_total_deg':3.},
        'face_hair_local_keyforms_changed':False,'source_pixels_modified':False,'user_acceptance':False,
        'official_reference':'https://docs.live2d.com/en/cubism-editor-manual/making-and-rotation-of-rotationdeformer/'}
    save(rig/'config/11_shared_joint_head_roll.json',spec)
    authored=out/'JointRoll_Authored.cmo3';d.write_new(authored);save(out/'save_spec.json',{'operations':[]});final=out/'JointRoll_HeadBody_08.cmo3'
    run([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',out/'save_spec.json','--output',final,'--heap-gb',8,'--timeout-seconds',900],out/'save_driver.log')
    run([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'export_driver.log')
    mats=json.loads((old/'materials_motion.json').read_text());mats.update(model=str(final),model_sha256=sha(final),head_roll_bound=True);save(out/'materials_motion.json',mats)
    save(out/'binding.json',dict(spec,status='native_saved_pending_roll_and_attachment_review',model=str(final),model_sha256=sha(final)))
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen docs changed')
    print(json.dumps({'model':str(final),'joint_canvas':data['joint_canvas'],'head_roll_degrees':10,'total_body_roll_bound_degrees':3}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);a=p.parse_args();main(a.project.resolve())
