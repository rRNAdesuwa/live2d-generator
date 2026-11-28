"""Bounded skull-base depth trial using actual neck coordinates and native rotation.

No anatomical landmark is inferred. A measured neck-top projection and an explicit
40 px front-plane depth prior replace the flat common-point approximation.
"""
from pathlib import Path
import argparse, hashlib, json, shutil, sys, time, urllib.request
from urllib.error import HTTPError
import numpy as np
from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def points(d,f):return np.fromstring(d.field(f,'positions').text,sep=' ').reshape(-1,2)
def zero(d,s):return next(f for p,f in d.forms(s) if all(v==0 for v in p.values()))
def api(value):
    request=urllib.request.Request('http://127.0.0.1:47849/api',data=json.dumps(value).encode(),headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(request,timeout=300) as stream:r=json.load(stream)
    except HTTPError as exc:
        detail = json.load(exc)
        raise RuntimeError(detail.get('error') or exc.reason) from exc
    if not r.get('ok'):raise RuntimeError(r)
    return r['result']

def main(project,version=15,depth=40.):
    if (version,depth) not in [(15,40.),(16,-40.)]:raise ValueError('Only the bounded signed-depth comparison is authorized by this trial')
    freeze=verify_frozen_docs();rig=project/'rigging'
    source=rig/'native_eyes_v11/Eyes_HeadBody_11.cmo3'
    if sha(source)!='3f6911bf69f2126b95042eb058e5a956b1045125ce5786017b51df2d821fe0ab':raise ValueError('Baseline changed')
    runtime=rig/'native_eyes_v11/eye_audit/runtime_result.json';data=json.loads(runtime.read_text())
    if data['model_sha256']!=sha(source):raise ValueError('Stale rest coordinates')
    rest=next(s for s in data['geometry'] if s['kind']=='preservation' and s['x']==s['y']==0)
    world=(np.array(rest['meshes']['Native_neck']).reshape(-1,2)*[1,-1]+.5)*1280
    d=ModelDocument(source);neck=d.source('Warp5');head=d.source('NativeHeadXY');rotation=d.source('Rotation2')
    grid=points(d,zero(d,neck));local_mesh=points(d,zero(d,d.source('Native_neck')))
    neck_parent=grid.min(0)+local_mesh*np.ptp(grid,axis=0)
    frame=np.linalg.lstsq(np.c_[neck_parent,np.ones(len(neck_parent))],world,rcond=None)[0]
    error=float(np.max(abs(np.c_[neck_parent,np.ones(len(neck_parent))]@frame-world)))
    if error>.002:raise ValueError('Neck coordinate frame is not affine')
    top=world[abs(world[:,1]-world[:,1].min())<.001]
    if len(top)<2:raise ValueError('No native top edge')
    joint=top.mean(0);target=(joint-frame[2])@np.linalg.inv(frame[:2])
    parent_node=d.resolve(d.named(rotation,'targetDeformerGuid','CDeformerGuid'))
    if parent_node.get('uuid')!=d.resolve(d.named(neck,'targetDeformerGuid','CDeformerGuid')).get('uuid'):raise ValueError('Not a shared body parent')
    rf=zero(d,rotation);origin=np.array([float(rf.get('originX')),float(rf.get('originY'))]);a=np.deg2rad(float(rf.get('angle')))
    if float(rf.get('scale'))!=1 or rf.get('isReflectX')!='false' or rf.get('isReflectY')!='false':raise ValueError('Unsupported rotation frame')
    matrix=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    delta=np.linalg.solve(matrix,target-origin)
    for params,f in d.forms(head):
        d.apply({'op':'set_form_positions','target':'NativeHeadXY','parameters':params,'space':'parent_local','positions':(points(d,f)-delta).tolist()})
    for params,f in d.forms(rotation):f.set('originX',str(target[0]));f.set('originY',str(target[1]))
    out=rig/f'native_neck_depth_v{version}';out.mkdir(exist_ok=False)
    prepared=out/'NeckDepth_Prepared.cmo3';d.write_new(prepared)
    spec={'schema':'neck-top-native-depth-trial/1','frozen_snapshot':freeze,'baseline':str(source),'baseline_sha256':sha(source),
        'source':str(prepared),'source_sha256':sha(prepared),'rest_capture':str(runtime),'rest_capture_sha256':sha(runtime),
        'neck_parent_to_canvas_affine':frame.tolist(),'frame_fit_error_px':error,'joint_canvas':joint.tolist(),
        'joint_in_common_parent':target.tolist(),'old_roll_origin':origin.tolist(),'head_child_coordinate_rebase':(-delta).tolist(),
        'neck_top_vertices_canvas':top.tolist(),'neck_mesh_bounds_canvas':[world.min(0).tolist(),world.max(0).tolist()],
        'objects':[{'id':'NativeHeadXY','parameters':['ParamAngleX','ParamAngleY'],'pivot':joint.tolist(),'angle_limits':[12,8],
                    'z_offset':depth,'perspective':0,'replace_existing':True}],
        'output_name':f'NeckDepth_HeadBody_{version}.cmo3','source_pixels_modified':False,'user_acceptance':False,
        'anatomical_occiput_recovered':False,'depth_status':f'Explicit signed {depth} canvas-pixel engineering prior, not measured 3D anatomy',
        'preserve':'Face/hair local shapes, body coupling, breath, neck rest rectangle; only whole-head native XY and roll origin change',
        'changed_sources':['NativeHeadXY','Rotation2'],'native_tool_sha256':sha(ROOT/'tools/cubism_native_body_ops.py'),
        'preparation_tool_sha256':sha(Path(__file__))}
    spec_path=rig/f'config/{version+2:02d}_neck_top_depth_trial.json';save(spec_path,spec)
    save(out/'preparation.json',spec)
    opened=api({'op':'open','file':str(prepared)});save(out/'editor_open.json',opened)
    deadline=time.time()+60
    while time.time()<deadline:
        status=api({'op':'status'})
        if Path(status.get('current',{}).get('file','')).resolve()==prepared:break
        time.sleep(.3)
    else:raise RuntimeError('Prepared document not active')
    receipt=api({'op':'extension','action':'native_body','phase':'rotate3d','spec':str(spec_path)})
    save(out/'native_api_response.json',receipt)
    final=out/spec['output_name']
    if not final.is_file():raise RuntimeError('Native save unavailable')
    mats=json.loads((source.parent/'materials_motion.json').read_text())
    mats.update(model=str(final),model_sha256=sha(final),head_neck_joint_canvas=joint.tolist())
    save(out/'materials_motion.json',mats)
    save(out/'binding.json',dict(spec,model=str(final),model_sha256=sha(final),status='native_depth_candidate_pending_visual_comparison'))
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen docs changed')
    print(json.dumps({'model':str(final),'sha256':sha(final),'joint_canvas':joint.tolist(),'depth_prior_px':depth}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);p.add_argument('--version',type=int,default=15);p.add_argument('--depth',type=float,default=40.);a=p.parse_args();main(a.project.resolve(),a.version,a.depth)
