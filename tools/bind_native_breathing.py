"""Bind a shared upper-body breath and small cloth follow, with native idle motion."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
import numpy as np
from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs

ROOT=Path(__file__).resolve().parents[1]
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pts(d,f):return np.fromstring(d.field(f,'positions').text,sep=' ').reshape(-1,2)
def run(args,log):
    with log.open('x',encoding='utf-8') as stream:r=subprocess.run([sys.executable,'-B',*[str(v) for v in args]],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError('Native operation failed: '+str(log))

def main(project):
    freeze=verify_frozen_docs();rig=project/'rigging';old=rig/'native_joint_roll_v8';source=old/'JointRoll_HeadBody_08.cmo3'
    geometry_path=old/'joint_audit/runtime_result.json';geometry=json.loads(geometry_path.read_text())
    if geometry['model_sha256']!=sha(source):raise ValueError('Rest geometry source mismatch')
    rest=next(s for s in geometry['geometry'] if s['x']==s['y']==s['z']==s['bx']==s['by']==s['bz']==0)
    d=ModelDocument(source)
    def fitted_frame(ident):
        s=d.source(ident);forms=d.forms(s)
        if len(forms)!=1:raise ValueError('Expected an unanimated rest mesh '+ident)
        local=pts(d,forms[0][1]);world=(np.array(rest['meshes'][ident]).reshape(-1,2)*[1,-1]+.5)*1280
        design=np.c_[local,np.ones(len(local))];a=np.linalg.lstsq(design,world,rcond=None)[0]
        error=float(np.max(abs(design@a-world)))
        if error>.002:raise ValueError('Nonaffine rest parent '+ident)
        return local,world,a,error
    mesh,world,a,error=fitted_frame('Native_topwear')
    breath=d.source('Warp3');bf=d.forms(breath)
    if len(bf)!=1:raise ValueError('Breath warp already bound')
    grid=pts(d,bf[0][1]);span=np.ptp(grid,axis=0);uv=(grid-grid.min(0))/span
    cp=np.c_[uv,np.ones(len(uv))]@a
    t=np.clip((cp[:,1]-300)/300,0,1);lift=1-t*t*(3-2*t)
    widen=np.exp(-.5*((cp[:,1]-345)/135)**2)*np.clip((650-cp[:,1])/220,0,1)
    delta=np.c_[.0035*(cp[:,0]-628)*widen,-2.4*lift]
    local_delta=(delta@np.linalg.inv(a[:2]))*span
    d.apply({'op':'set_keyform_grid','target':'Warp3','space':'parent_local','keys':{'ParamBreath':[0,.5,1]},'forms':[
        {'parameters':{'ParamBreath':b},'template_parameters':{},'positions':(grid+b*local_delta).tolist()} for b in [0,.5,1]]})
    d.apply({'op':'create_parameter','parameter':'ParamClothSway','name':'服装轻摆','description':'Small lower-skirt follow, waist anchored. Idle motion lags the breath by 0.45 seconds.','minValue':-1,'maxValue':1,'defaultValue':0,'template':'ParamMouthForm','after':'ParamBreath'})
    skirt_records=[]
    # Capture both from the same verified zero pose, while retaining separate ArtMeshes.
    for ident in ['Native_skirt_front','Native_skirt_back']:
        s=d.source(ident);forms=d.forms(s)
        if len(forms)!=1:raise ValueError('Skirt already has authored keys')
        local=pts(d,forms[0][1])
        # Lower-body parent is affine at rest. Static source placement is the authoritative mesh frame.
        native_world=local*1280
        parent=d.source('Warp4');pg=pts(d,d.forms(parent)[0][1]);native_world=(pg.min(0)+local*np.ptp(pg,axis=0))*1280
        weight=np.clip((native_world[:,1]-480)/240,0,1);weight=weight*weight*(3-2*weight)
        parent_scale=np.ptp(pg,axis=0)*1280
        cells=[]
        for sway in [-1,0,1]:
            for b in [0,.5,1]:
                dc=np.c_[(native_world[:,0]-628)*.004*b*weight+1.6*sway*weight,-.8*b*weight]
                cells.append({'parameters':{'ParamBreath':b,'ParamClothSway':sway},'template_parameters':{},'positions':(local+dc/parent_scale).tolist()})
        d.apply({'op':'set_keyform_grid','target':ident,'space':'parent_local','keys':{'ParamBreath':[0,.5,1],'ParamClothSway':[-1,0,1]},'forms':cells})
        skirt_records.append({'id':ident,'max_local_to_canvas_delta_px':float(max(np.linalg.norm((np.array(c['positions'])-local)*parent_scale,axis=1).max() for c in cells)),'waist_lock_canvas_y':480})
    out=rig/'native_breath_cloth_v9';out.mkdir(exist_ok=False)
    spec={'schema':'native-breath-cloth/1','frozen_snapshot':freeze,'source':str(source),'source_sha256':sha(source),'rest_geometry':str(geometry_path),'rest_geometry_sha256':sha(geometry_path),'output':str(out),
        'breath_parent':'Warp3','breath_key_values':[0,.5,1],'upper_control_max_lift_px':2.4,'upper_width_gain':.0035,'topwear_rest_fit_error_px':error,
        'head_neck_and_upper_clothes_share_breath_parent':True,'skirt_meshes_kept_separate':skirt_records,
        'automatic_motion':{'duration_s':8.4,'breath_period_s':4.2,'cloth_lag_s':.45,'body_sway_period_s':8.4,'body_z_parameter_amplitude':.5},
        'head_face_hair_local_keyforms_changed':False,'source_pixels_modified':False,'user_acceptance':False,
        'official_reference':'https://docs.live2d.com/en/cubism-sdk-manual/breath/'}
    save(rig/'config/12_breathing_cloth.json',spec)
    authored=out/'BreathCloth_Authored.cmo3';d.write_new(authored);save(out/'save_spec.json',{'operations':[]});final=out/'BreathCloth_HeadBody_09.cmo3'
    run([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',out/'save_spec.json','--output',final,'--heap-gb',8,'--timeout-seconds',900],out/'save_driver.log')
    run([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'export_driver.log')
    duration=8.4;count=252;times=np.linspace(0,duration,count+1)
    values={'ParamBreath':.5-.5*np.cos(times/4.2*2*np.pi),'ParamClothSway':-.7*np.cos((times-.45)/4.2*2*np.pi),'ParamBodyAngleZ':.5*np.sin(times/8.4*2*np.pi)}
    curves=[]
    for pid,v in values.items():
        segments=[0.,float(v[0])]
        for t,q in zip(times[1:],v[1:]):segments.extend([0,float(t),float(q)])
        curves.append({'Target':'Parameter','Id':pid,'Segments':segments})
    motion={'Version':3,'Meta':{'Duration':duration,'Fps':30,'Loop':True,'AreBeziersRestricted':True,'FadeInTime':1.,'FadeOutTime':1.,'CurveCount':len(curves),'TotalSegmentCount':len(curves)*count,'TotalPointCount':len(curves)*(count+1),'UserDataCount':0,'TotalUserDataSize':0},'Curves':curves}
    motions=out/'sdk/motions';motions.mkdir();save(motions/'IdleBreath.motion3.json',motion)
    model_file=next((out/'sdk').glob('*.model3.json'));native_model=json.loads(model_file.read_text());native_sha=sha(model_file);save(out/'sdk/native_model3.source.json',native_model)
    native_model['FileReferences']['Motions']={'Idle':[{'File':'motions/IdleBreath.motion3.json'}]};save(model_file,native_model)
    save(out/'sdk/idle_motion_packaging.json',{'native_model3_sha256':native_sha,'packaged_model3_sha256':sha(model_file),'motion_sha256':sha(motions/'IdleBreath.motion3.json'),'purpose':'Add an actual Cubism idle motion; native MOC3 and atlas unchanged'})
    mats=json.loads((old/'materials_motion.json').read_text());mats.update(model=str(final),model_sha256=sha(final),breath_cloth_bound=True);save(out/'materials_motion.json',mats)
    save(out/'binding.json',dict(spec,status='native_saved_pending_breath_cloth_and_attachment_review',model=str(final),model_sha256=sha(final)))
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen docs changed')
    print(json.dumps({'model':str(final),'breath_warp_keys':3,'skirt_keys_each':9,'idle_motion_seconds':duration}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);a=p.parse_args();main(a.project.resolve())
