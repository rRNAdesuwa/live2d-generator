"""Bound visible neck length with one whole-head correction and merge v14 controls.

The source pixels, neck shape, face/hair local shapes and body carriers are kept.
The exposure target is an explicit character-relative art constraint, not a claim
that a hidden anatomical skull base has been measured.
"""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys,copy
import numpy as np
from PIL import Image
from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs
from audit_head_neck_attachment import canvas,locate,mesh_alpha

ROOT=Path(__file__).resolve().parents[1]
RIG=ROOT/'workspace/single_front_native_20261113/rigging'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pts(d,f):return np.fromstring(d.field(f,'positions').text,sep=' ').reshape(-1,2)
def run(args,log):
    with log.open('x',encoding='utf-8') as s:r=subprocess.run([sys.executable,'-B',*[str(x) for x in args]],cwd=ROOT,stdout=s,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError(str(log))

def main(version=17):
    freeze=verify_frozen_docs();source=RIG/'native_controls_v14/Controls_HeadBody_14.cmo3';baseline=RIG/'native_neck_depth_v15/body_relative'
    source_meta=read(source.parent/'binding.json');head_meta=read(baseline/'binding.json')
    if sha(source)!=source_meta['model_sha256'] or source_meta['frozen_snapshot']!=freeze:raise ValueError('Stale all-controls source')
    data_path=baseline/'constraint_calibration/runtime_result.json';data=read(data_path)
    if data['model_sha256']!=head_meta['model_sha256'] or sha(head_meta['model'])!=data['model_sha256']:raise ValueError('Stale head calibration')
    d=ModelDocument(source);h=ModelDocument(head_meta['model']);info={k:{'indices':np.array(v['indices']).reshape(-1,3),'uvs':np.array(v['uvs']).reshape(-1,2),'texture_index':v['texture_index']} for k,v in data['mesh_info'].items()}
    alphas=[np.asarray(Image.open(baseline/'sdk'/t['file']).convert('RGBA'))[:,:,3]/255. for t in data['textures']]
    rest=next(s for s in data['geometry'] if all(v==0 for v in s['values'].values()))
    nv=canvas(rest['meshes']['Native_neck']);center=(nv[:,0].min()+nv[:,0].max())/2
    queries=np.c_[np.full(800,center),np.linspace(nv[:,1].min()+.1,nv[:,1].max()-.1,800)]
    neck=info['Native_neck'];face=info['Native_face'];cloth=info['Native_topwear'];tri,w,hit=locate(nv,neck['indices'],queries)
    if not hit.all():raise ValueError('Centerline outside source neck')
    neck_grid=next(pts(h,f) for p,f in h.forms(h.source('Warp5')) if all(v==0 for v in p.values()))
    mesh=pts(h,h.forms(h.source('Native_neck'))[0][1]);local=neck_grid.min(0)+mesh*np.ptp(neck_grid,axis=0);design=np.c_[local,np.ones(len(local))]
    # Both branches still use the identical neck parent coordinates; imported v14 roots are static.
    for _,f in d.forms(d.source('Warp5')):
        if not np.allclose(pts(d,f),neck_grid,atol=2e-6,rtol=0):raise ValueError('Neck forms differ')
    records=[];forms=[];source_forms={tuple(p[k] for k in ['ParamAngleX','ParamAngleY']):f for p,f in h.forms(h.source('NativeHeadXY'))}
    rotations={p['ParamAngleZ']:f for p,f in h.forms(h.source('Rotation2'))}
    def evaluator(state):
        n=canvas(state['meshes']['Native_neck']);f=canvas(state['meshes']['Native_face']);c=canvas(state['meshes']['Native_topwear']);q=(n[neck['indices'][tri]]*w[:,:,None]).sum(1)
        axis=q[-1]-q[0];length=np.linalg.norm(axis);axis/=length;step=length/(len(q)-1)
        visible_base=mesh_alpha(n,neck['indices'],neck['uvs'],alphas[neck['texture_index']],q,True)*(1-mesh_alpha(c,cloth['indices'],cloth['uvs'],alphas[cloth['texture_index']],q,True))
        def exposure(delta):
            fa=mesh_alpha(f,face['indices'],face['uvs'],alphas[face['texture_index']],q-axis*delta,True)
            return float(np.count_nonzero(visible_base*(1-fa)>=.5)*step)
        return exposure,axis,n
    evaluate,_,_=evaluator(rest);neutral=evaluate(0);lower=.30*neutral;upper=.60*neutral
    def target_exposure(initial):
        if version==17:
            difference=initial-neutral;span=upper if difference>=0 else lower
            return neutral+span*np.tanh(difference/span)
        # Leave ordinary neck exposure unchanged. The v17 visual review found
        # that compressing every positive deviation also shortened normal up-gaze.
        low,high=.7*neutral,1.8*neutral
        if initial<low:return low+.2*neutral*np.tanh((initial-low)/(.2*neutral))
        if initial>high:return high+.3*neutral*np.tanh((initial-high)/(.3*neutral))
        return initial
    for state in data['geometry']:
        ps=state['values'];exposure,axis,n=evaluator(state);initial=exposure(0);target=target_exposure(initial)
        if abs(target-initial)<.025:correction=0.
        else:
            lo,hi=-24.,24.
            if exposure(lo)<target or exposure(hi)>target:raise ValueError('Exposure target requires excessive head translation')
            for _ in range(15):
                mid=(lo+hi)/2
                if exposure(mid)>target:lo=mid
                else:hi=mid
            correction=(lo+hi)/2
        frame=np.linalg.lstsq(design,n,rcond=None)[0];error=float(np.max(abs(design@frame-n)))
        if error>.002:raise ValueError('Non-affine parent frame')
        rf=rotations[ps['ParamAngleZ']];a=np.deg2rad(float(rf.get('angle')));R=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
        delta_world=axis*correction;delta_local=delta_world@np.linalg.inv(R@frame[:2])
        base=pts(h,source_forms[(ps['ParamAngleX'],ps['ParamAngleY'])]);result=base+delta_local
        forms.append({'parameters':ps,'template_parameters':{k:ps[k] for k in ['ParamAngleX','ParamAngleY']},'positions':result.tolist()})
        records.append({'parameters':ps,'exposure_before_px':initial,'target_exposure_px':float(target),'predicted_exposure_after_px':exposure(correction),'translation_along_neck_axis_px':correction,'whole_head_translation_parent':delta_local.tolist(),'parent_frame_fit_error_px':error})
    d.apply({'op':'set_keyform_grid','target':'NativeHeadXY','space':'parent_local','keys':{'ParamAngleX':[-30,0,30],'ParamAngleY':[-30,0,30],'ParamAngleZ':[-30,0,30]},'forms':forms})
    rotation_forms=[]
    for z,f in rotations.items():
        values={k:float(f.get(k)) for k in ['angle','originX','originY','scale']};values.update(isReflectX=False,isReflectY=False)
        rotation_forms.append({'parameters':{'ParamAngleZ':z},'template_parameters':{'ParamAngleZ':z},'values':values})
    d.apply({'op':'set_keyform_grid','target':'Rotation2','keys':{'ParamAngleZ':[-30,0,30]},'forms':rotation_forms})
    out=RIG/f'native_integrated_controls_v{version}';out.mkdir(exist_ok=False)
    spec={'schema':'neck-exposure-full-controls/1','frozen_snapshot':freeze,'source':str(source),'source_sha256':sha(source),'head_source':head_meta['model'],'head_source_sha256':data['model_sha256'],
          'calibration':str(data_path),'calibration_sha256':sha(data_path),'joint_canvas':head_meta['joint_canvas'],'native_depth_prior_px':40,
          'neutral_visible_neck_px':neutral,'exposure_soft_limits_px':([neutral-lower,neutral+upper] if version==17 else [.5*neutral,2.1*neutral]),
          'unchanged_exposure_band_px':None if version==17 else [.7*neutral,1.8*neutral],
          'method':('Smooth saturating neck exposure' if version==17 else 'Identity within ordinary exposure band, C1 smooth saturation only outside it')+' measured without hair occlusion. Translate the complete head only in its parent coordinate frame; keep all local face/hair shapes.',
          'constraint_status':'Character-relative art prior, not anatomical ground truth','head_keys':27,'new_source_images':0,'source_pixels_modified':False,
          'records':records,'tool_sha256':sha(Path(__file__)),'user_acceptance':False}
    save(RIG/('config/19_neck_exposure_controls.json' if version==17 else 'config/20_neck_exposure_band.json'),spec);authored=out/'Integrated_Authored.cmo3';d.write_new(authored);save(out/'save_spec.json',{'operations':[]})
    final=out/f'Integrated_HeadBody_{version}.cmo3'
    run([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',out/'save_spec.json','--output',final,'--heap-gb',8,'--timeout-seconds',900],out/'save_driver.log')
    run([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'export_driver.log')
    # Native export supplies the actual MOC, texture and physics; retain runtime motion/expression registrations.
    old_json=read(source.parent/'sdk/Controls_HeadBody_14.model3.json');new_path=out/f'sdk/Integrated_HeadBody_{version}.model3.json';new_json=read(new_path)
    copied=[]
    for key in ['Motions','Expressions']:
        if key not in old_json['FileReferences']:continue
        value=old_json['FileReferences'][key];new_json['FileReferences'][key]=value
        entries=[entry for group in value.values() for entry in group] if key=='Motions' else value
        for entry in entries:
            rel=Path(entry['File']);src=(source.parent/'sdk'/rel).resolve();dst=(out/'sdk'/rel).resolve()
            if not src.is_relative_to((source.parent/'sdk').resolve()) or not dst.is_relative_to((out/'sdk').resolve()):raise ValueError('Invalid runtime asset path')
            dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(src.read_bytes());copied.append({'file':str(rel),'sha256':sha(dst)})
    if 'Groups' in old_json:new_json['Groups']=old_json['Groups']
    save(new_path,new_json);save(out/'runtime_assets_receipt.json',{'copied_unchanged':copied,'model3_sha256':sha(new_path)})
    mats=read(source.parent/'materials_motion.json');mats.update(model=str(final),model_sha256=sha(final),head_neck_joint_canvas=head_meta['joint_canvas']);save(out/'materials_motion.json',mats)
    save(out/'binding.json',dict(spec,model=str(final),model_sha256=sha(final),status='native_saved_pending_actual_combined_controls_review'))
    run([ROOT/'tools/cubism_model_capabilities.py',final,'--output',out/'capabilities.json'],out/'capabilities.log')
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen docs changed')
    print(json.dumps({'model':str(final),'model_sha256':sha(final),'limits':spec['exposure_soft_limits_px'],'max_head_correction_px':max(abs(r['translation_along_neck_axis_px']) for r in records)}),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',type=int,choices=[17,18],default=17)
    main(parser.parse_args().version)
