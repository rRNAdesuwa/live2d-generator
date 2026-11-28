"""Bind measured fresh-character eyes, brows and shared-body motion without new pixels."""
from pathlib import Path
import argparse
import itertools
import json
import math
import numpy as np
from PIL import Image
from bind_fresh_native_head_body import points,zero,affine,transform,run_native
from cubism_compact_mesh import apply as compact
from cubism_doc_api import ModelDocument
from deepseek_workflow_driver import ROOT,read,save,sha
from frozen_docs import verify_frozen_docs


def measure(project):
    folder=project/'rigging/native_autoface_fresh_v4'
    mats=read(folder/'materials_motion.json');doc=ModelDocument(mats['model'])
    if sha(mats['model'])!=mats['model_sha256']:raise ValueError('Current source changed')
    eyes=read(project/'rigging/controls_measurement_v1/measurement.json')
    if eyes['materials_sha256']!=sha(folder/'materials_motion.json'):raise ValueError('Eye measurement source mismatch')
    rows={r['artmesh_id']:r for r in mats['layers']}
    result={'frozen_snapshot':verify_frozen_docs(),'model':mats['model'],'model_sha256':mats['model_sha256'],
            'eyes':eyes['eyes'],'brows':{},'measurement':read(folder/'binding.json')['measurement'],
            'face_categories':read(project/'rigging/native_autoface_fresh_v2/native_create_receipt.json')['parts']}
    for side in ['LEFT','RIGHT']:
        r=rows['Native_brow_'+side];a=np.asarray(Image.open(r['source']).convert('RGBA'))[:,:,3]
        x,y,w,h=r['mesh_rect'];yy,xx=np.where(a[y:y+h,x:x+w]>=128);xx=xx+x;yy=yy+y
        result['brows'][side]={'bbox':[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())],
            'center':[float(xx.mean()),float(yy.mean())],'source':r['source'],'source_sha256':sha(r['source'])}
    save(project/'rigging/controls_measurement_v1/controls_measurement.json',result)
    return result


def grid(doc,target,keys,forms):
    doc.apply({'op':'set_keyform_grid','target':target,'space':'parent_local','keys':keys,'forms':forms})


def bind_eyes_and_brows(d,rows,m,s,smile_lift,smile_curve,smile_aperture):
    records=[];changed=[]
    open_keys=[0,.06,1/3,2/3,1]
    for side,short in [('LEFT','L'),('RIGHT','R')]:
        rec=m['eyes'][side];opening='ParamEye'+short+'Open';smile='ParamEye'+short+'Smile'
        if sha(rec['white_source'])!=rec['white_sha256']:raise ValueError('Eye source changed')
        for pid,default in [(opening,1),(smile,0)]:d.apply({'op':'set_parameter','parameter':pid,'values':{'minValue':0,'maxValue':1,'defaultValue':default}})
        for kind in ['eye_white','lash']:
            ident='Native_'+kind+'_'+side
            topology=compact(d,{'target':ident,'rect':rows[ident]['mesh_rect'],'divisions':[32,24]},parent_tolerance=5e-6)
            src=d.source(ident);native=points(d,src);local=points(d,zero(d,src));a,error=affine(native,local,5e-6)
            top=np.interp(native[:,0],rec['columns'],rec['top']);bottom=np.interp(native[:,0],rec['columns'],rec['bottom'])
            height=np.maximum(bottom-top,2);cx=np.array(rec['columns']);bn=np.array(rec['bottom']);nx=(cx-cx.mean())/(np.ptp(cx)/2)
            coeff=np.polyfit(nx[abs(nx)<.7],bn[abs(nx)<.7],2);norm=(native[:,0]-cx.mean())/(np.ptp(cx)/2)
            neutral=coeff[2]-.08*np.max(height)+.45*coeff[0]*norm**2+.5*coeff[1]*norm
            happy=coeff[2]-.60*np.max(height)-.30*coeff[0]*norm**2+.5*coeff[1]*norm
            cells=[]
            for smiling,opened in itertools.product([0,1],open_keys):
                closed=(1-smiling)*neutral+smiling*happy
                lower=opened*(bottom-smiling*height*(smile_lift+smile_curve*np.maximum(0,1-norm**2)))+(1-opened)*closed
                ratio=max(opened,.025)*(1-(1-smile_aperture)*smiling);upper=lower-ratio*height;y=native[:,1]
                thickness=1-.30*(1-opened)
                moved=native.copy();moved[:,1]=np.where(y<top,upper+(y-top)*thickness,np.where(y>bottom,y+lower-bottom,upper+(y-top)*ratio))
                cell={'parameters':{opening:opened,smile:smiling},'template_parameters':{},
                      'positions':(local if opened==1 and smiling==0 else transform(moved,a)).tolist()}
                if kind=='eye_white':cell['opacity']=0 if opened==0 else 1
                cells.append(cell)
            grid(d,ident,{opening:open_keys,smile:[0,1]},cells);changed.append(ident)
            if kind=='eye_white':white_affine=a
            records.append({'id':ident,'topology':topology,'affine_residual':error,'iris_scaled_for_blink':False})
        iris='Native_iris_'+side
        grid(d,iris,{opening:[0,.06,1]},[{'parameters':{opening:o},'template_parameters':{},'opacity':0 if o==0 else 1} for o in [0,.06,1]])
        d.apply({'op':'set_clipping','target':iris,'masks':['Native_eye_white_'+side]});changed.append(iris)
        gaze=m['face_categories'][side+'_EYE_BALL'][0]['id'];base=points(d,zero(d,d.source(gaze)))
        gx=np.ptp(rec['columns'])*s['gaze_width_fraction'];gy=np.max(np.array(rec['bottom'])-rec['top'])*s['gaze_height_fraction']
        grid(d,gaze,{'ParamEyeBallX':[-1,0,1],'ParamEyeBallY':[-1,0,1]},[
            {'parameters':{'ParamEyeBallX':x,'ParamEyeBallY':y},'template_parameters':{},
             'positions':(base+np.array([gx*x,-gy*y])@white_affine[:2]).tolist()} for y,x in itertools.product([-1,0,1],repeat=2)])
        changed.append(gaze);records.append({'id':gaze,'gaze_native_px':[float(gx),float(gy)],'from_current_native_category':True})
        brow='Native_brow_'+side;br=m['brows'][side];src=d.source(brow);native=points(d,src);local=points(d,zero(d,src));a,error=affine(native,local,5e-6)
        center=np.array(br['center']);width=br['bbox'][2]-br['bbox'][0];height=br['bbox'][3]-br['bbox'][1]
        ids=['ParamBrow'+short+k for k in ['X','Y','Angle','Form']];cells=[]
        for x,y,angle,form in itertools.product([-1,0,1],repeat=4):
            theta=math.radians(angle*s['brow_angle_deg']*(1 if side=='LEFT' else -1));rot=np.array([[math.cos(theta),math.sin(theta)],[-math.sin(theta),math.cos(theta)]])
            moved=(native-center)@rot+center
            moved[:,0]+=x*width*s['brow_width_fraction'];moved[:,1]-=y*max(height*.35,width*.065)
            norm=(native[:,0]-center[0])/(width/2);moved[:,1]-=form*width*.055*np.maximum(0,1-norm**2)
            cells.append({'parameters':dict(zip(ids,[x,y,angle,form])),'template_parameters':{},'positions':transform(moved,a).tolist()})
        grid(d,brow,{k:[-1,0,1] for k in ids},cells);changed.append(brow)
        records.append({'id':brow,'measured_native_center':br['center'],'keys':81,'angle_deg':s['brow_angle_deg'],'source_pixels_modified':False})
    return records,changed


def bind(spec_path):
    cfg=read(spec_path);freeze=verify_frozen_docs();m=cfg['measurement'];s=cfg['settings']
    source=Path(m['model']);out=Path(cfg['output']);project=source.parents[2]
    if cfg['frozen_snapshot']!=freeze or m['frozen_snapshot']!=freeze or sha(source)!=m['model_sha256']:raise ValueError('Stale plan')
    if not out.is_relative_to(project/'rigging') or not out.name.startswith('native_controls_'):raise ValueError('Output outside current stage')
    bounds={'head_roll_deg':(6,12),'body_roll_deg':(1,2.5),'head_roll_follow_deg':(0,.5),
            'breath_lift_px':(1,3),'cloth_sway_px':(.5,2),'gaze_width_fraction':(.06,.14),
            'gaze_height_fraction':(.04,.12),'brow_width_fraction':(.04,.12),'brow_angle_deg':(4,10)}
    for k,(lo,hi) in bounds.items():
        if not lo<=s[k]<=hi:raise ValueError('Setting outside bound: '+k)
    if s['body_roll_deg']+s['head_roll_follow_deg']>3:raise ValueError('Combined torso roll exceeds policy')
    smile_lift=s.get('smile_lower_lift_fraction',.45);smile_curve=s.get('smile_lower_curve_fraction',0);smile_aperture=s.get('smile_aperture_fraction',.7)
    if 'smile_lower_lift_fraction' in s and not (.12<=smile_lift<=.25 and .05<=smile_curve<=.15 and .4<=smile_aperture<=.65):raise ValueError('Unbounded smile correction')
    out.mkdir(exist_ok=False);d=ModelDocument(source);mats=read(source.parent/'materials_motion.json')
    rows={r['artmesh_id']:r for r in mats['layers']}
    records,changed=bind_eyes_and_brows(d,rows,m,s,smile_lift,smile_curve,smile_aperture)
    joint=m['measurement'];rotation=joint['head_roll_id'];rf=zero(d,d.source(rotation));origin=[float(rf.get(k)) for k in ['originX','originY']]
    if np.max(abs(np.array(origin)-joint['joint_in_common_parent']))>.001:raise ValueError('The shared rotation origin was not preserved')
    grid(d,rotation,{'ParamAngleZ':[-30,0,30]},[{'parameters':{'ParamAngleZ':z},'template_parameters':{},
        'values':{'angle':float(rf.get('angle'))+z*s['head_roll_deg']/30,'originX':origin[0],'originY':origin[1],
                  'scale':1,'isReflectX':False,'isReflectY':False}} for z in [-30,0,30]])
    changed.append(rotation)
    sway='NativeBodySwayZ';base=points(d,zero(d,d.source(sway)));canvas=base*1280
    full=joint['body_full_motion_until_y'];lock=joint['body_locked_from_y'];pivot=np.array(joint['body_geometry_pivot'])
    t=np.clip((canvas[:,1]-full)/(lock-full),0,1);weight=1-t*t*(3-2*t);cells=[]
    for z,b,breathe in itertools.product([-30,0,30],[-10,0,10],[0,.5,1]):
        angle=math.radians(z*s['head_roll_follow_deg']/30+b*s['body_roll_deg']/10)
        rot=np.array([[math.cos(angle),math.sin(angle)],[-math.sin(angle),math.cos(angle)]])
        delta=((canvas-pivot)@rot+pivot-canvas)*weight[:,None]
        delta[:,1]-=breathe*s['breath_lift_px']*weight
        cells.append({'parameters':{'ParamAngleZ':z,'ParamBodyAngleZ':b,'ParamBreath':breathe},'template_parameters':{},'positions':(base+delta/1280).tolist()})
    grid(d,sway,{'ParamAngleZ':[-30,0,30],'ParamBodyAngleZ':[-10,0,10],'ParamBreath':[0,.5,1]},cells);changed.append(sway)
    d.apply({'op':'create_parameter','parameter':'ParamClothSway','name':'服装轻摆','description':'Measured garment-only follow with a fixed upper region.','minValue':-1,'maxValue':1,'defaultValue':0,'template':'ParamMouthForm','after':'ParamBreath'})
    hem=max(rows[k]['mesh_rect'][1]+rows[k]['mesh_rect'][3] for k in ['Native_topwear','Native_skirt_front','Native_skirt_back'])
    for ident in ['Native_topwear','Native_skirt_front','Native_skirt_back']:
        src=d.source(ident);local=points(d,zero(d,src));native=points(d,src);a,error=affine(native,local,2e-6)
        r=rows[ident]['native_to_body'];world=native*r['scale']+r['translation']
        q=np.clip((world[:,1]-full)/(hem-full),0,1);w=q*q*(3-2*q)
        delta=np.c_[s['cloth_sway_px']*w,np.zeros(len(w))]/r['scale']@a[:2]
        grid(d,ident,{'ParamClothSway':[-1,0,1]},[{'parameters':{'ParamClothSway':v},'template_parameters':{},'positions':(local+v*delta).tolist()} for v in [-1,0,1]])
        changed.append(ident)
    authored=out/'FreshControls_Authored.cmo3';d.write_new(authored);save(out/'save_spec.json',{'operations':[]});final=out/'FreshControls.cmo3'
    run_native([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',out/'save_spec.json','--output',final,'--heap-gb',8,'--timeout-seconds',900],out/'native_save.log')
    run_native([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'native_export.log')
    duration=8.4;count=252;times=np.linspace(0,duration,count+1)
    opened=np.ones(len(times))
    for at in [1.2,5.4]:opened=np.minimum(opened,np.clip(abs(times-at)/.14,0,1))
    values={'ParamBreath':.5-.5*np.cos(times/4.2*2*np.pi),'ParamClothSway':.7*np.sin(times/4.2*2*np.pi),
            'ParamBodyAngleZ':1.5*np.sin(times/8.4*2*np.pi),'ParamEyeLOpen':opened,'ParamEyeROpen':opened}
    curves=[]
    for pid,vs in values.items():
        seg=[0.,float(vs[0])]
        for time,value in zip(times[1:],vs[1:]):seg.extend([0,float(time),float(value)])
        curves.append({'Target':'Parameter','Id':pid,'Segments':seg})
    motion={'Version':3,'Meta':{'Duration':duration,'Fps':30,'Loop':True,'AreBeziersRestricted':True,'FadeInTime':0.,'FadeOutTime':0.,
        'CurveCount':len(curves),'TotalSegmentCount':len(curves)*count,'TotalPointCount':len(curves)*(count+1),'UserDataCount':0,'TotalUserDataSize':0},'Curves':curves}
    save(out/'sdk/motions/FreshIdle.motion3.json',motion)
    model3=next((out/'sdk').glob('*.model3.json'));metadata=read(model3);save(out/'sdk/native_model3.source.json',metadata)
    metadata['FileReferences']['Motions']={'Idle':[{'File':'motions/FreshIdle.motion3.json'}]}
    metadata['Groups']=[{'Target':'Parameter','Name':'EyeBlink','Ids':['ParamEyeLOpen','ParamEyeROpen']}];save(model3,metadata)
    mats.update(model=str(final),model_sha256=sha(final));save(out/'materials_motion.json',mats)
    receipt=dict(cfg,model=str(final),model_sha256=sha(final),measurement=joint,control_measurement=m,records=records,
        changed_sources=changed,source_pixels_modified=False,status='native_saved_pending_actual_review',user_acceptance=False)
    save(out/'binding.json',receipt)
    run_native([ROOT/'tools/cubism_model_capabilities.py',final,'--output',out/'capabilities.json'],out/'capabilities.log')
    if verify_frozen_docs()!=freeze or sha(source)!=m['model_sha256']:raise ValueError('Source/freeze changed')
    print(json.dumps({'model':str(final),'model_sha256':sha(final),'status':receipt['status']}),flush=True)
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);a=p.parse_args();bind(a.spec.resolve())
