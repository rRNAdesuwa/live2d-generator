"""Bind measured native eyelids and clipped iris gaze on a preserved model copy."""
from pathlib import Path
import argparse, hashlib, json, shutil, subprocess, sys
import numpy as np
from cubism_doc_api import ModelDocument
from cubism_compact_mesh import apply as compact
from frozen_docs import verify_frozen_docs

ROOT=Path(__file__).resolve().parents[1]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v): p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def pts(d,s): return np.fromstring(d.field(s,'positions').text,sep=' ').reshape(-1,2)
def run(args,log):
    with log.open('x',encoding='utf-8') as stream:
        result=subprocess.run([sys.executable,'-B',*[str(x) for x in args]],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode: raise RuntimeError('Native operation failed: '+str(log))

def main(project,revision):
    freeze=verify_frozen_docs();rig=project/'rigging';old=rig/'native_breath_cloth_v9'
    source=old/'BreathCloth_HeadBody_09.cmo3'
    if sha(source)!='caa842199843706187600464def1723f2261f7e637133c61870d768b56058f6d':raise ValueError('Unexpected baseline')
    measured=rig/'eye_measurement_v1/measurement.json';measurement=json.loads(measured.read_text())
    mats=json.loads((old/'materials_motion.json').read_text(encoding='utf-8'));rows={r['artmesh_id']:r for r in mats['layers']}
    d=ModelDocument(source);records=[];open_keys=[0,.06,1/3,2/3,1]
    out=rig/('native_eyes_v'+str(revision));out.mkdir(exist_ok=False)
    spec={'schema':'native-measured-eyes/1','frozen_snapshot':freeze,'source':str(source),'source_sha256':sha(source),'measurement':str(measured),'measurement_sha256':sha(measured),'output':str(out),'open_keys':open_keys,'smile_keys':[0,1],'gaze_keys':[-1,0,1],'source_pixels_modified':False,'iris_geometry_not_scaled_for_blink':True,'source_script_sha256':sha(__file__),'reference':'https://docs.live2d.com/en/cubism-editor-manual/clipping-mask/','status':'planned_pending_native_export_and_visual_review'}
    spec['revision']=revision
    spec['smooth_closure_curve_and_dense_eye_mesh']=revision>=11
    save(rig/'config'/('13_native_eyes_v'+str(revision)+'.json'),spec)
    for side,short,gaze_warp in [('LEFT','L','Warp9'),('RIGHT','R','Warp10')]:
        rec=measurement['eyes'][side]
        if sha(rec['white_source'])!=rec['white_sha256']:raise ValueError('Native white changed')
        opening='ParamEye'+short+'Open';smile='ParamEye'+short+'Smile'
        d.apply({'op':'set_parameter','parameter':opening,'values':{'minValue':0,'maxValue':1,'defaultValue':1}})
        d.apply({'op':'set_parameter','parameter':smile,'values':{'minValue':0,'maxValue':1,'defaultValue':0}})
        maps={}
        for kind in ['eye_white','lash']:
            ident='Native_'+kind+'_'+side
            if revision>=11:compact(d,{'target':ident,'rect':rows[ident]['mesh_rect'],'divisions':[32,24]})
            s=d.source(ident);fs=d.forms(s)
            if len(fs)!=1 or fs[0][0]:raise ValueError('Eye source already animated')
            native=pts(d,s);local=pts(d,fs[0][1]);basis=np.c_[native,np.ones(len(native))]
            affine=np.linalg.lstsq(basis,local,rcond=None)[0];error=float(np.max(abs(basis@affine-local)))
            if error>2e-6:raise ValueError('Eye source is not affine at rest')
            maps[kind]=affine
            top=np.interp(native[:,0],rec['columns'],rec['top']);bottom=np.interp(native[:,0],rec['columns'],rec['bottom']);height=np.maximum(bottom-top,2)
            cells=[]
            for smiling in [0,1]:
                for opened in open_keys:
                    # A monotone map translates lashes outside the aperture at full thickness.
                    # Only the gap between measured upper/lower boundaries is compressed.
                    lower=bottom-(.45*smiling+.10*(1-opened))*height
                    if revision>=11:
                        cx=np.array(rec['columns']);bn=np.array(rec['bottom']);nx=(cx-cx.mean())/(np.ptp(cx)/2);keep=abs(nx)<.7
                        coeff=np.polyfit(nx[keep],bn[keep],2);norm=(native[:,0]-cx.mean())/(np.ptp(cx)/2)
                        neutral=coeff[2]-.08*np.max(height)+.45*coeff[0]*norm**2+.5*coeff[1]*norm
                        happy=coeff[2]-.60*np.max(height)-.30*coeff[0]*norm**2+.5*coeff[1]*norm
                        closed=(1-smiling)*neutral+smiling*happy
                        lower=opened*(bottom-.45*smiling*height)+(1-opened)*closed
                    ratio=max(opened,.025)*(1-.30*smiling)
                    upper=lower-ratio*height
                    y=native[:,1]
                    lash_thickness=1-.30*(1-opened) if revision>=11 else 1
                    mapped_y=np.where(y<top,upper+(y-top)*lash_thickness,np.where(y>bottom,y+(lower-bottom),upper+(y-top)*ratio))
                    moved=native.copy();moved[:,1]=mapped_y
                    new=local if opened==1 and smiling==0 else np.c_[moved,np.ones(len(moved))]@affine
                    cell={'parameters':{opening:opened,smile:smiling},'template_parameters':{},'positions':new.tolist()}
                    if kind=='eye_white':cell['opacity']=0 if opened==0 else 1
                    cells.append(cell)
            d.apply({'op':'set_keyform_grid','target':ident,'space':'parent_local','keys':{opening:open_keys,smile:[0,1]},'forms':cells})
            records.append({'id':ident,'native_to_parent_local':affine.tolist(),'fit_error':error,'keyforms':len(cells),'closed_white_hidden':kind=='eye_white'})
        iris='Native_iris_'+side
        d.apply({'op':'set_keyform_grid','target':iris,'space':'parent_local','keys':{opening:[0,.06,1]},'forms':[{'parameters':{opening:o},'template_parameters':{},'opacity':0 if o==0 else 1} for o in [0,.06,1]]})
        d.apply({'op':'set_clipping','target':iris,'masks':['Native_eye_white_'+side]})
        warp=d.source(gaze_warp);wf=d.forms(warp)
        if len(wf)!=1 or wf[0][0]:raise ValueError('Iris gaze warp already animated')
        grid=pts(d,wf[0][1]);white_affine=maps['eye_white']
        gx=(max(rec['columns'])-min(rec['columns']))*.12;gy=float(np.max(np.array(rec['bottom'])-rec['top']))*.08
        d.apply({'op':'set_keyform_grid','target':gaze_warp,'space':'parent_local','keys':{'ParamEyeBallX':[-1,0,1],'ParamEyeBallY':[-1,0,1]},'forms':[{'parameters':{'ParamEyeBallX':x,'ParamEyeBallY':y},'template_parameters':{},'positions':(grid+np.array([x*gx,-y*gy])@white_affine[:2]).tolist()} for y in [-1,0,1] for x in [-1,0,1]]})
        records.append({'id':gaze_warp,'gaze_amplitude_native_px':[gx,gy],'iris_scale_unchanged':True})
    authored=out/'Eyes_Authored.cmo3';d.write_new(authored);save(out/'save_spec.json',{'operations':[]});final=out/('Eyes_HeadBody_'+str(revision)+'.cmo3')
    run([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',out/'save_spec.json','--output',final,'--heap-gb',8,'--timeout-seconds',900],out/'save_driver.log')
    run([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'export_driver.log')
    sdk=out/'sdk';model_file=next(sdk.glob('*.model3.json'));metadata=json.loads(model_file.read_text());save(sdk/'native_model3.source.json',metadata)
    (sdk/'motions').mkdir();shutil.copyfile(old/'sdk/motions/IdleBreathFinal.motion3.json',sdk/'motions/IdleBreathFinal.motion3.json')
    metadata['FileReferences']['Motions']={'Idle':[{'File':'motions/IdleBreathFinal.motion3.json'}]}
    metadata['Groups']=[{'Target':'Parameter','Name':'EyeBlink','Ids':['ParamEyeLOpen','ParamEyeROpen']}]
    save(model_file,metadata)
    mats.update(model=str(final),model_sha256=sha(final),native_eyes_bound=True);save(out/'materials_motion.json',mats)
    save(out/'binding.json',dict(spec,status='native_saved_pending_visual_review',model=str(final),model_sha256=sha(final),records=records,user_acceptance=False))
    run([ROOT/'tools/cubism_model_capabilities.py',final,'--output',out/'capabilities.json'],out/'capabilities.log')
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen docs changed')
    print(json.dumps({'model':str(final),'model_sha256':sha(final),'new_bound_controls':6,'status':'pending_actual_visual_review'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);p.add_argument('--revision',type=int,choices=[10,11],default=10);a=p.parse_args();main(a.project.resolve(),a.revision)
