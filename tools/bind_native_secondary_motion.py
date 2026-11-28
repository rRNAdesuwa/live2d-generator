"""Keep iris highlights outside pupil contraction and bind bounded hair physics."""
from pathlib import Path
import argparse,hashlib,json,shutil,subprocess,sys
import numpy as np
from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def pts(d,s):return np.fromstring(d.field(s,'positions').text,sep=' ').reshape(-1,2)
def smooth(v):v=np.clip(v,0,1);return v*v*(3-2*v)
def run(args,log):
    with log.open('x',encoding='utf-8') as f:r=subprocess.run([sys.executable,'-B',*[str(x) for x in args]],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError('Native step failed: '+str(log))
def main(project):
    freeze=verify_frozen_docs();rig=project/'rigging';old=rig/'native_expressions_v12';source=old/'Expressions_HeadBody_12.cmo3';out=rig/'native_secondary_v13';out.mkdir(exist_ok=False)
    if sha(source)!='3d04faae07f8296cf438a60fdb0ef92163cb25ad61d044242e206bd858a68696':raise ValueError('Baseline changed')
    d=ModelDocument(source);records=[]
    spec={'schema':'native-secondary-motion/1','frozen_snapshot':freeze,'source':str(source),'source_sha256':sha(source),'output':str(out),'script_sha256':sha(__file__),'source_pixels_modified':False,'status':'planned'};save(rig/'config/15_native_secondary_motion.json',spec)
    pupil=json.loads((old/'expression_spec.json').read_text())['pupil_measurement']
    for side,short,radii,inner in [('LEFT','L',[18,17],.55),('RIGHT','R',[21,25],.52)]:
        s=d.source('Native_iris_'+side);native=pts(d,s);default=d.select_forms(s,{'ParamEye'+short+'Open':1,'ParamPupilSmall':0,'ParamEyeSpiral':0})[0];local=pts(d,default);basis=np.c_[native,np.ones(len(native))];a=np.linalg.lstsq(basis,local,rcond=None)[0]
        center=np.array(pupil[side]['center']);v=(native-center)/radii;r=np.linalg.norm(v,axis=1)
        for params,form in d.forms(s):
            small=params['ParamPupilSmall'];k=1-.65*small;rp=np.where(r<=inner,r*k,np.where(r<1,inner*k+(r-inner)*(1-inner*k)/(1-inner),r));factor=np.divide(rp,r,out=np.ones_like(r),where=r>1e-10);delta=v*(factor[:,None]-1)*radii
            d.apply({'op':'set_form_positions','target':'Native_iris_'+side,'parameters':params,'space':'parent_local','positions':(local+delta@a[:2]).tolist()})
        records.append({'id':'Native_iris_'+side,'pupil_center_native':center.tolist(),'fixed_ring_radius_native':radii,'contracted_core_fraction':inner,'minimum_scale':.35,'purpose':'Keep the upper iris highlight outside the deformed ring'})
    for id in ['Native_hair_front','Native_hair_back']:
        s=d.source(id);forms=d.forms(s)
        if len(forms)!=1:raise ValueError('Secondary hair already bound')
        native=pts(d,s);local=pts(d,forms[0][1]);basis=np.c_[native,np.ones(len(native))];a=np.linalg.lstsq(basis,local,rcond=None)[0];residual=float(np.max(abs(basis@a-local)))
        if residual>3e-5:raise ValueError('Hair rest frame requires a nonaffine mapping')
        x,y=native[:,0],native[:,1]
        if id=='Native_hair_front':
            front=smooth((y-135)/100)*(1-smooth((y-275)/100))*np.exp(-((x-625)/65)**4)
            side=smooth((abs(x-625)-30)/55)*smooth((y-175)/180)
            keys={'ParamHairFront':[-1,0,1],'ParamHairSide':[-1,0,1]};cells=[]
            for f in [-1,0,1]:
                for svalue in [-1,0,1]:
                    delta=np.c_[3*f*front+5*svalue*side,.8*f*front+1.2*svalue*side*np.sign(x-625)]
                    cells.append({'parameters':{'ParamHairFront':f,'ParamHairSide':svalue},'template_parameters':{},'positions':(local+delta@a[:2]).tolist()})
        else:
            back=smooth((y-175)/540);side=smooth((abs(x-625)-90)/170)*smooth((y-180)/280)
            keys={'ParamHairBack':[-1,0,1],'ParamHairSide':[-1,0,1]};cells=[]
            for b in [-1,0,1]:
                for svalue in [-1,0,1]:
                    delta=np.c_[8*b*back+4*svalue*side,1.5*b*back*np.sign(x-625)]
                    cells.append({'parameters':{'ParamHairBack':b,'ParamHairSide':svalue},'template_parameters':{},'positions':(local+delta@a[:2]).tolist()})
        d.apply({'op':'set_keyform_grid','target':id,'space':'parent_local','keys':keys,'forms':cells});records.append({'id':id,'root_lock_canvas_y':135 if id=='Native_hair_front' else 175,'affine_fit_residual_local':residual,'original_local_positions_preserved_at_zero':True})
    settings=[]
    for i,(pid,delay,scale) in enumerate([('ParamHairFront',.12,.055),('ParamHairSide',.17,.060),('ParamHairBack',.22,.065)]):
        settings.append({'Id':'PhysicsHair'+str(i+1),'Input':[{'Source':{'Target':'Parameter','Id':'ParamAngleX'},'Weight':45,'Type':'X','Reflect':False},{'Source':{'Target':'Parameter','Id':'ParamAngleZ'},'Weight':55,'Type':'Angle','Reflect':False}],
        'Output':[{'Destination':{'Target':'Parameter','Id':pid},'VertexIndex':2,'Scale':scale,'Weight':100,'Type':'Angle','Reflect':False}],
        'Vertices':[{'Position':{'X':0,'Y':0},'Mobility':0,'Delay':0,'Acceleration':0,'Radius':0},{'Position':{'X':0,'Y':10},'Mobility':.8,'Delay':delay,'Acceleration':1,'Radius':10},{'Position':{'X':0,'Y':23},'Mobility':.75,'Delay':delay+.03,'Acceleration':1,'Radius':13}],
        'Normalization':{'Position':{'Minimum':-10,'Default':0,'Maximum':10},'Angle':{'Minimum':-10,'Default':0,'Maximum':10}}})
    physics={'Version':3,'Meta':{'PhysicsSettingCount':3,'TotalInputCount':6,'TotalOutputCount':3,'VertexCount':9,'EffectiveForces':{'Gravity':{'X':0,'Y':-1},'Wind':{'X':0,'Y':0}},'PhysicsDictionary':[{'Id':s['Id'],'Name':s['Output'][0]['Destination']['Id']} for s in settings],'Fps':60},'PhysicsSettings':settings};save(out/'hair.physics3.json',physics)
    authored=out/'Secondary_Authored.cmo3';d.write_new(authored);save(out/'save_spec.json',{'operations':[]});saved=out/'Secondary_Saved.cmo3'
    run([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',out/'save_spec.json','--output',saved,'--heap-gb',8,'--timeout-seconds',900],out/'save_driver.log')
    final=out/'Secondary_HeadBody_13.cmo3';run([ROOT/'tools/cubism_physics_import.py',saved,'--physics',out/'hair.physics3.json','--output',final,'--heap-gb',8,'--timeout-seconds',900],out/'physics_driver.log')
    run([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'export_driver.log')
    sdk=out/'sdk';mf=next(sdk.glob('*.model3.json'));metadata=json.loads(mf.read_text());save(sdk/'native_model3.source.json',metadata);oldmeta=json.loads(next((old/'sdk').glob('*.model3.json')).read_text())
    for name in ['motions','expressions']:shutil.copytree(old/'sdk'/name,sdk/name)
    for key in ['Motions','Expressions']:metadata['FileReferences'][key]=oldmeta['FileReferences'][key]
    if 'Physics' not in metadata['FileReferences']:shutil.copyfile(out/'hair.physics3.json',sdk/'hair.physics3.json');metadata['FileReferences']['Physics']='hair.physics3.json'
    metadata['Groups']=oldmeta['Groups'];save(mf,metadata)
    mats=json.loads((old/'materials_motion.json').read_text(encoding='utf-8'));mats.update(model=str(final),model_sha256=sha(final),secondary_hair_physics_bound=True);save(out/'materials_motion.json',mats)
    save(out/'binding.json',dict(spec,status='native_saved_pending_secondary_and_expression_review',model=str(final),model_sha256=sha(final),records=records,user_acceptance=False))
    run([ROOT/'tools/cubism_model_capabilities.py',final,'--output',out/'capabilities.json'],out/'capabilities.log')
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen rules changed')
    print(json.dumps({'model':str(final),'model_sha256':sha(final),'hair_physics_groups':3}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);a=p.parse_args();main(a.project.resolve())
