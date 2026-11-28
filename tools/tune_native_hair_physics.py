"""Tune actual hair-physics output from measured runtime ranges, on a new model."""
from pathlib import Path
import argparse,json,shutil
from bind_native_secondary_motion import sha,save,run,ROOT
from frozen_docs import verify_frozen_docs

def main(project):
    freeze=verify_frozen_docs();rig=project/'rigging';old=rig/'native_secondary_v13';out=rig/'native_controls_v14';out.mkdir(exist_ok=False);source=old/'Secondary_HeadBody_13.cmo3'
    if sha(source)!='dba583676b5804881da516e097f4931298483410cea3ecd1aa60016d8ceb8504':raise ValueError('Unexpected baseline')
    evidence=old/'control_audit/runtime_result.json';data=json.loads(evidence.read_text());states=[s for s in data['geometry'] if s['kind']=='physics']
    if data['model_sha256']!=sha(source) or len(states)!=120:raise ValueError('Measured physics evidence mismatch')
    metadata=json.loads(next((old/'sdk').glob('*.model3.json')).read_text());physics=json.loads((old/'sdk'/metadata['FileReferences']['Physics']).read_text());changes=[]
    scales={'ParamHairFront':1.7,'ParamHairSide':1.8,'ParamHairBack':1.9}
    for setting in physics['PhysicsSettings']:
        output=setting['Output'][0];pid=output['Destination']['Id'];changes.append({'id':pid,'before_scale':output['Scale'],'after_scale':scales[pid],'measured_old_min':min(s['physical_values'][pid] for s in states),'measured_old_max':max(s['physical_values'][pid] for s in states)});output['Scale']=scales[pid]
    config={'schema':'measured-hair-physics-tuning/1','frozen_snapshot':freeze,'source':str(source),'source_sha256':sha(source),'evidence':str(evidence),'evidence_sha256':sha(evidence),'changes':changes,'model_geometry_changes':False,'source_pixels_modified':False,'status':'planned_pending_actual_motion_review'}
    save(rig/'config/16_tuned_hair_physics.json',config);save(out/'hair.physics3.json',physics)
    final=out/'Controls_HeadBody_14.cmo3';run([ROOT/'tools/cubism_physics_import.py',source,'--physics',out/'hair.physics3.json','--output',final,'--replace-existing','--heap-gb',8,'--timeout-seconds',900],out/'physics_driver.log')
    run([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'export_driver.log')
    sdk=out/'sdk';mf=next(sdk.glob('*.model3.json'));newmeta=json.loads(mf.read_text());save(sdk/'native_model3.source.json',newmeta)
    for name in ['motions','expressions']:shutil.copytree(old/'sdk'/name,sdk/name)
    for name in ['Motions','Expressions']:newmeta['FileReferences'][name]=metadata['FileReferences'][name]
    newmeta['Groups']=metadata['Groups'];save(mf,newmeta)
    mats=json.loads((old/'materials_motion.json').read_text(encoding='utf-8'));mats.update(model=str(final),model_sha256=sha(final));save(out/'materials_motion.json',mats)
    save(out/'binding.json',dict(config,status='native_saved_pending_actual_motion_review',model=str(final),model_sha256=sha(final),user_acceptance=False))
    run([ROOT/'tools/cubism_model_capabilities.py',final,'--output',out/'capabilities.json'],out/'capabilities.log')
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen rules changed')
    print(json.dumps({'model':str(final),'model_sha256':sha(final),'geometry_unchanged':True}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);a=p.parse_args();main(a.project.resolve())
