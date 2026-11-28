"""Persist measured inertial hair settings through the native Cubism importer."""
from pathlib import Path
import json,shutil
import numpy as np
from bind_native_secondary_motion import ROOT,sha,save,run
from frozen_docs import verify_frozen_docs
from cubism_doc_api import ModelDocument

def main():
    freeze=verify_frozen_docs();rig=ROOT/'workspace/single_front_native_20261113/rigging';old=rig/'native_integrated_controls_v18'
    b=json.loads((old/'binding.json').read_text(encoding='utf-8'));source=Path(b['model'])
    if sha(source)!=b['model_sha256']:raise ValueError('Changed source model')
    path=old/'physics_calibration/runtime_result.json';data=json.loads(path.read_text(encoding='utf-8'))
    if data['model_sha256']!=sha(source):raise ValueError('Stale physics measurements')
    trial=data['trials'][0];physics=trial['spec'];a=np.array([r['output'] for r in trial['rows']])
    # Exclude explicit instantaneous parameter jumps from the amplitude estimate.
    # Such jumps remain stress cases and are reported, rather than disguised as
    # continuous tracking or used to reduce ordinary movement almost to zero.
    smooth=np.r_[a[:480],a[960:1440]];maxima=np.max(abs(smooth),axis=0);scales=.85/maxima
    for setting,scale in zip(physics['PhysicsSettings'],scales):setting['Output'][0]['Scale']=float(scale)
    out=rig/'native_inertia_v19';out.mkdir(exist_ok=False);save(out/'hair.physics3.json',physics)
    spec={'schema':'native-hair-inertia/1','frozen_snapshot':freeze,'source':str(source),'source_sha256':sha(source),
      'calibration':str(path),'calibration_sha256':sha(path),'calibration_continuous_peaks':maxima.tolist(),'output_scales':scales.tolist(),
      'normal_motion_target_output':.85,'calibration_excludes_instantaneous_jumps':True,
      'diagnosis':'Original small Delay values repeatedly placed moving particle x inside the official MovementThreshold deadband; recorded particle x and x velocity stayed zero. New delays preserve dynamic state and inertial settling.',
      'source_pixels_modified':False,'model_geometry_modified':False,'tool_sha256':sha(Path(__file__)),'user_acceptance':False}
    save(rig/'config/21_hair_inertia.json',spec)
    final=out/'Inertia_HeadBody_19.cmo3'
    run([ROOT/'tools/cubism_physics_import.py',source,'--physics',out/'hair.physics3.json','--output',final,'--replace-existing','--heap-gb',8,'--timeout-seconds',900],out/'physics_driver.log')
    run([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'export_driver.log')
    metadata=json.loads((old/'sdk/Integrated_HeadBody_18.model3.json').read_text());mp=out/'sdk/Inertia_HeadBody_19.model3.json';new=json.loads(mp.read_text())
    for folder in ['motions','expressions']:shutil.copytree(old/'sdk'/folder,out/'sdk'/folder)
    for key in ['Motions','Expressions']:new['FileReferences'][key]=metadata['FileReferences'][key]
    new['Groups']=metadata['Groups'];save(mp,new)
    before=ModelDocument(source);after=ModelDocument(final);differences=[]
    for s in before.sources:
        ident=before.source_id(s);target=after.source(ident)
        if [(p,f.attrib) for p,f in before.forms(s)]!=[(p,f.attrib) for p,f in after.forms(target)]:differences.append([ident,'forms'])
        for (_,f),(_,g) in zip(before.forms(s),after.forms(target)):
            a=before.field(f,'positions');z=after.field(g,'positions')
            if a is not None and not np.allclose(np.fromstring(a.text,sep=' '),np.fromstring(z.text,sep=' '),atol=2e-6,rtol=0,equal_nan=True):differences.append([ident,'positions'])
    if differences:raise ValueError('Physics-only import changed forms: '+str(differences))
    mats=json.loads((old/'materials_motion.json').read_text(encoding='utf-8'));mats.update(model=str(final),model_sha256=sha(final));save(out/'materials_motion.json',mats)
    save(out/'binding.json',dict(spec,model=str(final),model_sha256=sha(final),status='native_saved_pending_actual_physics_motion',verified_unchanged_source_forms=len(before.sources)))
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen docs changed')
    print(json.dumps({'model':str(final),'scales':scales.tolist(),'unchanged_sources':len(before.sources)}),flush=True)

if __name__=='__main__':main()
