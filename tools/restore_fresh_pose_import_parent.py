"""Restore the one root relationship changed by the fresh pose native import."""
from pathlib import Path
import copy
import shutil
import subprocess
import sys
from deepseek_workflow_driver import ROOT, read, save, sha
from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs
from audit_fresh_pose_arms import preservation


def restore(folder):
    freeze=verify_frozen_docs(); binding=read(folder/'binding.json')
    source=Path(binding['source_model']); candidate=Path(binding['model'])
    if binding['frozen_snapshot']!=freeze or sha(source)!=binding['source_model_sha256'] or sha(candidate)!=binding['model_sha256']:
        raise ValueError('Original/candidate provenance changed')
    old,doc=ModelDocument(source),ModelDocument(candidate)
    def parent(d,s):
        node=d.named(s,'targetDeformerGuid','CDeformerGuid')
        return d.resolve(node).get('uuid') if node is not None else None
    differences=[old.source_id(s) for s in old.sources if parent(old,s)!=parent(doc,doc.source(old.source_id(s)))]
    if differences!=['ExpressionsImport_Rotation']:
        raise ValueError('Only the observed native import root change is supported: '+str(differences))
    target=doc.named(doc.source(differences[0]),'targetDeformerGuid','CDeformerGuid')
    original=old.resolve(old.named(old.source(differences[0]),'targetDeformerGuid','CDeformerGuid'))
    if original.get('note')!='ROOT':raise ValueError('Original source was not at model root')
    before=parent(doc,doc.source(differences[0]))
    target.clear();target.attrib.update({'xs.n':'targetDeformerGuid','uuid':original.get('uuid'),'note':'ROOT'})
    out=folder/'root_parent_repair';out.mkdir(exist_ok=False)
    authored=out/'FreshPoseArmsRootRestored_Authored.cmo3';doc.write_new(authored)
    save(out/'repair_plan.json',{'frozen_snapshot':freeze,'candidate':str(candidate),'candidate_sha256':sha(candidate),
        'source':str(source),'source_sha256':sha(source),'implementation_sha256':sha(__file__),
        'only_change':{'id':differences[0],'before_parent':before,'after_parent':original.get('uuid')},
        'source_pixels_modified':False,'visual_repair':False,'user_acceptance':False})
    save(out/'save_spec.json',{'operations':[]})
    final=out/'FreshPoseArms.cmo3'
    def run(args,log):
        with (out/log).open('x',encoding='utf-8') as stream:
            result=subprocess.run([sys.executable,'-B',*[str(v) for v in args]],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError('Native operation failed; preserve '+str(out/log))
    run([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',out/'save_spec.json','--output',final,'--heap-gb',8,'--timeout-seconds',900],'save_driver.log')
    save(out/'source_preservation_before_export.json',preservation(source,final))
    run([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],'export_driver.log')
    meta=read(out/'sdk/FreshPoseArms.model3.json');previous=read(folder/'sdk/FreshPoseArms.model3.json')
    for name in ['expressions','motions']:
        shutil.copytree(folder/'sdk'/name,out/'sdk'/name)
    for key in ['Expressions','Motions']:meta['FileReferences'][key]=copy.deepcopy(previous['FileReferences'][key])
    meta['Groups']=copy.deepcopy(previous['Groups']);save(out/'sdk/FreshPoseArms.model3.json',meta)
    if read(out/'sdk'/meta['FileReferences']['Physics'])!=read(folder/'sdk'/previous['FileReferences']['Physics']):
        raise ValueError('Native saving changed existing physics')
    for name in ['pose_binding_spec.json','asset_import.json']:
        shutil.copy2(folder/name,out/name)
    materials=read(folder/'materials_motion.json');materials.update(model=str(final),model_sha256=sha(final));save(out/'materials_motion.json',materials)
    binding.update(model=str(final),model_sha256=sha(final),technical_repair=str(out/'repair_plan.json'))
    save(out/'binding.json',binding)
    run([ROOT/'tools/cubism_model_capabilities.py',final,'--output',out/'capabilities.json'],'capabilities.log')
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen instructions changed')
    return {'folder':str(out),'model':str(final),'model_sha256':sha(final),'restored_original_parent':True,'new_inference':False,'user_acceptance':False}
