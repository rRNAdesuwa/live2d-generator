"""Replace only mouth-transition keyforms on the preserved fresh expression candidate."""
from pathlib import Path
import argparse,itertools,json,shutil
import numpy as np
from bind_fresh_native_head_body import points,affine,transform,run_native
from cubism_doc_api import ModelDocument
from deepseek_workflow_driver import ROOT,read,save,sha
from frozen_docs import verify_frozen_docs
from library_assets import LIBRARY


def repair(spec_path):
    spec=read(spec_path);freeze=verify_frozen_docs();source=Path(spec['source']);out=Path(spec['output']);settings=spec['settings']
    if spec['frozen_snapshot']!=freeze or sha(source)!=spec['source_sha256']:raise ValueError('Stale mouth-repair plan')
    if not .12<=settings['fade_end']<=.3 or not .8<=settings['crossover_height_ratio']<=1.2 or not 0<=settings['upper_anchor_fraction']<=.3:raise ValueError('Unbounded transition repair')
    if not out.is_relative_to(source.parent.parent) or not out.name.startswith('native_expressions_fresh_'):raise ValueError('Output scope mismatch')
    replay_validation=None
    if 'recorded_recipe_replay' in spec:
        from validate_fresh_recipe_replay import validate
        replay_validation=validate(spec,'mouth_transition')
    else:
        approval=read(source.parent/'codex_secondary_review.json')
        if approval['pass_for_model']:raise ValueError('A recorded visual failure is required')
    out.mkdir(exist_ok=False);old=read(source.parent/'binding.json');m=old['expression_measurement'];d=ModelDocument(source)
    if replay_validation is not None:save(out/'recorded_recipe_validation.json',replay_validation)
    mouth=d.source('Native_mouth');f=d.select_forms(mouth,{'ParamMouthOpenY':0})[0];mapping,_=affine(points(d,mouth),points(d,f),1e-5)
    bbox=m['mouth']['alpha_bbox'];native_width=bbox[2]-bbox[0];native_height=bbox[3]-bbox[1]
    center=np.array([m['mouth']['center'][0],bbox[1]+settings['upper_anchor_fraction']*native_height])
    manifest=read(LIBRARY/'mouths/art_v1/manifest.json');view=next(v for v in manifest['sets'] if v['kind']==old['settings']['mouth_kind'] and v['yaw']==v['pitch']==0);anc=view['states']['wide']['anchors'];origin=np.array(anc['upper_mid']);libwidth=anc['corner_image_right'][0]-anc['corner_image_left'][0];libheight=anc['lower_mid_checkpoint'][1]-anc['upper_mid'][1]
    def order(id):return int(next(n.text for n in d.forms(d.source(id))[0][1].iter() if n.get('xs.n')=='drawOrder'))
    end=settings['fade_end'];keys=sorted(set([0,.04,.05,.08,.12,end,.35,.5,1]));faceorder=order('Native_face');mouthorder=order('Native_mouth');changed=[]
    for i,slot in enumerate(['mouth_inner','tongue','teeth_upper','lip_lower','lip_upper']):
        id='Generic_'+slot;src=d.source(id);native=points(d,src);cells=[]
        for opening,form in itertools.product(keys,[-1,0,1]):
            width=np.interp(opening,[0,.04,.05,end,.5,1],[.004*libwidth,.95*native_width,native_width,1.04*native_width,1.10*native_width,old['settings']['mouth_width_ratio']*native_width])
            height=np.interp(opening,[0,.04,.05,end,.5,1],[.004*libheight,.003*libheight,.30*native_height,settings['crossover_height_ratio']*native_height,1.65*native_height,old['settings']['mouth_width_ratio']*native_width*old['settings']['mouth_height_width_ratio']])
            relative=native-origin;relative[:,0]*=1+.12*form;relative[:,1]+=18*form*np.maximum(0,1-((native[:,0]-256)/175)**2)
            target=relative*[width/libwidth,height/libheight]+center
            opacity=1-opening/.04 if opening<.04 else float(np.clip((opening-.05)/(end-.05),0,1))
            cells.append({'parameters':{'ParamMouthOpenY':opening,'ParamMouthForm':form},'template_parameters':{'ParamMouthOpenY':0,'ParamMouthForm':0},'positions':transform(target,mapping).tolist(),'opacity':opacity,'draw_order':faceorder-10+i if opening<.05 else mouthorder+1+i})
        d.apply({'op':'set_keyform_grid','target':id,'space':'parent_local','keys':{'ParamMouthOpenY':keys,'ParamMouthForm':[-1,0,1]},'forms':cells});changed.append(id)
    d.apply({'op':'set_keyform_grid','target':'Native_mouth','space':'parent_local','keys':{'ParamMouthOpenY':keys},'forms':[{'parameters':{'ParamMouthOpenY':v},'template_parameters':{'ParamMouthOpenY':0},'opacity':1-float(np.clip((v-.05)/(end-.05),0,1))} for v in keys]});changed.append('Native_mouth')
    authored=out/'MouthTransition_Authored.cmo3';d.write_new(authored);save(out/'save_spec.json',{'operations':[]});final=out/'FreshExpressions.cmo3'
    run_native([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',out/'save_spec.json','--output',final,'--heap-gb',8,'--timeout-seconds',900],out/'save_driver.log')
    run_native([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'export_driver.log')
    model3=next((out/'sdk').glob('*.model3.json'));meta=read(model3);save(out/'sdk/native_model3.source.json',meta);previous=read(next((source.parent/'sdk').glob('*.model3.json')))
    for name,key in [('motions','Motions'),('expressions','Expressions')]:shutil.copytree(source.parent/'sdk'/name,out/'sdk'/name);meta['FileReferences'][key]=previous['FileReferences'][key]
    meta['Groups']=previous['Groups'];save(model3,meta);mats=read(source.parent/'materials_motion.json');mats.update(model=str(final),model_sha256=sha(final))
    for row in mats['layers']:
        if row['artmesh_id'].startswith('Generic_') and row['slot'] in ['mouth_inner','tongue','teeth_upper','lip_lower','lip_upper']:row['placement'].update(upper_anchor_native=center.tolist(),library_reference=origin.tolist())
    save(out/'materials_motion.json',mats);shutil.copy2(source.parent/'asset_selection.json',out/'asset_selection.json')
    receipt=dict(old,model=str(final),model_sha256=sha(final),source=str(source),source_sha256=sha(source),mouth_transition_repair=spec,changed_sources=changed,
        status='mouth_transition_repaired_pending_visual_review',mouth_transition_keys=keys,mouth_upper_anchor_native=center.tolist(),user_acceptance=False)
    save(out/'binding.json',receipt);run_native([ROOT/'tools/cubism_model_capabilities.py',final,'--output',out/'capabilities.json'],out/'capabilities.log')
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen documents changed')
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);a=p.parse_args();repair(a.spec.resolve())
