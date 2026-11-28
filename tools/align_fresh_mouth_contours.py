"""Align native mouth ink to the open-mouth contour before the color handover."""
from pathlib import Path
import argparse,itertools,shutil
import numpy as np
from PIL import Image
from bind_fresh_native_head_body import points,affine,transform,run_native
from cubism_doc_api import ModelDocument
from deepseek_workflow_driver import ROOT,read,save,sha
from frozen_docs import verify_frozen_docs
from library_assets import LIBRARY

def contour(alpha):
    xs=np.flatnonzero((alpha>=128).any(0));tops=[];bottoms=[]
    for x in xs:
        ys=np.flatnonzero(alpha[:,x]>=128);tops.append(ys.min());bottoms.append(ys.max())
    return xs,np.array(tops),np.array(bottoms)

def bind(spec_path):
    cfg=read(spec_path);freeze=verify_frozen_docs();source=Path(cfg['source']);out=Path(cfg['output']);s=cfg['settings']
    if cfg['frozen_snapshot']!=freeze or sha(source)!=cfg['source_sha256']:raise ValueError('Stale source')
    if not .12<=s['fade_end']<=.25 or not .8<=s['initial_height_ratio']<=1.2:raise ValueError('Unbounded contour repair')
    replay_validation=None
    if 'recorded_recipe_replay' in cfg:
        from validate_fresh_recipe_replay import validate
        replay_validation=validate(cfg,'mouth_contour')
    else:
        if out.parent!=source.parent.parent or out.name!='native_expressions_fresh_v10':raise ValueError('Output scope')
        if read(source.parent/'codex_secondary_review.json')['pass_for_model']:raise ValueError('Visual rejection required')
    out.mkdir(exist_ok=False);b=read(source.parent/'binding.json');m=b['expression_measurement'];d=ModelDocument(source);mats=read(source.parent/'materials_motion.json')
    if replay_validation is not None:save(out/'recorded_recipe_validation.json',replay_validation)
    native=points(d,d.source('Native_mouth'));rest=points(d,d.select_forms(d.source('Native_mouth'),{'ParamMouthOpenY':0})[0]);mapping,_=affine(native,rest,1e-5)
    original_alpha=np.asarray(Image.open(m['mouth']['source']).convert('RGBA'))[:,:,3];ox,ot,ob=contour(original_alpha)
    generic_ids=['Generic_'+n for n in ['mouth_inner','tongue','teeth_upper','lip_lower','lip_upper']]
    alphas=[np.asarray(Image.open(next(r['image'] for r in mats['layers'] if r['artmesh_id']==id)).convert('RGBA'))[:,:,3] for id in ['Generic_mouth_inner','Generic_lip_lower','Generic_lip_upper']]
    lx,lt,lb=contour(np.maximum.reduce(alphas));bbox=m['mouth']['alpha_bbox'];nw=bbox[2]-bbox[0];nh=bbox[3]-bbox[1]
    manifest=read(LIBRARY/'mouths/art_v1/manifest.json');v=next(v for v in manifest['sets'] if v['kind']==b['settings']['mouth_kind'] and v['yaw']==v['pitch']==0);anc=v['states']['wide']['anchors'];origin=np.array(anc['upper_mid']);lw=anc['corner_image_right'][0]-anc['corner_image_left'][0];lh=anc['lower_mid_checkpoint'][1]-anc['upper_mid'][1]
    center=np.array(b['mouth_upper_anchor_native']);end=s['fade_end'];keys=sorted(set([0,.02,.04,.05,.08,.10,.12,.15,end,.35,.5,1]))
    def geometry(opening,form,xy):
        width=np.interp(opening,[0,.04,.05,end,.5,1],[.004*lw,.95*nw,nw,1.04*nw,1.10*nw,b['settings']['mouth_width_ratio']*nw])
        height=np.interp(opening,[0,.04,.05,end,.5,1],[.004*lh,.003*lh,s['initial_height_ratio']*nh,1.10*nh,1.65*nh,b['settings']['mouth_width_ratio']*nw*b['settings']['mouth_height_width_ratio']])
        relative=xy-origin;relative[:,0]*=1+.12*form;relative[:,1]+=18*form*np.maximum(0,1-((xy[:,0]-256)/175)**2)
        return relative*[width/lw,height/lh]+center
    def order(id):return int(next(n.text for n in d.forms(d.source(id))[0][1].iter() if n.get('xs.n')=='drawOrder'))
    face_order=order('Native_face');mouth_order=order('Native_mouth')
    for i,id in enumerate(generic_ids):
        xy=points(d,d.source(id));cells=[]
        for opening,form in itertools.product(keys,[-1,0,1]):
            opacity=1-opening/.04 if opening<.04 else float(np.clip((opening-.05)/(end-.05),0,1))
            cells.append({'parameters':{'ParamMouthOpenY':opening,'ParamMouthForm':form},'template_parameters':{'ParamMouthOpenY':0,'ParamMouthForm':0},'positions':transform(geometry(opening,form,xy),mapping).tolist(),'opacity':opacity,'draw_order':face_order-10+i if opening<.05 else mouth_order+1+i})
        d.apply({'op':'set_keyform_grid','target':id,'space':'parent_local','keys':{'ParamMouthOpenY':keys,'ParamMouthForm':[-1,0,1]},'forms':cells})
    # Move the original ink by coordinates only. Its whole source image stays intact.
    libx=(native[:,0]-ox[0])/(ox[-1]-ox[0])*(lx[-1]-lx[0])+lx[0]
    top=np.interp(native[:,0],ox,ot);bot=np.interp(native[:,0],ox,ob);fraction=(native[:,1]-top)/np.maximum(bot-top,nh*.25)
    libtop=np.interp(libx,lx,lt);libbot=np.interp(libx,lx,lb);libpoints=np.c_[libx,libtop+fraction*np.maximum(libbot-libtop,2)]
    cells=[]
    for opening,form in itertools.product(keys,[-1,0,1]):
        t=float(np.clip(opening/.05,0,1));weight=t*t*(3-2*t)
        aligned=geometry(max(.05,opening),form,libpoints);target=native*(1-weight)+aligned*weight
        cells.append({'parameters':{'ParamMouthOpenY':opening,'ParamMouthForm':form},'template_parameters':{'ParamMouthOpenY':0},'positions':(rest if opening==0 else transform(target,mapping)).tolist(),'opacity':1-float(np.clip((opening-.05)/(end-.05),0,1))})
    d.apply({'op':'set_keyform_grid','target':'Native_mouth','space':'parent_local','keys':{'ParamMouthOpenY':keys,'ParamMouthForm':[-1,0,1]},'forms':cells})
    authored=out/'ContourAligned_Authored.cmo3';d.write_new(authored);save(out/'save_spec.json',{'operations':[]});final=out/'FreshExpressions.cmo3'
    run_native([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',out/'save_spec.json','--output',final,'--heap-gb',8,'--timeout-seconds',900],out/'save_driver.log')
    run_native([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'export_driver.log')
    mf=next((out/'sdk').glob('*.model3.json'));meta=read(mf);save(out/'sdk/native_model3.source.json',meta);oldmeta=read(next((source.parent/'sdk').glob('*.model3.json')))
    for name,key in [('motions','Motions'),('expressions','Expressions')]:shutil.copytree(source.parent/'sdk'/name,out/'sdk'/name);meta['FileReferences'][key]=oldmeta['FileReferences'][key]
    meta['Groups']=oldmeta['Groups'];save(mf,meta);mats.update(model=str(final),model_sha256=sha(final));save(out/'materials_motion.json',mats);shutil.copy2(source.parent/'asset_selection.json',out/'asset_selection.json')
    receipt=dict(b,model=str(final),model_sha256=sha(final),source=str(source),source_sha256=sha(source),contour_repair=cfg,changed_sources=generic_ids+['Native_mouth'],status='native_saved_pending_contour_review',user_acceptance=False)
    save(out/'binding.json',receipt);run_native([ROOT/'tools/cubism_model_capabilities.py',final,'--output',out/'capabilities.json'],out/'capabilities.log')
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen docs changed')
    return receipt

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);a=p.parse_args();bind(a.spec.resolve())
