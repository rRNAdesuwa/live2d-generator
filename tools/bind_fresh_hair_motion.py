"""Current-character hair-root measurements and native Cubism secondary motion."""
from pathlib import Path
import argparse,itertools,shutil
import numpy as np
from PIL import Image,ImageDraw
from cubism_attachment import smooth, physics
from cubism_doc_api import ModelDocument
from bind_fresh_native_head_body import points,affine,run_native
from deepseek_workflow_driver import ROOT,read,save,sha
from frozen_docs import verify_frozen_docs


def measure(project):
    freeze=verify_frozen_docs();ptr=read(project/'rigging/config/current_stage.json');source=Path(ptr['model']);b=read(source.parent/'binding.json')
    if sha(source)!=ptr['model_sha256'] or freeze!=ptr['frozen_snapshot']:raise ValueError('Stale current model')
    out=project/'rigging/hair_measurement_v1';out.mkdir(exist_ok=False);d=ModelDocument(source);mats=read(source.parent/'materials_motion.json');layers={r['artmesh_id']:r for r in mats['layers']}
    face=layers['Native_face'];alpha=np.asarray(Image.open(face['image']).convert('RGBA'))[:,:,3];ys,xs=np.where(alpha>=128);tr=face['native_to_body'];lo=np.array([xs.min(),ys.min()])*tr['scale']+tr['translation'];hi=np.array([xs.max(),ys.max()])*tr['scale']+tr['translation'];width=float(hi[0]-lo[0])
    irises=b['expression_measurement']['pupils'];eye_native=np.mean([irises[k]['dark_component']['center'] for k in ['LEFT','RIGHT']],0);eye=eye_native*tr['scale']+tr['translation'];records={}
    canvas=Image.new('RGBA',(1280,1280),(218,221,228,255))
    for id in ['Native_hair_back','Native_face','Native_hair_front']:
        row=layers[id];im=Image.open(row['image']).convert('RGBA');t=row['native_to_body']
        if t['scale']==1 and t['translation']==[0.,0.]:canvas.alpha_composite(im)
    for id in ['Native_hair_front','Native_hair_back']:
        row=layers[id]
        if row['native_to_body']['scale']!=1 or row['native_to_body']['translation']!=[0.,0.]:raise ValueError('Hair measurement needs registered source-canvas pixels')
        xy=points(d,d.source(id));forms=d.forms(d.source(id))
        if len(forms)!=1 or forms[0][0]:raise ValueError('Hair is already keyed')
        _,error=affine(xy,points(d,forms[0][1]),2e-5);a=np.asarray(Image.open(row['image']).convert('RGBA'))[:,:,3];yy,xx=np.where(a>=128)
        root=float(yy.min()+.25*(eye[1]-yy.min())) if id.endswith('front') else float(eye[1])
        records[id]={'alpha_bbox':[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())],'root_fixed_until_canvas_y':root,'root_vertex_indices':np.where(xy[:,1]<=root)[0].tolist(),'source':row['image'],'source_sha256':sha(row['image']),'source_vertices':len(xy),'source_to_parent_affine_error':error}
        if not records[id]['root_vertex_indices']:raise ValueError('No root support vertices')
    result={'frozen_snapshot':freeze,'source':str(source),'source_sha256':sha(source),'face_alpha_bbox_canvas':[lo.tolist(),hi.tolist()],'face_width_canvas':width,'eye_midpoint_canvas':eye.tolist(),'hair':records,'measurements_are_2d':True,'source_pixels_modified':False}
    save(out/'measurement.json',result);draw=ImageDraw.Draw(canvas)
    for id,r in records.items():draw.line((470,r['root_fixed_until_canvas_y'],815,r['root_fixed_until_canvas_y']),fill=(220,40,35,255),width=2);draw.text((815,r['root_fixed_until_canvas_y']),id,fill=(20,20,20))
    canvas.crop((455,45,875,490)).convert('RGB').save(out/'root_diagnostic.png');return result


def bind(spec_path):
    cfg=read(spec_path);freeze=verify_frozen_docs();m=cfg['measurement'];source=Path(m['source']);out=Path(cfg['output']);s=cfg['settings']
    if cfg['frozen_snapshot']!=freeze or m['frozen_snapshot']!=freeze or sha(source)!=m['source_sha256']:raise ValueError('Stale measurements')
    replay_proof=None
    if out.parent!=source.parent.parent:raise ValueError('Invalid candidate output')
    if out.name in {'native_hair_fresh_replay_v11','native_hair_fresh_complete_v11'}:
        from verify_fresh_replay_source import verify
        recipe=source.parent.parent/'config/ds_fresh_hair_v11/hair_spec.json'
        ref=cfg.get('recorded_recipe_replay',{})
        if Path(ref.get('spec','')).resolve()!=recipe or ref.get('spec_sha256')!=sha(recipe):raise ValueError('Registered hair recipe required')
        old=read(recipe);expected=dict(old['measurement'],source=str(source),source_sha256=sha(source))
        if old['frozen_snapshot']!=freeze or old['settings']!=s or m!=expected or cfg['calibration']!=old['calibration']:raise ValueError('Hair replay recipe/measurement differs')
        replay_proof=verify(Path(old['measurement']['source']),source)
    elif out.name!='native_hair_fresh_v11':raise ValueError('Invalid candidate output')
    for k,lo,hi in [('front_px',2,5),('side_px',6,12),('back_px',10,20)]:
        if not lo<=s[k]<=hi:raise ValueError('Unbounded hair amplitude '+k)
    if len(s['physics_scales'])!=3 or any(not .1<=v<=10 for v in s['physics_scales']):raise ValueError('Unbounded physics scale')
    approval=read(source.parent/'codex_secondary_review.json')
    if not approval['pass_for_model']:raise ValueError('Source candidate has unresolved blocking review')
    if replay_proof is not None and (approval['model_sha256']!=sha(source) or approval['frozen_snapshot']!=freeze):raise ValueError('Replay secondary review is stale')
    out.mkdir(exist_ok=False);d=ModelDocument(source);cx,ey=m['eye_midpoint_canvas'];fw=m['face_width_canvas'];records=[]
    if replay_proof is not None:save(out/'measurement_and_calibration_reuse.json',{'source_equivalence':replay_proof,'recorded_recipe':cfg['recorded_recipe_replay'],'calibration':cfg['calibration'],'new_calibration_run':False,'visual_approval_transferred':False})
    for id in ['Native_hair_front','Native_hair_back']:
        src=d.source(id);xy=points(d,src);forms=d.forms(src);rest=points(d,forms[0][1]);mapping,error=affine(xy,rest,2e-5);x,y=xy[:,0],xy[:,1];r=m['hair'][id];root=r['root_fixed_until_canvas_y'];bottom=r['alpha_bbox'][3]
        if id.endswith('front'):
            front=smooth((y-root)/(ey-root))*(1-smooth((y-(ey+.08*fw))/(.32*fw)))*np.exp(-((x-cx)/(.42*fw))**4)
            side=smooth((abs(x-cx)-.25*fw)/(.4*fw))*smooth((y-ey)/(.85*(bottom-ey)))
            keys={'ParamHairFront':[-1,0,1],'ParamHairSide':[-1,0,1]};cells=[]
            for a,z in itertools.product([-1,0,1],repeat=2):
                delta=np.c_[s['front_px']*a*front+s['side_px']*z*side,.12*s['front_px']*a*front+.12*s['side_px']*z*side*np.sign(x-cx)]
                cells.append({'parameters':{'ParamHairFront':a,'ParamHairSide':z},'template_parameters':{},'positions':(rest+delta@mapping[:2]).tolist()})
        else:
            back=smooth((y-root)/(bottom-root));side=smooth((abs(x-cx)-.35*fw)/(.55*(r['alpha_bbox'][2]-r['alpha_bbox'][0])))*back
            keys={'ParamHairBack':[-1,0,1],'ParamHairSide':[-1,0,1]};cells=[]
            for a,z in itertools.product([-1,0,1],repeat=2):
                delta=np.c_[s['back_px']*a*back+.65*s['side_px']*z*side,.1*s['back_px']*a*back*np.sign(x-cx)]
                cells.append({'parameters':{'ParamHairBack':a,'ParamHairSide':z},'template_parameters':{},'positions':(rest+delta@mapping[:2]).tolist()})
        d.apply({'op':'set_keyform_grid','target':id,'space':'parent_local','keys':keys,'forms':cells});records.append({'id':id,'root_indices':r['root_vertex_indices'],'source_to_parent_affine_error':error,'keys':keys,'zero_positions_unchanged':True})
    save(out/'hair.physics3.json',physics(s));authored=out/'Hair_Authored.cmo3';d.write_new(authored);save(out/'save_spec.json',{'operations':[]});saved=out/'Hair_Saved.cmo3'
    run_native([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',out/'save_spec.json','--output',saved,'--heap-gb',8,'--timeout-seconds',900],out/'save_driver.log')
    final=out/'FreshHair.cmo3';run_native([ROOT/'tools/cubism_physics_import.py',saved,'--physics',out/'hair.physics3.json','--output',final,'--heap-gb',8,'--timeout-seconds',900],out/'physics_driver.log')
    run_native([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'export_driver.log')
    mf=next((out/'sdk').glob('*.model3.json'));meta=read(mf);save(out/'sdk/native_model3.source.json',meta);oldmeta=read(next((source.parent/'sdk').glob('*.model3.json')))
    if 'Physics' not in meta['FileReferences']:raise ValueError('Native physics export missing')
    for name,key in [('motions','Motions'),('expressions','Expressions')]:shutil.copytree(source.parent/'sdk'/name,out/'sdk'/name);meta['FileReferences'][key]=oldmeta['FileReferences'][key]
    meta['Groups']=oldmeta['Groups'];save(mf,meta);mats=read(source.parent/'materials_motion.json');mats.update(model=str(final),model_sha256=sha(final));save(out/'materials_motion.json',mats)
    b=read(source.parent/'binding.json');receipt=dict(b,source=str(source),source_sha256=sha(source),model=str(final),model_sha256=sha(final),hair_plan=cfg,hair_records=records,status='hair_saved_pending_actual_physics_review',user_acceptance=False);save(out/'binding.json',receipt)
    run_native([ROOT/'tools/cubism_model_capabilities.py',final,'--output',out/'capabilities.json'],out/'capabilities.log')
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen docs changed')
    return receipt

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);a=p.parse_args();bind(a.spec.resolve())
