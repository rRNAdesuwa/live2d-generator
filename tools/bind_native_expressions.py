"""Bind indexed mouth/cheek/spiral art, brows, and local pupil contraction."""
from pathlib import Path
import argparse,hashlib,itertools,json,shutil,subprocess,sys
import numpy as np
from cubism_doc_api import ModelDocument
from cubism_authoring_ops import install_single_form
from cubism_compact_mesh import apply as compact
from frozen_docs import verify_frozen_docs
from audit_head_neck_attachment import locate

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def pts(d,s):return np.fromstring(d.field(s,'positions').text,sep=' ').reshape(-1,2)
def run(args,log):
    with log.open('x',encoding='utf-8') as f:r=subprocess.run([sys.executable,'-B',*[str(x) for x in args]],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError('Native step failed: '+str(log))
def affine(d,id,parameters=None):
    s=d.source(id);form=d.select_forms(s,parameters)[0] if parameters is not None else d.forms(s)[0][1]
    native=pts(d,s);local=pts(d,form);a=np.linalg.lstsq(np.c_[native,np.ones(len(native))],local,rcond=None)[0]
    error=float(np.max(abs(np.c_[native,np.ones(len(native))]@a-local)))
    if error>1e-5:raise ValueError('Rest placement not affine: '+id+'; local residual '+str(error))
    return a
def mesh_mapping(d,id):
    s=d.source(id);native=pts(d,s);local=pts(d,d.forms(s)[0][1]);indices=np.fromstring(d.field(s,'indices').text,sep=' ',dtype=int).reshape(-1,3)
    def transform(points):
        tri,weights,hit=locate(native,indices,points)
        if not hit.all():raise ValueError('Expression extends outside the admitted native face mesh')
        return (local[indices[tri]]*weights[:,:,None]).sum(1)
    return transform
def mapped(points,a):return a(points) if callable(a) else np.c_[points,np.ones(len(points))]@a

def main(project):
    freeze=verify_frozen_docs();rig=project/'rigging';out=rig/'native_expressions_v12';selection=json.loads((out/'asset_selection.json').read_text(encoding='utf-8'))
    if freeze!=selection['frozen_snapshot']:raise ValueError('Frozen rules changed')
    imported=out/'import/ExpressionsImported.cmo3';d=ModelDocument(imported);mats=json.loads((rig/'native_eyes_v11/materials_motion.json').read_text(encoding='utf-8'))
    maps={'mouth':affine(d,'Native_mouth'),'face':mesh_mapping(d,'Native_face')};records=[]
    for side in ['LEFT','RIGHT']:maps['iris_'+side]=affine(d,'Native_iris_'+side,{'ParamEye'+('L' if side=='LEFT' else 'R')+'Open':1})
    for pid,name in [('ParamPupilSmall','瞳孔缩小'),('ParamEyeSpiral','圈圈眼切换')]:
        d.apply({'op':'create_parameter','parameter':pid,'name':name,'description':'Local pupil contraction with fixed outer iris' if pid=='ParamPupilSmall' else 'Use 0 or 1 for normal/spiral eye replacement','minValue':0,'maxValue':1,'defaultValue':0,'template':'ParamCheek','after':'ParamEyeBallY' if pid=='ParamPupilSmall' else 'ParamPupilSmall'})
    # Eight independent brow controls; each brow keeps its existing head-XY parent.
    for side,short,sign in [('LEFT','L',1),('RIGHT','R',-1)]:
        id='Native_brow_'+side;s=d.source(id);native=pts(d,s);local=pts(d,d.forms(s)[0][1]);a=affine(d,id);center=native.mean(0);span=np.ptp(native,axis=0);t=(native[:,0]-native[:,0].min())/span[0]
        keys={p:[-1,0,1] for p in ['ParamBrow'+short+'X','ParamBrow'+short+'Y','ParamBrow'+short+'Angle','ParamBrow'+short+'Form']};forms=[]
        for x,y,ang,shape in itertools.product([-1,0,1],repeat=4):
            moved=native.copy();moved[:,1]-=8*shape*np.sin(np.pi*t);theta=np.deg2rad(10*sign*ang);rot=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
            moved=(moved-center)@rot+center+[6*x,-12*y]
            forms.append({'parameters':dict(zip(keys,[x,y,ang,shape])),'template_parameters':{},'positions':(local if x==y==ang==shape==0 else mapped(moved,a)).tolist()})
        d.apply({'op':'set_keyform_grid','target':id,'space':'parent_local','keys':keys,'forms':forms});records.append({'id':id,'keys':81,'native_translation_px':[6,12],'rotation_degrees':10,'form_lift_native_px':8})
    # Pupil centers measured from the native iris only. Classification measures a
    # dark interior region; it does not cut pixels into a new character asset.
    pupil={'RIGHT':{'center':[540.3653846153846,814.4935897435897],'fixed_ring_radius':[27,32],'measured_dark_bbox':[533,804,546,823]},'LEFT':{'center':[779.2129629629629,797.4074074074074],'fixed_ring_radius':[27,29],'measured_dark_bbox':[774,792,784,804]}}
    for side,short in [('LEFT','L'),('RIGHT','R')]:
        id='Native_iris_'+side;s=d.source(id);opening='ParamEye'+short+'Open';forms=d.forms(s)
        if any(not np.allclose(pts(d,f),pts(d,forms[0][1]),atol=2e-6,rtol=0) for p,f in forms):raise ValueError('Iris already has animated positions')
        template=d.select_forms(s,{opening:1})[0];install_single_form(d,s,template);d.refresh_index()
        native=pts(d,s);fit_residual=float(np.max(abs(mapped(native,maps['iris_'+side])-pts(d,d.forms(s)[0][1]))))
        # Native save rounds normalized coordinates; remove only its measured
        # <1e-5 local affine residual before adding denser pupil controls.
        d.apply({'op':'set_form_positions','target':id,'parameters':{},'space':'parent_local','positions':mapped(native,maps['iris_'+side]).tolist()})
        rect=[*native.min(0),*np.ptp(native,axis=0)];compact(d,{'target':id,'rect':list(map(float,rect)),'divisions':[32,32]})
        native=pts(d,s);a=maps['iris_'+side];local=mapped(native,a);center=np.array(pupil[side]['center']);radii=np.array(pupil[side]['fixed_ring_radius']);v=(native-center)/radii;r=np.linalg.norm(v,axis=1)
        cells=[]
        for opening_value,small,spiral in itertools.product([0,.06,1],[0,.5,1],[0,1]):
            k=1-.65*small;rp=np.where(r<=.4,r*k,np.where(r<1,.4*k+(r-.4)*(1-.4*k)/.6,r));factor=np.divide(rp,r,out=np.ones_like(r),where=r>1e-10)
            moved=center+v*factor[:,None]*radii
            cells.append({'parameters':{opening:opening_value,'ParamPupilSmall':small,'ParamEyeSpiral':spiral},'template_parameters':{},'positions':(local if small==0 else mapped(moved,a)).tolist(),'opacity':0 if opening_value==0 or spiral==1 else 1})
        d.apply({'op':'set_keyform_grid','target':id,'space':'parent_local','keys':{opening:[0,.06,1],'ParamPupilSmall':[0,.5,1],'ParamEyeSpiral':[0,1]},'forms':cells})
        records.append({'id':id,'pupil':pupil[side],'inner_radius_fraction':.4,'minimum_radial_scale':.35,'outer_ring_unchanged':True,'iris_boundary_not_scaled':True,'rest_affine_roundoff_residual_local':fit_residual})
    d.apply({'op':'create_part','id':'Part_GenericExpressions','name':'Generic expressions','parent':'__RootPart__'})
    mouth_keys=[0,.049,.05,.08,.2,.5,1];mouth_x=[.004,.12,.12,.125,.145,.18,.22];mouth_y=[.004,.003,.003,.025,.08,.15,.22]
    for entry in selection['entries']:
        id=entry['id'];s=d.source(id);native=pts(d,s);rect=[*native.min(0),*np.ptp(native,axis=0)];compact(d,{'target':id,'rect':list(map(float,rect)),'divisions':[32,24]});native=pts(d,s)
        d.apply({'op':'set_parent_part','target':id,'parent':'Part_GenericExpressions'})
        if entry['kind']=='mouth':
            parent='Warp19';a=maps['mouth'];slot=entry['slot'];order=['mouth_inner','tongue','teeth_upper','lip_lower','lip_upper'].index(slot);cells=[]
            for o,form in itertools.product(mouth_keys,[-1,0,1]):
                sx=np.interp(o,mouth_keys,mouth_x);sy=np.interp(o,mouth_keys,mouth_y);relative=native-[256,214];relative[:,0]*=1+.12*form
                relative[:,1]+=18*form*np.maximum(0,1-((native[:,0]-256)/175)**2)
                target=relative*[sx,sy]+[663.5,936.5]
                cells.append({'parameters':{'ParamMouthOpenY':o,'ParamMouthForm':form},'template_parameters':{},'positions':mapped(target,a).tolist(),'opacity':1,'draw_order':(290 if o<.05 else 344)+order})
            d.set_ref(d.named(s,'targetDeformerGuid','CDeformerGuid'),d.source_guid(d.source(parent)))
            d.apply({'op':'set_keyform_grid','target':id,'space':'parent_local','keys':{'ParamMouthOpenY':mouth_keys,'ParamMouthForm':[-1,0,1]},'forms':cells})
            if slot in ['tongue','teeth_upper']:d.apply({'op':'set_clipping','target':id,'masks':['Generic_mouth_inner']})
            placement={'parent':parent,'anchor_native_head':[663.5,936.5],'closed_draw_order_below_native_face':True,'closed_opacity':1}
        elif entry['kind']=='cheek':
            side=entry['slot'][-1];anchor=selection['selections']['cheek']['nominal_anchors']['cheek_center_'+side];center=[520,865] if side=='R' else [785,848]
            target=(native-anchor)*.55+center;positions=mapped(target,maps['face']);parent='Warp6'
            d.set_ref(d.named(s,'targetDeformerGuid','CDeformerGuid'),d.source_guid(d.source(parent)))
            d.apply({'op':'set_keyform_grid','target':id,'space':'parent_local','keys':{'ParamCheek':[0,1]},'forms':[{'parameters':{'ParamCheek':v},'template_parameters':{},'positions':positions.tolist(),'opacity':v*.6,'draw_order':305} for v in [0,1]]})
            d.apply({'op':'set_clipping','target':id,'masks':['Native_face']});placement={'parent':parent,'center_native_head':center,'source_scale':.55}
        else:
            side=entry['side'];short='L' if side=='LEFT' else 'R';opening='ParamEye'+short+'Open';parent='Warp9' if side=='LEFT' else 'Warp10';target=(native-[256,256])*.22+pupil[side]['center'];positions=mapped(target,maps['iris_'+side]);cells=[]
            d.set_ref(d.named(s,'targetDeformerGuid','CDeformerGuid'),d.source_guid(d.source(parent)))
            for o,spiral in itertools.product([0,.06,1],[0,1]):cells.append({'parameters':{opening:o,'ParamEyeSpiral':spiral},'template_parameters':{},'positions':positions.tolist(),'opacity':0 if o==0 else spiral,'draw_order':321})
            d.apply({'op':'set_keyform_grid','target':id,'space':'parent_local','keys':{opening:[0,.06,1],'ParamEyeSpiral':[0,1]},'forms':cells});d.apply({'op':'set_clipping','target':id,'masks':['Native_eye_white_'+side]});placement={'parent':parent,'center_native_head':pupil[side]['center'],'source_scale':.22}
        records.append({'id':id,'source_sha256':entry['sha256'],**placement})
        mats['layers'].append({'artmesh_id':id,'slot':entry['slot'],'source':entry['png'],'image':entry['png'],'image_sha256':entry['sha256'],'source_kind':'prepared_generic_asset','library_id':entry['library_id'],'pose':'center_level','placement':placement,'source_pixels_modified':False})
    # The native mouth contains translucent ink, not an opaque skin patch. The
    # existing face occludes the stowed generic mouth; preserve its own mouth ink.
    d.apply({'op':'set_keyform_grid','target':'Native_mouth','space':'parent_local','keys':{'ParamMouthOpenY':mouth_keys},'forms':[{'parameters':{'ParamMouthOpenY':o},'template_parameters':{},'opacity':1 if o<.05 else 0} for o in mouth_keys]})
    authored=out/'Expressions_Authored.cmo3';d.write_new(authored);save(out/'save_spec.json',{'operations':[]});final=out/'Expressions_HeadBody_12.cmo3'
    save(out/'expression_spec.json',{'frozen_snapshot':freeze,'source':selection['source'],'source_sha256':selection['source_sha256'],'imported_sha256':sha(imported),'source_script_sha256':sha(__file__),'records':records,'pupil_measurement':pupil,'mouth_closed_occluder':'Native_face plus Native_mouth; generic mouth remains opacity 1 but is below opaque face','source_pixels_modified':False,'user_acceptance':False})
    run([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',out/'save_spec.json','--output',final,'--heap-gb',8,'--timeout-seconds',900],out/'save_driver.log')
    run([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'export_driver.log')
    sdk=out/'sdk';mf=next(sdk.glob('*.model3.json'));metadata=json.loads(mf.read_text());save(sdk/'native_model3.source.json',metadata);(sdk/'motions').mkdir();shutil.copyfile(rig/'native_eyes_v11/sdk/motions/IdleBreathFinal.motion3.json',sdk/'motions/IdleBreathFinal.motion3.json')
    metadata['FileReferences']['Motions']={'Idle':[{'File':'motions/IdleBreathFinal.motion3.json'}]};metadata['Groups']=[{'Target':'Parameter','Name':'EyeBlink','Ids':['ParamEyeLOpen','ParamEyeROpen']},{'Target':'Parameter','Name':'LipSync','Ids':['ParamMouthOpenY']}]
    expression_dir=sdk/'expressions';expression_dir.mkdir();expressions=[]
    for name,values in [('NormalEyes',{'ParamEyeSpiral':0}),('SpiralEyes',{'ParamEyeSpiral':1}),('SmallPupils',{'ParamPupilSmall':1}),('NormalPupils',{'ParamPupilSmall':0})]:
        file=name+'.exp3.json';save(expression_dir/file,{'Type':'Live2D Expression','FadeInTime':0 if 'Eyes' in name else .15,'FadeOutTime':0 if 'Eyes' in name else .15,'Parameters':[{'Id':p,'Value':v,'Blend':'Overwrite'} for p,v in values.items()]});expressions.append({'Name':name,'File':'expressions/'+file})
    metadata['FileReferences']['Expressions']=expressions;save(mf,metadata)
    mats.update(model=str(final),model_sha256=sha(final),native_expressions_bound=True);save(out/'materials_motion.json',mats)
    save(out/'binding.json',{'status':'native_saved_pending_expression_review','model':str(final),'model_sha256':sha(final),'source':selection['source'],'source_sha256':selection['source_sha256'],'frozen_snapshot':freeze,'source_pixels_modified':False,'user_acceptance':False})
    run([ROOT/'tools/cubism_model_capabilities.py',final,'--output',out/'capabilities.json'],out/'capabilities.log')
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen docs changed')
    print(json.dumps({'model':str(final),'model_sha256':sha(final),'new_meshes':9,'status':'pending_actual_render_review'}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);a=p.parse_args();main(a.project.resolve())
