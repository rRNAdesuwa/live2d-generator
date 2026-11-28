"""Fresh-character measured pupils and indexed expression assets, with native import."""
from pathlib import Path
import argparse,itertools,json,shutil,sys
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import label
from bind_fresh_native_head_body import points,affine,transform,run_native
from cubism_authoring_ops import install_single_form
from cubism_compact_mesh import apply as compact
from cubism_doc_api import ModelDocument
from bind_native_expressions import mesh_mapping
from deepseek_workflow_driver import ROOT,read,save,sha
from frozen_docs import verify_frozen_docs
from library_assets import mouth,expression,LIBRARY


def measure(project):
    current=read(project/'rigging/config/current_stage.json');source=Path(current['model'])
    if source.parent.name!='native_controls_fresh_v7' or sha(source)!=current['model_sha256']:raise ValueError('Need the reviewed fresh v7 candidate')
    mats=read(source.parent/'materials_motion.json');rows={r['artmesh_id']:r for r in mats['layers']}
    result={'frozen_snapshot':verify_frozen_docs(),'model':str(source),'model_sha256':sha(source),'materials':str(source.parent/'materials_motion.json'),
            'face_categories':read(project/'rigging/native_autoface_fresh_v2/native_create_receipt.json')['parts'],'pupils':{},'source_pixels_modified':False}
    for side in ['LEFT','RIGHT']:
        row=rows['Native_iris_'+side];x,y,w,h=row['mesh_rect'];rgba=np.asarray(Image.open(row['source']).convert('RGBA'))[y:y+h,x:x+w]
        yy,xx=np.where(rgba[:,:,3]>=128);low=np.array([xx.min(),yy.min()]);high=np.array([xx.max(),yy.max()]);center=(low+high)/2
        gx,gy=np.meshgrid(np.arange(w),np.arange(h));inside=((gx-center[0])/((high[0]-low[0])*.32))**2+((gy-center[1])/((high[1]-low[1])*.32))**2<1
        inside &=rgba[:,:,3]>=128;luma=rgba[:,:,:3]@np.array([.2126,.7152,.0722]);threshold=np.quantile(luma[inside],.2)
        labels,count=label(inside&(luma<=threshold));components=[]
        for k in range(1,count+1):
            cy,cx=np.where(labels==k)
            if len(cx)>10:components.append({'area':len(cx),'center':[float(cx.mean()+x),float(cy.mean()+y)],'bbox':[int(cx.min()+x),int(cy.min()+y),int(cx.max()+x),int(cy.max()+y)]})
        component=max(components,key=lambda a:a['area']);c=np.array(component['center']);bb=np.array(component['bbox']);native_low=low+[x,y];native_high=high+[x,y]
        radii=np.minimum((bb[2:]-bb[:2]+1)*.95,np.minimum(c-native_low,native_high-c)*.85)
        result['pupils'][side]={'source':row['source'],'source_sha256':sha(row['source']),'alpha_bbox':[*(native_low.tolist()),*(native_high.tolist())],
            'alpha_center':[float(xx.mean()+x),float(yy.mean()+y)],'dark_component':component,'other_dark_components':components,'threshold':float(threshold),
            'fixed_ring_radius':radii.tolist(),'core_fraction':.65,'method':'Largest dark component within central 0.64-diameter iris ellipse, luma quantile0.2; measurement only, never pixel cutting.'}
    row=rows['Native_mouth'];x,y,w,h=row['mesh_rect'];a=np.asarray(Image.open(row['source']).convert('RGBA'))[y:y+h,x:x+w];yy,xx=np.where(a[:,:,3]>=128)
    result['mouth']={'source':row['source'],'source_sha256':sha(row['source']),'center':[float(xx.mean()+x),float(yy.mean()+y)],
        'alpha_bbox':[int(xx.min()+x),int(yy.min()+y),int(xx.max()+x),int(yy.max()+y)],'native_to_body':row['native_to_body'],
        'closure':'Existing native face occludes a stowed opaque generic mouth; native mouth line retained at closed state.'}
    folder=project/'rigging/expression_measurement_v1';folder.mkdir(exist_ok=True);save(folder/'measurement.json',result)
    sheet=Image.new('RGB',(900,550),(234,219,215));draw=ImageDraw.Draw(sheet)
    for i,side in enumerate(['RIGHT','LEFT']):
        r=rows['Native_iris_'+side];x,y,w,h=r['mesh_rect'];im=Image.open(r['source']).convert('RGBA').crop((x,y,x+w,y+h));bg=Image.new('RGBA',im.size,(234,219,215,255));bg.alpha_composite(im);big=bg.resize((w*4,h*4),Image.Resampling.NEAREST);sheet.paste(big,(i*450+15,45))
        rec=result['pupils'][side];c=rec['dark_component']['center'];rad=rec['fixed_ring_radius'];cx=(c[0]-x)*4+i*450+15;cy=(c[1]-y)*4+45
        draw.ellipse((cx-rad[0]*4,cy-rad[1]*4,cx+rad[0]*4,cy+rad[1]*4),outline=(0,180,80),width=2);draw.line((cx-8,cy,cx+8,cy),fill='red',width=2);draw.line((cx,cy-8,cx,cy+8),fill='red',width=2);draw.text((i*450+15,15),side+' measurement only; ring outside fixed',fill='black')
    sheet.save(folder/'pupil_measurement.png');return result


def prepare(spec_path):
    cfg=read(spec_path);m=cfg['measurement'];out=Path(cfg['output']);source=Path(m['model']);freeze=verify_frozen_docs()
    if cfg['frozen_snapshot']!=freeze or sha(source)!=m['model_sha256']:raise ValueError('Stale import plan')
    if not out.is_relative_to(source.parents[2]/'rigging') or not out.name.startswith('native_expressions_fresh_'):raise ValueError('Output scope mismatch')
    out.mkdir(exist_ok=False);selections={'mouth':mouth(cfg['settings']['mouth_kind'],0,0,'wide'),'cheek':expression('cheek-blush-v1',0,0),'spiral':expression('spiral-eye-v1',0,0)}
    entries=[]
    for part in selections['mouth']['parts_bottom_to_top']:entries.append({**part,'id':'Generic_'+part['slot'],'kind':'mouth','library_id':'mouth-art-v1'})
    for part in selections['cheek']['parts_bottom_to_top']:
        if not part.get('optional',False):entries.append({**part,'id':'Generic_'+part['slot'],'kind':'cheek','library_id':'cheek-blush-v1'})
    for side in ['LEFT','RIGHT']:entries.append({**selections['spiral']['parts_bottom_to_top'][0],'id':'Generic_spiral_'+side,'kind':'spiral','side':side,'library_id':'spiral-eye-v1'})
    layers=[]
    for entry in entries:
        if sha(entry['png'])!=entry['sha256']:raise ValueError('Indexed asset changed')
        canvas=Image.new('RGBA',(1280,1280));canvas.paste(Image.open(entry['png']).convert('RGBA'),(0,0));layers.append({'name':entry['id'],'image':canvas,'visible':True})
    save(out/'asset_selection.json',{'frozen_snapshot':freeze,'source':str(source),'source_sha256':sha(source),'library_index_sha256':sha(LIBRARY/'INDEX.json'),'selections':selections,'entries':entries})
    sys.path.insert(0,str(ROOT/'.local/psdkit'));from psd_builder import build_psd
    psd=out/'expression_import_layout.psd';build_psd(canvas_size=(1280,1280),layers=layers,out_path=psd,crop_to_content=True,keep_channels=True,overwrite=False)
    options=['--new-mesh-root-only'] if cfg.get('preserve_existing_native_hierarchy') else []
    run_native([ROOT/'tools/cubism_bootstrap.py',psd,'--template',source,'--output-dir',out/'import','--name','ExpressionsImported','--root-prefix','ExpressionsImport','--atlas-size','4096','--no-auto-mesh',*options,'--heap-gb',8,'--timeout-seconds',900],out/'import_driver.log')
    return out


def bind(spec_path):
    cfg=read(spec_path);out=Path(cfg['output']);m=cfg['measurement'];s=cfg['settings'];freeze=verify_frozen_docs();source=Path(m['model'])
    if cfg['frozen_snapshot']!=freeze or sha(source)!=m['model_sha256']:raise ValueError('Stale expression plan')
    for k,lo,hi in [('mouth_width_ratio',1,1.5),('mouth_height_width_ratio',.3,.6),('pupil_min_scale',.25,.55),('spiral_radius_fraction',.7,1),('cheek_opacity',.2,.65)]:
        if not lo<=s[k]<=hi:raise ValueError('Unbounded setting '+k)
    selection=read(out/'asset_selection.json');d=ModelDocument(out/'import/ExpressionsImported.cmo3');mats=read(m['materials']);rows={r['artmesh_id']:r for r in mats['layers']};records=[]
    def fit(id,params=None):
        src=d.source(id);form=d.select_forms(src,params)[0] if params is not None else d.forms(src)[0][1]
        return affine(points(d,src),points(d,form),1e-5)[0]
    mouth_map=fit('Native_mouth');face_map=mesh_mapping(d,'Native_face');iris_maps={side:fit('Native_iris_'+side,{'ParamEye'+short+'Open':1}) for side,short in [('LEFT','L'),('RIGHT','R')]}
    for pid,name in [('ParamPupilSmall','瞳孔缩小'),('ParamEyeSpiral','圈圈眼切换')]:d.apply({'op':'create_parameter','parameter':pid,'name':name,'description':'Fixed outer iris, local measured pupil' if pid=='ParamPupilSmall' else 'Use expression endpoints0/1; no fade for eye replacement','minValue':0,'maxValue':1,'defaultValue':0,'template':'ParamCheek','after':'ParamEyeBallY' if pid=='ParamPupilSmall' else 'ParamPupilSmall'})
    spiral_keys=[0,.499,.5,1]
    for side,short in [('LEFT','L'),('RIGHT','R')]:
        id='Native_iris_'+side;src=d.source(id);opened='ParamEye'+short+'Open';template=d.select_forms(src,{opened:1})[0]
        install_single_form(d,src,template);d.refresh_index();native=points(d,src);a=iris_maps[side]
        d.apply({'op':'set_form_positions','target':id,'parameters':{},'space':'parent_local','positions':transform(native,a).tolist()})
        compact(d,{'target':id,'rect':[*native.min(0).tolist(),*np.ptp(native,axis=0).tolist()],'divisions':[32,32]},parent_tolerance=1e-5)
        native=points(d,src);local=transform(native,a);rec=m['pupils'][side];center=np.array(rec['dark_component']['center']);radii=np.array(rec['fixed_ring_radius']);v=(native-center)/radii;r=np.linalg.norm(v,axis=1);inner=rec['core_fraction'];cells=[]
        for o,small,spiral in itertools.product([0,.06,1],[0,.5,1],spiral_keys):
            scale=1-(1-s['pupil_min_scale'])*small;rp=np.where(r<=inner,r*scale,np.where(r<1,inner*scale+(r-inner)*(1-inner*scale)/(1-inner),r));factor=np.divide(rp,r,out=np.ones_like(r),where=r>1e-10)
            moved=center+v*factor[:,None]*radii;cells.append({'parameters':{opened:o,'ParamPupilSmall':small,'ParamEyeSpiral':spiral},'template_parameters':{},'positions':(local if small==0 else transform(moved,a)).tolist(),'opacity':0 if o==0 or spiral>=.5 else 1})
        d.apply({'op':'set_keyform_grid','target':id,'space':'parent_local','keys':{opened:[0,.06,1],'ParamPupilSmall':[0,.5,1],'ParamEyeSpiral':spiral_keys},'forms':cells})
        records.append({'id':id,'pupil_measurement':rec,'minimum_radial_scale':s['pupil_min_scale'],'outer_iris_unchanged':True})
    d.apply({'op':'create_part','id':'Part_GenericExpressions','name':'Generic expressions','parent':'__RootPart__'})
    catalog=m['face_categories'];mouthkeys=[0,.049,.05,.08,.2,.5,1];mouth_center=np.array(m['mouth']['center']);box=m['mouth']['alpha_bbox'];width=box[2]-box[0]
    def draw_order(ident):return int(next(n.text for n in d.forms(d.source(ident))[0][1].iter() if n.get('xs.n')=='drawOrder'))
    native_face_order=draw_order('Native_face');native_mouth_order=draw_order('Native_mouth')
    manifest=read(LIBRARY/'mouths/art_v1/manifest.json');view=next(v for v in manifest['sets'] if v['kind']==s['mouth_kind'] and v['yaw']==v['pitch']==0);anc=view['states']['wide']['anchors'];libwidth=anc['corner_image_right'][0]-anc['corner_image_left'][0];libheight=anc['lower_mid_checkpoint'][1]-anc['upper_mid'][1]
    apertures=m['mouth'].get('apertures')
    if apertures:
        if len(apertures)!=len(mouthkeys) or any(row['open']!=v for row,v in zip(apertures,mouthkeys)):
            raise ValueError('Mouth registration must cover every crossover and aperture key')
        if any(not 0<r['width'] or not 0<r['height'] or not 0<=r['opacity']<=1 for r in apertures):
            raise ValueError('Invalid mouth extents or opacity')
    for entry in selection['entries']:
        id=entry['id'];src=d.source(id);native=points(d,src);compact(d,{'target':id,'rect':[*native.min(0).tolist(),*np.ptp(native,axis=0).tolist()],'divisions':[32,24]});native=points(d,src);d.apply({'op':'set_parent_part','target':id,'parent':'Part_GenericExpressions'})
        if entry['kind']=='mouth':
            parent=catalog['MOUTH'][0]['id'];order=['mouth_inner','tongue','teeth_upper','lip_lower','lip_upper'].index(entry['slot']);cells=[]
            for opening,form in itertools.product(mouthkeys,[-1,0,1]):
                sx=np.interp(opening,mouthkeys,[.004,width*.85/libwidth,width*.85/libwidth,width*.87/libwidth,width*.95/libwidth,width*1.08/libwidth,width*s['mouth_width_ratio']/libwidth])
                sy=np.interp(opening,mouthkeys,[.004,.003,.003,.015,.045,.11,width*s['mouth_width_ratio']*s['mouth_height_width_ratio']/libheight])
                opacity=1.
                if apertures:
                    frame=apertures[mouthkeys.index(opening)]
                    sx,sy,opacity=frame['width']/libwidth,frame['height']/libheight,frame['opacity']
                relative=native-[256,214];relative[:,0]*=1+.12*form;relative[:,1]+=18*form*np.maximum(0,1-((native[:,0]-256)/175)**2)
                target=relative*[sx,sy]+mouth_center;cells.append({'parameters':{'ParamMouthOpenY':opening,'ParamMouthForm':form},'template_parameters':{},'positions':transform(target,mouth_map).tolist(),'opacity':opacity,'draw_order':native_face_order-10+order if opening<.05 else native_mouth_order+1+order})
            keys={'ParamMouthOpenY':mouthkeys,'ParamMouthForm':[-1,0,1]};placement={'anchor_native':mouth_center.tolist(),'width_native':width,'closed_stowed_below_face':True}
        elif entry['kind']=='spiral':
            side=entry['side'];short='L' if side=='LEFT' else 'R';opened='ParamEye'+short+'Open';parent=catalog[side+'_EYE_BALL'][0]['id'];rec=m['pupils'][side];bb=rec['alpha_bbox'];radius=min(bb[2]-bb[0],bb[3]-bb[1])*.5*s['spiral_radius_fraction'];scale=radius/171
            target=(native-[256,256])*scale+rec['dark_component']['center'];pos=transform(target,iris_maps[side]);cells=[{'parameters':{opened:o,'ParamEyeSpiral':spiral},'template_parameters':{},'positions':pos.tolist(),'opacity':0 if o==0 or spiral<.5 else 1,'draw_order':draw_order('Native_iris_'+side)+1} for o,spiral in itertools.product([0,.06,1],spiral_keys)]
            keys={opened:[0,.06,1],'ParamEyeSpiral':spiral_keys};placement={'center_native':rec['dark_component']['center'],'radius_native':radius,'native_gaze_parent':parent}
        else:
            side='LEFT' if entry['slot'].endswith('_L') else 'RIGHT';sign=1 if side=='LEFT' else -1;rec=m['pupils'][side];bb=rec['alpha_bbox'];eye_width=bb[2]-bb[0]
            center=[rec['alpha_center'][0]+sign*.12*eye_width,bb[3]+.35*(mouth_center[1]-bb[3])];anchor=selection['selections']['cheek']['nominal_anchors']['cheek_center_'+entry['slot'][-1]]
            scale=eye_width*.65/180;target=(native-anchor)*scale+center;pos=face_map(target);parent=catalog['FACE'][0]['id'];cells=[{'parameters':{'ParamCheek':v},'template_parameters':{},'positions':pos.tolist(),'opacity':v*s['cheek_opacity'],'draw_order':native_face_order+5} for v in [0,1]];keys={'ParamCheek':[0,1]};placement={'center_native':center,'scale':scale}
        d.set_ref(d.named(src,'targetDeformerGuid','CDeformerGuid'),d.source_guid(d.source(parent)))
        d.apply({'op':'set_keyform_grid','target':id,'space':'parent_local','keys':keys,'forms':cells})
        mask='Native_eye_white_'+entry['side'] if entry['kind']=='spiral' else 'Native_face' if entry['kind']=='cheek' else 'Generic_mouth_inner' if entry['slot'] in ['tongue','teeth_upper'] else None
        if mask:d.apply({'op':'set_clipping','target':id,'masks':[mask]})
        records.append({'id':id,'parent':parent,'source_sha256':entry['sha256'],**placement});mats['layers'].append({'artmesh_id':id,'slot':entry['slot'],'source':entry['png'],'image':entry['png'],'image_sha256':entry['sha256'],'source_kind':'prepared_generic_asset','library_id':entry['library_id'],'pose':'center_level','source_pixels_modified':False,'placement':placement})
    if apertures:
        native=points(d,d.source('Native_mouth'))
        delta=native-mouth_center
        edge=np.minimum(1.,np.abs(delta[:,0])/max(1.,width*.5))**1.7
        cells=[]
        for opening,form in itertools.product(mouthkeys,(-1,0,1)):
            moved=native.copy()
            moved[:,0]=mouth_center[0]+delta[:,0]*(1+.12*form)
            moved[:,1]-=form*.85*edge
            cells.append({'parameters':{'ParamMouthOpenY':opening,'ParamMouthForm':form},'template_parameters':{},
                          'positions':transform(moved,mouth_map).tolist(),'opacity':1 if opening<.05 else 0})
        d.apply({'op':'set_keyform_grid','target':'Native_mouth','space':'parent_local',
                 'keys':{'ParamMouthOpenY':mouthkeys,'ParamMouthForm':[-1,0,1]},'forms':cells})
    else:
        d.apply({'op':'set_keyform_grid','target':'Native_mouth','space':'parent_local','keys':{'ParamMouthOpenY':mouthkeys},'forms':[{'parameters':{'ParamMouthOpenY':o},'template_parameters':{},'opacity':1 if o<.05 else 0} for o in mouthkeys]})
    authored=out/'FreshExpressions_Authored.cmo3';d.write_new(authored);save(out/'save_spec.json',{'operations':[]});final=out/'FreshExpressions.cmo3'
    run_native([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',out/'save_spec.json','--output',final,'--heap-gb',8,'--timeout-seconds',900],out/'save_driver.log')
    run_native([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'export_driver.log')
    sdk=out/'sdk';mf=next(sdk.glob('*.model3.json'));metadata=read(mf);save(sdk/'native_model3.source.json',metadata)
    if (source.parent/'sdk/motions').is_dir():
        shutil.copytree(source.parent/'sdk/motions',sdk/'motions');metadata['FileReferences']['Motions']=read(next((source.parent/'sdk').glob('*.model3.json')))['FileReferences']['Motions']
    metadata['Groups']=[{'Target':'Parameter','Name':'EyeBlink','Ids':['ParamEyeLOpen','ParamEyeROpen']},{'Target':'Parameter','Name':'LipSync','Ids':['ParamMouthOpenY']}]
    expressions=[]
    for name,values in [('NormalEyes',{'ParamEyeSpiral':0}),('SpiralEyes',{'ParamEyeSpiral':1}),('SmallPupils',{'ParamPupilSmall':1}),('NormalPupils',{'ParamPupilSmall':0})]:
        file=name+'.exp3.json';save(sdk/'expressions'/file,{'Type':'Live2D Expression','FadeInTime':0 if 'Eyes' in name else .15,'FadeOutTime':0 if 'Eyes' in name else .15,'Parameters':[{'Id':k,'Value':v,'Blend':'Overwrite'} for k,v in values.items()]});expressions.append({'Name':name,'File':'expressions/'+file})
    metadata['FileReferences']['Expressions']=expressions;save(mf,metadata);mats.update(model=str(final),model_sha256=sha(final));save(out/'materials_motion.json',mats)
    measured_body=read(Path(cfg['body_binding']) if 'body_binding' in cfg else source.parent/'binding.json')['measurement']
    receipt=dict(cfg,model=str(final),model_sha256=sha(final),measurement=measured_body,expression_measurement=m,records=records,status='native_saved_pending_actual_expression_review',source_pixels_modified=False,user_acceptance=False);save(out/'binding.json',receipt)
    run_native([ROOT/'tools/cubism_model_capabilities.py',final,'--output',out/'capabilities.json'],out/'capabilities.log')
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen documents changed')
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--prepare',action='store_true');a=p.parse_args();prepare(a.spec) if a.prepare else bind(a.spec)
