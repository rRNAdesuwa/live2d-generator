"""Import separately generated native resolutions without shrinking face textures."""
from pathlib import Path
import argparse,hashlib,json,math,sys
import numpy as np
from PIL import Image
from prepare_native_autoface import run,save,sha,ROOT
from frozen_docs import verify_frozen_docs
from cubism_doc_api import ModelDocument
from cubism_compact_mesh import apply as compact

def measured_pair_axis(alpha):
    """Measure a gap in preclassified paired parts; never change source pixels."""
    mask=alpha>=16;columns=mask.sum(axis=0);xs=np.flatnonzero(columns)
    if len(xs)<2:raise ValueError('Paired layer has insufficient visible support')
    cumulative=columns.cumsum();total=int(cumulative[-1]);candidates=[]
    for left,right in zip(xs[:-1],xs[1:]):
        gap=int(right-left-1)
        if gap<3:continue
        left_area=int(cumulative[left]);right_area=total-left_area
        if min(left_area,right_area)<.15*total:continue
        candidates.append((gap,int(left),int(right),left_area,right_area))
    if not candidates:raise ValueError('No clear internal gap in paired native layer; review actual geometry')
    gap,left,right,left_area,right_area=max(candidates)
    axis=(left+right+1)//2
    return {'axis_x_native':axis,'empty_gap_columns':[left+1,right],
            'viewer_left_visible_pixels':left_area,'viewer_right_visible_pixels':right_area,
            'method':'largest internal alpha-support gap with at least 15 percent of visible pixels on each side',
            'alpha_for_geometry_only':16,'source_pixels_modified':False,'anatomical_landmark':False}

def main(spec_path,resume):
    cfg=json.loads(spec_path.read_text(encoding='utf-8-sig'));freeze=verify_frozen_docs()
    if freeze!=cfg['frozen_snapshot']:raise ValueError('Frozen snapshot changed')
    if 'psd_manifest' in cfg:
        manifest=Path(cfg['psd_manifest']['path']).resolve()
        review=Path(cfg['psd_review']['path']).resolve()
        if sha(manifest)!=cfg['psd_manifest']['sha256'] or sha(review)!=cfg['psd_review']['sha256']:
            raise ValueError('PSD source or independent readback review changed')
        review_data=json.loads(review.read_bytes())
        if review_data['manifest_sha256']!=sha(manifest) or review_data['pass_for_import'] is not True:
            raise ValueError('Review the actual PSD readback before importing')
    out=Path(cfg['output']).resolve();out.mkdir(parents=True,exist_ok=resume)
    if (out/'NativeFullPrepared.cmo3').exists():raise FileExistsError('Prepared model exists')
    rows=[];layers=[];parts={};both={'iris':'EYE_BALL','brow':'BROW','eye_white':'EYE','lash':'EYE','ears':'EAR','ear_accessory':'EAR'}
    body_pairs={'handwear','legwear','footwear'}
    for src in cfg['layers']:
        if sha(src['source'])!=src['sha256']:raise ValueError('Native image changed')
        picture=Image.open(src['source']).convert('RGBA');alpha=np.array(picture.getchannel('A'));slot=src['slot']
        if picture.size!=(1280,1280):raise ValueError('Native canvas differs')
        pair_info=measured_pair_axis(alpha) if cfg.get('measure_pair_axes',False) and (slot in both or slot in body_pairs) else None
        axis=pair_info['axis_x_native'] if pair_info else 640
        for side in (['LEFT','RIGHT'] if slot in both or slot in body_pairs else [None]):
            selection=alpha>=16
            if side=='LEFT':selection[:,:axis]=False
            elif side=='RIGHT':selection[:,axis:]=False
            yy,xx=np.where(selection)
            if not len(xx):continue
            bx0,by0,bx1,by1=picture.getchannel('A').getbbox();x0=max(bx0,int(xx.min())-3);y0=max(by0,int(yy.min())-3);x1=min(bx1,int(xx.max())+4);y1=min(by1,int(yy.max())+4)
            if cfg.get('use_visible_components_for_mesh',False) and slot in {*both,'face','mouth','nose','headwear'}:
                # LayerDiff may leave tiny disconnected alpha fragments well
                # outside the actual silhouette. A distant fragment must not
                # determine the native deformer bounds of an eye or eyebrow.
                from scipy.ndimage import label
                labels,count=label(selection)
                sizes=np.bincount(labels.ravel(),minlength=count+1)
                sizes[0]=0
                keep=sizes>=max(1,round(sizes.max()*.012))
                keep[0]=False
                yy,xx=np.where(keep[labels])
                x0=max(bx0,int(xx.min())-3);y0=max(by0,int(yy.min())-3)
                x1=min(bx1,int(xx.max())+4);y1=min(by1,int(yy.max())+4)
            if side=='LEFT':x0=max(axis,x0)
            elif side=='RIGHT':x1=min(axis,x1)
            identifier='Native_'+slot+('_'+side if side else '')
            part=side+'_'+both[slot] if slot in both else {'face':'FACE','mouth':'MOUTH','nose':'NOSE','hair_front':'HAIR','hair_back':'HAIR','headwear':'HAIR'}.get(slot,'BODY')
            row={'artmesh_id':identifier,'slot':slot,'part':part,'source':src['source'],'image':src['source'],'image_sha256':src['sha256'],'source_kind':src['source_kind'],'pose':'center_level','draw_order':src['draw_order'],'mesh_rect':[x0,y0,x1-x0,y1-y0],'native_to_body':src['native_to_body'],'source_pixels_modified':False}
            if side:row['paired_region_measurement']=pair_info or {'axis_x_native':640,'method':'legacy fixed canvas center; not a measured anatomical point'}
            rows.append(row);layers.append({'name':identifier,'image':picture,'visible':True});parts.setdefault(part,[]).append(identifier)
    order={r['artmesh_id']:r['draw_order'] for r in rows};layers.sort(key=lambda r:(order[r['name']],r['name']))
    sys.path.insert(0,str(ROOT/'.local/psdkit'));from psd_builder import build_psd
    psd=out/'native_full_import_layout.psd'
    if not psd.exists():build_psd(canvas_size=(1280,1280),layers=layers,out_path=psd,crop_to_content=True,keep_channels=True,overwrite=False)
    imported=out/'import/NativeFullImported.cmo3'
    if not imported.exists():run([ROOT/'tools/cubism_bootstrap.py',psd,'--output-dir',out/'import','--name','NativeFullImported','--root-prefix','NativeFrontRoot','--atlas-size',4096,'--no-auto-mesh','--heap-gb',8,'--timeout-seconds',900],out/'import.log')
    doc=ModelDocument(imported)
    for part in parts:doc.apply({'op':'create_part','id':'Part_'+part,'name':part,'parent':'__RootPart__'})
    for row in rows:
        x,y,w,h=row['mesh_rect'];compact(doc,{'target':row['artmesh_id'],'rect':[x,y,w,h],'divisions':[max(2,min(32,math.ceil(w/12))),max(2,min(32,math.ceil(h/12)))]})
        s=doc.source(row['artmesh_id']);form=doc.forms(s)[0][1];position=np.fromstring(doc.field(form,'positions').text,sep=' ').reshape(-1,2)
        transform=row['native_to_body'];mapped=position*transform['scale']+np.array(transform['translation'])/1280
        doc.apply({'op':'set_form_positions','target':row['artmesh_id'],'parameters':{},'space':'parent_local','positions':mapped.tolist()})
        doc.apply({'op':'set_parent_part','target':row['artmesh_id'],'parent':'Part_'+row['part']});doc.apply({'op':'set_draw_order','target':row['artmesh_id'],'parameters':{},'value':row['draw_order']})
    for side in ['LEFT','RIGHT']:doc.apply({'op':'set_clipping','target':'Native_iris_'+side,'masks':['Native_eye_white_'+side]})
    for pid,lo,hi in [('ParamAngleX',-30,30),('ParamAngleY',-30,30),('ParamBodyAngleX',-10,10),('ParamBodyAngleY',-10,10)]:doc.apply({'op':'set_parameter','parameter':pid,'values':{'minValue':lo,'maxValue':hi,'defaultValue':0}})
    authored=out/'NativeFullPrepared_Authored.cmo3';doc.write_new(authored)
    save(out/'save_spec.json',{'operations':[]});final=out/'NativeFullPrepared.cmo3'
    run([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',out/'save_spec.json','--output',final,'--heap-gb',8,'--timeout-seconds',900],out/'save.log')
    save(out/'materials.json',{'schema':'single-front-mixed-native-resolution/1','frozen_snapshot':freeze,'model':str(final),'model_sha256':sha(final),'canvas':[1280,1280],'layers':rows,'parts':parts,'head_focus':cfg.get('head_focus',[640,210]),'poses':[{'id':'center_level','yaw':0,'pitch':0}],'head_texture_downsampled':False,'import_psd_is_delivery':False,'import_psd_notice':'Texture-import layout only; final registered positions are in CMO3 geometry. Not a registered delivery PSD.','user_acceptance':False})
    print(json.dumps({'model':str(final),'layers':len(rows),'head_texture_downsampled':False}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',required=True,type=Path);p.add_argument('--resume',action='store_true');a=p.parse_args();main(a.spec.resolve(),a.resume)
