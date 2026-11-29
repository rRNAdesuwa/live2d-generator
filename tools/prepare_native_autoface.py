"""Prepare existing frontal SeeThrough pixels for Cubism's own face generator."""
from pathlib import Path
import argparse, hashlib, json, math, subprocess, sys
import numpy as np
from PIL import Image
from frozen_docs import verify_frozen_docs
from cubism_doc_api import ModelDocument
from cubism_compact_mesh import apply as compact
from indexed_expression_parts import import_parts
from native_collar_planes import for_rows as collar_planes

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def run(argv,log):
    with Path(log).open('x',encoding='utf-8') as f:r=subprocess.run([sys.executable,'-B',*[str(x) for x in argv]],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError('Native stage failed: '+str(log))

def main(materials,out,resume=False,indexed_expressions=False):
    freeze=verify_frozen_docs();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=resume)
    if (out/'NativeFrontPrepared.cmo3').exists():raise FileExistsError('Prepared model already exists')
    original=json.loads(Path(materials).read_text(encoding='utf-8-sig'))
    collar_images,collar_record=collar_planes(original['layers'])
    # Auto-guard against SeeThrough face.png scalp over-painting protruding past front_hair over back_hair
    scalp_record=None
    slot_map={src['slot']:Path(src['source']) for src in original['layers'] if src['pose']=='center_level'}
    if {'face','hair_front','hair_back'}<=slot_map.keys():
        try:
            from fix_face_scalp import trim_face_scalp
            trimmed_face=out/'face_scalp_trimmed.png'
            res_s=trim_face_scalp(
                face_png=slot_map['face'],
                front_hair_png=slot_map['hair_front'],
                back_hair_png=slot_map['hair_back'],
                eyebrow_png=slot_map.get('brow'),
                eyewhite_png=slot_map.get('eye_white'),
                output_png=trimmed_face,
            )
            if res_s.get('exposed_scalp_before_px',0)>=80:
                collar_images['face']=Image.open(trimmed_face).convert('RGBA')
                scalp_record=res_s
            elif trimmed_face.exists():
                trimmed_face.unlink()
        except Exception as exc:
            scalp_record={'status':'skipped','reason':str(exc)}
    rows=[];layers=[];parts={}
    canvas=None
    # Left/Right here follow the character's side (viewer-right is character-left).
    both={'iris':'EYE_BALL','brow':'BROW','eye_white':'EYE','lash':'EYE','ears':'EAR','ear_accessory':'EAR'}
    for src in original['layers']:
        if src['pose']!='center_level':continue
        if sha(src['source'])!=src['image_sha256']:raise ValueError('Source image changed')
        im=collar_images.get(src['slot'])
        if im is None:
            im=Image.open(src['source']).convert('RGBA')
        alpha=np.array(im.getchannel('A'))
        if canvas is not None and im.size!=canvas:
            raise ValueError('Use layers in one registered PSD canvas')
        canvas=im.size
        center=int(src.get('split_x',original.get('face_center_x',canvas[0]/2)))
        if 'split_x' in src and (not 0<center<canvas[0] or alpha[:,center].any()):
            raise ValueError('Separate limb pieces only along a fully transparent source column')
        split=src['slot'] in both or 'split_x' in src
        for side in (['LEFT','RIGHT'] if split else [None]):
            selection=alpha>=16
            if side=='LEFT':selection[:,:center]=False
            elif side=='RIGHT':selection[:,center:]=False
            yy,xx=np.where(selection)
            if not len(xx):continue
            bx0,by0,bx1,by1=im.getchannel('A').getbbox()
            x0,y0=max(bx0,int(xx.min())-3),max(by0,int(yy.min())-3)
            x1,y1=min(bx1,int(xx.max())+4),min(by1,int(yy.max())+4)
            if side=='LEFT':x0=max(center,x0)
            elif side=='RIGHT':x1=min(center,x1)
            slot=src['slot'];identifier='Native_'+slot+('_'+side if side else '')
            part=src.get('part',{'face':'FACE','mouth':'MOUTH','nose':'NOSE'}.get(slot,'HAIR'))
            if side:
                part=side+'_'+both.get(slot,part)
            row={'artmesh_id':identifier,'slot':slot,'part':part,'source':src['source'],'image':src['source'],'image_sha256':src['image_sha256'],
                 'mesh_rect':[x0,y0,x1-x0,y1-y0],'draw_order':src['draw_order'],'pose':'center_level','source_kind':'native_generated',
                 'source_pixels_modified':False,'geometry_selection':'alpha>=16 bounding region; paired anatomy assigned to disjoint half-canvas meshes; PNG unchanged'}
            rows.append(row);layers.append({'name':identifier,'image':im,'visible':True});parts.setdefault(part,[]).append(identifier)
    indexed_rows=[]
    if indexed_expressions and canvas:
        import_parts(canvas,indexed_rows,layers,parts)
    order={r['artmesh_id']:r['draw_order'] for r in [*rows,*indexed_rows]};layers.sort(key=lambda r:(order[r['name']],r['name']))
    sys.path.insert(0,str(ROOT/'.local/psdkit'));from psd_builder import build_psd
    psd=out/'native_front.psd'
    if not layers:raise ValueError('No registered front layers')
    if not (resume and psd.is_file()):build_psd(canvas_size=canvas,layers=layers,out_path=psd,crop_to_content=True,keep_channels=True,overwrite=False)
    if not (resume and (out/'import/NativeFrontImported.cmo3').is_file()):
        run([ROOT/'tools/cubism_bootstrap.py',psd,'--output-dir',out/'import','--name','NativeFrontImported','--root-prefix','NativeFrontRoot','--atlas-size',4096,'--no-auto-mesh','--heap-gb',8,'--timeout-seconds',900],out/'import.log')
    doc=ModelDocument(out/'import/NativeFrontImported.cmo3')
    for part in parts:doc.apply({'op':'create_part','id':'Part_'+part,'name':part,'parent':'__RootPart__'})
    for row in [*rows,*indexed_rows]:
        x,y,w,h=row['mesh_rect']
        divisions=[max(2,min(32,math.ceil(w/12))),max(2,min(32,math.ceil(h/12)))]
        if indexed_expressions and row['slot'] in ('iris','eye_white','lash','brow'):
            # A pupil needs interior vertices as well as a fixed iris rim. Eyelids
            # and the brow need distinct endpoints and a smooth editable arch.
            divisions=[20,20] if row['slot']=='iris' else [18,8]
        compact(doc,{'target':row['artmesh_id'],'rect':[x,y,w,h],'divisions':divisions})
        doc.apply({'op':'set_parent_part','target':row['artmesh_id'],'parent':'Part_'+row['part']})
        doc.apply({'op':'set_draw_order','target':row['artmesh_id'],'parameters':{},'value':row['draw_order']})
        if row.get('asset_id'):
            doc.apply({'op':'set_key_opacity','target':row['artmesh_id'],'parameters':{},'value':0})
    for side in ['LEFT','RIGHT']:
        doc.apply({'op':'set_clipping','target':'Native_iris_'+side,'masks':['Native_eye_white_'+side]})
    for pid,lo,hi in [('ParamAngleX',-30,30),('ParamAngleY',-30,30)]:
        doc.apply({'op':'set_parameter','parameter':pid,'values':{'minValue':lo,'maxValue':hi,'defaultValue':0}})
    model=out/'NativeFrontPrepared.cmo3';doc.write_new(model)
    result={'schema':'native-autoface-input/1','frozen_snapshot':freeze,'model':str(model),'model_sha256':sha(model),'layers':rows,'parts':parts,
            'canvas':list(canvas),'poses':[{'id':'center_level','yaw':0,'pitch':0}], 'software_feature':'Cubism automatic facial motion, frontal input',
            'user_acceptance':False,'source_pixels_modified':False}
    if indexed_rows:result['indexed_expression_parts']=indexed_rows
    if collar_record:result['native_collar_planes']=collar_record
    if scalp_record:result['face_scalp_guard']=scalp_record
    save(out/'materials.json',result);print(json.dumps({'model':str(model),'layers':len(rows),'parts':list(parts)}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--resume-preparation',action='store_true')
    p.add_argument('--indexed-expressions',action='store_true')
    a=p.parse_args();main(a.materials,a.output,a.resume_preparation,a.indexed_expressions)
