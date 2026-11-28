"""Connect this front's generated deformers and check the saved geometry in Cubism."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from audit_native_face_phase import capture_editor, render
from capture_neck_roll_editor import open_model
from cubism_attachment import parents
from cubism_doc_api import ModelDocument
from cubism_native_export import ROOT, sha
from frozen_docs import verify_frozen_docs
from prepare_head_neck_depth_candidate import api


def load(path):
    return json.loads(Path(path).read_bytes())


def plan(path, value):
    if path.exists():
        if load(path) != value:
            raise ValueError(f'Existing stage record differs: {path}')
    else:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return path.resolve()


def body(config, model, phase, receipt, **extras):
    value = {'phase':phase, 'source':str(model), 'source_sha256':sha(model),
             'frozen_snapshot':verify_frozen_docs(), **extras}
    # A record is bound to the exact source model: a new revision must not overwrite or be
    # rejected by the record of a previous model. Legacy name is kept when it still matches.
    legacy = config/f'front_{phase}_v1.json'
    target = legacy if (not legacy.exists() or load(legacy) == value) else config/f'front_{phase}_{sha(model)[:8]}_v1.json'
    path = plan(target, value)
    evidence = model.parent/receipt
    if not evidence.exists():
        open_model(model)
        result = api({'op':'extension','action':'native_body','phase':phase,'spec':str(path)})
    else:
        result = load(evidence)
    saved = Path(result['model']['path'])
    if sha(saved) != result['model']['sha256']:
        raise ValueError('Native saved model differs from its receipt')
    return saved


def connect(config, folder):
    source = folder/'NativeAutoFace_Static.cmo3'
    face_receipt = load(folder/'native_create_receipt.json')
    if sha(source) != face_receipt['model']['sha256']:
        raise ValueError('Wrong native face model')
    fg = {category:[r['id'] for r in rows] for category,rows in face_receipt['parts'].items()}
    bg = load(folder/'native_body_deformer_receipt.json')['category_deformers']
    start = parents(ModelDocument(source))
    want = {fg[group][0]:bg['FACE_ROT'] for group in ('FACE','MOUTH','NOSE','LEFT_EYE','RIGHT_EYE','LEFT_EAR','RIGHT_EAR','LEFT_BROW','RIGHT_BROW')}
    for side in ('LEFT','RIGHT'):
        eye = fg[side+'_EYE'][0]
        ball = fg[side+'_EYE_BALL'][0]
        brow,shift,tilt = fg[side+'_BROW']
        want.update({ball:eye, 'Native_iris_'+side:ball,'Native_eye_white_'+side:eye,'Native_lash_'+side:eye,
                     shift:brow,tilt:shift,'Native_brow_'+side:tilt,'Native_legwear_'+side:bg['LOWER_BODY'],
                     'Native_footwear_'+side:bg['LOWER_BODY'],'Native_handwear_'+side:bg[side+'_ARM_ROT']})
    hair = [row['artmesh_id'] for row in load(folder/'materials.json')['layers'] if row['part']=='HAIR']
    want.update({k:bg['FACE_ROT'] for k in hair})
    if 'Native_collar_back' in start:
        want.update({k:bg['BREATH'] for k in ('Native_topwear','Native_neck','Native_collar_back')})
    differences = [{'id':obj,'parent':parent} for obj,parent in want.items() if start[obj] != parent]
    connected = body(config,source,'connect_hierarchy','native_body_connections.json',connections=differences)
    graph = parents(ModelDocument(connected))
    if any(graph[obj] != parent for obj,parent in want.items()):
        raise ValueError('A preserving reparent did not survive native save')
    roots = body(config,connected,'motion_roots','native_motion_roots.json')
    coupled = body(config,roots,'coupled_body_roots','coupled_body_roots.json')
    branch = 'NativeHatHairXY'
    operations = [{'op':'create_warp','id':branch,'name':'Hat and hair XY','parent':'NativeHeadXY','rect':[0,0,1,1],
                   'bezier':[3,3],'divisions':[12,12]}]
    operations.extend({'op':'reparent_preserve','target':obj,'parent':branch} for obj in hair)
    spec = plan(config/'front_hat_hierarchy_v1.json',{'source_sha256':sha(coupled),'frozen_snapshot':verify_frozen_docs(),
                'operations':operations})
    target = folder/'FrontHierarchy.cmo3'
    if not target.exists():
        subprocess.run([sys.executable,'-B',str(ROOT/'tools/cubism_native_hierarchy.py'),str(coupled),
                        '--spec',str(spec),'--output',str(target)],check=True)
    saved = load(target.with_suffix('.native_hierarchy.json'))
    if saved['source_sha256'] != sha(coupled) or saved['spec_sha256'] != sha(spec) or saved['output_sha256'] != sha(target):
        raise ValueError('Wrong final static hierarchy')
    graph = parents(ModelDocument(target))
    if any(graph[k] != branch for k in hair) or graph[branch] != 'NativeHeadXY':
        raise ValueError('Hat planes and hair must share head rotation')
    plan(config/'front_hierarchy_readback_v1.json',{'model':str(target),'model_sha256':sha(target),
         'frozen_snapshot':verify_frozen_docs(),'parents':graph,'corrected_connections':differences,'hat_hair':hair})
    return target


def sheet(tiles, dest, size=360, columns=3):
    page = Image.new('RGB',(columns*size,((len(tiles)+columns-1)//columns)*(size+36)),'#ebedf2')
    ink = ImageDraw.Draw(page)
    font = ImageFont.truetype('arial.ttf',18)
    for n,(label,path) in enumerate(tiles):
        frame = Image.open(path).convert('RGBA')
        frame.thumbnail((size,size),Image.Resampling.LANCZOS)
        x,y = n%columns*size,n//columns*(size+36)
        page.paste(frame,(x+(size-frame.width)//2,y+(size-frame.height)//2),frame)
        ink.text((x+8,y+size+6),label,fill='#222630',font=font)
    page.save(dest)


def static_review(config,folder,output):
    target = folder/'FrontHierarchy.cmo3'
    materials = load(folder/'materials.json')
    layers = materials['layers']
    ids = [row['artmesh_id'] for row in layers]
    output.mkdir(exist_ok=True)
    index = output/'editor_geometry.json'
    if not index.exists():
        open_model(target)
        capture_editor(target,ids,{'neutral':{}},index,('neutral',))
    geometry=load(index)
    if geometry['model_sha256']!=sha(target):
        raise ValueError('Wrong Editor readback')
    observed = {r['id']:np.array(r['positions']).reshape(-1,2) for r in geometry['states']['neutral']['geometry']}
    imported=ModelDocument(folder/'FrontPrepared.cmo3')
    error = {}
    for row in layers:
        k=row['artmesh_id']
        pixels=np.fromstring(imported.field(imported.source(k),'positions').text,sep=' ').reshape(-1,2)
        error[k]=float(np.max(abs(observed[k]-pixels)))
    if max(error.values())>.1:
        raise ValueError(f'Neutral ArtMesh drift exceeds 0.1 canvas pixel: {error}')
    face_parts=[r['artmesh_id'] for r in layers if r['part'] not in ('HAIR','BODY','FACE','LEFT_EAR','RIGHT_EAR')]
    hair=[r['artmesh_id'] for r in layers if r['part']=='HAIR']
    views=[('full','Neutral, whole model',[640,640],1.95,[]),
           ('face','Hat, face and collar',[640,242],6,[]),
           ('bare_face','Face with eyes, mouth and hair hidden',[640,244],12,face_parts+hair),
           ('lining','Hat lining behind the fringe',[640,180],4,['Native_headwear']),
           ('skirt','Rear skirt behind legs and boots',[640,769],3.25,['Native_skirt_front']),
           ('sleeves','Shoulders with both sleeves hidden',[640,469],4.3,['Native_handwear_LEFT','Native_handwear_RIGHT'])]
    tiles=[]
    for n,(label,name,center,scale,hide) in enumerate(views):
        out=output/label
        out.mkdir(exist_ok=True)
        runtime=out/'frames/runtime_result.json'
        if not runtime.exists():
            render(target,ids,{'neutral':{}},out,47914+2*n,center,scale,1280,
                   sdk=output/'full/sdk' if n else None,hide=hide)
        if load(runtime)['model_sha256']!=sha(target):
            raise ValueError('Wrong runtime frame')
        tiles.append((name,out/'frames/neutral.png'))
    sheet(tiles,output/'imagegen_input.png')
    plan(output/'audit.json',{'model':str(target),'model_sha256':sha(target),'frozen_snapshot':verify_frozen_docs(),
         'editor':str(index),'editor_sha256':sha(index),'max_neutral_vertex_error_canvas_px':error,
         'views':[{'label':label,'path':str(p),'sha256':sha(p)} for label,p in tiles],
         'imagegen_input':str(output/'imagegen_input.png'),'status':'awaiting_visual_review'})
    print(output/'imagegen_input.png',flush=True)
