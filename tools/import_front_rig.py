"""Import a reviewed project front PSD, classify its ArtMeshes and prepare native face generation."""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from cubism_compact_mesh import apply as compact
from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs
from prepare_native_autoface import run
from psd_workflow import ROOT, read, sha, under, write


def build(spec_path):
    config=read(spec_path)
    project=Path(config['project']).resolve()
    under(project,ROOT/'workspace')
    under(spec_path,project/'rigging/config')
    freeze=verify_frozen_docs()
    if config['frozen_snapshot']!=freeze:
        raise ValueError('Stale import plan')
    manifest_path=under(config['manifest'],ROOT/'output/psd'/project.name)
    review_path=under(config['psd_review'],project/'processed')
    mats=read(manifest_path)
    review=read(review_path)
    if sha(manifest_path)!=config['manifest_sha256'] or sha(review_path)!=config['psd_review_sha256'] or not review['pass_for_import'] or review['manifest_sha256']!=sha(manifest_path):
        raise ValueError('PSD material release mismatch')
    psd=Path(mats['psd'])
    if sha(psd)!=mats['psd_sha256'] or sha(mats['readback'])!=mats['readback_sha256'] or mats['frozen_snapshot']!=freeze:
        raise ValueError('PSD or its readback changed')
    out=under(project/config['out'],project/'rigging')
    if not out.name.startswith('native_autoface_'):
        raise ValueError('Expected a separately versioned native-face project')
    out.mkdir(exist_ok=True)
    imported=out/'import/FrontImported.cmo3'
    final=out/'FrontPrepared.cmo3'
    if final.exists() and (out/'materials.json').exists():
        previous=read(out/'materials.json')
        if previous['model_sha256']==sha(final) and previous['spec_sha256']==sha(spec_path):
            print(final)
            return
        raise ValueError('Prepared model version already exists')
    if not imported.exists():
        run([ROOT/'tools/cubism_bootstrap.py',psd,'--output-dir',out/'import','--name','FrontImported',
             '--root-prefix','WitchRoot','--atlas-size',2048,'--no-auto-mesh','--heap-gb',4,'--timeout-seconds',900],out/'import.log')
    receipt=read(imported.parent/'bootstrap_receipt.json')
    if receipt['source_sha256']!=sha(psd) or receipt['cmo3_sha256']!=sha(imported) or receipt['new_source_rgba_checks']!='passed':
        raise ValueError('Native PSD importer did not preserve the source artwork')
    doc=ModelDocument(imported)
    parts={}
    rows=[]
    for layer in mats['layers']:
        ident=layer['artmesh_id']
        group=layer['part']
        drawing=doc.source(ident)
        if drawing.tag!='CArtMeshSource':
            raise ValueError('Missing ArtMesh '+ident)
        if doc.source_id(drawing)!=ident:
            identity=doc.shared_object('CDrawableId',{'idstr':ident})
            doc.set_ref(doc.named(drawing,'id','CDrawableId'),identity)
        if group not in parts:
            doc.apply({'op':'create_part','id':'Part_'+group,'name':group,'parent':'__RootPart__'})
            parts[group]=[]
        parts[group].append(ident)
        pic=Image.open(layer['image']).convert('RGBA')
        if sha(layer['image'])!=layer['image_sha256']:
            raise ValueError('Selected native layer changed')
        source_points=np.fromstring(doc.field(drawing,'positions').text,sep=' ').reshape(-1,2)
        alpha=np.asarray(pic.getchannel('A'))
        visible=pic.getchannel('A').point(lambda a:255 if a>=8 else 0).getbbox()
        if not visible:
            raise ValueError('No visible silhouette for '+ident)
        minimum=np.maximum(source_points.min(axis=0),[visible[0]-3,visible[1]-3])
        maximum=np.minimum(source_points.max(axis=0),[visible[2]+3,visible[3]+3])
        w,h=maximum-minimum
        if min(w,h)<=0:
            raise ValueError('No overlap between native import and image for '+ident)
        step=config['mesh_step_px'].get(layer['semantic'],config['mesh_step_px']['default'])
        divisions=[max(3,min(32,math.ceil(w/step))),max(3,min(32,math.ceil(h/step)))]
        rect=[*map(float,minimum),float(w),float(h)]
        layout=config.get('registered_meshes',{}).get(ident)
        if layout:
            rect=layout['rect']
            divisions=layout['divisions']
            minimum=np.asarray(rect[:2])
            maximum=minimum+rect[2:]
        mesh=compact(doc,{'target':ident,'rect':rect,'divisions':divisions})
        excluded=alpha.copy()
        excluded[math.floor(minimum[1]):math.ceil(maximum[1]),math.floor(minimum[0]):math.ceil(maximum[0])]=0
        mesh['max_alpha_outside_mesh_0_to_255']=int(excluded.max())
        if excluded.max()>=8:
            raise ValueError('Visible pixels outside static mesh for '+ident)
        doc.apply({'op':'set_parent_part','target':ident,'parent':'Part_'+group})
        doc.apply({'op':'set_draw_order','target':ident,'parameters':{},'value':layer['draw_order']})
        rows.append({**layer,'slot':layer['semantic'],'part':group,'source':layer['image'],'source_kind':layer['source_evidence']['source_kind'],
                     'native_to_body':{'scale':1,'translation':[0,0]},'mesh_rect':[int(v) for v in rect],'mesh':mesh})
    for side in ('LEFT','RIGHT'):
        doc.apply({'op':'set_clipping','target':'Native_iris_'+side,'masks':['Native_eye_white_'+side]})
    for pid,lo,hi in [('ParamAngleX',-30,30),('ParamAngleY',-30,30),('ParamBodyAngleX',-10,10),('ParamBodyAngleY',-10,10)]:
        doc.apply({'op':'set_parameter','parameter':pid,'values':{'minValue':lo,'maxValue':hi,'defaultValue':0}})
    doc.apply({'op':'set_parameter','parameter':'ParamMouthOpenY','values':{'defaultValue':0}})
    authored=out/'FrontClassified.cmo3'
    if not authored.exists():
        doc.write_new(authored)
    save_spec=out/'native_save.json'
    write(save_spec,{'operations':[]})
    run([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',save_spec,'--output',final,'--heap-gb',4,'--timeout-seconds',600],out/'native_save.log')
    reopened=ModelDocument(final)
    ids={reopened.source_id(s) for s in reopened.sources if s.tag=='CArtMeshSource'}
    if ids!={r['artmesh_id'] for r in rows} or verify_frozen_docs()!=freeze:
        raise ValueError('Native round trip lost a selected ArtMesh')
    write(out/'materials.json',{'schema':'front-native-static/1','frozen_snapshot':freeze,'spec_sha256':sha(spec_path),
                                 'manifest_sha256':sha(manifest_path),'psd_sha256':sha(psd),'model':str(final),'model_sha256':sha(final),
                                 'layers':rows,'parts':parts,'canvas':mats['canvas'],'head_focus':config['head_focus'],
                                 'poses':[{'id':'center_level','yaw':0,'pitch':0}],'user_acceptance':False})
    print(final)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    build(parser.parse_args().spec.resolve())

