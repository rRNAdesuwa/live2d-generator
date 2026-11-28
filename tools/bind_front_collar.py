"""Install reviewed collar planes in the existing keyed face rig and fix the neck to the torso."""
import argparse
import io
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image
from bind_fresh_native_head_body import affine, points, transform, zero
from cubism_compact_mesh import apply as compact
from cubism_doc_api import ModelDocument
from cubism_verify_source_layers import image_mapping
from front_native_rig_stage import parents, plan
from frozen_docs import verify_frozen_docs
from psd_workflow import ROOT, read, sha, write


def run(spec_path):
    cfg=read(spec_path)
    project=Path(cfg['project']).resolve()
    rig=project/'rigging'
    frozen=verify_frozen_docs()
    folder=rig/cfg['folder']
    if not folder.parent==rig or not spec_path.is_relative_to(rig/'config') or cfg['frozen_snapshot']!=frozen:
        raise ValueError('Current collar plan required')
    source=Path(cfg['source'])
    evidence=read(cfg['face_review'])
    manifest=read(cfg['manifest'])
    if (sha(source)!=cfg['source_sha256'] or evidence['model_sha256']!=sha(source) or evidence['status']!='passed'
            or sha(cfg['manifest'])!=cfg['manifest_sha256'] or not read(cfg['psd_review'])['pass_for_import']
            or read(cfg['psd_review'])['manifest_sha256']!=sha(cfg['manifest'])):
        raise ValueError('Input collar PSD or approved face source changed')
    folder.mkdir(exist_ok=True)
    doc=ModelDocument(source)
    original=image_mapping(doc)
    rows={r['artmesh_id']:r for r in manifest['layers']}
    torso='Native_topwear'
    rear='Native_collar_back'
    for name in (torso,rear,'Native_neck'):
        if sha(rows[name]['image'])!=rows[name]['image_sha256']:
            raise ValueError('Changed collar artwork')
    info=original[torso]
    matrix=info['placement']
    if [matrix[i] for i in (0,1,3,4)]!=[1.,0.,0.,1.] or any(matrix[i]!=round(matrix[i]) for i in (2,5)):
        raise ValueError('Expected a unit-scale embedded garment')
    x,y=int(matrix[2]),int(matrix[5])
    w,h=info['image'].size
    replacement=Image.open(rows[torso]['image']).convert('RGBA').crop((x,y,x+w,y+h))
    cropped=io.BytesIO()
    replacement.save(cropped,format='PNG')
    resource=[r for r in doc.root.iter('CImageResource') if not r.get('xs.ref') and doc.field(r,'imageFileBuf') is not None and doc.field(r,'imageFileBuf').get('path')==info['archive_entry']]
    if len(resource)!=1:raise ValueError('Expected exactly one original torso image resource')
    resource[0].set('imageFileBuf_size',str(len(cropped.getvalue())))
    template=folder/'CollarFrontTemplate.cmo3'
    if not template.exists():
        doc.archive.write_new(template,{'main.xml':doc.prefix+ET.tostring(doc.root,encoding='utf-8'),info['archive_entry']:cropped.getvalue()})
    sys.path.insert(0,str(ROOT/'.local/psdkit'))
    from psd_builder import build_psd
    overlay=folder/'collar_only_import.psd'
    if not overlay.exists():
        build_psd(tuple(manifest['canvas']),[{'name':rear,'image':Image.open(rows[rear]['image']).convert('RGBA'),'visible':True}],overlay,keep_channels=True,crop_to_content=True)
    imported=folder/'import/CollarAdded.cmo3'
    if not imported.exists():
        subprocess.run([sys.executable,'-B',str(ROOT/'tools/cubism_bootstrap.py'),str(overlay),'--template',str(template),
                        '--output-dir',str(imported.parent),'--name','CollarAdded','--root-prefix','CollarImport',
                        '--atlas-size','2048','--no-auto-mesh','--new-mesh-root-only','--heap-gb','4'],check=True)
    d=ModelDocument(imported)
    extra=d.source(rear)
    if d.source_id(extra)!=rear:
        d.set_ref(d.named(extra,'id','CDrawableId'),d.shared_object('CDrawableId',{'idstr':rear}))
    old_sources=parents(doc);new_sources=parents(d)
    if any(parent!=new_sources[k] for k,parent in old_sources.items()):
        raise ValueError('Native import changed an established parent')
    parent=old_sources[torso]
    torso_mesh=d.source(torso)
    to_parent,residual=affine(points(d,torso_mesh),points(d,zero(d,torso_mesh)),2e-5)
    raw=points(d,extra)
    lo,hi=raw.min(0),raw.max(0)
    compact(d,{'target':rear,'rect':[*lo.tolist(),*(hi-lo).tolist()],'divisions':[12,4]})
    for ident in (rear,'Native_neck'):
        mesh=d.source(ident)
        if len(d.forms(mesh))!=1 or d.forms(mesh)[0][0]:
            raise ValueError('Neck and rear collar must have no independent motion')
        d.set_ref(d.named(mesh,'targetDeformerGuid','CDeformerGuid'),d.source_guid(d.source(parent)))
        d.apply({'op':'set_form_positions','target':ident,'space':'parent_local','parameters':{},
                 'positions':transform(points(d,mesh),to_parent).tolist()})
        d.apply({'op':'set_draw_order','target':ident,'parameters':{},'value':rows[ident]['draw_order']})
    d.apply({'op':'set_parent_part','target':rear,'parent':'Part_BODY'})
    adjusted=folder/'CollarAttached.cmo3'
    if not adjusted.exists():d.write_new(adjusted)
    save=plan(folder/'native_save_spec.json',{'operations':[]})
    final=folder/'BodyFixedNeck.cmo3'
    if not final.exists():
        subprocess.run([sys.executable,'-B',str(ROOT/'tools/cubism_native_hierarchy.py'),str(adjusted),'--spec',str(save),'--output',str(final)],check=True)
    final_doc=ModelDocument(final)
    final_images=image_mapping(final_doc)
    graph=parents(final_doc)
    if set(final_images)!=set(rows) or any(graph[k]!=parent for k in (torso,rear,'Native_neck')):
        raise ValueError('Wrong final drawable set or torso attachment')
    for k,old in original.items():
        expected=replacement if k==torso else old['image']
        if final_images[k]['image'].tobytes()!=expected.tobytes() or final_images[k]['placement']!=old['placement']:
            raise ValueError('Unexpected artwork or placement change on '+k)
    face_parts=read(source.with_name('native_corner_receipt.json'))['targets']
    for ident in face_parts.values():
        before=doc.forms(doc.source(ident));after=final_doc.forms(final_doc.source(ident))
        if len(before)!=len(after) or any(p!=q or not np.array_equal(points(doc,a),points(final_doc,b)) for (p,a),(q,b) in zip(before,after)):
            raise ValueError('Saved native face motion changed on '+ident)
    materials=read(source.with_name('materials.json'))
    old_rows={r['artmesh_id']:r for r in materials['layers']}
    new=[]
    for ident,row in rows.items():
        if ident==rear:
            item=dict(row,source=row['image'],source_kind=row['source_evidence']['source_kind'],native_to_body={'scale':1,'translation':[0,0]},mesh_rect=[*lo.tolist(),*(hi-lo).tolist()])
        else:
            item={**old_rows[ident],**row,'source':row['image']}
        new.append(item)
    materials.update(model=str(final),model_sha256=sha(final),layers=new,psd_sha256=manifest['psd_sha256'])
    write(folder/'materials.json',materials)
    for name in ('native_body_deformer_receipt.json','native_create_receipt.json'):
        shutil.copy2(source.with_name(name),folder/name)
    plan(folder/'collar_binding.json',{'model':str(final),'model_sha256':sha(final),'frozen_snapshot':frozen,
         'input_face':str(source),'input_face_sha256':sha(source),'parts':{k:graph[k] for k in (rear,'Native_neck',torso)},
         'draw_order':[rows[k]['draw_order'] for k in (rear,'Native_neck',torso)],
         'face_xy_keyforms_exact':sum(len(doc.forms(doc.source(k))) for k in face_parts.values()),
         'neck_independent_keyforms':0,'source_to_torso_parent_affine_residual':residual,'user_acceptance':False})
    return final

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    print(run(parser.parse_args().spec.resolve()))
