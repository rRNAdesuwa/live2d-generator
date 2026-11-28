"""Give the actual rear hair a native rear-depth XY branch independent of the fringe."""
import argparse
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
from bind_fresh_native_head_body import affine, points, transform, warp_affine, zero
from capture_neck_roll_editor import open_model
from cubism_doc_api import ModelDocument
from front_native_rig_stage import parents, plan
from frozen_docs import verify_frozen_docs
from rigging_handoff import allow_rear_curtain
from prepare_head_neck_depth_candidate import api
from psd_workflow import ROOT, read, sha


def saved_hierarchy(source, operations, dest):
    if not dest.exists():
        subprocess.run([sys.executable,'-B',str(ROOT/'tools/cubism_native_hierarchy.py'),str(source),
                        '--spec',str(operations),'--output',str(dest),'--heap-gb','8'],check=True)
    receipt=read(dest.with_suffix('.native_hierarchy.json'))
    if (receipt['source_sha256'],receipt['spec_sha256'],receipt['output_sha256'])!=(sha(source),sha(operations),sha(dest)):
        raise ValueError('Changed native hierarchy or inputs')


def source_bound(directory, name, value, source):
    """Stage record bound to the exact source model so a new revision gets its own record."""
    legacy = Path(directory)/name
    if not legacy.exists() or read(legacy) == value:
        return plan(legacy, value)
    stem, suffix = name.rsplit('.', 1)
    return plan(Path(directory)/(stem + '_' + sha(source)[:8] + '.' + suffix), value)


def run(spec):
    cfg=read(spec)
    frozen=verify_frozen_docs()
    source=Path(cfg['source'])
    allow_rear_curtain(source)
    out=Path(cfg['out'])
    if not spec.parent.is_relative_to(source.parent.parent/'config') or out.parent!=source.parent.parent:
        raise ValueError('Expected this project rigging config and branch')
    if cfg['frozen_snapshot']!=frozen or sha(source)!=cfg['source_sha256']:
        raise ValueError('Source model or frozen documents changed')
    out.mkdir(exist_ok=True)
    rear='Native_hair_back'
    front='NativeHatHairXY'
    new='NativeBackHairXY'
    head='NativeHeadXY'
    ops=source_bound(spec.parent,'front_rear_hierarchy_v3b.json',{'frozen_snapshot':frozen,'source_sha256':sha(source),
        'operations':[{'op':'create_warp','id':new,'name':'Back hair XY - behind head','parent':head,
                       'rect':[0,0,1,1],'bezier':[2,3],'divisions':[8,12]}]}, source)
    static=out/'RearWarpCreated.cmo3'
    saved_hierarchy(source,ops,static)
    doc=ModelDocument(static)
    graph=parents(doc)
    if (graph[front],graph[new],graph[rear])!=(head,head,front):
        raise ValueError('Expected two sibling frames and the rear artwork on the old foreground frame')
    if len(doc.forms(doc.source(rear)))!=1:
        raise ValueError('Rebasing expects an unkeyed rear ArtMesh')
    # Convert the mesh in the neutral key only. The old animated sibling has the
    # rejected forward-depth motion; copying its non-neutral forms would restore it.
    old_basis=warp_affine(doc,doc.source(front))
    new_basis=warp_affine(doc,doc.source(new))
    mesh=doc.source(rear)
    common=transform(points(doc,zero(doc,mesh)),old_basis)
    rest=(common-new_basis[2])@np.linalg.inv(new_basis[:2])
    if np.max(abs(transform(rest,new_basis)-common))>1e-6:
        raise ValueError('Neutral rear registration changed')
    doc.set_ref(doc.named(mesh,'targetDeformerGuid','CDeformerGuid'),doc.source_guid(doc.source(new)))
    doc.apply({'op':'set_form_positions','target':rear,'parameters':{},'space':'parent_local','positions':rest.tolist()})
    grid=points(doc,zero(doc,doc.source(new))).tolist()
    axes={'ParamAngleX':[-30,0,30],'ParamAngleY':[-30,0,30]}
    forms=[{'parameters':dict(zip(axes,xy)),'template_parameters':{},'positions':grid}
           for xy in itertools.product(*axes.values())]
    doc.apply({'op':'set_keyform_grid','target':new,'space':'parent_local','keys':axes,'forms':forms})
    keyed=out/'RearDepthPrepared.cmo3'
    if not keyed.exists():
        doc.write_new(keyed)
    rot=cfg['native_rotation']
    if rot['z_offset']>=0 or not 0<rot['angle_limits'][0]<=30:
        raise ValueError('Rear depth and yaw are inconsistent with the design')
    stage=source_bound(spec.parent,'front_rear_rotate_v3.json',{'phase':'rotate3d','frozen_snapshot':frozen,
        'source':str(keyed),'source_sha256':sha(keyed),'objects':[dict(rot,id=new,parameters=list(axes))],
        'output_name':'WitchRearDepth.cmo3'}, source)
    receipt=out/'native_3d_receipt.json'
    if not receipt.exists():
        open_model(keyed)
        api({'op':'extension','action':'native_body','phase':'rotate3d','spec':str(stage)})
    native=read(receipt)
    final=Path(native['model']['path'])
    if sha(final)!=native['model']['sha256'] or native['spec_sha256']!=sha(stage):
        raise ValueError('Changed native rotation output')
    result=ModelDocument(final)
    final_graph=parents(result)
    before=ModelDocument(source)
    if ({k:final_graph[k] for k in parents(before) if k!=rear}!=
        {k:v for k,v in parents(before).items() if k!=rear} or final_graph[rear]!=new or final_graph[new]!=head):
        raise ValueError('Unexpected change to the hierarchy')
    protected=[]
    for obj in before.sources:
        if 'DeformerSource' not in obj.tag and obj.tag!='CArtMeshSource':
            continue
        name=before.source_id(obj)
        if name==rear:
            continue
        original=before.forms(obj)
        after=result.forms(result.source(name))
        if len(original)!=len(after):
            raise ValueError('Changed key count '+name)
        for (k,f),(nk,nf) in zip(original,after):
            if k!=nk:
                raise ValueError('Changed protected key '+name)
            if 'RotationDeformer' in obj.tag:
                for a in ('angle','originX','originY','scale'):
                    if f.get(a)!=nf.get(a):
                        raise ValueError('Changed protected roll '+name)
            elif not np.array_equal(points(before,f),points(result,nf)):
                raise ValueError('Changed protected geometry '+name)
        protected.append(name)
    reg=Path(cfg['materials_folder']) if cfg.get('materials_folder') else source.parent
    mat=read(reg/'materials.json')
    mat.update(model=str(final),model_sha256=sha(final))
    plan(out/'materials.json',mat)
    plan(out/'rear_binding.json',{'frozen_snapshot':frozen,'spec':str(spec),'spec_sha256':sha(spec),
        'source':str(source),'source_sha256':sha(source),'model':str(final),'model_sha256':sha(final),
        'rear_mesh':rear,'rear_xy':new,'rear_xy_parent':head,'foreground_xy':front,
        'native_rotation':rot,'protected_objects_all_forms_identical':protected,
        'status':'native_rotation_saved_pending_runtime_review','user_acceptance':False})
    print(final,flush=True)
    return final


def refine_corners(spec):
    """Dampen rigid yaw-pitch cross travel below the shoulder on the long curtain."""
    cfg=read(spec)
    source=Path(cfg['source'])
    allow_rear_curtain(source)
    if sha(source)!=cfg['source_sha256'] or cfg['frozen_snapshot']!=verify_frozen_docs():
        raise ValueError('Changed native rear-deformer reference')
    out=source.parent
    actual=read(cfg['editor'])
    if actual['model_sha256']!=sha(source):
        raise ValueError('Expected actual neutral from the same rear model')
    real=next(mesh for mesh in actual['states']['neutral']['geometry'] if mesh['id']=='Native_hair_back')
    d=ModelDocument(source)
    warp=d.source('NativeBackHairXY')
    local=points(d,zero(d,d.source('Native_hair_back')))
    in_parent=transform(local,warp_affine(d,warp))
    to_canvas,error=affine(in_parent,np.array(real['positions']).reshape(-1,2),.12)
    rest=points(d,zero(d,warp))
    height=transform(rest,to_canvas)[:,1]
    start,end=cfg['fade_y']
    if not 250<=start<end<=500:
        raise ValueError('Transition must span this registered neck-to-shoulder region')
    t=np.clip((height-start)/(end-start),0,1)
    weight=t*t*(3-2*t)
    keys={(k['ParamAngleX'],k['ParamAngleY']):points(d,f) for k,f in d.forms(warp)}
    for x,y in itertools.product((-30,30),repeat=2):
        original=keys[x,y]
        separate=keys[x,0]+keys[0,y]-rest
        delta_canvas=(separate-original)@to_canvas[:2]
        delta_canvas[:,1]=0
        final_key=original+(delta_canvas*weight[:,None])@np.linalg.inv(to_canvas[:2])
        d.apply({'op':'set_form_positions','target':'NativeBackHairXY',
                 'parameters':{'ParamAngleX':x,'ParamAngleY':y},'space':'parent_local','positions':final_key.tolist()})
    authored=out/'RearCornersAuthored.cmo3'
    if not authored.exists():
        d.write_new(authored)
    save=plan(out/'rear_save.json',{'operations':[]})
    final=out/'WitchRearDepthRefined.cmo3'
    saved_hierarchy(authored,save,final)
    after=ModelDocument(final)
    for k,f in after.forms(after.source('NativeBackHairXY')):
        xy=k['ParamAngleX'],k['ParamAngleY']
        if 0 in xy and not np.array_equal(points(after,f),keys[xy]):
            raise ValueError('The corner correction changed a cardinal')
    plan(out/'rear_corner_binding.json',{'frozen_snapshot':cfg['frozen_snapshot'],'model':str(final),'model_sha256':sha(final),
        'source':str(source),'source_sha256':sha(source),'spec':str(spec),'spec_sha256':sha(spec),
        'affected':'NativeBackHairXY, four diagonal keys, horizontal component below shoulder transition',
        'neutral_and_cardinals_exact':True,'neutral_frame_fit_error_px':error})
    return final


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    parser.add_argument('--refine-corners',action='store_true')
    args=parser.parse_args()
    (refine_corners if args.refine_corners else run)(args.spec.resolve())
