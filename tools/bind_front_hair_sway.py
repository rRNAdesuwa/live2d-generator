"""Add root-protected secondary motion underneath the two reviewed depth branches."""
import argparse
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from bind_fresh_hair_motion import physics, smooth
from bind_fresh_native_head_body import affine, points, transform, zero
from bind_front_hair_follow import anchor
from cubism_doc_api import ModelDocument
from front_native_rig_stage import parents, plan
from frozen_docs import verify_frozen_docs
from psd_workflow import ROOT, read, sha
from redo_front_back_hair import saved_hierarchy


BRANCHES={'Native_hair_front':('NativeFringeSway','NativeHatHairXY',[3,4]),
          'Native_hair_back':('NativeRearSway','NativeBackHairXY',[2,5])}


def run(spec):
    cfg=read(spec)
    freeze=verify_frozen_docs()
    source=Path(cfg['source'])
    out=Path(cfg['out'])
    if cfg['frozen_snapshot']!=freeze or sha(source)!=cfg['source_sha256'] or out.parent!=source.parent.parent:
        raise ValueError('Changed source or output branch')
    review=read(cfg['review'])
    if review['model_sha256']!=sha(source) or review['status']!='passed':
        raise ValueError('The rear direction must first pass the actual-frame review')
    cal=read(cfg['calibration'])
    if cal['model_sha256']!=sha(source) or cal['frozen_snapshot']!=freeze:
        raise ValueError('Wrong physics calibration')
    geo=read(cfg['editor_geometry'])
    if geo['model_sha256']!=sha(source):
        raise ValueError('Wrong Editor geometry')
    native={row['id']:np.asarray(row['positions']).reshape(-1,2) for row in geo['states']['neutral']['geometry']}
    out.mkdir(exist_ok=True)
    original=ModelDocument(source)
    materials=read(source.parent/'materials.json')
    layers={r['artmesh_id']:r for r in materials['layers']}
    charts={}
    operations=[]
    for id,(warp,parent,divisions) in BRANCHES.items():
        if parents(original)[id]!=parent:
            raise ValueError('Unexpected hair direction branch '+id)
        coordinates=points(original,zero(original,original.source(id)))
        to_canvas,error=affine(coordinates,native[id],.12)
        charts[id]=to_canvas
        pad=8/np.linalg.norm(to_canvas[:2],axis=1)
        low=coordinates.min(0)-pad
        span=np.ptp(coordinates,axis=0)+2*pad
        operations.extend([{'op':'create_warp','id':warp,'name':warp,'parent':parent,
                            'rect':[*low.tolist(),*span.tolist()],'bezier':divisions},
                           {'op':'reparent_preserve','target':id,'parent':warp}])
    constructor=plan(out/'sway_hierarchy.json',{'source_sha256':sha(source),'operations':operations})
    inserted=out/'HairSwayHierarchy.cmo3'
    saved_hierarchy(source,constructor,inserted)
    doc=ModelDocument(inserted)
    mat=cfg['shape']
    measurement={'hair':{},'eye_midpoint_canvas':mat['eye_center'],'joint_canvas':cfg['joint'],'anchors':{}}
    for name in ('Native_face','Native_neck'):
        tri,w=anchor(doc,name,cfg['joint'])
        measurement['anchors'][name]={'vertices':tri.tolist(),'weights':w.tolist()}
    records=[]
    for id,(warp,parent,_) in BRANCHES.items():
        layer=layers[id]
        a=np.asarray(Image.open(layer['image']).convert('RGBA'))[:,:,3]
        yy,xx=np.where(a>=128)
        chart=charts[id]
        mesh=doc.source(warp)
        base=points(doc,zero(doc,mesh))
        xy=transform(base,chart)
        x,y=xy.T
        cx,ey=mat['eye_center']
        if id.endswith('front'):
            root=mat['fringe_fixed_to_y']
            crest=smooth((y-root)/(ey+10-root))*(1-smooth((y-ey-20)/57))*np.exp(-((x-cx)/45)**4)
            side=smooth((abs(x-cx)-22)/35)*smooth((y-root-3)/(yy.max()-root-3))
            axes=['ParamHairFront','ParamHairSide']
            dx=[mat['front_px']*crest,mat['side_px']*side]
            dy=[.07*dx[0],.09*dx[1]*np.sign(x-cx)]
            protected_y=mat['fringe_check_root_y']
        else:
            root=mat['rear_fixed_to_y']
            tip=smooth((y-root)/(yy.max()-root))
            side=smooth((abs(x-cx)-42)/83)*tip
            axes=['ParamHairBack','ParamHairSide']
            dx=[mat['rear_px']*tip,mat['rear_side_px']*side]
            dy=[.07*dx[0]*np.sign(x-cx),.05*dx[1]*np.sign(x-cx)]
            protected_y=mat['rear_check_root_y']
        forms=[]
        for v,w in itertools.product((-1,0,1),repeat=2):
            delta=np.c_[v*dx[0]+w*dx[1],v*dy[0]+w*dy[1]]
            forms.append({'parameters':dict(zip(axes,(v,w))),'template_parameters':{},
                          'positions':(base+delta@np.linalg.inv(chart[:2])).tolist()})
        keys={pid:[-1,0,1] for pid in axes}
        doc.apply({'op':'set_keyform_grid','target':warp,'keys':keys,'forms':forms,'space':'parent_local'})
        protected=np.flatnonzero(native[id][:,1]<=protected_y).tolist()
        if len(protected)<5:
            raise ValueError('Missing real root vertices '+id)
        records.append({'id':id,'direction_parent':parent,'sway_deformer':warp,'axes':keys,'root_indices':protected})
        measurement['hair'][id]={'alpha_bbox':[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())],
                                 'protected_root_y':protected_y,'sway_enabled_below_y':root,
                                 'source':layer['image'],'source_sha256':sha(layer['image'])}
    authored=out/'HairSwayAuthored.cmo3'
    if not authored.exists():
        doc.write_new(authored)
    saved=out/'HairSwaySaved.cmo3'
    saved_hierarchy(authored,plan(out/'save.json',{'operations':[]}),saved)
    actual_physics=plan(out/'hair.physics3.json',physics({'physics_scales':cal['scales']}))
    final=out/'WitchHairPhysics.cmo3'
    if not final.exists():
        subprocess.run([sys.executable,'-B',str(ROOT/'tools/cubism_physics_import.py'),str(saved),'--physics',str(actual_physics),
                        '--output',str(final),'--heap-gb','8'],check=True)
    phy_receipt=read(final.with_suffix('.physics_import.json'))
    if phy_receipt['output_sha256']!=sha(final) or phy_receipt['source_sha256']!=sha(saved):
        raise ValueError('Native physics file changed')
    sdk=out/'sdk'
    if not (sdk/'export_receipt.json').exists():
        subprocess.run([sys.executable,'-B',str(ROOT/'tools/cubism_native_export.py'),str(final),'--output-dir',str(sdk),
                        '--pixels-per-unit','1280','--heap-gb','8'],check=True)
    metadata=read(next(sdk.glob('*.model3.json')))
    if 'Physics' not in metadata['FileReferences']:
        raise ValueError('Missing native exported physics')
    materials.update(model=str(final),model_sha256=sha(final))
    plan(out/'materials_motion.json',materials)
    package={'frozen_snapshot':freeze,'source':str(source),'source_sha256':sha(source),'model':str(final),'model_sha256':sha(final),
             'hair_plan':{'measurement':measurement,'settings':mat},'hair_records':records,'measurement':measurement,
             'physics':metadata['FileReferences']['Physics'],'calibration_receipt':cfg['calibration'],'user_acceptance':False}
    plan(out/'binding.json',package)
    print(final)
    return final


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    run(parser.parse_args().spec.resolve())
