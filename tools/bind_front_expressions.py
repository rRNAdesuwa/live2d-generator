"""Measure this face at native opacity, register indexed expressions and verify the import."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label

from bind_fresh_native_expressions import bind, prepare
from cubism_doc_api import ModelDocument
from cubism_verify_source_layers import image_mapping
from front_native_rig_stage import parents, plan
from frozen_docs import verify_frozen_docs
from psd_workflow import read, sha


def eye_measurement(row):
    x,y,w,h=row['mesh_rect']
    crop=np.asarray(Image.open(row['image']).convert('RGBA'))[y:y+h,x:x+w]
    ya,xa=np.where(crop[:,:,3]>=128)
    low=np.array([xa.min(),ya.min()]); high=np.array([xa.max(),ya.max()])
    extent=high-low
    center=(high+low)/2
    yy,xx=np.mgrid[:h,:w]
    interior=(((xx-center[0])/(extent[0]*.32))**2+((yy-center[1])/(extent[1]*.32))**2<1)&(crop[:,:,3]>=128)
    light=crop[:,:,:3]@np.array([.2126,.7152,.0722])
    threshold=np.quantile(light[interior],.2)
    labels,count=label(interior&(light<=threshold))
    candidates=[]
    for n in range(1,count+1):
        py,px=np.where(labels==n)
        candidates.append({'area':len(px),'center':[float(px.mean()+x),float(py.mean()+y)],
                           'bbox':[int(px.min()+x),int(py.min()+y),int(px.max()+x),int(py.max()+y)]})
    core=max(candidates,key=lambda c:c['area'])
    low+= [x,y]; high+=[x,y]
    c=np.asarray(core['center'])
    b=np.asarray(core['bbox'])
    radius=np.minimum((b[2:]-b[:2]+1)*.95,np.minimum(c-low,high-c)*.85)
    if min(radius)<=1:
        raise ValueError('Measured pupil has no usable surrounding iris')
    return {'source':row['image'],'source_sha256':sha(row['image']),'alpha_bbox':[*(low.tolist()),*(high.tolist())],
            'alpha_center':[float(xa.mean()+x),float(ya.mean()+y)],'dark_component':core,'threshold':float(threshold),
            'fixed_ring_radius':radius.tolist(),'core_fraction':.65}


def run(spec):
    cfg=read(spec)
    source=Path(cfg['source'])
    if cfg['frozen_snapshot']!=verify_frozen_docs() or sha(source)!=cfg['source_sha256']:
        raise ValueError('Frozen context or source changed')
    prev=read(cfg['review'])
    if prev['status']!='passed' or prev['model_sha256']!=sha(source):
        raise ValueError('Expected the reviewed eyes and their source')
    materials=source.parent/'materials_motion.json'
    rows={r['artmesh_id']:r for r in read(materials)['layers']}
    pupils={side:eye_measurement(rows['Native_iris_'+side]) for side in ('LEFT','RIGHT')}
    mouth=rows['Native_mouth']
    alpha=np.asarray(Image.open(mouth['image']).convert('RGBA'))[:,:,3]
    threshold=max(8,round(int(alpha.max())*.28))
    y,x=np.where(alpha>=threshold)
    center=[float(np.average(x+.5,weights=alpha[y,x])),float(np.average(y+.5,weights=alpha[y,x]))]
    width=float(x.max()-x.min()+1)
    eye_distance=np.linalg.norm(np.array(pupils['LEFT']['alpha_center'])-pupils['RIGHT']['alpha_center'])
    full=eye_distance*cfg['mouth_width_fraction_of_eye_distance']
    high=full*cfg['settings']['mouth_height_width_ratio']
    measured={'model':str(source),'model_sha256':sha(source),'materials':str(materials),
              'materials_sha256':sha(materials),'face_categories':read(cfg['classification'])['parts'],'pupils':pupils,
              'mouth':{'source':mouth['image'],'source_sha256':sha(mouth['image']),'threshold':threshold,'max_alpha':int(alpha.max()),
                  'center':center,'alpha_bbox':[int(x.min()),int(y.min()),int(x.max()),int(y.max())],
                  'native_to_body':mouth['native_to_body'],'support_width_px':width,'eye_spacing_px':float(eye_distance),
                  'designed_full_aperture_px':[float(full),float(high)]},'frozen_snapshot':cfg['frozen_snapshot']}
    openings=[0,.049,.05,.08,.2,.5,1]
    widths=[1,width*.92,width*.92,width*1.12,.55*full,.79*full,full]
    heights=[.30,.38,.38,.95,.27*high,.58*high,high]
    opacity=[1,.26,.26,.55,.93,1,1]
    measured['mouth']['apertures']=[{'open':o,'width':float(w),'height':float(h),'opacity':v}
                                    for o,w,h,v in zip(openings,widths,heights,opacity)]
    out=Path(cfg['output'])
    value={'output':str(out),'frozen_snapshot':cfg['frozen_snapshot'],
        'measurement':measured,'settings':cfg['settings'],'body_binding':cfg['body_binding'],'preserve_existing_native_hierarchy':True}
    # Stage record bound to the exact source model: a later revision must not be rejected by, or
    # overwrite, the record of an earlier model.
    legacy=spec.parent/'front_expression_inputs_v7.json'
    target_name=legacy if (not legacy.exists() or read(legacy)==value) else spec.parent/f'front_expression_inputs_{sha(source)[:8]}_v7.json'
    job=plan(target_name,value)
    if not (out/'import/ExpressionsImported.cmo3').is_file():
        prepare(job)
    if not (out/'binding.json').is_file():
        bind(job)
    check=read(out/'binding.json')
    final=Path(check['model'])
    if sha(final)!=check['model_sha256']:
        raise ValueError('Wrong expression output')
    old=ModelDocument(source);new=ModelDocument(final)
    prior=parents(old);current=parents(new)
    if any(current[k]!=v for k,v in prior.items()):
        raise ValueError('Expression import changed the approved body or face hierarchy')
    a=image_mapping(old);b=image_mapping(new)
    for k in a:
        av,bv=a[k],b[k]
        if (av['placement']!=bv['placement'] or av['optional_placement']!=bv['optional_placement']
                or av['image'].size!=bv['image'].size or av['image'].tobytes()!=bv['image'].tobytes()):
            raise ValueError('Original source artwork or registration changed '+k)
    plan(out/'source_preservation.json',{'source_sha256':sha(source),'model_sha256':sha(final),'original_assets_same_rgba':len(a),
                                      'original_parents_unchanged':len(prior),'library_artmeshes':sorted(set(b)-set(a))})
    print(final,flush=True)
    return final


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('spec',type=Path)
    run(p.parse_args().spec.resolve())
