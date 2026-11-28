"""Register the first lip opening to the actual resting line and the spiral to the iris."""
import argparse
import itertools
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from bind_fresh_native_head_body import affine, points, transform, zero
from cubism_doc_api import ModelDocument
from front_native_rig_stage import plan
from frozen_docs import verify_frozen_docs
from psd_workflow import ROOT, read, sha, write
from redo_front_back_hair import saved_hierarchy


def run(spec):
    cfg=read(spec);source=Path(cfg['source']);out=Path(cfg['output'])
    if sha(source)!=cfg['source_sha256'] or cfg['frozen_snapshot']!=verify_frozen_docs():
        raise ValueError('Changed expression input')
    out.mkdir(exist_ok=True)
    prior=read(source.parent/'binding.json');m=prior['expression_measurement']
    mouth=m['mouth'];native_source=Path(mouth['source'])
    if sha(native_source)!=mouth['source_sha256']:
        raise ValueError('Mouth line changed')
    d=ModelDocument(source)
    before=ModelDocument(Path(m['model']))
    mouth_mesh=before.source('Native_mouth')
    mouth_map,_=affine(points(before,mouth_mesh),points(before,zero(before,mouth_mesh)),1e-5)
    parts=read(source.parent/'asset_selection.json')
    sel=parts['selections']['mouth']
    anchors=sel.get('anchors') or read(ROOT/'assets/library/mouths/art_v1/manifest.json')
    if 'sets' in anchors:
        anchors=next(a for a in anchors['sets'] if a['kind']==prior['settings']['mouth_kind'] and a['yaw']==a['pitch']==0)['states']['wide']['anchors']
    libwidth=anchors['corner_image_right'][0]-anchors['corner_image_left'][0]
    libheight=anchors['lower_mid_checkpoint'][1]-anchors['upper_mid'][1]
    alpha=np.asarray(Image.open(native_source).convert('RGBA'))[:,:,3]
    yy,xx=np.where(alpha>=8)
    raw_x=np.unique(xx)
    line=gaussian_filter1d(np.asarray([np.average(yy[xx==x]+.5,weights=alpha[yy[xx==x],x]) for x in raw_x]),.7)
    cx,cy=mouth['center'];width=mouth['support_width_px'];full,high=mouth['designed_full_aperture_px']
    key_rows=cfg['handoff']
    opens=[p['open'] for p in key_rows]
    if opens!=sorted(set(opens)) or opens[0]!=0 or opens[-1]!=1:
        raise ValueError('Invalid new aperture keys')
    for entry in parts['entries']:
        if entry['kind']!='mouth':
            continue
        ident=entry['id'];obj=d.source(ident);native=points(d,obj)
        low=d.select_forms(obj,{'ParamMouthOpenY':0,'ParamMouthForm':0})[0]
        above=d.select_forms(obj,{'ParamMouthOpenY':1,'ParamMouthForm':0})[0]
        order=lambda f:int(next(n.text for n in f.iter() if n.get('xs.n')=='drawOrder'))
        behind,visible=order(low),order(above);cells=[]
        for frame,form in itertools.product(key_rows,(-1,0,1)):
            opening=frame['open']
            target_width=width*frame['width_closed']+full*frame['width_full']
            target_height=frame['height_fixed']+high*frame['height_full']
            nx=(native[:,0]-256)/libwidth
            x=cx+nx*target_width*(1+.12*form)
            shape=1-np.minimum(1.,abs(nx*2))**2
            y=cy+(native[:,1]-214+18*form*shape)*target_height/libheight
            blend=frame['line_registration']
            y+=blend*np.clip(np.interp(x,raw_x+.5,line)-cy,-1.15,1.15)
            y-=blend*form*.85*np.minimum(1.,abs(x-cx)/(width*.5))**1.7
            cells.append({'parameters':{'ParamMouthOpenY':opening,'ParamMouthForm':form},
                          'template_parameters':{'ParamMouthOpenY':0,'ParamMouthForm':form},
                          'positions':transform(np.c_[x,y],mouth_map).tolist(),'opacity':frame['library_opacity'],
                          'draw_order':visible if frame['above_skin'] else behind})
        d.apply({'op':'set_keyform_grid','target':ident,'space':'parent_local',
                 'keys':{'ParamMouthOpenY':opens,'ParamMouthForm':[-1,0,1]},'forms':cells})
    original=d.source('Native_mouth');cells=[]
    for frame,form in itertools.product(key_rows,(-1,0,1)):
        template={'ParamMouthOpenY':0,'ParamMouthForm':form}
        cells.append({'parameters':{'ParamMouthOpenY':frame['open'],'ParamMouthForm':form},'template_parameters':template,
                      'positions':points(d,d.select_forms(original,template)[0]).tolist(),'opacity':frame['original_opacity']})
    d.apply({'op':'set_keyform_grid','target':'Native_mouth','space':'parent_local',
             'keys':{'ParamMouthOpenY':opens,'ParamMouthForm':[-1,0,1]},'forms':cells})
    spirals={}
    for side,short in (('LEFT','L'),('RIGHT','R')):
        iris='Native_iris_'+side;ref=before.source(iris)
        matrix,_=affine(points(before,ref),points(before,before.select_forms(ref,{'ParamEye'+short+'Open':1})[0]),1e-5)
        data=m['pupils'][side]
        old=np.array(data['dark_component']['center']);new=np.array(data['alpha_center'])+.5
        obj=d.source('Generic_spiral_'+side)
        for k,f in d.forms(obj):
            local=points(d,f)
            screen=(local-matrix[2])@np.linalg.inv(matrix[:2])
            mapped=(screen-old)*cfg['spiral_radius_factor']+new
            d.apply({'op':'set_form_positions','target':'Generic_spiral_'+side,'space':'parent_local','parameters':k,
                     'positions':transform(mapped,matrix).tolist()})
        spirals[side]={'old_dark_core':old.tolist(),'registered_iris_center':new.tolist()}
    authored=out/'ExpressionHandoffAuthored.cmo3'
    if not authored.exists():
        d.write_new(authored)
    final=out/'WitchExpressions.cmo3'
    saved_hierarchy(authored,plan(out/'save.json',{'operations':[]}),final)
    sdk=out/'sdk'
    if not (sdk/'export_receipt.json').exists():
        subprocess.run([sys.executable,'-B',str(ROOT/'tools/cubism_native_export.py'),str(final),'--output-dir',str(sdk),
                        '--pixels-per-unit','1280','--heap-gb','8'],check=True)
    md=next(sdk.glob('*.model3.json'));metadata=read(md)
    oldmeta=read(next((source.parent/'sdk').glob('*.model3.json')))
    if not (sdk/'native_model3.source.json').exists():
        plan(sdk/'native_model3.source.json',metadata)
    for exp in oldmeta['FileReferences']['Expressions']:
        src=source.parent/'sdk'/exp['File'];dst=sdk/exp['File'];dst.parent.mkdir(exist_ok=True)
        if not dst.exists():
            shutil.copy2(src,dst)
        if sha(src)!=sha(dst):
            raise ValueError('Changed expression file')
    metadata['FileReferences']['Expressions']=oldmeta['FileReferences']['Expressions'];metadata['Groups']=oldmeta['Groups']
    write(md,metadata)
    materials=read(source.parent/'materials_motion.json');materials.update(model=str(final),model_sha256=sha(final))
    plan(out/'materials_motion.json',materials)
    plan(out/'binding.json',{**prior,'model':str(final),'model_sha256':sha(final),'source':str(source),'source_sha256':sha(source),
         'handoff_shape':key_rows,'measured_spiral_placement':spirals,'asset_selection':str(source.parent/'asset_selection.json'),
         'handoff_probe_values':[0,.02,.027,.03,.032,.035,.04,.049,.0495,.05,.065,.08,.1,.12,.18,.2,.5,.75,1]})
    return final


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('spec',type=Path)
    run(p.parse_args().spec.resolve())
