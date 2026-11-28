"""Bind continuous blink, gaze and brows on the reviewed native head."""
import argparse
import itertools
from pathlib import Path

import numpy as np
from PIL import Image
from audit_native_face_phase import capture_editor, render
from bind_fresh_native_controls import bind_eyes_and_brows
from cubism_doc_api import ModelDocument
from front_native_rig_stage import plan, sheet
from frozen_docs import verify_frozen_docs
from psd_workflow import read, sha
from redo_front_back_hair import saved_hierarchy


def run(spec):
    cfg=read(spec)
    source=Path(cfg['source'])
    out=Path(cfg['out'])
    if cfg['frozen_snapshot']!=verify_frozen_docs() or sha(source)!=cfg['source_sha256']:
        raise ValueError('Changed controls source')
    previous=read(cfg['review'])
    if previous['status']!='passed' or previous['model_sha256']!=sha(source):
        raise ValueError('Source physics review missing')
    out.mkdir(exist_ok=True)
    materials=read(source.parent/'materials_motion.json')
    rows={r['artmesh_id']:r for r in materials['layers']}
    measurement={'eyes':read(cfg['eyelids'])['eyes'],'face_categories':read(cfg['classification'])['parts'],'brows':{}}
    for side in ('LEFT','RIGHT'):
        row=rows['Native_brow_'+side]
        alpha=np.asarray(Image.open(row['image']).convert('RGBA'))[:,:,3]
        threshold=max(8,round(alpha.max().item()*.28))
        y,x=np.where(alpha>=threshold)
        weights=alpha[y,x].astype(float)
        measurement['brows'][side]={'source':row['image'],'sha256':sha(row['image']),'max_alpha':int(alpha.max()),
              'threshold':threshold,'bbox':[int(x.min()),int(y.min()),int(x.max()),int(y.max())],
              'center':[float(np.average(x+.5,weights=weights)),float(np.average(y+.5,weights=weights))]}
    d=ModelDocument(source)
    s=cfg['settings']
    records,changed=bind_eyes_and_brows(d,rows,measurement,s,s['smile_lift'],s['smile_curve'],s['smile_aperture'])
    raw=out/'EyesAuthored.cmo3'
    if not raw.exists():
        d.write_new(raw)
    final=out/'WitchEyeControls.cmo3'
    saved_hierarchy(raw,plan(out/'save.json',{'operations':[]}),final)
    materials.update(model=str(final),model_sha256=sha(final))
    plan(out/'materials_motion.json',materials)
    plan(out/'eye_binding.json',{'frozen_snapshot':cfg['frozen_snapshot'],'source':str(source),'source_sha256':sha(source),
         'model':str(final),'model_sha256':sha(final),'measurement':measurement,'records':records,'changed':changed})
    return final


def audit(spec):
    cfg=read(spec)
    out=Path(cfg['out'])
    evidence=out/'eye_review'
    evidence.mkdir(exist_ok=True)
    b=read(out/'eye_binding.json')
    model=Path(b['model'])
    if b['frozen_snapshot']!=verify_frozen_docs() or sha(model)!=b['model_sha256']:
        raise ValueError('Stale eye model')
    ids=[r['artmesh_id'] for r in read(out/'materials_motion.json')['layers']]
    states={}
    for smile,opening in itertools.product((0,1),(0,.06,.333333,.666667,1)):
        states[f'eye_{smile}_{round(opening*100)}']={'ParamEyeLOpen':opening,'ParamEyeROpen':opening,
                                                      'ParamEyeLSmile':smile,'ParamEyeRSmile':smile}
    states['neutral']={}
    for side in ('L','R'):
        states['wink_'+side]={'ParamEye'+side+'Open':0}
        for axis in ('X','Y','Angle','Form'):
            for k in (-1,1):
                states[f'brow_{side}_{axis}_{k+1}']={'ParamBrow'+side+axis:k}
    for x,y in itertools.product((-1,1),repeat=2):
        states[f'gaze_{x+1}_{y+1}']={'ParamEyeBallX':x,'ParamEyeBallY':y}
        states[f'combined_{x+1}_{y+1}']={'ParamEyeBallX':x,'ParamEyeBallY':y,'ParamAngleX':30*x,'ParamAngleY':20*y,
               'ParamAngleZ':12*x,'ParamEyeLOpen':0 if x<0 else 1,'ParamEyeROpen':1 if x<0 else 0,'ParamEyeLSmile':1,'ParamEyeRSmile':1}
    editor=evidence/'editor.json'
    if not editor.exists():
        capture_editor(model,ids,states,editor,('neutral','eye_0_0','combined_2_0'))
    if not (evidence/'frames/runtime_result.json').exists():
        render(model,ids,states,evidence,48104,[638,243],15.5,1280,geometry=tuple(i for i in ids if any(
            s in i for s in ('eye_white','iris','lash','brow','hair_front','neck'))))
    for plate,labels in {'eyelids':[f'eye_{s}_{o}' for s in (0,1) for o in (100,67,33,6,0)],
                         'gaze_and_wink':['wink_L','neutral','wink_R','gaze_0_0','gaze_0_2','gaze_2_2','combined_0_0','combined_2_0','combined_2_2'],
                         'brows':['brow_L_Y_0','neutral','brow_R_Y_2','brow_L_Angle_0','brow_L_Form_2','brow_R_Angle_2']}.items():
        cols=5 if plate=='eyelids' else 3
        sheet([(k,evidence/'frames'/(k+'.png')) for k in labels],evidence/(plate+'.png'),size=260,columns=cols)
    runtime=read(evidence/'frames/runtime_result.json')
    closure={}
    for frame in runtime['frames']:
        for side,short in [('LEFT','L'),('RIGHT','R')]:
            if frame['values'].get('ParamEye'+short+'Open')==0:
                closure[frame['name']+'_'+side]={id:frame['drawables'][id]['opacity'] for id in ('Native_eye_white_'+side,'Native_iris_'+side,'Native_lash_'+side)}
    if any(any(v!=0 for k,v in item.items() if 'lash' not in k) or not any('lash' in k and v>.9 for k,v in item.items()) for item in closure.values()):
        raise ValueError('Closed white or iris remains visible or lash line disappears')
    plan(evidence/'audit.json',{'frozen_snapshot':b['frozen_snapshot'],'model':str(model),'model_sha256':sha(model),
             'frames':[{'file':str(evidence/f),'sha256':sha(evidence/f)} for f in ('eyelids.png','gaze_and_wink.png','brows.png')],
             'states':len(states),'closed_opacity':closure,'actual_core_result':str(evidence/'frames/runtime_result.json'),'editor':str(editor)})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    parser.add_argument('--audit',action='store_true')
    args=parser.parse_args()
    (audit if args.audit else run)(args.spec.resolve())
