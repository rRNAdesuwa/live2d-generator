"""Compare coincident skin and collar material points across real Editor and Core poses."""
import argparse
from pathlib import Path

import numpy as np
from audit_head_neck_attachment import locate
from audit_native_face_phase import render
from cubism_doc_api import ModelDocument
from front_native_rig_stage import parents, sheet
from frozen_docs import verify_frozen_docs
from psd_workflow import read, sha, write

TORSO = 'Native_topwear'
ATTACHED = ('Native_neck', 'Native_collar_back')


def attachment(states, indices):
    home = states['neutral']
    reference = home[TORSO]
    samples = {}
    for name in ATTACHED:
        triangles, weights, hits = locate(reference, indices, home[name])
        if not hits.any():
            raise ValueError('No shared collar material points for '+name)
        samples[name] = (hits, indices[triangles[hits]], weights[hits])
    result = {}
    for label, meshes in states.items():
        errors = {}
        for name, (hits, triangles, weights) in samples.items():
            predicted = np.einsum('ni,nij->nj', weights, meshes[TORSO][triangles])
            delta = predicted - meshes[name][hits]
            errors[name] = float(np.max(np.linalg.norm(delta, axis=1)))
        result[label] = errors
    return {'common_points':{name:int(item[0].sum()) for name,item in samples.items()},
            'states':result, 'max_px':{name:max(errors[name] for errors in result.values()) for name in ATTACHED}}


def run(spec):
    cfg=read(spec)
    model=Path(cfg['model']).parent/cfg['filename']
    out=Path(cfg['out'])
    frozen=verify_frozen_docs()
    if sha(model)!=cfg['model_sha256'] or cfg['frozen_snapshot']!=frozen:
        raise ValueError('Model or frozen documents have changed')
    doc=ModelDocument(model)
    graph=parents(doc)
    bindings={name:{'parent':graph[name],'form_count':len(doc.forms(doc.source(name)))} for name in (TORSO,*ATTACHED)}
    if len({row['parent'] for row in bindings.values()})!=1 or any(row['form_count']!=1 for row in bindings.values()):
        raise ValueError('All three parts must inherit the same torso without local animation')
    editor=read(out/'editor_geometry.json')
    if editor['model_sha256']!=sha(model):
        raise ValueError('Wrong Editor model')
    meshes={key:{row['id']:np.asarray(row['positions']).reshape(-1,2) for row in pose['geometry']}
            for key,pose in editor['states'].items()}
    ix=np.fromstring(doc.field(doc.source(TORSO),'indices').text,sep=' ',dtype=int).reshape(-1,3)
    checks={'editor':attachment(meshes,ix)}
    core={}
    core_states={}
    for section in ('head','body'):
        data=read(out/section/'frames/runtime_result.json')
        if data['model_sha256']!=sha(model):
            raise ValueError('Wrong Core model')
        indices=np.asarray(data['meshInfo'][TORSO]['indices']).reshape(-1,3)
        for state in data['frames']:
            core[state['name']]={k:(np.asarray(v).reshape(-1,2)*[1,-1]+.5)*1280 for k,v in state['meshes'].items()}
            core_states[state['name']]=state['values']
    checks['core']=attachment(core,indices)
    pose_names=('neutral','roll_left','roll_right','body_roll','same','opposite')
    close=out/'combo_collar'
    close.mkdir(exist_ok=True)
    if not (close/'frames/runtime_result.json').is_file():
        drawables=[r['artmesh_id'] for r in read(model.parent/'materials.json')['layers']]
        render(model,drawables,{k:core_states[k] for k in pose_names},close,cfg['port']+8,[640,281],12.6,1280,sdk=out/'head/sdk')
    sheet([(label,close/'frames'/(name+'.png')) for label,name in zip(
        ['Neutral','Head roll L','Head roll R','Body lean','Head + body same','Head + body opposite'],pose_names)],
          out/'collar_combined.png',size=320)
    result={'frozen_snapshot':frozen,'model':str(model),'model_sha256':sha(model),'bindings':bindings,
            'method':'Interpolate actual upper-garment motion at each neutral neck and rear-rim vertex inside the garment mesh. Compare the same material position in each pose.',
            'checks':checks,'frame':{'path':str(out/'collar_combined.png'),'sha256':sha(out/'collar_combined.png')}}
    write(out/'collar_attachment.json',result)
    print({engine:r['max_px'] for engine,r in checks.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    run(parser.parse_args().spec.resolve())
