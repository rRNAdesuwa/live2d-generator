"""Capture real hair/head, torso and neck poses and check material-point agreement."""
import argparse
import itertools
from pathlib import Path

import numpy as np
from PIL import Image
from audit_native_face_phase import capture_editor, render
from bind_front_hair_follow import anchor, at
from bind_fresh_native_head_body import affine, transform
from cubism_doc_api import ModelDocument
from front_native_rig_stage import sheet
from frozen_docs import verify_frozen_docs
from psd_workflow import read, sha, write


def audit(spec_path):
    cfg=read(spec_path);folder=Path(cfg['model']).parent
    model=folder/cfg['filename'];out=Path(cfg['out']);out.mkdir(exist_ok=True)
    if sha(model)!=cfg['model_sha256'] or cfg['frozen_snapshot']!=verify_frozen_docs():
        raise ValueError('Changed hair model or frozen specification')
    model_doc=ModelDocument(model)
    ids=[row['artmesh_id'] for row in read(folder/'materials.json')['layers']]
    view={}
    for y,x in itertools.product((-30,-15,0,15,30),repeat=2):
        def label(a):return ('m' if a<0 else 'p')+str(abs(a))
        name='neutral' if x==0 and y==0 else 'x'+label(x)+'_y'+label(y)
        view[name]={'ParamAngleX':x,'ParamAngleY':y}
    combos={'only_body_left':{'ParamBodyAngleX':-10},'only_body_right':{'ParamBodyAngleX':10},
            'only_body_up':{'ParamBodyAngleY':10},'only_body_down':{'ParamBodyAngleY':-10},
            'roll_left':{'ParamAngleZ':-30},'roll_right':{'ParamAngleZ':30},
            'breath_in':{'ParamBreath':1},'body_roll':{'ParamBodyAngleZ':10},
            'same':{'ParamAngleX':30,'ParamAngleY':30,'ParamAngleZ':30,'ParamBodyAngleX':10,'ParamBodyAngleY':10,'ParamBodyAngleZ':10,'ParamBreath':1},
            'opposite':{'ParamAngleX':-30,'ParamAngleY':30,'ParamAngleZ':-30,'ParamBodyAngleX':10,'ParamBodyAngleY':-10,'ParamBodyAngleZ':10,'ParamBreath':1}}
    states={**view,**combos};geo=out/'editor_geometry.json'
    if not geo.exists():capture_editor(model,ids,states,geo,('neutral','xp30_yp30','opposite'))
    if read(geo)['model_sha256']!=sha(model):raise ValueError('Wrong editor model')
    tracks=['Native_topwear','Native_neck','Native_collar_back','Native_face','Native_hair_front','Native_hair_back',
            'Native_headwear','Native_hat_lining','Native_hair_clip','Native_iris_RIGHT','Native_iris_LEFT','Native_footwear_LEFT','Native_footwear_RIGHT']
    for i,(region,center,scale,poses) in enumerate([('head',[640,353],3.55,view),('face',[640,247],10.5,view),
                                                   ('body',[640,640],1.94,{'neutral':{},**combos})]):
        d=out/region;d.mkdir(exist_ok=True);frames=d/'frames'
        if not (frames/'runtime_result.json').exists():render(model,ids,poses,d,cfg['port']+i*2,center,scale,1280,
                   sdk=out/'head/sdk' if i else None,geometry=tracks)
    states_geom=read(geo)['states']
    meshes={k:{r['id']:np.array(r['positions']).reshape(-1,2) for r in v['geometry']} for k,v in states_geom.items()}
    home=meshes['neutral'];j=read(cfg['hair_binding']);pt=j['hair_root_landmark']
    root=anchor(model_doc,'Native_hair_front',pt);skin=anchor(model_doc,'Native_face',pt)
    fraction=cfg['fringe_eye_follow_fraction']
    errors=[];by_state={}
    for k,obs in meshes.items():
        torso=home['Native_topwear'];upper=torso[:,1]<400
        design=np.c_[torso[upper],np.ones(upper.sum())]
        common=np.linalg.lstsq(design,obs['Native_topwear'][upper],rcond=None)[0]
        err={a:float(np.max(np.linalg.norm(transform(home[a],common)-obs[a],axis=1)))
             for a in ('Native_neck','Native_collar_back')}
        hair_delta=at(obs['Native_hair_front'],root)-at(home['Native_hair_front'],root)
        eye=(obs['Native_iris_LEFT'].mean(0)+obs['Native_iris_RIGHT'].mean(0)
             -home['Native_iris_LEFT'].mean(0)-home['Native_iris_RIGHT'].mean(0))/2
        wanted=(1-fraction)*(at(obs['Native_face'],skin)-at(home['Native_face'],skin))+fraction*eye
        root_error=float(np.linalg.norm(hair_delta-wanted))
        if k in view:errors.append(root_error)
        boots=max(float(np.max(np.linalg.norm(obs[a]-home[a],axis=1))) for a in ('Native_footwear_LEFT','Native_footwear_RIGHT'))
        by_state[k]={'neck_and_rear_relative_to_torso_canvas_px':err,'fringe_root_position_error_px':root_error,
                     'fringe_root_delta':hair_delta.tolist(),'foot_mesh_max_displacement_px':boots}
    selects=['xm30_yp30','xp0_yp30','xp30_yp30','xm30_yp0','neutral','xp30_yp0','xm30_ym30','xp0_ym30','xp30_ym30']
    caption=['Left + up','Up','Right + up','Left','Neutral','Right','Left + down','Down','Right + down']
    for case in ('head','face'):
        sheet([(label,out/case/'frames'/(k+'.png')) for k,label in zip(selects,caption)],out/(case+'_angles.png'),size=300)
    sheet([(k,out/'body/frames'/(k+'.png')) for k in ('neutral','only_body_left','only_body_right','roll_left','opposite','same')],
          out/'combined_body.png',size=280)
    sheet([(label,out/'face/frames'/(k+'.png')) for k,label in zip(selects,caption)],out/'imagegen_input.png',size=320)
    order=['neutral','xm15_yp0','xm30_yp0','xm30_yp15','xm15_yp30','xp0_yp30','xp15_yp30','xp30_yp15','xp30_yp0','xp30_ym15','xp15_ym30','xp0_ym30','xm15_ym15','neutral']
    sequence=[]
    for name in order:
        img=Image.open(out/'head/frames'/(name+'.png')).convert('RGBA')
        bg=Image.new('RGBA',img.size,'#e8eaf0');bg.alpha_composite(img)
        sequence.append(bg.convert('RGB').resize((600,600),Image.Resampling.LANCZOS))
    sequence[0].save(out/'hair_head_playback.gif',save_all=True,append_images=sequence[1:],duration=145,loop=0,disposal=2,optimize=True)
    summary={'frozen_snapshot':verify_frozen_docs(),'stage':'hair_body','model':str(model),'model_sha256':sha(model),
        'status':'awaiting_visual_review','frames':[{'file':str(out/n),'sha256':sha(out/n)} for n in ('head_angles.png','face_angles.png','combined_body.png','hair_head_playback.gif')],
        'editor':str(geo),'editor_sha256':sha(geo),'states':by_state,'head_xy_max_fringe_root_error_px':max(errors),
        'max_neck_relative_to_torso_px':max(r['neck_and_rear_relative_to_torso_canvas_px']['Native_neck'] for r in by_state.values()),
        'max_collar_back_relative_to_torso_px':max(r['neck_and_rear_relative_to_torso_canvas_px']['Native_collar_back'] for r in by_state.values())}
    write(out/'audit.json',summary)
    print({k:v for k,v in summary.items() if 'max_' in k},flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    audit(parser.parse_args().spec.resolve())
