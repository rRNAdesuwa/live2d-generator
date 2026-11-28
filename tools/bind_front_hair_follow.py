"""Use the preserved face keys to register native hair rotation and body-fixed neck motion."""
import argparse
import itertools
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from bind_fresh_native_head_body import affine, points, transform, warp_affine, zero
from cubism_attachment import anchor, at
from capture_neck_roll_editor import open_model
from cubism_doc_api import ModelDocument
from front_native_rig_stage import body, parents, plan
from frozen_docs import verify_frozen_docs
from prepare_head_neck_depth_candidate import api
from psd_workflow import ROOT, read, sha, write


def evaluated(ids, parameters):
    requested=api({'op':'extension','action':'parameters','reset':True,'values':parameters,'render_now':True})['values']
    for _ in range(35):
        result=api({'op':'extension','action':'native_body','phase':'inspect','mesh_ids':ids,'evaluated_values':True})
        if all(abs(value-result['evaluated_values'][key])<1e-5 for key,value in requested.items()):
            return {r['id']:np.array(r['positions']).reshape(-1,2) for r in result['mesh_geometry']}
        time.sleep(.05)
    raise RuntimeError('Cubism did not evaluate the requested geometry')


def write_positions(doc,ident,keys,coords):
    doc.apply({'op':'set_form_positions','target':ident,'parameters':keys,'space':'parent_local','positions':coords.tolist()})


def run(spec_path):
    cfg=read(spec_path);frozen=verify_frozen_docs()
    source=Path(cfg['source']);folder=source.parent;config=spec_path.parent
    # The source model may be a later stage's output folder, while this character's body deformer
    # receipt and material registry live in the import folder. Reads use the recorded registry
    # folder; outputs still stay next to the source model.
    read_folder=Path(cfg['materials_folder']) if cfg.get('materials_folder') else folder
    accepted=read(cfg['collar_review'])
    if (cfg['frozen_snapshot']!=frozen or sha(source)!=cfg['source_sha256'] or not config.is_relative_to(source.parent.parent/'config')
            or accepted['status']!='passed'):
        raise ValueError('Expected this accepted body-fixed collar and the current approved face')
    if accepted['model_sha256']!=sha(source):
        # The source may be the accepted face model extended by a later stage (for this project the
        # measured neck jaw follow). Every step of that lineage must verify by hash, must start at
        # the accepted model and must end at this exact source; nothing is taken on trust.
        lineage=cfg.get('source_lineage') or []
        if not lineage:
            raise ValueError('Source is not the accepted face model and no lineage was recorded')
        for step in lineage:
            if sha(step['source'])!=step['source_sha256']:
                raise ValueError('Lineage source changed: '+str(step.get('stage')))
            if sha(step['model'])!=step['model_sha256']:
                raise ValueError('Lineage output changed: '+str(step.get('stage')))
        if lineage[0]['source_sha256']!=accepted['model_sha256']:
            raise ValueError('Lineage does not start at the accepted face model')
        if lineage[-1]['model_sha256']!=sha(source):
            raise ValueError('Lineage does not end at this source')
    joint=read(cfg['joint'])
    if sha(cfg['joint'])!=cfg['joint_sha256']:raise ValueError('Changed joint measurement')
    d=ModelDocument(source);graph=parents(d);bg=read(read_folder/'native_body_deformer_receipt.json')['category_deformers']
    torso_frame_parts=[k for k in ('Native_topwear','Native_topwear_rear','Native_collar_back') if k in graph]
    if not torso_frame_parts or any(graph[k]!=bg['BREATH'] for k in torso_frame_parts):
        raise ValueError('Clothing must share the torso frame')
    # RIGGING 3: the neck skin belongs to the torso frame, but it may hang from its own neck warp
    # (the measured jaw follow) as long as that warp's frame root is the torso deformer.
    if 'Native_neck' in graph:
        cursor, seen = 'Native_neck', set()
        while cursor in graph and cursor != bg['BREATH'] and cursor not in seen:
            seen.add(cursor); cursor = graph[cursor]
        if cursor != bg['BREATH']:
            raise ValueError('Neck skin must hang from the torso frame')
    geom=read(cfg['neutral_geometry'])['states']['neutral']['geometry']
    native={r['id']:np.array(r['positions']).reshape(-1,2) for r in geom}
    head='NativeHeadXY';hair='NativeHatHairXY';front='Native_hair_front'
    local=points(d,zero(d,d.source(front)))
    local=transform(transform(local,warp_affine(d,d.source(hair))),warp_affine(d,d.source(head)))
    to_canvas,fit=affine(local,native[front],.12)
    roll=bg['FACE_ROT'];rf=zero(d,d.source(roll))
    if abs(float(rf.get('angle')))>1e-3 or abs(float(rf.get('scale'))-1)>1e-3:
        raise ValueError('Unexpected rest roll transform')
    origin=np.array([float(rf.get('originX')),float(rf.get('originY'))])
    shift=(np.array(joint['joint_common_body_pixels'])-to_canvas[2])@np.linalg.inv(to_canvas[:2])
    origin+=shift
    headrest=zero(d,d.source(head));write_positions(d,head,{},points(d,headrest)-shift)
    rf.set('originX',str(origin[0]));rf.set('originY',str(origin[1]))
    params=['ParamAngleX','ParamAngleY']
    bx=['ParamBodyAngleX','ParamBodyAngleY']
    measured_face_width=cfg['face_width']
    yaw,pitch=cfg['hair_angle_deg'];body_angles=cfg['independent_body_deg'];follow=cfg['following_body_deg']
    if not 0<yaw<=30 or not 0<pitch<=20 or any(a+b>bound for a,b,bound in zip(body_angles,follow,(3,2))):
        raise ValueError('Angles outside this motion budget')
    objects=[{'id':hair,'parameters':params,'pivot':cfg['hair_pivot'],'angle_limits':[yaw,pitch],'z_offset':.20*measured_face_width,'perspective':0},
             {'id':'NativeBodyXY','parameters':bx,'pivot':cfg['body_pivot'],'angle_limits':body_angles,'z_offset':cfg['body_depth'],'perspective':0},
             {'id':'NativeBodyFollowXY','parameters':params,'pivot':cfg['body_pivot'],'angle_limits':follow,'z_offset':cfg['body_depth'],'perspective':0}]
    for row in objects:
        ident=row['id'];px,py=row['parameters'];v=10 if ident=='NativeBodyXY' else 30
        keys=[-v,0,v]
        rest=points(d,zero(d,d.source(ident))).tolist()
        d.apply({'op':'set_keyform_grid','target':ident,'space':'parent_local','keys':{px:keys,py:keys},
                 'forms':[{'parameters':{px:x,py:y},'template_parameters':{},'positions':rest} for x,y in itertools.product(keys,repeat=2)]})
    prepared=folder/'HairBodyRotationKeys.cmo3'
    if not prepared.exists():d.write_new(prepared)
    rotated=body(config,prepared,'rotate3d','native_3d_receipt.json',objects=objects,output_name='HairBodyProjected.cmo3')
    d=ModelDocument(rotated)
    full,lock=cfg['body_full_to_locked_y']
    for ident in ('NativeBodyXY','NativeBodyFollowXY'):
        target=d.source(ident);rest=points(d,zero(d,target));world=rest if ident=='NativeBodyXY' else rest*1280
        t=np.clip((world[:,1]-full)/(lock-full),0,1);weight=1-t*t*(3-2*t)
        for keys,form in d.forms(target):
            write_positions(d,ident,keys,rest+(points(d,form)-rest)*weight[:,None])
    roll_degrees=cfg['head_roll_deg']
    if not 0<roll_degrees<=20:raise ValueError('Excessive head roll')
    d.apply({'op':'set_keyform_grid','target':roll,'space':'parent_local','keys':{'ParamAngleZ':[-30,0,30]},
             'forms':[{'parameters':{'ParamAngleZ':v},'template_parameters':{},'values':{'angle':v*roll_degrees/30,
                      'scale':1,'originX':origin[0],'originY':origin[1],'isReflectX':False,'isReflectY':False}} for v in (-30,0,30)]})
    sway='NativeBodySwayZ';target=d.source(sway);rest=points(d,zero(d,target));world=rest*1280
    t=np.clip((world[:,1]-full)/(lock-full),0,1);weight=1-t*t*(3-2*t);pivot=np.array(cfg['body_pivot'])
    sk={'ParamBodyAngleZ':[-10,0,10],'ParamBreath':[0,.5,1]};forms=[]
    for z,breath in itertools.product(*sk.values()):
        angle=math.radians(z*cfg['body_roll_deg']/10)
        rotation=np.array([[math.cos(angle),math.sin(angle)],[-math.sin(angle),math.cos(angle)]])
        delta=((world-pivot)@rotation+pivot-world)*weight[:,None]
        delta[:,1]-=cfg['breath_lift']*breath*weight
        forms.append({'parameters':{'ParamBodyAngleZ':z,'ParamBreath':breath},'template_parameters':{},
                      'positions':(rest+delta/1280).tolist()})
    d.apply({'op':'set_keyform_grid','target':sway,'space':'parent_local','keys':sk,'forms':forms})
    damped=folder/'FeetAnchoredProjection.cmo3'
    if not damped.exists():d.write_new(damped)
    open_model(damped)
    d=ModelDocument(damped)
    iris_l,iris_r='Native_iris_LEFT','Native_iris_RIGHT'
    ids=[iris_l,iris_r,'Native_face',front]
    rest_world=evaluated(ids,{})
    point=joint['forehead_hair_attachment_body_pixels']
    fore_anchor=anchor(d,front,point);skin_anchor=anchor(d,'Native_face',point)
    hairframe=affine(points(d,zero(d,d.source(front))),rest_world[front],.15)[0]
    neutral_hair=at(rest_world[front],fore_anchor)
    neutral_forehead=at(rest_world['Native_face'],skin_anchor)
    base_eyes=(rest_world[iris_l].mean(0)+rest_world[iris_r].mean(0))/2
    rows=[]
    weight=cfg['fringe_eye_follow_fraction']
    if not 0<=weight<=1:raise ValueError('Fringe attachment must interpolate actual landmarks')
    for keys,form in d.forms(d.source(hair)):
        meshes=evaluated(ids,keys)
        eyes=(meshes[iris_l].mean(0)+meshes[iris_r].mean(0))/2
        target_pos=neutral_hair+(1-weight)*(at(meshes['Native_face'],skin_anchor)-neutral_forehead)+weight*(eyes-base_eyes)
        observed=at(meshes[front],fore_anchor)
        correction=target_pos-observed
        if np.linalg.norm(correction)>35:raise ValueError('Incorrect hair parent frame or projection')
        if any(keys.values()):
            write_positions(d,hair,keys,points(d,form)+correction@np.linalg.inv(hairframe[:2]))
        rows.append({'xy':keys,'canvas_before':observed.tolist(),'canvas_target':target_pos.tolist(),
                     'canvas_correction':correction.tolist()})
    final_raw=folder/'HairFollowingAuthored.cmo3'
    if not final_raw.exists():d.write_new(final_raw)
    final=folder/'WitchHairBody.cmo3'
    if not final.exists():
        subprocess.run([sys.executable,'-B',str(ROOT/'tools/cubism_native_hierarchy.py'),str(final_raw),
                        '--spec',str(folder/'native_save_spec.json'),'--output',str(final)],check=True)
    plan(folder/'hair_body_binding.json',{'frozen_snapshot':frozen,'model':str(final),'model_sha256':sha(final),
         'source':str(source),'source_sha256':sha(source),'rotation_objects':objects,'hair_root_landmark':point,
         'registration':rows,'head_roll_joint':joint['joint_common_body_pixels'],'fit_error_canvas_px':fit,
         'neck_parent':graph['Native_neck'],'neck_skin_keyforms':len(d.forms(d.source('Native_neck'))),
         'face_keyforms_overwritten':False,'user_acceptance':False})
    print(final,flush=True)
    return final

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    run(parser.parse_args().spec.resolve())
