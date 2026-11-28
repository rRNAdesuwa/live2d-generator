"""Native single-front motion with a measured common-frame attachment constraint.

All character coordinates come from this model's actual native rest geometry.
The overlap point is a 2D engineering proxy, never a recovered anatomical occiput.
"""
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys
import numpy as np

from cubism_attachment import affine, locate, points, transform, warp_affine, zero
from capture_neck_roll_editor import open_model
from cubism_doc_api import ModelDocument
from deepseek_workflow_driver import ROOT, read, save, sha
from frozen_docs import verify_frozen_docs
from prepare_head_neck_depth_candidate import api


def actual_meshes(ids,values=None):
    api({'op':'extension','action':'parameters','values':values or {},'reset':True})
    result=api({'op':'extension','action':'native_body','phase':'inspect','mesh_ids':ids})
    return {r['id']:np.array(r['positions']).reshape(-1,2) for r in result['mesh_geometry']}
def run_native(args,log):
    with log.open('x',encoding='utf-8') as stream:
        result=subprocess.run([sys.executable,'-B',*[str(v) for v in args]],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('Native save/export failed; inspect '+str(log))


def measure(folder):
    complete=folder.name in {'native_autoface_fresh_complete_v2','native_autoface_fresh_complete_v2r1'}
    state_path=('config/ds_fresh_complete_hierarchy_v2r1/state.json' if folder.name.endswith('v2r1') else 'config/ds_fresh_complete_hierarchy_v2/state.json') if complete else 'config/ds_native_hierarchy/state.json'
    state=read(folder.parent/state_path);source=Path(state['current_model'])
    freeze=verify_frozen_docs()
    if source.parent!=folder:raise ValueError('Static hierarchy belongs to a different branch')
    if sha(source)!=state['current_model_sha256'] or state['frozen_snapshot']!=freeze:raise ValueError('Static hierarchy changed')
    native_path=Path(state.get('rest_geometry',str(folder/'rest_native_geometry.json')))
    if native_path.parent!=folder:raise ValueError('Native geometry belongs to another branch')
    doc=ModelDocument(source);native=read(native_path)
    if native['model_sha256']!=sha(source):raise ValueError('Actual geometry is from a different saved model')
    meshes={r['id']:np.array(r['positions']).reshape(-1,2) for r in native['mesh_geometry']}
    cats=read(folder/'native_body_deformer_receipt.json')['category_deformers']
    joint_path=folder.parent/('native_autoface_fresh_complete_v1/static_joint_measurement/measurement.json' if complete else 'native_autoface_fresh_v1/static_joint_measurement/measurement.json')
    joint_record=read(joint_path)
    if sha(joint_record['model'])!=joint_record['model_sha256'] or joint_record['frozen_snapshot']!=freeze:
        raise ValueError('Projected joint measurement source changed')
    joint=joint_record['joint_common_body_pixels']
    neck=doc.source('Native_neck');neck_warp=doc.source(cats['NECK'])
    local=points(doc,zero(doc,neck));parent_points=transform(local,warp_affine(doc,neck_warp))
    common_to_canvas,error=affine(parent_points,meshes['Native_neck'])
    joint_common=(np.array(joint)-common_to_canvas[2])@np.linalg.inv(common_to_canvas[:2])
    rotation=doc.source(cats['FACE_ROT']);rf=zero(doc,rotation)
    if doc.resolve(doc.named(rotation,'targetDeformerGuid','CDeformerGuid')).get('uuid')!=doc.resolve(doc.named(neck_warp,'targetDeformerGuid','CDeformerGuid')).get('uuid'):
        raise ValueError('Head/neck must share an actual native parent')
    a=np.deg2rad(float(rf.get('angle')));scale=float(rf.get('scale'))
    if rf.get('isReflectX')!='false' or rf.get('isReflectY')!='false':raise ValueError('Reflected rotation frame unsupported')
    rot=scale*np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    old_origin=np.array([float(rf.get('originX')),float(rf.get('originY'))])
    rebase=(joint_common-old_origin)@np.linalg.inv(rot)
    anchors={}
    for ident in ['Native_face','Native_neck']:
        src=doc.source(ident);indices=np.fromstring(doc.field(src,'indices').text,dtype=int,sep=' ').reshape(-1,3)
        triangle,weights,hit=locate(meshes[ident],indices,np.array([joint]))
        if not hit[0]:raise ValueError('Attachment proxy is outside '+ident)
        anchors[ident]={'vertices':indices[triangle[0]].tolist(),'weights':weights[0].tolist()}
    torso=meshes['Native_topwear'];lo,hi=torso.min(0),torso.max(0)
    feet_top=min(meshes[k][:,1].min() for k in ['Native_footwear_LEFT','Native_footwear_RIGHT'])
    lock_y=(np.floor(feet_top/(1280/12))-1)*(1280/12)
    result={'schema':'fresh-native-motion-measurement/1','frozen_snapshot':freeze,'model':str(source),'model_sha256':sha(source),
        'native_geometry':str(native_path),'native_geometry_sha256':sha(native_path),
        'body_categories':cats,'joint_canvas':joint,'joint_measurement':str(joint_path),'joint_measurement_sha256':sha(joint_path),'joint_in_common_parent':joint_common.tolist(),
        'common_parent_to_canvas':common_to_canvas.tolist(),'common_frame_max_error_px':error,
        'head_roll_id':cats['FACE_ROT'],'head_roll_matrix':rot.tolist(),'old_roll_origin':old_origin.tolist(),
        'head_child_rebase':(-rebase).tolist(),'neck_parent_points':parent_points.tolist(),'anchors':anchors,
        'face_width_px':float(np.ptp(meshes['Native_face'],axis=0)[0]),
        'body_geometry_pivot':((lo+hi)/2).tolist(),'body_geometry_width':float(hi[0]-lo[0]),
        'body_full_motion_until_y':float((lo[1]+hi[1])/2),'body_locked_from_y':float(lock_y),
        'footwear_top_y':float(feet_top),'anatomical_occiput_recovered':False,
        'measurement_notice':'Canvas dimensions, opaque overlap proxy and native parent geometry. Width-scaled depth is an explicit prior if selected, not measured 3D anatomy.'}
    return result


def bind(spec_path):
    cfg=read(spec_path);freeze=verify_frozen_docs()
    if cfg['frozen_snapshot']!=freeze:raise ValueError('Frozen requirements changed')
    source=Path(cfg['source']);folder=Path(cfg['output']);project=source.parents[2]
    if sha(source)!=cfg['source_sha256'] or not folder.is_relative_to(project/'rigging') or not folder.name.startswith('native_autoface_'):
        raise ValueError('Invalid project-native source/output')
    settings=cfg['settings'];m=cfg['measurement']
    if m['model_sha256']!=sha(source):raise ValueError('Measurements belong to another model')
    if not 1<=settings['face_level']<=10:raise ValueError('Face motion level outside native limits')
    if not 0<settings['head_yaw_deg']<=30 or not 0<settings['head_pitch_deg']<=20:raise ValueError('Head range outside current policy')
    if not 0<=settings['head_depth_width_ratio']<=.5:raise ValueError('Unbounded head depth prior')
    for axis,limit in [('yaw',3),('pitch',2)]:
        if not 0<settings['body_'+axis+'_deg'] or not 0<settings['follow_'+axis+'_deg'] or settings['body_'+axis+'_deg']+settings['follow_'+axis+'_deg']>limit:
            raise ValueError('Combined torso motion exceeds current policy')
    folder.mkdir(exist_ok=False)
    for name in ['native_body_deformer_receipt.json','native_create_receipt.json']:
        shutil.copy2(source.parent/name,folder/name)
    doc=ModelDocument(source);head=doc.source('NativeHeadXY');rf=zero(doc,doc.source(m['head_roll_id']))
    for p,f in doc.forms(head):
        doc.apply({'op':'set_form_positions','target':'NativeHeadXY','parameters':p,'space':'parent_local',
                   'positions':(points(doc,f)+np.array(m['head_child_rebase'])).tolist()})
    rf.set('originX',str(m['joint_in_common_parent'][0]));rf.set('originY',str(m['joint_in_common_parent'][1]))
    prepared=folder/'NativeJoint_Static.cmo3';doc.write_new(prepared)
    open_model(prepared)
    face_cfg=dict(cfg,source=str(prepared),source_sha256=sha(prepared),phase='motion')
    face_spec=spec_path.parent/'face_motion_invocation.json';save(face_spec,face_cfg)
    face_receipt=api({'op':'extension','action':'native_autoface','phase':'motion','motion_level':settings['face_level'],'spec':str(face_spec)})
    save(folder/'face_api_response.json',face_receipt)
    face_model=Path(face_receipt['model']['path']);doc=ModelDocument(face_model)
    objects=[{'id':'NativeHeadXY','parameters':['ParamAngleX','ParamAngleY'],'pivot':m['joint_canvas'],
              'angle_limits':[settings['head_yaw_deg'],settings['head_pitch_deg']],
              'z_offset':m['face_width_px']*settings['head_depth_width_ratio'],'perspective':0},
             {'id':'NativeBodyXY','parameters':['ParamBodyAngleX','ParamBodyAngleY'],'pivot':m['body_geometry_pivot'],
              'angle_limits':[settings['body_yaw_deg'],settings['body_pitch_deg']],
              'z_offset':m['body_geometry_width']*.25,'perspective':0},
             {'id':'NativeBodyFollowXY','parameters':['ParamAngleX','ParamAngleY'],'pivot':m['body_geometry_pivot'],
              'angle_limits':[settings['follow_yaw_deg'],settings['follow_pitch_deg']],
              'z_offset':m['body_geometry_width']*.25,'perspective':0}]
    for row in objects:
        s=doc.source(row['id']);forms=doc.forms(s)
        if len(forms)!=1:raise ValueError('Common container is already animated')
        rest=points(doc,forms[0][1]).tolist();px,py=row['parameters'];limit=10 if px.startswith('ParamBody') else 30
        keys=[-limit,0,limit]
        doc.apply({'op':'set_keyform_grid','target':row['id'],'space':'parent_local','keys':{px:keys,py:keys},
            'forms':[{'parameters':{px:x,py:y},'template_parameters':{},'positions':rest} for y in keys for x in keys]})
    keyed=folder/'NativeRotation_Keys.cmo3';doc.write_new(keyed)
    native_cfg=dict(cfg,source=str(keyed),source_sha256=sha(keyed),phase='rotate3d',objects=objects,output_name='NativeHeadBody_3D.cmo3')
    native_spec=spec_path.parent/'native_rotation_invocation.json';save(native_spec,native_cfg);open_model(keyed)
    result=api({'op':'extension','action':'native_body','phase':'rotate3d','spec':str(native_spec)})
    save(folder/'rotation_api_response.json',result);rotated=Path(result['model']['path']);doc=ModelDocument(rotated)
    body_changes=[]
    for ident in ['NativeBodyXY','NativeBodyFollowXY']:
        s=doc.source(ident);rest=points(doc,zero(doc,s));world=rest if ident=='NativeBodyXY' else rest*1280
        t=np.clip((world[:,1]-m['body_full_motion_until_y'])/(m['body_locked_from_y']-m['body_full_motion_until_y']),0,1)
        weight=1-t*t*(3-2*t)
        for params,form in doc.forms(s):
            original=points(doc,form);new=rest+(original-rest)*weight[:,None]
            doc.apply({'op':'set_form_positions','target':ident,'parameters':params,'space':'parent_local','positions':new.tolist()})
        body_changes.append({'id':ident,'full_until_y':m['body_full_motion_until_y'],'locked_from_y':m['body_locked_from_y']})
    footlocked=folder/'NativeFeetLocked.cmo3';doc.write_new(footlocked);open_model(footlocked)
    # Evaluate the actual native mesh at nine keys. A barycentric point tracks the
    # same material location, including the internal generated face deformation.
    doc=ModelDocument(footlocked);head=doc.source('NativeHeadXY');records=[]
    for params,form in doc.forms(head):
        meshes=actual_meshes(['Native_neck','Native_face'],params)
        tracked={name:np.array(a['weights'])@meshes[name][a['vertices']] for name,a in m['anchors'].items()}
        common,error=affine(np.array(m['neck_parent_points']),meshes['Native_neck'])
        matrix=np.array(m['head_roll_matrix'])@common[:2]
        delta_canvas=tracked['Native_neck']-tracked['Native_face'];delta=delta_canvas@np.linalg.inv(matrix)
        doc.apply({'op':'set_form_positions','target':'NativeHeadXY','parameters':params,'space':'parent_local','positions':(points(doc,form)+delta).tolist()})
        records.append({'parameters':params,'face_anchor_before':tracked['Native_face'].tolist(),
            'neck_anchor':tracked['Native_neck'].tolist(),'canvas_translation':delta_canvas.tolist(),
            'head_parent_translation':delta.tolist(),'parent_frame_fit_error_px':error})
    authored=folder/'NativeSharedJoint_Authored.cmo3';doc.write_new(authored)
    save(folder/'save_spec.json',{'operations':[]});final=folder/'FreshHeadBody.cmo3'
    run_native([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',folder/'save_spec.json','--output',final,'--heap-gb',8,'--timeout-seconds',900],folder/'save.log')
    run_native([ROOT/'tools/cubism_native_export.py',final,'--output-dir',folder/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],folder/'export.log')
    materials=read(source.parent/'materials.json');materials.update(model=str(final),model_sha256=sha(final),body_follows_head_in_model=True,
        head_neck_joint_canvas=m['joint_canvas'],poses=[{'id':'center_level','yaw':0,'pitch':0}],native_key_grid=[-30,0,30])
    save(folder/'materials_motion.json',materials)
    receipt=dict(cfg,model=str(final),model_sha256=sha(final),native_objects=objects,body_weighting=body_changes,
        attachment_corrections=records,status='native_motion_saved_pending_actual_dynamic_review',
        source_pixels_modified=False,user_acceptance=False,anatomical_occiput_recovered=False,
        constraint_notice='One projected material point is shared; this alone does not prove anatomical pivot, neck rectangle at every combination, hair adhesion or blur quality.')
    save(folder/'binding.json',receipt)
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen requirements changed')
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',required=True,type=Path);a=p.parse_args()
    result=bind(a.spec.resolve());print(json.dumps({'model':result['model'],'sha256':result['model_sha256']}),flush=True)
