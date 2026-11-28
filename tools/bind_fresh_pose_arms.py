"""Bind imported native pose branches using this character's measured shoulder frames."""
from pathlib import Path
import argparse
import copy
import itertools
import math
import shutil
import numpy as np
from bind_native_expressions import mapped,pts,run
from bind_native_pose_arms import POSE_KEYS,pose_index,gesture_motion
from cubism_doc_api import ModelDocument
from cubism_compact_mesh import apply as compact
from deepseek_workflow_driver import ROOT,read,save,sha
from frozen_docs import verify_frozen_docs
from measure_fresh_pose_arms import parent_frame


def swing(points,measurement,value,amplitude):
    root=np.asarray(measurement['root_canvas']);vectors=points-root
    radius=np.linalg.norm(vectors,axis=1);pin=measurement['root_pin_radius_px'];full=measurement['full_motion_radius_px']
    weight=np.clip((radius-pin)/(full-pin),0,1);weight=weight*weight*(3-2*weight)
    sign=-1 if measurement['mesh_id'].endswith('_LEFT') else 1
    theta=np.deg2rad(amplitude*value*sign)*weight;c,s=np.cos(theta),np.sin(theta)
    return root+np.c_[vectors[:,0]*c-vectors[:,1]*s,vectors[:,0]*s+vectors[:,1]*c]


def bind(spec_path):
    spec=read(spec_path);freeze=verify_frozen_docs()
    if spec['frozen_snapshot']!=freeze or spec['scope']!='fresh_native_measured_pose_arms/1':raise ValueError('Wrong binding scope')
    for tool in spec['tools']:
        if sha(tool['path'])!=tool['sha256']:raise ValueError('Recorded implementation changed')
    measurement=read(spec['measurement'])
    if sha(spec['measurement'])!=spec['measurement_sha256']:raise ValueError('Measured attachment frame changed')
    amplitude=float(spec['arm_sway_deg'])
    # Current inherited body roll is 1.8 degrees manual plus 0.3 from head roll.
    # No new out-of-plane arm motion is introduced.
    if not 0<amplitude<=2.5 or amplitude+2.1>5:raise ValueError('Combined planar arm envelope exceeds current policy')
    out=Path(spec['output']);selection=read(out/'asset_import.json')
    if sha(selection['spec'])!=selection['spec_sha256'] or selection['spec_sha256']!=spec['import_spec_sha256']:
        raise ValueError('Original native import plan changed')
    source=Path(selection['source_model'])
    if sha(source)!=selection['source_model_sha256'] or sha(source)!=measurement['source_model_sha256']:
        raise ValueError('Saved source model changed')
    imported=out/'import/FreshPoseArmsImported.cmo3';final=out/'FreshPoseArms.cmo3'
    if final.exists():raise FileExistsError('Candidate already saved; inspect existing state')
    d=ModelDocument(imported)
    maps={};calibration=[]
    for side,arm in measurement['arms'].items():
        parent,matrix,error=parent_frame(d,arm['mesh_id'])
        if parent!=arm['parent'] or np.max(abs(matrix-np.asarray(arm['source_to_parent_affine'])))>.001:
            raise ValueError('Actual arm parent changed during native import')
        maps[side]=matrix;calibration.append({'side':side,'parent':parent,'max_error_px':error})
    for pid,name,low,high,after in [('ParamArmPose','Arm pose presets (0-3)',0,3,'ParamHairBack'),
                                    ('ParamArmL','Left arm sway',-1,1,'ParamArmPose'),
                                    ('ParamArmR','Right arm sway',-1,1,'ParamArmL')]:
        d.apply({'op':'create_parameter','parameter':pid,'name':name,'minValue':low,'maxValue':high,'defaultValue':0,
                 'template':'ParamCheek','after':after,'description':'Discrete pose preset; use zero-fade expressions' if pid=='ParamArmPose' else 'Measured shoulder attachment; small planar sway only'})
    d.apply({'op':'create_part','id':'Part_FreshPoseArms','name':'Fresh pose arms','parent':'__RootPart__'})
    entries=[{'id':arm['mesh_id'],'side':side,'pose':'neutral','pose_value':0,
              'source_to_base_body_affine':[[1,0],[0,1],[0,0]]} for side,arm in measurement['arms'].items()]+selection['entries']
    records=[]
    for entry in entries:
        ident,side=entry['id'],entry['side'];arm=measurement['arms'][side];mesh=d.source(ident)
        if entry['pose_value']:
            x,y,w,h=entry['mesh_rect']
            compact(d,{'target':ident,'rect':[x,y,w,h],
                       'divisions':[max(2,min(32,math.ceil(w/12))),max(2,min(32,math.ceil(h/12)))]},parent_tolerance=5e-6)
            d.set_ref(d.named(mesh,'targetDeformerGuid','CDeformerGuid'),d.source_guid(d.source(arm['parent'])))
            d.apply({'op':'set_parent_part','target':ident,'parent':'Part_FreshPoseArms'})
        native=pts(d,mesh);base=mapped(native,np.asarray(entry['source_to_base_body_affine']))
        rest=pts(d,d.forms(mesh)[0][1]).copy() if entry['pose_value']==0 else mapped(base,maps[side])
        control='ParamArmL' if side=='LEFT' else 'ParamArmR'
        forms=[]
        for pose,value in itertools.product(POSE_KEYS,[-1,0,1]):
            position=rest+mapped(swing(base,arm,value,amplitude),maps[side])-mapped(base,maps[side])
            if value==0:position=rest.copy()
            forms.append({'parameters':{'ParamArmPose':pose,control:value},'template_parameters':{},'positions':position.tolist(),
                          'opacity':1 if pose_index(pose)==entry['pose_value'] else 0,'draw_order':arm['draw_order']})
        d.apply({'op':'set_keyform_grid','target':ident,'space':'parent_local','keys':{'ParamArmPose':POSE_KEYS,control:[-1,0,1]},'forms':forms})
        protected=np.flatnonzero(np.linalg.norm(base-np.asarray(arm['root_canvas']),axis=1)<=arm['root_pin_radius_px']).tolist()
        if not protected:raise ValueError('Pose has no geometry vertices in measured shoulder attachment region')
        records.append({'id':ident,'pose':entry['pose'],'pose_value':entry['pose_value'],'side':side,'control':control,
                        'root_canvas':arm['root_canvas'],'protected_vertex_indices':protected,'additional_planar_swing_deg':amplitude,
                        'root_pin_radius_px':arm['root_pin_radius_px'],'full_motion_radius_px':arm['full_motion_radius_px'],
                        'parent':arm['parent'],'draw_order':arm['draw_order'],'forms':len(forms)})
    authored=out/'FreshPoseArms_Authored.cmo3';saved=out/'FreshPoseArms_Saved.cmo3';d.write_new(authored)
    save(out/'save_spec.json',{'operations':[]})
    save(out/'pose_binding_spec.json',{'frozen_snapshot':freeze,'records':records,'arm_frame_calibration':calibration,
          'measurement':spec['measurement'],'measurement_sha256':spec['measurement_sha256'],
          'imported_model_sha256':sha(imported),'authored_sha256':sha(authored),'source_pixels_modified':False,'user_acceptance':False,
          'pose_switch':{'supported_values':[0,1,2,3],'mapping':{'0':'neutral','1':'sway_hand','2':'wave','3':'palms_up'},
                         'method':'Zero-fade expressions or integer snapping before Core update',
                         'narrow_raw_editor_blend_intervals':[[.499,.5],[1.499,1.5],[2.499,2.5]],'continuous_morph_between_poses':False}})
    run([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',out/'save_spec.json','--output',saved,'--heap-gb',8,'--timeout-seconds',900],out/'save_driver.log')
    old=read(source.parent/'sdk'/(source.stem+'.model3.json'));physics=source.parent/'sdk'/old['FileReferences']['Physics']
    run([ROOT/'tools/cubism_physics_import.py',saved,'--physics',physics,'--output',final,'--replace-existing','--heap-gb',8,'--timeout-seconds',900],out/'physics_driver.log')
    run([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'export_driver.log')
    for folder in ['motions','expressions']:
        shutil.copytree(source.parent/'sdk'/folder,out/'sdk'/folder)
    mp=out/'sdk/FreshPoseArms.model3.json';meta=read(mp)
    for key in ['Motions','Expressions']:meta['FileReferences'][key]=copy.deepcopy(old['FileReferences'][key])
    meta['Groups']=copy.deepcopy(old['Groups'])
    for name,value in [('NeutralArms',0),('LowHandSway',1),('WaveHand',2),('PalmsUp',3)]:
        path='expressions/'+name+'.exp3.json'
        save(out/'sdk'/path,{'Type':'Live2D Expression','FadeInTime':0,'FadeOutTime':0,
                           'Parameters':[{'Id':p,'Value':v,'Blend':'Overwrite'} for p,v in [('ParamArmPose',value),('ParamArmL',0),('ParamArmR',0)]]})
        meta['FileReferences']['Expressions'].append({'Name':name,'File':path})
    motions=[]
    for name,value,duration,amount in [('LowHandSway',1,2.0,.7),('WaveHand',2,1.6,1),('PalmsUp',3,2.4,.5)]:
        path='motions/'+name+'.motion3.json';save(out/'sdk'/path,gesture_motion(value,duration,amount));motions.append({'File':path})
    meta['FileReferences']['Motions']['Gestures']=motions;save(mp,meta)
    materials=read(source.parent/'materials_motion.json');materials.update(model=str(final),model_sha256=sha(final))
    for entry in selection['entries']:
        materials['layers'].append({'artmesh_id':entry['id'],'slot':'pose_arm_'+entry['side'],'part':'BODY','pose':entry['pose'],
                                    'source':entry['source'],'image':entry['source'],'image_sha256':entry['source_sha256'],
                                    'source_kind':'native_generated','native_split_receipt':entry['native_split_receipt'],
                                    'draw_order':measurement['arms'][entry['side']]['draw_order'],'source_pixels_modified':False})
    save(out/'materials_motion.json',materials)
    binding=read(source.parent/'binding.json');binding.update(status='native_saved_pending_actual_pose_review',model=str(final),
        model_sha256=sha(final),source_model=str(source),source_model_sha256=sha(source),frozen_snapshot=freeze,
        pose_plan=str(spec_path),pose_records=records,pose_count_including_neutral=4,new_arm_meshes=len(selection['entries']),
        source_pixels_modified=False,user_acceptance=False)
    save(out/'binding.json',binding)
    run([ROOT/'tools/cubism_model_capabilities.py',final,'--output',out/'capabilities.json'],out/'capabilities.log')
    verify_frozen_docs()
    return {'model':str(final),'model_sha256':sha(final),'arm_branches':len(entries),'expected_total_controls':33,'user_acceptance':False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',required=True,type=Path)
    import json
    print(json.dumps(bind(p.parse_args().spec.resolve())))
