"""Rebuild the calibrated head, physical hair and expressions after native facial XY."""
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image
from audit_front_collar_attachment import run as audit_collar
from audit_front_hair_follow import audit as audit_hair
from audit_front_sway_yaw import run as audit_sway
from audit_fresh_hair_motion import CALIBRATION, render as physics_render
from audit_native_face_phase import capture_editor, render
from audit_rear_hair_direction import GARMENT, REAR, film, measure, read_core, register
from bind_fresh_hair_motion import physics
from bind_front_expressions import run as expressions
from bind_front_eye_controls import audit as audit_eyes, run as eyes
from bind_front_hair_follow import run as hair_body
from bind_front_hair_sway import run as sway
from front_native_rig_stage import plan
from psd_workflow import read, sha, write
from redo_front_back_hair import refine_corners, run as rear_branch
from run_character_binding import artifact, visual_gate


def rear_sweep(model, directory):
    materials = read(model.parent/'materials.json')
    layers = {r['artmesh_id']:r for r in materials['layers']}
    alpha = np.asarray(Image.open(layers[REAR]['image']).convert('RGBA'))[:,:,3]
    poses = {f'yaw_{i:02d}':{'ParamAngleX':i-30,'ParamAngleY':0} for i in range(61)}
    for i,view in enumerate(('full','rear')):
        folder = directory/('sweep_'+view)
        folder.mkdir()
        render(model,list(layers),poses,folder,48246+i*2,[640,358],3.55,1280,sdk=directory/'head/sdk',
               hide=tuple(k for k in layers if k!=REAR) if i else (),
               geometry=() if i else (REAR,GARMENT,'Native_iris_LEFT','Native_iris_RIGHT'))
    metrics = {}
    for name, filename in [('grid','head'),('sweep','sweep_full')]:
        states, ix, digest = read_core(directory/filename/'frames/runtime_result.json')
        if digest != sha(model):
            raise ValueError('Wrong rear-hair render')
        result = measure(states,register(states[0,0][REAR],ix,alpha))
        if result['direction_failures']:
            raise ValueError('Rear hair follows the face at '+str(result['direction_failures'][:2]))
        metrics[name] = result
    film(directory,poses,metrics['sweep'])
    write(directory/'rear_direction.json',{'model':artifact(model),**metrics})


def head_and_body(job, source, decision):
    folder = source.parent
    # All three clothing/skin planes were imported directly from this 29-layer PSD.
    plan(folder/'native_save_spec.json',{'operations':[]})
    cfg = job.calibrated('hair_body',source=str(source),source_sha256=sha(source),collar_review=str(decision),
           joint=str(job.inputs['joint']),neutral_geometry=str(decision.parent/'editor_geometry.json'))
    projected = hair_body(cfg)
    out = job.rig/('native_rear_'+job.run_id)
    cfg = job.calibrated('rear',source=str(projected),source_sha256=sha(projected),out=str(out))
    rear = rear_branch(cfg)
    neutral = out/'neutral.json'
    capture_editor(rear,[REAR],{'neutral':{}},neutral)
    cfg = job.calibrated('rear_corners',source=str(rear),source_sha256=sha(rear),editor=str(neutral))
    model = refine_corners(cfg)
    job.record('Native 3D face-follow, body, front hair and reverse-depth rear hair',model)
    dest = job.config/'hair_body_review'
    spec = job.calibrated('hair_audit',model=str(model),model_sha256=sha(model),filename=model.name,out=str(dest),
                port=48230,hair_binding=str(folder/'hair_body_binding.json'))
    audit_hair(spec)
    audit_collar(spec)
    collar = read(dest/'collar_attachment.json')
    if any(n>.15 for engine in collar['checks'].values() for n in engine['max_px'].values()):
        raise ValueError('Neck/rear collar drift relative to the garment exceeds 0.15 canvas pixels')
    rear_sweep(model,dest)
    review = visual_gate('head_body_hair',model,dest,
                         ['rear_turn_comparison.png','head_angles.png','collar_combined.png','combined_body.png'])
    return model, review


def physical_hair(job, source, previous):
    dest = previous.parent
    unit = physics({'physics_scales':[1,1,1]})
    original = read(job.inputs['physics_scales'])
    data = physics_render(source.parent,dest/'calibration',CALIBRATION.replace('REPLACE_PHYSICS',json.dumps(unit)),
              48254,'fresh_physics_calibration',{'model_sha256':sha(source),'measurement':{'anchors':{}}},
              sdk=dest/'head/sdk',materials=dest/'head/materials.json')
    values = np.asarray([row['output'] for row in data['rows']])
    peaks = np.max(abs(np.r_[values[:480],values[960:1440]]),axis=0)
    if len(values)!=1800 or not np.isfinite(values).all() or min(peaks)<.01:
        raise ValueError('Official physics calibration did not complete')
    scales = np.asarray(original['normalized_target'])/peaks
    calibration = plan(dest/'physics_scales.json',{'model_sha256':sha(source),'frozen_snapshot':job.docs,
                      'runtime':artifact(dest/'calibration/runtime_result.json'),'scales':scales.tolist(),
                      'target':original['normalized_target'],'normal_peaks':peaks.tolist()})
    out = job.rig/('native_sway_'+job.run_id)
    cfg = job.calibrated('sway',source=str(source),source_sha256=sha(source),out=str(out),review=str(previous),
                      editor_geometry=str(dest/'editor_geometry.json'),calibration=str(calibration))
    model = sway(cfg)
    job.record('Root-protected hair sway and embedded physics',model)
    audit_sway(cfg)
    dest = out/'yaw_physics'
    summary = read(dest/'yaw_summary.json')
    if summary['actual_framework_frames']!=540 or summary['yaw_reversal_errors_for_abs_x_at_least_3']:
        raise ValueError('Failed the 60 Hz reversal, hold and settling check')
    plan(dest/'audit.json', {'model':str(model),'model_sha256':sha(model),'physics':artifact(dest/'yaw_summary.json'),
                    'editor':artifact(dest/'editor.json'),'frames':[artifact(dest/'yaw_with_physics.png')]})
    review = visual_gate('hair_physics',model,dest,['yaw_with_physics.png'])
    return model,review


def facial_controls(job,source,previous):
    out = job.rig/('native_eyes_'+job.run_id)
    classification = job.front/'native_create_receipt.json'
    cfg = job.calibrated('eyes',source=str(source),source_sha256=sha(source),out=str(out),review=str(previous),
                         eyelids=str(job.inputs['lid_landmarks']),classification=str(classification))
    model = eyes(cfg)
    job.record('Eye, gaze and brow controls',model)
    audit_eyes(cfg)
    review = visual_gate('eyes',model,out/'eye_review',['eyelids.png','gaze_and_wink.png','brows.png'])
    dest = out/'expression_reference'
    dest.mkdir()
    ids = [r['artmesh_id'] for r in read(out/'materials_motion.json')['layers']]
    stable = ['Native_face','Native_neck','Native_hair_front','Native_hair_back','Native_topwear','Native_headwear',
              'Native_footwear_LEFT','Native_footwear_RIGHT']
    poses = {f'y{y+30}_x{x+30}':{'ParamAngleY':y,'ParamAngleX':x} for y,x in itertools.product((-30,0,30),repeat=2)}
    render(model,ids,poses,dest,48262,[640,248],10,1280,sdk=out/'eye_review/sdk',geometry=stable)
    final_dir = job.rig/('native_expressions_fresh_'+job.run_id)
    cfg = job.calibrated('expressions',source=str(model),source_sha256=sha(model),output=str(final_dir),
               review=str(review),classification=str(classification),body_binding=str(source.parent/'binding.json'))
    final = expressions(cfg)
    job.record('Library-backed eyes, mouth, blush and runtime export',final)
    from character_binding_verification import finish_expressions
    return finish_expressions(job,final,cfg)


def bind_and_verify(job,model,decision):
    model,decision=head_and_body(job,model,decision)
    model,decision=physical_hair(job,model,decision)
    return facial_controls(job,model,decision)
