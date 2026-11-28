"""Add measured planar elbow and wrist motion, then package the native SDK."""
import argparse
import copy
import json
import math
import shutil
from pathlib import Path

import numpy as np

from audit_native_face_phase import record
from bind_fresh_native_head_body import affine, points, run_native, transform
from bind_fresh_pose_arms import swing
from bind_native_pose_arms import gesture_motion
from cubism_doc_api import ModelDocument
from cubism_model_capabilities import inspect as capabilities
from cubism_native_export import ROOT, sha
from cubism_verify_source_layers import image_mapping
from frozen_docs import generation_policy
from integrate_native_face_keys import default_form, read, verified


def rotate_distal(positions, joint, direction, transition, angle):
    delta = positions-joint
    direction = np.asarray(direction)
    distance = delta@(direction/np.linalg.norm(direction))
    weight = np.clip(distance/transition,0,1)
    theta = math.radians(angle)*weight*weight*(3-2*weight)
    cosine, sine = np.cos(theta), np.sin(theta)
    return joint + np.c_[delta[:,0]*cosine-delta[:,1]*sine, delta[:,0]*sine+delta[:,1]*cosine]


def refine_arms(doc, material, settings, policy):
    original = {r['id']:r for r in material['records']}
    images = image_mapping(doc)
    changes = []
    for identifier, row in settings.items():
        reference = original[identifier]
        side = reference['side']
        upper, elbow, wrist = (row['angles'][key] for key in ('shoulder','elbow','wrist'))
        total = abs(upper)+abs(elbow)+abs(wrist)+2.1
        if total>policy['arm_in_plane_max_deg'] or not all(math.isfinite(v) for v in (upper,elbow,wrist)):
            raise ValueError('Planar arm envelope exceeded at '+identifier)
        source = doc.source(identifier)
        model_image = images[identifier]
        native, rest = points(doc,source), points(doc,default_form(doc,source))
        mapping, residual = affine(native,rest,.004)
        base = transform(native,np.asarray(row['source_to_base_body_affine']))
        to_parent, _ = affine(base,rest,.004)
        first = np.asarray(row['elbow'])
        second = np.asarray(row['wrist'])
        for joint in (first,second):
            x,y = np.rint(joint-np.array(model_image['placement'][2::3])).astype(int)
            if not (0<=x<model_image['image'].width and 0<=y<model_image['image'].height and model_image['image'].getpixel((x,y))[3]>=128):
                raise ValueError('Pivot must lie inside its existing registered sleeve or hand: '+identifier)
        if np.linalg.norm(second-first)<20:
            raise ValueError('Elbow and wrist controls are too close')
        pinned = reference['protected_vertex_indices']
        axis = 'ParamArmL' if side=='LEFT' else 'ParamArmR'
        first_direction, second_direction = np.asarray(row['elbow_direction']), np.asarray(row['wrist_direction'])
        if min(np.linalg.norm(first_direction),np.linalg.norm(second_direction))<.5:
            raise ValueError('Specify the sleeve and hand directions')
        shoulder = {**reference,'mesh_id':identifier}
        for key, _ in doc.forms(source):
            value = key[axis]
            if value == 0:
                continue
            corrected = rotate_distal(native, second, second_direction, 36, value*wrist)
            corrected = rotate_distal(corrected, first, first_direction, 44, value*elbow)
            corrected = rest + transform(corrected,mapping)-transform(native,mapping)
            corrected += transform(swing(base,shoulder,value,upper),to_parent)-transform(base,to_parent)
            corrected[pinned] = rest[pinned]
            doc.apply({'op':'set_form_positions','target':identifier,'parameters':key,'space':'parent_local','positions':corrected.tolist()})
        changes.append({'id':identifier,'angles':row['angles'],'axes':[first.tolist(),second.tolist()],
                        'root_preserved_vertices':len(pinned),'with_body_bound_deg':total,'rest_fit_error':residual})
    return changes


def package(model, old_sdk, out):
    run_native([ROOT/'tools/cubism_native_export.py', model, '--output-dir', out, '--pixels-per-unit', 1280, '--heap-gb', 8],
               out.with_name('export.log'))
    native = next(out.glob('*.model3.json'))
    meta = read(native)
    original_metadata = out/'native_model3.source.json'
    shutil.copy2(native,original_metadata)
    older = read(next(old_sdk.glob('*.model3.json')))
    meta['Groups'] = copy.deepcopy(older['Groups'])
    for key in ('Expressions','Motions'):
        meta['FileReferences'][key] = copy.deepcopy(older['FileReferences'][key])
    shutil.copytree(old_sdk/'expressions',out/'expressions')
    (out/'motions').mkdir()
    idle_path = Path(meta['FileReferences']['Motions']['Idle'][0]['File'])
    idle = read(old_sdk/idle_path)
    fps = idle['Meta']['Fps']
    duration = idle['Meta']['Duration']
    for curve in idle['Curves']:
        if curve['Id'] not in ('ParamBodyAngleZ','ParamClothSway'):
            continue
        for index in range(4, len(curve['Segments']), 3):
            seconds = curve['Segments'][index-1]
            period = duration if curve['Id']=='ParamBodyAngleZ' else duration/2
            angle = seconds*2*math.pi/period
            if curve['Id']=='ParamClothSway':
                # Lag the sway behind the breathing cycle and keep the loop closed.
                curve['Segments'][index] = .72*math.sin(angle-.34)+.72*math.sin(.34)
            else:
                curve['Segments'][index] = 1.5*math.sin(angle)+.26*math.sin(2*angle)
        curve['Segments'][1] = 0.0
    if fps != 30:
        raise ValueError('Unexpected source idle motion cadence')
    record(out/idle_path, idle)
    for item, pose, duration, amount in zip(meta['FileReferences']['Motions']['Gestures'], (1,2,3), (2.,1.6,2.4), (.82,1.,.66)):
        motion = gesture_motion(pose,duration,amount)
        segments = sum((len(curve['Segments'])-2)//3 for curve in motion['Curves'])
        motion['Meta']['TotalSegmentCount'] = segments
        motion['Meta']['TotalPointCount'] = segments+len(motion['Curves'])
        for curve in motion['Curves'][1:]:
            if pose in (1,2) and curve['Id']=='ParamArmL':
                continue
            for i in range(4,len(curve['Segments']),3):
                seconds = curve['Segments'][i-1]
                phase = seconds*2*math.pi/duration
                envelope = math.sin(math.pi*seconds/duration)**2
                curve['Segments'][i] = amount*envelope*math.sin(phase*(2 if pose==2 else 1))
        # Current 5.3 SDK packaging requires explicit per-curve fade values.
        for curve in motion['Curves']:
            curve['FadeInTime'] = 0
            curve['FadeOutTime'] = 0
        record(out/item['File'],motion)
    native.write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return native


def main(spec_path):
    spec_path = spec_path.resolve()
    spec = read(spec_path)
    policy = generation_policy()
    if spec['schema']!='cubism-native-idle-gestures/1' or spec['frozen_snapshot']!=policy['freeze']:
        raise ValueError('Stale motion stage plan')
    source, review_path, arm_proof, sdk_meta, asset_proof = (
        verified(spec[name]) for name in ('source','review','arms','sdk_metadata','pose_assets')
    )
    out = Path(spec['output']).resolve()
    if out.parent != source.parent.parent or not out.name.startswith('native_autoface_') or not spec_path.is_relative_to(out.parent/'config'):
        raise ValueError('New stage output in the same project is required')
    review = read(review_path)
    if (review['stage'], review['status'], review['model_sha256']) != ('eye_mouth','passed',spec['source']['sha256']):
        raise ValueError('Eye and mouth must pass on this version first')
    entries = {r['id']:r for r in read(asset_proof)['entries']}
    for identifier, data in spec['arm_controls'].items():
        entry = entries[identifier]
        if data['source_to_base_body_affine'] != entry['source_to_base_body_affine'] or (
            data['source_sha256'] != entry['source_sha256'] or sha(Path(entry['source'])) != data['source_sha256']
        ):
            raise ValueError('Pose registration or source changed for '+identifier)
    doc = ModelDocument(source)
    changes = refine_arms(doc,read(arm_proof),spec['arm_controls'],policy['motion'])
    out.mkdir()
    authored = out/'NativeMotion_Authored.cmo3'
    model = out/'NativeMotion.cmo3'
    doc.write_new(authored)
    save = out/'save_spec.json'
    record(save,{'operations':[]})
    run_native([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',save,'--output',model,'--heap-gb',8],out/'native_save.log')
    metadata = package(model,sdk_meta.parent,out/'sdk')
    sdk_assets = read(metadata)['FileReferences']
    delivery_files = [sdk_assets['Moc'],sdk_assets['Physics'],*sdk_assets['Textures']]
    delivery_files += [row['File'] for row in sdk_assets['Expressions']]
    delivery_files += [row['File'] for group in sdk_assets['Motions'].values() for row in group]
    capabilities(model,out/'capabilities.json')
    if generation_policy()['freeze'] != policy['freeze'] or sha(source) != spec['source']['sha256']:
        raise ValueError('Source or frozen requirements changed')
    record(out/'motion_receipt.json',{
        'status':'pending_visual_review','source':spec['source'],'model':{'path':str(model),'sha256':sha(model)},
        'native_motion_tools':['Cubism native hierarchy save','Cubism native SDK export','Cubism motion3'],
        'motion_changes':changes,'metadata_sha256':sha(metadata),'frozen_snapshot':policy['freeze'],
        'sdk_files_sha256':{name:sha(metadata.parent/name) for name in delivery_files},
        'plan_sha256':sha(spec_path),'user_acceptance':False,
    })
    print(model)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    main(parser.parse_args().spec)
