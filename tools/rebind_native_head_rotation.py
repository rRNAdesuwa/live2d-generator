"""Regenerate head rotation and match the facial branch to its reviewed world motion."""
import argparse
from pathlib import Path

import numpy as np

from audit_native_face_phase import record
from bind_fresh_native_head_body import affine, points, run_native, transform
from capture_neck_roll_editor import open_model
from cubism_doc_api import ModelDocument
from cubism_native_export import ROOT, sha
from cubism_verify_source_layers import image_mapping
from frozen_docs import verify_frozen_docs
from integrate_native_face_keys import default_form, read, verified
from prepare_head_neck_depth_candidate import api


def warp_frame(doc, source, form):
    cols = int(doc.field(source, 'col').text)
    rows = int(doc.field(source, 'row').text)
    x, y = np.meshgrid(np.linspace(0, 1, cols+1), np.linspace(0, 1, rows+1))
    return affine(np.c_[x.ravel(),y.ravel()], points(doc, form), .001)[0]


def in_frame(new_parent, world):
    return (world-new_parent[2]) @ np.linalg.inv(new_parent[:2])


def adjust_pitch_profile(doc, head, parent, specs, targets):
    for label, profile in specs.items():
        source = doc.source(targets[label])
        for key, form in doc.forms(source):
            pitch = key['ParamAngleY']
            if pitch==0:
                continue
            parent_frame = warp_frame(doc,parent,doc.select_forms(parent,key)[0])
            head_frame = warp_frame(doc,head,doc.select_forms(head,key)[0])
            frame = np.vstack((parent_frame[:2] @ head_frame[:2],transform(parent_frame[2:3],head_frame)))
            frame_points = transform(points(doc,form),frame)
            row = np.asarray(profile['up' if pitch>0 else 'down'],dtype=float)
            if row.ndim!=2 or row.shape[1]!=2 or not len(row) or not np.isfinite(row).all() or np.any(np.diff(row[:,0])<=0) or np.max(abs(row[:,1]))>12:
                raise ValueError('Invalid bounded vertical correction for '+label)
            frame_points[:,1] += np.interp(frame_points[:,1],row[:,0],row[:,1])
            corrected = in_frame(frame,frame_points).astype(np.float32)
            doc.apply({'op':'set_form_positions','target':targets[label],'parameters':key,
                       'space':'parent_local','positions':corrected.tolist()})


def set_ear_occlusion(doc, ears):
    for drawable, setting in ears.items():
        source = doc.source(drawable)
        old = doc.forms(source)
        if source.tag!='CArtMeshSource' or len(old)!=1 or old[0][0]:
            raise ValueError('Expected an unkeyed ear ArtMesh for yaw occlusion')
        current = int(doc.field(next(old[0][1].iter('ACDrawableForm')),'drawOrder').text)
        face = doc.source(setting['face'])
        face_order = int(doc.field(next(default_form(doc,face).iter('ACDrawableForm')),'drawOrder').text)
        orders = setting['orders']
        if len(orders)!=3 or orders[1]!=current or any(type(n) is not int or not 0<=n<=1000 for n in orders):
            raise ValueError('Ear draw order must preserve the neutral form')
        if sum(n<face_order for n in orders)!=1:
            raise ValueError('Expected the far ear behind the cheek at one yaw endpoint')
        far_sign = -1 if orders[0]<face_order else 1
        fade = setting.get('fade')
        if fade is None:
            keys = [-30,0,30]
            opacity = [1,1,1]
        else:
            start, switch, finish = fade
            if not 0<start<switch<finish<30:
                raise ValueError('Expected a bounded ear occlusion fade interval')
            keys = sorted([-30,0,30,far_sign*start,far_sign*(switch-1),far_sign*(switch+1),far_sign*finish])
            opacity = np.interp(np.array(keys)*far_sign,[-30,start,switch-1,switch+1,finish,30],[1,1,0,0,1,1])
            orders = [face_order-2 if key*far_sign>switch else face_order+2 if key*far_sign>=switch-1 else current for key in keys]
        positions = points(doc,old[0][1]).tolist()
        doc.apply({'op':'set_keyform_grid','target':drawable,'space':'parent_local','keys':{'ParamAngleX':keys},
                   'forms':[{'parameters':{'ParamAngleX':key},'template_parameters':{},'positions':positions,'draw_order':order,'opacity':float(alpha)}
                            for key,order,alpha in zip(keys,orders,opacity,strict=True)]})


def main(spec_path):
    spec = read(spec_path)
    freeze = verify_frozen_docs()
    source, receipt_path = (verified(spec[k]) for k in ('source', 'integration_receipt'))
    receipt = read(receipt_path)
    rig = source.parent.parent
    out = Path(spec['output']).resolve()
    if (spec['schema'] != 'cubism-head-rotation-rebind/1' or spec['frozen_snapshot'] != freeze
            or receipt['model'] != spec['source'] or receipt['frozen_snapshot'] != freeze
            or rig.name != 'rigging' or not rig.is_relative_to(ROOT/'workspace') or out.parent != rig
            or not out.name.startswith('native_autoface_') or not spec_path.is_relative_to(rig/'config')):
        raise ValueError('Expected a current integrated head diagnostic and a fresh output')
    head_id, branch_id = spec['head_parent'], spec['face_branch']
    original = ModelDocument(source)
    original_head = original.source(head_id)
    head_keys = original.forms(original_head)
    expected_keys = {tuple(k.values()) for k, _ in head_keys}
    if expected_keys != {(x,y) for x in (-30,0,30) for y in (-30,0,30)} or len(head_keys) != 9:
        raise ValueError('Expected a 3x3 native head grid')
    extension = list(original_head.iter('CRotate3DExtension'))
    if len(extension) != 1:
        raise ValueError('Expected exactly one existing head rotation extension')
    pivot = [float(original.field(extension[0], key).text) for key in ('centerX','centerY')]
    angles = spec['angles']
    depth = spec['depth_offset']
    if (len(angles) != 2 or not all(np.isfinite(angles)) or not all(0<abs(n)<=30 for n in angles)
            or not np.isfinite(depth) or abs(depth)>80):
        raise ValueError('Specify bounded signed head angles and depth in the project plan')
    shift = np.asarray(spec.get('head_axis_translation_px',[0,0]),dtype=float)
    if shift.shape!=(2,) or not np.isfinite(shift).all() or np.max(abs(shift))>18:
        raise ValueError('Specify a bounded XY translation in the head parent frame')

    out.mkdir()
    staged = out/'HeadRotationInput.cmo3'
    # Generate against the original file's neutral state in a fresh save folder.
    original.write_new(staged)
    invocation = spec_path.with_name(spec_path.stem+'_native.json')
    record(invocation, {'phase':'rotate3d','source':str(staged),'source_sha256':sha(staged),'frozen_snapshot':freeze,
        'objects':[{'id':head_id,'parameters':['ParamAngleX','ParamAngleY'],'pivot':pivot,
                    'angle_limits':angles,'z_offset':depth,'perspective':0,'replace_existing':True}],
        'output_name':'HeadRotation_Native.cmo3'})
    previous = Path(api({'op':'status'})['current']['file'])
    values = api({'op':'extension','action':'parameters','reset':False,'values':{}})['values']
    try:
        open_model(staged)
        native = api({'op':'extension','action':'native_body','phase':'rotate3d','spec':str(invocation)})
    finally:
        open_model(previous)
        api({'op':'extension','action':'parameters','reset':False,'values':values})
    doc = ModelDocument(verified(native['model']))
    head = doc.source(head_id)
    branch = doc.source(branch_id)
    if doc.inspect()['sources'] != original.inspect()['sources']:
        raise ValueError('Native head generation changed the keyed hierarchy')
    pitch_profiles = spec.get('pitch_profiles', {})
    targets = {row['category']:row['target'] for row in receipt['face_forms']}
    if not set(pitch_profiles) <= {'FACE','MOUTH','NOSE','LEFT_EYE','RIGHT_EYE','LEFT_BROW','RIGHT_BROW'}:
        raise ValueError('Pitch correction applies only to the reviewed local face targets')
    rows = []
    for key, form in doc.forms(branch):
        old_head = warp_frame(original, original_head, original.select_forms(original_head,key)[0])
        head_form = doc.select_forms(head,key)[0]
        native_head = warp_frame(doc, head, head_form)
        old_branch = points(original, original.select_forms(original.source(branch_id),key)[0])
        old_world = transform(old_branch,old_head)
        if all(value==0 for value in key.values()):
            neutral_error = float(np.max(abs(transform(points(doc,form),native_head)-old_world)))
            if neutral_error>.003:
                raise ValueError('The native operation changed the neutral head coordinate frame')
            continue
        offset = np.array([key['ParamAngleX'],-key['ParamAngleY']])*shift/30
        corrected = in_frame(native_head,old_world-offset)
        doc.apply({'op':'set_form_positions','target':head_id,'parameters':key,'space':'parent_local',
                   'positions':(points(doc,head_form)+offset).tolist()})
        doc.apply({'op':'set_form_positions','target':branch_id,'parameters':key,'space':'parent_local',
                   'positions':corrected.tolist()})
        rows.append({'key':key,'head_parent_offset':offset.tolist(),
                     'reprojection_error_px':float(np.max(abs(transform(corrected,native_head)+offset-old_world)))})
    adjust_pitch_profile(doc,head,branch,pitch_profiles,targets)
    ears = spec.get('ear_draw_orders',{})
    set_ear_occlusion(doc,ears)
    authored = out/'HeadRotation_Authored.cmo3'
    model = out/'HeadRotation.cmo3'
    doc.write_new(authored)
    save_spec = out/'save_spec.json'
    record(save_spec, {'operations':[]})
    run_native([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',save_spec,'--output',model,'--heap-gb',8],out/'save.log')
    saved = ModelDocument(model)
    before, after = image_mapping(original), image_mapping(saved)
    if before.keys() != after.keys() or any(
        before[k]['image'].tobytes()!=after[k]['image'].tobytes()
        or any(before[k][field]!=after[k][field] for field in ('model_image_guid','placement','optional_placement'))
        for k in before
    ):
        raise ValueError('Head operation changed approved textures or their registration')
    correction_by_key = {tuple(r['key'].items()):r for r in rows}
    pitch_targets = {targets[k] for k in pitch_profiles}
    for item in original.sources:
        ident = original.source_id(item)
        expected = doc.forms(doc.source(ident))
        forms = saved.forms(saved.source(ident))
        for (p,f),(q,g) in zip(expected,forms,strict=True):
            if p!=q:
                raise ValueError('Native save changed the expected forms on '+ident)
            if ident in ears:
                expected_drawable, saved_drawable = next(f.iter('ACDrawableForm')),next(g.iter('ACDrawableForm'))
                if any(float(doc.field(expected_drawable,k).text)!=float(saved.field(saved_drawable,k).text) for k in ('drawOrder','opacity')):
                    raise ValueError('Native save lost ear occlusion keys for '+ident)
            if doc.field(f,'positions') is None:
                continue
            correction = correction_by_key.get(tuple(p.items())) if ident in (branch_id,head_id) else None
            if ident in pitch_targets and p['ParamAngleY']!=0:
                if not np.array_equal(points(doc,f).astype(np.float32),points(saved,g).astype(np.float32)):
                    raise ValueError('Native save changed the corrected pitch coordinates on '+ident)
                continue
            if correction is None:
                if not np.array_equal(points(doc,f),points(saved,g),equal_nan=True):
                    raise ValueError('Native save changed the expected coordinates on '+ident)
                continue
            expected_points, actual_points = points(doc,f),points(saved,g)
            if ident==branch_id:
                saved_parent = saved.source(head_id)
                frame = warp_frame(saved,saved_parent,saved.select_forms(saved_parent,p)[0])
                expected_points, actual_points = transform(expected_points,frame),transform(actual_points,frame)
            pixel_error = float(np.max(abs(expected_points-actual_points)))
            if pixel_error>.001:
                raise ValueError('Native float roundtrip moved the face branch')
            correction[ident+'_native_roundtrip_max_px'] = pixel_error
    if verify_frozen_docs() != freeze or sha(source) != spec['source']['sha256']:
        raise ValueError('Source or frozen requirements changed during head rotation')
    record(out/'head_rotation_receipt.json',{'stage':'head_motion','status':'awaiting_visual_review',
        'model':{'path':str(model),'sha256':sha(model)},'source':spec['source'],'native_rotation':native,
        'reprojected_face_branch':branch_id,'face_alignment':rows,'pitch_profiles':pitch_profiles,
        'ear_draw_orders':ears,'preserved_images':len(before),
        'frozen_snapshot':freeze,'plan_sha256':sha(spec_path),'downstream_release':False})
    print(model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    main(parser.parse_args().spec.resolve())
