"""Apply native Cubism head motion and anchor the neck to measured collar overlap."""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from audit_head_neck_attachment import locate
from cubism_attachment import parents
from bind_fresh_native_head_body import affine, points, run_native, transform
from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs
from integrate_native_face_keys import default_form
from rebind_native_head_rotation import in_frame, warp_frame
from stage_native_head_rig import Stage, artifact, verified
from psd_workflow import ROOT, read, sha, write


HEAD_AXES = ('ParamAngleX','ParamAngleY')
BODY_AXES = ('ParamBodyAngleX','ParamBodyAngleY')
HEAD_KEYS = (-30,0,30)
BODY_KEYS = (-10,0,10)
NECK_ID = 'Native_neck'
FACE_ID = 'Native_face'
HEAD_ID = 'NativeHeadXY'
FACE_FRAME_ID = 'FaceXYCompensation'


def set_xy_grid(doc, ident, axes, keys, positions):
    doc.apply({'op':'set_keyform_grid', 'target':ident,'space':'parent_local',
               'keys':{axis:list(keys) for axis in axes},
               'forms':[{'parameters':dict(zip(axes,(x,y))), 'template_parameters':{},
                         'positions':positions(x,y).tolist()} for y in keys for x in keys]})


def fit_canvas_body_carriers(doc):
    """Extend neutral body warp domains to the native canvas, preserving descendants in canvas pixels."""
    keys = ('NativeBodyXY', 'NativeBodyFollowXY', 'NativeBodySwayZ')
    graph = parents(doc)
    if graph[keys[0]] is not None or any(graph[child] != parent for parent, child in zip(keys, keys[1:])):
        raise ValueError('Expected three nested, neutral body carriers')
    canvas = next(node for node in doc.root.iter('CImageCanvas') if not node.get('xs.ref'))
    size = np.array([float(doc.field(canvas, k).text) for k in ('pixelWidth','pixelHeight')])
    frames = []
    for identifier in keys:
        node = doc.source(identifier)
        forms = doc.forms(node)
        if len(forms) != 1 or forms[0][0]:
            raise ValueError('Body carrier already has active keys: '+identifier)
        frames.append(warp_frame(doc, node, forms[0][1]))
    identity = np.array([[1.,0.],[0.,1.],[0.,0.]])
    if any(not np.allclose(frame, identity, atol=1.e-5) for frame in frames[1:]):
        raise ValueError('Body carrier registration needs neutral unit inner warps')
    root = doc.source(keys[0])
    rest = points(doc, default_form(doc, root))
    scaled = in_frame(frames[0], rest) * size
    children = [name for name, parent in graph.items() if parent == keys[-1]]
    for name in children:
        child = doc.source(name)
        if child.tag != 'CWarpDeformerSource':
            raise ValueError('Expected registered upper and lower body warps under the motion root')
        for key, form in doc.forms(child):
            previous_canvas = transform(points(doc, form), frames[0])
            doc.apply({'op':'set_form_positions','target':name,'parameters':key,'space':'parent_local',
                       'positions':(previous_canvas / size).tolist()})
    doc.apply({'op':'set_form_positions','target':keys[0],'parameters':{},'space':'parent_local',
               'positions':scaled.tolist()})


def attachment_weights(doc, ident, vertices, coordinates):
    mesh = doc.source(ident)
    faces = np.fromstring(doc.field(mesh,'indices').text,dtype=int,sep=' ').reshape(-1,3)
    triangle, weights, matches = locate(vertices, faces, coordinates)
    if not matches.all():
        raise ValueError('Measured attachment does not lie within '+ident)
    return faces[triangle], weights[...,None]


def static_fitting(doc, spec, rotation_id):
    rest = {row['id']:np.asarray(row['positions']).reshape(-1,2) for row in spec['mesh_geometry']}
    face = rest[FACE_ID]
    neck = rest[NECK_ID]
    collar = rest['Native_topwear']
    neck_mesh = doc.source(NECK_ID)
    parent_ref = doc.resolve(doc.named(neck_mesh, 'targetDeformerGuid','CDeformerGuid'))
    parent = next((source for source in doc.sources if source.tag == 'CWarpDeformerSource'
                   and doc.source_guid(source) is parent_ref), None)
    if parent is None:
        raise ValueError('The native neck must have a warp parent')
    roll = doc.source(rotation_id)
    neck_carrier = doc.resolve(doc.named(parent,'targetDeformerGuid','CDeformerGuid'))
    roll_carrier = doc.resolve(doc.named(roll,'targetDeformerGuid','CDeformerGuid'))
    if neck_carrier is None or roll_carrier is None or neck_carrier.get('uuid')!=roll_carrier.get('uuid'):
        raise ValueError('Expected the neck warp and head rotation to share a native parent')
    local = points(doc,default_form(doc,neck_mesh))
    to_canvas, residual = affine(local,neck)
    neck_warp = warp_frame(doc,parent,default_form(doc,parent))
    common_frame, common_error = affine(transform(local,neck_warp),neck)
    rotation = default_form(doc,roll)
    angle = np.deg2rad(float(rotation.get('angle')))
    scale = float(rotation.get('scale'))
    head_parent = scale*np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
    return face, collar, local, to_canvas, residual, common_frame, common_error, head_parent


def add_roll(doc, rotation_id, neck, neck_to_canvas, neutral_neck, influence,
             joint, offsets, degrees, common_frame, head_parent):
    roll = doc.source(rotation_id)
    form = default_form(doc,roll)
    parent_origin = np.array([float(form.get('originX')),float(form.get('originY'))])
    angle = float(form.get('angle'))
    scale = float(form.get('scale'))
    if len(doc.forms(roll)) != 1 or scale <= 0 or any(form.get('isReflect'+axis) != 'false' for axis in 'XY'):
        raise ValueError('A static, unreflected native head rotation frame is required')
    pivot = in_frame(common_frame,joint)
    local_shift = (parent_origin-pivot)@np.linalg.inv(head_parent)
    head = doc.source(HEAD_ID)
    for key,keyform in doc.forms(head):
        doc.apply({'op':'set_form_positions','target':HEAD_ID,'parameters':key,'space':'parent_local',
                   'positions':(points(doc,keyform)+local_shift).tolist()})
    roll_axis = 'ParamAngleZ'
    doc.apply({'op':'set_keyform_grid','target':rotation_id,'keys':{roll_axis:list(HEAD_KEYS)},
               'forms':[{'parameters':{roll_axis:z},'template_parameters':{},
                         'values':{'angle':angle+degrees*z/30, 'scale':scale,
                                   'originX':pivot[0],'originY':pivot[1],
                                   'isReflectX':False,'isReflectY':False}} for z in HEAD_KEYS]})
    canvas_neck = transform(neutral_neck,neck_to_canvas)
    forms = []
    for y in HEAD_KEYS:
        for x in HEAD_KEYS:
            for z in HEAD_KEYS:
                shift = offsets[x,y][1] if x or y else np.zeros(2)
                theta = np.deg2rad(degrees*z/30)
                matrix = np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
                moved = (canvas_neck+shift-joint)@matrix+joint
                local = in_frame(neck_to_canvas,canvas_neck+(moved-canvas_neck)*influence[:,None])
                forms.append({'parameters':dict(zip((*HEAD_AXES,roll_axis),(x,y,z))),
                              'template_parameters':{},'positions':local.tolist()})
    doc.apply({'op':'set_keyform_grid','target':neck,'space':'parent_local',
               'keys':{axis:list(HEAD_KEYS) for axis in (*HEAD_AXES,roll_axis)},'forms':forms})


def operation(stage, source, audit, output):
    cfg = stage.spec
    freeze = stage.freeze
    review_file = verified(cfg['source_review'],stage.rig/'config')
    review = read(review_file)
    if (review['stage'],review['status'],review['model_sha256']) != ('corners','passed',sha(source)):
        raise ValueError('Review the current native face corners before fitting head and neck')
    if review['imagegen']['tool']!='image_gen.imagegen':
        raise ValueError('Native face review lacks ImageGen evidence')
    for item in (review['audit'],review['imagegen']['output'],*review['imagegen']['inputs']):
        verified(item,stage.rig/'config')
    imported = read(verified(cfg['static_joint'],stage.rig))
    rest_record = read(verified(cfg['rest_geometry'],stage.rig))
    if imported['frozen_snapshot'] != freeze or rest_record['frozen_snapshot'] != freeze:
        raise ValueError('The attachment measurements came from another freeze')
    for rec in (imported,rest_record):
        if sha(Path(rec['model']))!=rec['model_sha256']:
            raise ValueError('The measured static geometry source has changed')
    doc = ModelDocument(source)
    if cfg.get('fit_registered_canvas'):
        fit_canvas_body_carriers(doc)
    rotation_id = cfg['head_roll_id']
    face,collar,neck_points,neck_to_canvas,fit_error,common_frame,common_error,head_parent = static_fitting(
        doc,rest_record,rotation_id)
    head_world_basis = head_parent@common_frame[:2]
    roll_form = default_form(doc,doc.source(rotation_id))
    rotation_origin = np.array([float(roll_form.get('originX')),float(roll_form.get('originY'))])
    head_world = np.vstack([head_world_basis, transform(rotation_origin[None,:],common_frame)[0]])
    head_inverse = np.linalg.inv(head_world_basis)
    joint = np.asarray(imported['joint_common_body_pixels'],dtype=float)
    collar_contact = np.asarray(imported['collar_common_body_pixels'],dtype=float)
    head_yaw,head_pitch = cfg['head_angles']
    depth = float(cfg['hair_depth_px'])
    if not 0 < head_yaw <= 30 or not 0 < head_pitch <= 20 or not 0 <= depth <= np.ptp(face[:,0])/2:
        raise ValueError('Head rotation or the authored hair depth is out of range')
    chin_outline = np.asarray(imported['chin_outline_body_pixels'],dtype=float)
    attachment_ids, attachment_weights_ = attachment_weights(doc,FACE_ID,face,np.vstack([joint,chin_outline]))
    hair_root = np.asarray(imported['forehead_hair_attachment_body_pixels'],dtype=float)
    hair_face_ids, hair_face_weights = attachment_weights(doc,FACE_ID,face,np.array([hair_root]))
    hair_tracking = float(cfg['hair_root_tracking'])
    if not 0 <= hair_tracking <= 1:
        raise ValueError('Hair attachment tracking must be a blend weight')
    rest_chin = float(chin_outline[:,1].max())
    neck_lateral = float(cfg['max_neck_lateral_px'])
    chin_travel = float(cfg['chin_vertical_travel_px'])
    if not 0 < neck_lateral <= 6 or not 0 < chin_travel <= 4:
        raise ValueError('Specify a small lateral and vertical attachment budget')
    center = ((collar.min(0)+collar.max(0))/2).tolist()
    transform_plan = [
        {'id':HEAD_ID, 'parameters':HEAD_AXES,'pivot':joint.tolist(),
         'angle_limits':[head_yaw,head_pitch], 'z_offset':depth,'perspective':0},
        {'id':'NativeBodyFollowXY','parameters':HEAD_AXES,'pivot':center,
         'angle_limits':[.8,.5],'z_offset':20,'perspective':0},
        {'id':'NativeBodyXY','parameters':BODY_AXES,'pivot':center,
         'angle_limits':[1.5,.9],'z_offset':20,'perspective':0},
    ]
    for obj in transform_plan:
        identifier = obj['id']
        target = doc.source(identifier)
        if len(doc.forms(target))!=1:
            raise ValueError('A fresh static carrier is required: '+identifier)
        rest = points(doc,default_form(doc,target))
        axes = tuple(obj['parameters'])
        set_xy_grid(doc,identifier,axes,HEAD_KEYS if axes==HEAD_AXES else BODY_KEYS,
                    lambda x,y: rest)
    output.mkdir()
    input_file = output/'NativeRotation_Input.cmo3'
    doc.write_new(input_file)
    rotated, native = stage.native(input_file,'native_body','rotate3d',
                                   objects=transform_plan,output_name='NativeRotation_Output.cmo3')
    doc = ModelDocument(rotated)
    head = doc.source(HEAD_ID)
    compensator = doc.source(FACE_FRAME_ID)
    control = points(doc,default_form(doc,compensator))
    before = warp_frame(doc,head,default_form(doc,head))
    hair_local = in_frame(before,in_frame(head_world,hair_root))

    # Use the native carrier for hair. Remove its squash at the same keys from
    # the face branch, while keeping one shared translation for face and hair.
    original_face = ModelDocument(source)
    face_parent = original_face.source(FACE_FRAME_ID)
    face_frame = warp_frame(original_face,face_parent,default_form(original_face,face_parent))
    anchored_rest = transform(neck_points,neck_to_canvas)
    upper_y = max(joint[1], float(anchored_rest[:,1].min()))
    lower_y = min(collar_contact[1],rest_chin)
    if lower_y-upper_y < 4:
        raise ValueError('Unusable upper and lower neck overlap geometry')
    influence = np.clip((lower_y-anchored_rest[:,1])/(lower_y-upper_y),0,1)
    influence = influence*influence*(3-2*influence)
    offsets = {}
    for (x,y), value in audit.items():
        if x==y==0:
            continue
        tracked = (value[attachment_ids]*attachment_weights_).sum(axis=1)
        movement = tracked[0]-joint
        chin_motion = tracked[1:,1].max()-rest_chin
        # Keep the pitch shapes generated for the face and limit the amount of
        # neck revealed below the chin. Fade the neck correction under the jaw.
        target_chin_motion = -chin_travel*y/30
        delta = np.array([np.clip(movement[0],-neck_lateral,neck_lateral)-movement[0],
                          target_chin_motion-chin_motion])
        offsets[x,y] = (movement, movement+delta)

    x_axis, y_axis = HEAD_AXES
    face_offsets = {}
    hair_correction = {}
    for key,form in doc.forms(head):
        x,y = key[x_axis],key[y_axis]
        if x==y==0:
            continue
        movement, remaining = offsets[x,y]
        head_shift = remaining-movement
        face_offsets[x,y] = head_shift@head_inverse
        native_hair = transform(transform(hair_local[None,:],warp_frame(doc,head,form)),head_world)[0]
        native_forehead = (audit[x,y][hair_face_ids]*hair_face_weights).sum(axis=1)[0]
        delta = (native_forehead-native_hair)*hair_tracking
        hair_correction[x,y] = delta.tolist()
        doc.apply({'op':'set_form_positions','target':HEAD_ID,'parameters':key,
                   'space':'parent_local','positions':(points(doc,form)+(head_shift+delta)@head_inverse).tolist()})

    def face_positions(x,y):
        if x==y==0:
            return control
        current = warp_frame(doc,head,doc.select_forms(head,{x_axis:x,y_axis:y})[0])
        original = transform(transform(control,face_frame),before)
        return in_frame(current,original+face_offsets[x,y])

    set_xy_grid(doc,FACE_FRAME_ID,HEAD_AXES,HEAD_KEYS,face_positions)
    roll_angle = float(cfg.get('roll_degrees',0))
    if not 0<=roll_angle<=10:
        raise ValueError('Unsupported planar head tilt')
    if roll_angle:
        add_roll(doc,rotation_id,NECK_ID,neck_to_canvas,neck_points,influence,
                 joint,offsets,roll_angle,common_frame,head_parent)
    else:
        def neck_positions(x,y):
            if x==y==0:
                return neck_points
            return in_frame(neck_to_canvas,anchored_rest+influence[:,None]*offsets[x,y][1])
        set_xy_grid(doc,NECK_ID,HEAD_AXES,HEAD_KEYS,neck_positions)
    # Taper both body carriers to zero below the waist to hold foot placement.
    for name in ('NativeBodyXY','NativeBodyFollowXY'):
        root = doc.source(name)
        rest = points(doc,default_form(doc,root))
        if name == 'NativeBodyXY':
            y_pixels = rest[:,1]
        else:
            body = doc.source('NativeBodyXY')
            body_to_canvas = warp_frame(doc, body, default_form(doc, body))
            y_pixels = transform(rest, body_to_canvas)[:,1]
        fraction = np.clip((y_pixels-cfg['body_full_height'])/(cfg['body_fixed_height']-cfg['body_full_height']),0,1)
        weight = 1-fraction*fraction*(3-2*fraction)
        for key,form in doc.forms(root):
            moved = points(doc,form)
            doc.apply({'op':'set_form_positions','target':name,'parameters':key,'space':'parent_local',
                       'positions':(rest+(moved-rest)*weight[:,None]).tolist()})
    authored = output/'HeadNeck_Authored.cmo3'
    doc.write_new(authored)
    save_spec = output/'save.json'
    write(save_spec,{'operations':[]})
    model = output/'HeadNeck.cmo3'
    run_native([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',save_spec,
                '--output',model,'--heap-gb',8],output/'save.log')
    verified(cfg['source'],stage.rig)
    if verify_frozen_docs() != freeze:
        raise ValueError('Frozen requirements changed while saving the rig')
    write(output/'binding.json',{'stage':'head_motion','status':'pending_visual_review',
          'source':artifact(source),'model':artifact(model),'frozen_snapshot':freeze,
          'native_rotation':native,'neck_frame_fit_px':fit_error,'common_frame_fit_px':common_error,
          'joint_canvas':joint.tolist(),'collar_canvas':collar_contact.tolist(),'roll_degrees':roll_angle,
          'neutral_chin_y':rest_chin,'neck_correction_falls_to_zero_at_y':lower_y,
          'max_neck_lateral_px':neck_lateral,'chin_vertical_travel_px':chin_travel,
          'forehead_hair_anchor':hair_root.tolist(),'hair_root_tracking':hair_tracking,
          'hair_root_corrections':[{'xy':[x,y],'canvas_delta':d} for (x,y),d in hair_correction.items()],
          'neck_motion':[{ 'xy':[x,y], 'upper_canvas_delta':remaining.tolist(),
                           'unconstrained_face_delta':movement.tolist()}
                         for (x,y),(movement,remaining) in offsets.items() if x or y],
          'user_acceptance':False})
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    parser.add_argument('--replay',metavar='VERSION',help='Save a separate run with the same reviewed inputs')
    args = parser.parse_args()
    stage = Stage(args.spec.resolve())
    for item in stage.spec['tools']:
        verified(item,ROOT/'tools')
    if args.replay:
        if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,31}',args.replay):
            parser.error('Choose a version name using lowercase ASCII letters, digits, hyphens or underscores')
        config = stage.config.with_stem(f'{stage.config.stem}_{args.replay}')
        output = Path(stage.spec['output']).with_name(Path(stage.spec['output']).name+'_'+args.replay)
        if output.exists():
            raise FileExistsError(output)
        with config.open('x',encoding='utf-8') as stream:
            json.dump({**stage.spec,'output':str(output)},stream,indent=2,ensure_ascii=False)
            stream.write('\n')
        stage = Stage(config)
    source = verified(stage.spec['source'],stage.rig)
    result = stage.spec['output']
    output = Path(result).resolve()
    if output.parent != stage.rig or not output.name.startswith('native_autoface_'):
        raise ValueError('Expected a versioned head motion output')
    coordinates = read(verified(stage.spec['face_key_geometry'],stage.rig/'config'))
    if coordinates['model_sha256'] != sha(source):
        raise ValueError('Geometry must come from the current native face keys')
    audit = {(row['x'],row['y']):np.asarray(next(mesh['positions'] for mesh in row['geometry']
              if mesh['id']==FACE_ID)).reshape(-1,2) for row in coordinates['states'].values()
              if row['x'] in HEAD_KEYS and row['y'] in HEAD_KEYS}
    if set(audit)!={(x,y) for x in HEAD_KEYS for y in HEAD_KEYS}:
        raise ValueError('Native face geometry is required at all nine keys')
    print(operation(stage,source,audit,output))


if __name__ == '__main__':
    main()
