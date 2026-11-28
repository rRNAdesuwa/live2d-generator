"""Bind one project's own nine-view materials in native Cubism, step by step.

Subcommands publish one stage each: compact source meshes, a new static deformer
hierarchy, real XY direction keyforms plus this project's bounded motion keys,
native offscreen direction blending, physics and the native SDK export.

Nothing here reuses another character's skeleton, binding spec or physics: the
deformer tree, slot parents and amplitudes come from the project rig spec, and
every image source is the project's own prepared direction layer. Source pixels
are never regenerated, and no user-interface input is simulated.
"""
from pathlib import Path
import argparse, hashlib, json, math, subprocess, sys
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from cubism_doc_api import ModelDocument
from cubism_contour_keyforms import profile, fit, FIT_MODES


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def run(args, log):
    with Path(log).open('x', encoding='utf-8') as handle:
        done = subprocess.run([sys.executable, '-B', *[str(a) for a in args]], cwd=ROOT,
                              stdout=handle, stderr=subprocess.STDOUT)
    if done.returncode:
        raise RuntimeError('Native stage failed; see ' + str(log))


def load(materials_path, spec_path, model_path):
    return read(materials_path), read(spec_path), Path(model_path)


# ------------------------------------------------------------ shared helpers
def uuid_name(doc):
    mapping = {}
    for source in doc.sources:
        if source.tag in ('CRotationDeformerSource', 'CWarpDeformerSource'):
            guid = doc.source_guid(source)
            if guid is not None:
                mapping[guid.get('uuid')] = doc.source_id(source)
    return mapping


def deformer_parent(doc, mesh, names):
    reference = doc.named(mesh, 'targetDeformerGuid', 'CDeformerGuid')
    if reference is None:
        return None
    resolved = doc.resolve(reference)
    node = resolved if resolved is not None else reference
    return names.get(node.get('uuid'))


def form_positions(doc, node):
    return np.fromstring(doc.field(node, 'positions').text, sep=' ').reshape(-1, 2)


def local_affine(doc, mesh_id):
    """Fit the exact affine from published source pixels to a mesh parent frame."""
    doc_source = doc.source(mesh_id)
    pixels = np.fromstring(doc.field(doc_source, 'positions').text, sep=' ').reshape(-1, 2)
    local = form_positions(doc, doc.forms(doc_source)[0][1])
    basis = np.c_[pixels, np.ones(len(pixels))]
    matrix, *_ = np.linalg.lstsq(basis, local, rcond=None)
    residual = float(np.max(np.abs(basis @ matrix - local)))
    # The installed native preserving converter stores float32 document units, so
    # a long limb keeps a sub-hundredth-pixel residual; anything larger is a real
    # non-affine parent frame and must stop the stage.
    if residual > 1e-3:
        raise ValueError('Mesh parent frame is not affine: ' + mesh_id + ' residual=' + str(residual))
    return np.vstack([matrix.T, [0.0, 0.0, 1.0]])


def frame_of(doc, deformer, rows, slot_bone, unit):
    """Canvas-to-parent affine for a new deformer, from its own sibling meshes."""
    if deformer['parent'] == 'PurpleRoot_Warp':
        return np.array([[1.0 / unit, 0.0, 0.0], [0.0, 1.0 / unit, 0.0], [0.0, 0.0, 1.0]])
    for row in rows:
        if slot_bone[row['slot']] == deformer['parent']:
            return local_affine(doc, row['artmesh_id'])
    raise ValueError('No sibling mesh to measure the parent frame of ' + deformer['id'])


def to_parent(frame, points):
    return (np.c_[points, np.ones(len(points))] @ frame.T)[:, :2]


def to_canvas(frame, points):
    inverse = np.linalg.inv(frame)
    return (np.c_[points, np.ones(len(points))] @ inverse.T)[:, :2]


def rotate(points, degrees, center):
    theta = math.radians(degrees)
    shift = points - np.asarray(center)
    cos, sin = math.cos(theta), math.sin(theta)
    return np.c_[shift[:, 0] * cos - shift[:, 1] * sin,
                 shift[:, 0] * sin + shift[:, 1] * cos] + np.asarray(center)


# ---------------------------------------------------------------- mesh stage
def mesh_stage(materials_path, spec_path, model, out_dir):
    materials, spec, model = load(materials_path, spec_path, model)
    doc = ModelDocument(model)
    present = {doc.source_id(s) for s in doc.sources if s.tag == 'CArtMeshSource'}
    expected = {row['artmesh_id'] for row in materials['layers']}
    if present != expected:
        raise ValueError('Imported ArtMeshes do not match the prepared materials')
    meshes = []
    for row in materials['layers']:
        x0, y0, x1, y1 = row['alpha_bbox']
        width, height = x1 - x0, y1 - y0
        if width < 1 or height < 1:
            raise ValueError('Empty published source: ' + row['artmesh_id'])
        divisions = [max(2, min(32, int(math.ceil(width / 24)))),
                     max(2, min(32, int(math.ceil(height / 24))))]
        meshes.append({'target': row['artmesh_id'], 'rect': [x0, y0, width, height],
                       'divisions': divisions})
    spec_out = out_dir / 'mesh_grids.json'
    save(spec_out, {'meshes': meshes})
    result = out_dir / 'purple_02_gridded.cmo3'
    run([ROOT / 'tools/cubism_compact_mesh.py', model, '--spec', spec_out, '--output', result],
        out_dir / 'mesh_driver.log')
    receipt = {'stage': 'mesh', 'source_model': str(model), 'source_model_sha256': sha(model),
               'output': str(result), 'output_sha256': sha(result),
               'spec': str(spec_out), 'spec_sha256': sha(spec_out), 'meshes': len(meshes),
               'vertex_total': sum((m['divisions'][0] + 1) * (m['divisions'][1] + 1) for m in meshes),
               'method': 'Explicit rectangular grid inside each own published alpha bounding box;'
                         ' UV and parent placement stay affine; no source pixels changed.'}
    save(out_dir / 'mesh_receipt.json', receipt)
    print(json.dumps({k: receipt[k] for k in ('stage', 'output', 'meshes', 'vertex_total')}, ensure_ascii=False))
    return receipt


# ----------------------------------------------------------- hierarchy stage
def creation_frames(spec, unit):
    """Resolve each new deformer's creation arguments into its parent frame.

    The installed editor keeps a warp child frame equal to its parent frame, while
    a rotation child frame is the parent frame translated to the pivot and scaled
    to model pixels. The spec keeps human canvas pixels; this resolves them.
    """
    # Measured from the installed editor: a rotation origin is stored in canvas
    # units (canvas pixels / 1280) and its child frame becomes canvas pixels
    # translated to that pivot; a warp keeps its rect in the parent frame and its
    # own child frame is the canvas unit frame again.
    frames = {'PurpleRoot_Warp': {'units': 'unit', 'offset': (0.0, 0.0)}}
    resolved = {}
    for deformer in spec['deformers']:
        parent = frames[deformer['parent']]
        if deformer['type'] == 'rotation':
            resolved[deformer['id']] = {'origin': [float(deformer['origin'][0]) / unit,
                                                   float(deformer['origin'][1]) / unit]}
            frames[deformer['id']] = {'units': 'pixels',
                                      'offset': (float(deformer['origin'][0]),
                                                 float(deformer['origin'][1]))}
        elif deformer['type'] == 'warp':
            x, y, width, height = [float(value) for value in deformer['rect']]
            if parent['units'] == 'unit':
                rect = [x / unit, y / unit, width / unit, height / unit]
            else:
                rect = [x - parent['offset'][0], y - parent['offset'][1], width, height]
            resolved[deformer['id']] = {'rect': rect}
            frames[deformer['id']] = {'units': 'unit', 'offset': (0.0, 0.0)}
        else:
            raise ValueError('Unknown deformer type: ' + deformer['type'])
    return resolved


def hierarchy_stage(materials_path, spec_path, model, out_dir):
    materials, spec, model = load(materials_path, spec_path, model)
    unit = float(materials['canvas'][0])
    resolved = creation_frames(spec, unit)
    operations = []
    for deformer in spec['deformers']:
        if deformer['type'] == 'rotation':
            operation = {'op': 'create_rotation', 'id': deformer['id'], 'name': deformer['id'],
                         'part': '__RootPart__', 'parent': deformer['parent'],
                         'origin': resolved[deformer['id']]['origin'],
                         'angle': float(deformer.get('angle', 0)),
                         'scale': float(deformer.get('scale', 1))}
        elif deformer['type'] == 'warp':
            bezier = deformer.get('bezier', [3, 2])
            operation = {'op': 'create_warp', 'id': deformer['id'], 'name': deformer['id'],
                         'part': '__RootPart__', 'parent': deformer['parent'],
                         'rect': resolved[deformer['id']]['rect'],
                         'bezier': bezier, 'divisions': [4 * bezier[0], 4 * bezier[1]]}
        else:
            raise ValueError('Unknown deformer type: ' + deformer['type'])
        operations.append(operation)
    bones = spec['slot_bone']
    for slot in materials['slots']:
        if slot not in bones:
            raise ValueError('Slot has no deformer parent: ' + slot)
    for row in materials['layers']:
        operations.append({'op': 'reparent_preserve', 'target': row['artmesh_id'],
                           'parent': bones[row['slot']]})
    spec_out = out_dir / 'hierarchy.json'
    save(spec_out, {'operations': operations})
    result = out_dir / 'purple_02_static.cmo3'
    run([ROOT / 'tools/cubism_native_hierarchy.py', model, '--spec', spec_out, '--output', result,
         '--heap-gb', '12', '--timeout-seconds', '1800'], out_dir / 'hierarchy_driver.log')

    doc = ModelDocument(result)
    names = uuid_name(doc)
    wrong = []
    for row in materials['layers']:
        source = doc.source(row['artmesh_id'])
        parent = deformer_parent(doc, source, names)
        if parent != bones[row['slot']] or len(doc.forms(source)) != 1:
            wrong.append({'artmesh': row['artmesh_id'], 'parent': parent,
                          'expected': bones[row['slot']], 'forms': len(doc.forms(source))})
    if wrong:
        raise ValueError('Native reparenting readback failed: ' + json.dumps(wrong[:5]))
    unit = float(materials['canvas'][0])
    frames, control_extents = {}, {}
    for deformer in spec['deformers']:
        frame = frame_of(doc, deformer, materials['layers'], bones, unit)
        linear = frame[:2, :2]
        frames[deformer['id']] = {'affine': frame.round(6).tolist(), 'residual_ok': True}
        if deformer['type'] == 'warp':
            warp = doc.source(deformer['id'])
            base = form_positions(doc, doc.forms(warp)[0][1])
            extents = to_canvas(frame, base)
            control_extents[deformer['id']] = [float(np.floor(extents[:, 0].min())),
                                               float(np.floor(extents[:, 1].min())),
                                               float(np.ceil(extents[:, 0].max())),
                                               float(np.ceil(extents[:, 1].max()))]
            if not (abs(control_extents[deformer['id']][0]) <= 2 and abs(control_extents[deformer['id']][1]) <= 2
                    and abs(control_extents[deformer['id']][2] - unit) <= 2
                    and abs(control_extents[deformer['id']][3] - unit) <= 2):
                raise ValueError('Warp control grid does not cover the canvas: ' + deformer['id'])
    receipt = {'stage': 'hierarchy', 'source_model': str(model), 'source_model_sha256': sha(model),
               'output': str(result), 'output_sha256': sha(result),
               'spec': str(spec_out), 'spec_sha256': sha(spec_out),
               'created': [d['id'] for d in spec['deformers']],
               'branches_reparented': len(materials['layers']), 'frames': frames,
               'warp_control_canvas_extents': control_extents,
               'readback': 'Each branch owns exactly one static keyform under its slot deformer and'
                           ' each warp control grid spans the full 1280 canvas frame.',
               'method': 'Installed native deformer creation plus preserving hierarchy conversion.'}
    save(out_dir / 'hierarchy_receipt.json', receipt)
    print(json.dumps({'stage': 'hierarchy', 'output': str(result), 'created': receipt['created'],
                      'warp_control_canvas_extents': control_extents}, ensure_ascii=False))
    return receipt


# -------------------------------------------------------------- author stage
HEAD_KEYS = {'ParamAngleX': [-30, 0, 30], 'ParamAngleY': [-20, 0, 20]}


def head_transform(points, yaw, pitch, center):
    tx = (yaw / 30.0) * 6.0
    ty = (pitch / 20.0) * 4.0
    sx = 1.0 - 0.04 * abs(yaw) / 30.0
    sy = 1.0 - 0.04 * abs(pitch) / 20.0
    return np.c_[center[0] + (points[:, 0] - center[0]) * sx + tx,
                 center[1] + (points[:, 1] - center[1]) * sy + ty]


def body_transform(points, body_x, body_z, waist_y=480.0, center_x=640.0):
    weight = np.clip((700.0 - points[:, 1]) / (700.0 - waist_y), 0.0, 1.0)
    rotated = rotate(points, (body_z / 3.0) * 3.0, (center_x, waist_y))
    rotate_weight = weight[:, None]
    blended = points + (rotated - points) * rotate_weight
    blended[:, 0] += (body_x / 3.0) * 4.0 * weight
    return blended


def skirt_transform(points, amount):
    weight = np.clip((points[:, 1] - 620.0) / (1240.0 - 620.0), 0.0, 1.0)
    result = points.copy()
    result[:, 0] += amount * 12.0 * weight
    return result


def author_stage(materials_path, spec_path, model, out_dir):
    materials, spec, model = load(materials_path, spec_path, model)
    doc = ModelDocument(model)
    unit = float(materials['canvas'][0])
    rows = materials['layers']
    bones = spec['slot_bone']
    changes = []
    # 1. Real parameter ranges from the project motion snapshot.
    for pid, limits in (('ParamAngleY', (-20, 20)), ('ParamAngleZ', (-10, 10)),
                        ('ParamBodyAngleX', (-3, 3)), ('ParamBodyAngleZ', (-3, 3))):
        changes += doc.apply({'op': 'set_parameter', 'parameter': pid,
                              'values': {'minValue': limits[0], 'maxValue': limits[1],
                                         'defaultValue': 0.0}})
    for parameter in spec['parameters']:
        if parameter['id'] in doc.parameters:
            continue
        changes += doc.apply({'op': 'create_parameter', 'parameter': parameter['id'],
                              'name': parameter['id'], 'minValue': parameter['min'],
                              'maxValue': parameter['max'], 'defaultValue': parameter['default'],
                              'after': 'ParamHairBack'})
    # 2. One semantic Part per slot, so classification and stacking are explicit.
    for slot in materials['slots']:
        doc.apply({'op': 'create_part', 'id': 'Group_' + slot, 'name': slot,
                   'parent': '__RootPart__'})
        for row in rows:
            if row['slot'] == slot:
                doc.apply({'op': 'set_parent_part', 'target': row['artmesh_id'],
                           'parent': 'Group_' + slot})
    # 3. Real XY direction keyforms: own image only at its own node.
    profiles = {row['artmesh_id']: profile(row['image']) for row in rows}
    by_key = {(row['pose'], row['slot']): row for row in rows}
    pose_by_cell = {(pose['yaw'], pose['pitch']): pose['id'] for pose in materials['poses']}
    geometry = {'bounded_contour': 0, 'affine_fallback': 0, 'own_node_native': 0}
    for row in rows:
        source = doc.source(row['artmesh_id'])
        own = form_positions(doc, doc.forms(source)[0][1])
        own_x, own_y = row['parameters']['ParamAngleX'], row['parameters']['ParamAngleY']
        cells = []
        for axis_y in HEAD_KEYS['ParamAngleY']:
            for axis_x in HEAD_KEYS['ParamAngleX']:
                is_own = axis_x == own_x and axis_y == own_y
                cell = {'parameters': {'ParamAngleX': axis_x, 'ParamAngleY': axis_y},
                        'template_parameters': {}, 'opacity': 1.0 if is_own else 0.0,
                        'draw_order': row['draw_order']}
                if is_own:
                    cell['positions'] = own.tolist()
                    geometry['own_node_native'] += 1
                else:
                    target_row = by_key.get((pose_by_cell[(axis_x, axis_y)], row['slot']))
                    if target_row is not None and profiles[row['artmesh_id']] and profiles[target_row['artmesh_id']]:
                        cell['positions'] = fit(doc, source, profiles[row['artmesh_id']],
                                                profiles[target_row['artmesh_id']])
                cells.append(cell)
        doc.apply({'op': 'set_keyform_grid', 'target': row['artmesh_id'], 'space': 'parent_local',
                   'keys': HEAD_KEYS, 'forms': cells})
    # 4. This project's own bounded motion keys on its own deformers.
    control_report = []
    for control in spec['controls']:
        target = doc.source(control['target'])
        frame = frame_of(doc, next(d for d in spec['deformers'] if d['id'] == control['target']),
                         rows, bones, unit)
        keys = {pid: [float(v) for v in values] for pid, values in control['keys'].items()}
        forms = []
        combinations = [(x, y) for y in keys[list(keys)[1]] for x in keys[list(keys)[0]]] \
            if len(keys) == 2 else [(value,) for value in keys[list(keys)[0]]]
        if control['kind'] == 'rotation':
            base = doc.forms(target)[0][1]
            base_angle = float(base.get('angle', 0))
            base_origin = to_canvas(frame, np.array([[float(base.get('originX', 0)),
                                                      float(base.get('originY', 0))]]))[0]
            base_scale = float(base.get('scale', 1))
            for values in combinations:
                pairs = dict(zip(keys, values))
                delta_origin = np.zeros(2)
                angle = base_angle
                if control['target'] == 'Rig_Neck':
                    angle += 1.5 * pairs.get('ParamAngleZ', 0) / 10.0
                    delta_origin[1] -= 1.5 * pairs.get('ParamBreath', 0)
                elif control['target'] == 'Rig_EyeGaze':
                    delta_origin[0] += 2.5 * pairs.get('ParamEyeBallX', 0)
                    delta_origin[1] -= 2.0 * pairs.get('ParamEyeBallY', 0)
                elif control['target'] == 'Rig_HairFront':
                    angle += 2.0 * pairs.get('ParamAngleZ', 0) / 10.0 + 5.0 * pairs.get('ParamHairFront', 0)
                elif control['target'] == 'Rig_BackTail':
                    angle += 3.0 * pairs.get('ParamAngleZ', 0) / 10.0 + 6.0 * pairs.get('ParamHairBack', 0)
                elif control['target'] == 'Rig_ArmWarp':
                    angle += 3.0 * pairs.get('ParamArm', 0)
                else:
                    raise ValueError('Unknown rotation control: ' + control['target'])
                origin = to_parent(frame, (base_origin + delta_origin)[None, :])[0]
                forms.append({'parameters': pairs, 'template_parameters': {},
                              'values': {'angle': angle, 'originX': float(origin[0]),
                                         'originY': float(origin[1]), 'scale': base_scale}})
        else:
            base = form_positions(doc, doc.forms(target)[0][1])
            canvas_points = to_canvas(frame, base)
            for values in combinations:
                pairs = dict(zip(keys, values))
                if control['kind'] == 'head_warp':
                    moved = head_transform(canvas_points, pairs['ParamAngleX'], pairs['ParamAngleY'],
                                           spec['head_center'])
                elif control['kind'] == 'body_warp':
                    moved = body_transform(canvas_points, pairs['ParamBodyAngleX'],
                                           pairs['ParamBodyAngleZ'])
                elif control['kind'] == 'skirt_warp':
                    moved = skirt_transform(canvas_points, pairs['ParamSkirt'])
                else:
                    raise ValueError('Unknown warp control: ' + control['kind'])
                forms.append({'parameters': pairs, 'template_parameters': {},
                              'positions': to_parent(frame, moved).tolist()})
        doc.apply({'op': 'set_keyform_grid', 'target': control['target'], 'space': 'parent_local',
                   'keys': keys, 'forms': forms})
        control_report.append({'target': control['target'], 'kind': control['kind'],
                               'keys': control['keys'], 'forms': len(forms),
                               'mapping': control['mapping']})
    bound = out_dir / 'purple_02_bound.cmo3'
    doc.write_new(bound)
    receipt = {'stage': 'author', 'source_model': str(model), 'source_model_sha256': sha(model),
               'output': str(bound), 'output_sha256': sha(bound),
               'parameters': {p['id']: [p['min'], p['max'], p['default']] for p in spec['parameters']},
               'direction_keyforms': len(rows) * 9, 'source_branches': len(rows),
               'transition_geometry': geometry,
               'transition_method': 'Own node keeps the native imported geometry; every other node'
                                    ' follows the same slot own silhouette of that direction, with the'
                                    ' measured positive bbox-affine fallback. Texture pixels unchanged.',
               'controls': control_report,
               'unsupported': spec['unsupported']}
    save(out_dir / 'author_receipt.json', receipt)
    print(json.dumps({k: receipt[k] for k in ('stage', 'output', 'direction_keyforms', 'controls')},
                     ensure_ascii=False))
    return receipt


# --------------------------------------------------------------- blend stage
def blend_stage(materials_path, model, out_dir):
    result = out_dir / 'purple_02_blended.cmo3'
    run([ROOT / 'tools/cubism_direction_blend.py', model, '--materials', materials_path,
         '--output', result], out_dir / 'blend_driver.log')
    receipt = {'stage': 'blend', 'output': str(result), 'output_sha256': sha(result),
               'record': str(result.with_suffix('.blend.json'))}
    print(json.dumps(receipt, ensure_ascii=False))
    return receipt


# ------------------------------------------------------------- physics stage
def physics_document():
    def vertex(x, y, mobility, delay, acceleration, radius):
        return {'Position': {'X': x, 'Y': y}, 'Mobility': mobility, 'Delay': delay,
                'Acceleration': acceleration, 'Radius': radius}

    def setting(identifier, name, inputs, output, scale, radius_scale):
        return {'Id': identifier,
                'Input': inputs,
                'Output': [{'Destination': {'Target': 'Parameter', 'Id': output},
                            'VertexIndex': 2, 'Scale': scale, 'Weight': 100,
                            'Type': 'Angle', 'Reflect': False}],
                'Vertices': [vertex(0, 0, 1, 1, 1, 0),
                             vertex(0, 12 * radius_scale, 1, 2, 1.4, 12 * radius_scale),
                             vertex(0, 15 * radius_scale, 1, 3, 1.6, 15 * radius_scale)],
                'Normalization': {'Position': {'Minimum': -10, 'Default': 0, 'Maximum': 10},
                                  'Angle': {'Minimum': -10, 'Default': 0, 'Maximum': 10}}}

    settings = [
        setting('PhysicsSetting1', 'Back hair and tail', [
            {'Source': {'Target': 'Parameter', 'Id': 'ParamAngleX'}, 'Weight': 60, 'Type': 'X', 'Reflect': False},
            {'Source': {'Target': 'Parameter', 'Id': 'ParamAngleY'}, 'Weight': 20, 'Type': 'Y', 'Reflect': False},
            {'Source': {'Target': 'Parameter', 'Id': 'ParamAngleZ'}, 'Weight': 40, 'Type': 'Angle', 'Reflect': False},
            {'Source': {'Target': 'Parameter', 'Id': 'ParamBodyAngleX'}, 'Weight': 30, 'Type': 'X', 'Reflect': False}],
            'ParamHairBack', 8, 1.0),
        setting('PhysicsSetting2', 'Front hair', [
            {'Source': {'Target': 'Parameter', 'Id': 'ParamAngleX'}, 'Weight': 40, 'Type': 'X', 'Reflect': False},
            {'Source': {'Target': 'Parameter', 'Id': 'ParamAngleZ'}, 'Weight': 30, 'Type': 'Angle', 'Reflect': False}],
            'ParamHairFront', 6, 0.8),
        setting('PhysicsSetting3', 'Skirt hem', [
            {'Source': {'Target': 'Parameter', 'Id': 'ParamBodyAngleX'}, 'Weight': 70, 'Type': 'X', 'Reflect': False},
            {'Source': {'Target': 'Parameter', 'Id': 'ParamBodyAngleZ'}, 'Weight': 40, 'Type': 'Angle', 'Reflect': False},
            {'Source': {'Target': 'Parameter', 'Id': 'ParamBreath'}, 'Weight': 20, 'Type': 'Y', 'Reflect': False}],
            'ParamSkirt', 6, 1.2)]
    document = {'Version': 3,
                'Meta': {'PhysicsSettingCount': len(settings),
                         'TotalInputCount': sum(len(s['Input']) for s in settings),
                         'TotalOutputCount': sum(len(s['Output']) for s in settings),
                         'VertexCount': sum(len(s['Vertices']) for s in settings),
                         'EffectiveForces': {'Gravity': {'X': 0, 'Y': -1}, 'Wind': {'X': 0, 'Y': 0}},
                         'PhysicsDictionary': [{'Id': s['Id'], 'Name': s['Id'] + ' ' + s['Id']} for s in settings],
                         'Fps': 30},
                'PhysicsSettings': settings}
    for s, source in zip(document['Meta']['PhysicsDictionary'], settings):
        s['Name'] = source['Id']
    return document


def physics_stage(model, out_dir):
    document = physics_document()
    path = out_dir / 'purple_02_physics3.json'
    save(path, document)
    result = out_dir / 'purple_02_physics.cmo3'
    run([ROOT / 'tools/cubism_physics_import.py', model, '--physics', path, '--output', result,
         '--heap-gb', '12', '--timeout-seconds', '900'], out_dir / 'physics_driver.log')
    receipt = {'stage': 'physics', 'output': str(result), 'output_sha256': sha(result),
               'physics': str(path), 'physics_sha256': sha(path),
               'settings': len(document['PhysicsSettings']),
               'note': 'Inputs are the head and body controls; outputs drive this project own'
                       ' ParamHairBack, ParamHairFront and ParamSkirt keyforms.'}
    save(out_dir / 'physics_receipt.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False))
    return receipt


# -------------------------------------------------------------- export stage
def export_stage(model, out_dir, pixels_per_unit):
    target = out_dir / 'sdk'
    run([ROOT / 'tools/cubism_native_export.py', model, '--output-dir', target,
         '--pixels-per-unit', pixels_per_unit, '--heap-gb', '12', '--timeout-seconds', '1800'],
        out_dir / 'export_driver.log')
    receipt = {'stage': 'export', 'model': str(model), 'model_sha256': sha(model),
               'sdk': str(target), 'pixels_per_unit': pixels_per_unit}
    save(out_dir / 'export_receipt.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False))
    return receipt


STAGES = {'mesh': mesh_stage, 'hierarchy': hierarchy_stage, 'author': author_stage}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    for name in ('mesh', 'hierarchy', 'author'):
        item = sub.add_parser(name)
        item.add_argument('--materials', required=True, type=Path)
        item.add_argument('--rig-spec', required=True, type=Path)
        item.add_argument('--model', required=True, type=Path)
        item.add_argument('--out', required=True, type=Path)
    blend = sub.add_parser('blend')
    blend.add_argument('--materials', required=True, type=Path)
    blend.add_argument('--model', required=True, type=Path)
    blend.add_argument('--out', required=True, type=Path)
    physics = sub.add_parser('physics')
    physics.add_argument('--model', required=True, type=Path)
    physics.add_argument('--out', required=True, type=Path)
    export = sub.add_parser('export')
    export.add_argument('--model', required=True, type=Path)
    export.add_argument('--out', required=True, type=Path)
    export.add_argument('--pixels-per-unit', type=int, default=1280)
    a = parser.parse_args()
    if a.stage in ('mesh', 'hierarchy', 'author'):
        STAGES[a.stage](a.materials.resolve(), a.rig_spec.resolve(), a.model.resolve(), a.out.resolve())
    elif a.stage == 'blend':
        blend_stage(a.materials.resolve(), a.model.resolve(), a.out.resolve())
    elif a.stage == 'physics':
        physics_stage(a.model.resolve(), a.out.resolve())
    else:
        export_stage(a.model.resolve(), a.out.resolve(), a.pixels_per_unit)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
