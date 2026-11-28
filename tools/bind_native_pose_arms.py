"""Bind native pose-arm branches and bounded root-preserving planar motion."""
from pathlib import Path
import argparse
import itertools
import json
import math
import shutil

import numpy as np

from bind_native_expressions import mapped, pts, run, save, sha
from cubism_doc_api import ModelDocument
from cubism_compact_mesh import apply as compact
from frozen_docs import verify_frozen_docs

ROOT = Path(__file__).resolve().parents[1]
POSE_KEYS = [0, .499, .5, 1, 1.499, 1.5, 2, 2.499, 2.5, 3]
ROOTS = {'LEFT': [691.9145299145299, 300.0], 'RIGHT': [560.7674418604652, 299.0]}


def arm_parent_mapping(document, side):
    source = document.source('Native_handwear_' + side)
    parent = document.source('Rotation3' if side == 'LEFT' else 'Rotation4')
    if parent.tag != 'CRotationDeformerSource' or len(document.forms(parent)) != 1:
        raise ValueError('Unexpected animated/non-rotation arm frame')
    native, local = pts(document, source), pts(document, document.forms(source)[0][1])
    basis = np.c_[native, np.ones(len(native))]
    matrix = np.linalg.lstsq(basis, local, rcond=None)[0]
    error = float(np.max(abs(basis @ matrix - local)))
    scales = np.linalg.svd(matrix[:2], compute_uv=False)
    if error > .001 or np.any(abs(scales - 1) > .001):
        raise ValueError('Cannot recover the measured pixel-offset arm frame')
    return matrix, {'side': side, 'max_residual_parent_pixels': error,
                    'parent_units_per_native_pixel': scales.tolist(),
                    'neutral_existing_arm_positions_preserved': True}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def pose_index(value):
    return min(3, int(math.floor(value + .5)))


def swing(points, side, value):
    root = np.asarray(ROOTS[side])
    vectors = points - root
    radius = np.linalg.norm(vectors, axis=1)
    weight = np.clip((radius - 40) / 60, 0, 1)
    weight = weight * weight * (3 - 2 * weight)
    # Body roll is already bounded by 3 degrees. Two additional planar degrees
    # keep the combined conservative envelope at 5; no out-of-plane turn added.
    theta = np.deg2rad(2 * value * (-1 if side == 'LEFT' else 1)) * weight
    c, s = np.cos(theta), np.sin(theta)
    return root + np.c_[vectors[:, 0] * c - vectors[:, 1] * s,
                       vectors[:, 0] * s + vectors[:, 1] * c]


def gesture_motion(pose, duration, amplitude):
    times = np.linspace(0, duration, round(duration * 30) + 1)
    curves = [{'Target': 'Parameter', 'Id': 'ParamArmPose', 'Segments': [0, pose, 0, duration, pose]}]
    for side in ['L', 'R']:
        segments = [0, 0]
        for t in times[1:]:
            value = amplitude * math.sin(2 * math.pi * float(t) / duration)
            if pose in [1, 2] and side == 'L':
                value = 0
            segments += [0, float(t), float(value)]
        curves.append({'Target': 'Parameter', 'Id': 'ParamArm' + side, 'Segments': segments})
    return {'Version': 3, 'Meta': {'Duration': duration, 'Fps': 30, 'Loop': True,
                                  'FadeInTime': 0, 'FadeOutTime': 0,
                                  'AreBeziersRestricted': True, 'CurveCount': 3,
                                  'TotalSegmentCount': 1 + 2 * (len(times)-1),
                                  'TotalPointCount': 2 + 2 * len(times),
                                  'UserDataCount': 0, 'TotalUserDataSize': 0},
            'Curves': curves, 'UserData': []}


def main(spec_path):
    spec = read(spec_path)
    if spec.get('scope') != 'single_front_native_20261113_character_only':
        raise ValueError('The measured shoulder roots are not a universal template')
    freeze = verify_frozen_docs()
    if spec['frozen_snapshot'] != freeze or spec['bind_tool_sha256'] != sha(Path(__file__)):
        raise ValueError('Frozen rules or binding tool changed')
    out = Path(spec['output'])
    imported = out / 'import/PoseArmsImported.cmo3'
    selection = read(out / 'asset_import.json')
    if selection['spec_sha256'] != spec.get('import_spec_sha256', sha(spec_path)):
        raise ValueError('Import plan changed after native import')
    if sha(selection['spec']) != selection['spec_sha256']:
        raise ValueError('Original import plan changed')
    if (out / 'Pose_HeadBody_23.cmo3').exists():
        raise FileExistsError('Bound candidate already exists; inspect its receipts')
    d = ModelDocument(imported)
    calibrated = {side: arm_parent_mapping(d, side) for side in ROOTS}
    maps = {side: value[0] for side, value in calibrated.items()}
    for pid, name, low, high in [('ParamArmPose', 'Arm Pose (0-3 presets)', 0, 3),
                                 ('ParamArmL', 'Left Arm Sway', -1, 1),
                                 ('ParamArmR', 'Right Arm Sway', -1, 1)]:
        d.apply({'op': 'create_parameter', 'parameter': pid, 'name': name,
                 'description': 'Integer pose presets; use zero-fade expression switches' if pid == 'ParamArmPose' else 'Root-preserving small planar swing',
                 'minValue': low, 'maxValue': high, 'defaultValue': 0, 'template': 'ParamCheek',
                 'after': 'ParamHairBack' if pid == 'ParamArmPose' else ('ParamArmPose' if pid == 'ParamArmL' else 'ParamArmL')})
    d.apply({'op': 'create_part', 'id': 'Part_PoseArms', 'name': 'Pose arms', 'parent': '__RootPart__'})
    entries = [{'id': 'Native_handwear_' + side, 'side': side, 'pose': 'neutral', 'pose_value': 0,
                'source_to_base_body_affine': [[1, 0], [0, 1], [0, 0]]} for side in ROOTS] + selection['entries']
    records = []
    for entry in entries:
        ident, side = entry['id'], entry['side']
        source = d.source(ident)
        if entry['pose_value']:
            x, y, w, h = entry['mesh_rect']
            compact(d, {'target': ident, 'rect': [x, y, w, h],
                        'divisions': [max(2, min(32, math.ceil(w/12))), max(2, min(32, math.ceil(h/12)))]})
            parent = 'Rotation3' if side == 'LEFT' else 'Rotation4'
            d.set_ref(d.named(source, 'targetDeformerGuid', 'CDeformerGuid'), d.source_guid(d.source(parent)))
            d.apply({'op': 'set_parent_part', 'target': ident, 'parent': 'Part_PoseArms'})
        native = pts(d, source)
        base = mapped(native, np.asarray(entry['source_to_base_body_affine']))
        rest_local = pts(d, d.forms(source)[0][1]).copy() if entry['pose_value'] == 0 else mapped(base, maps[side])
        control = 'ParamArmL' if side == 'LEFT' else 'ParamArmR'
        forms = []
        for pose, value in itertools.product(POSE_KEYS, [-1, 0, 1]):
            position = rest_local + mapped(swing(base, side, value), maps[side]) - mapped(base, maps[side])
            if value == 0:
                position = rest_local.copy()
            forms.append({'parameters': {'ParamArmPose': pose, control: value}, 'template_parameters': {},
                          'positions': position.tolist(), 'opacity': 1 if pose_index(pose) == entry['pose_value'] else 0,
                          'draw_order': 250})
        d.apply({'op': 'set_keyform_grid', 'target': ident, 'space': 'parent_local',
                 'keys': {'ParamArmPose': POSE_KEYS, control: [-1, 0, 1]}, 'forms': forms})
        protected = np.where(np.linalg.norm(base - ROOTS[side], axis=1) <= 40)[0].tolist()
        if not protected:
            raise ValueError('Pose arm has no protected shoulder vertices')
        records.append({'id': ident, 'pose': entry['pose'], 'pose_value': entry['pose_value'], 'side': side,
                        'control': control, 'root_canvas': ROOTS[side], 'protected_vertex_indices': protected,
                        'additional_planar_swing_deg': 2, 'root_pin_radius_px': 40,
                        'full_motion_radius_px': 100, 'forms': len(forms)})
    authored = out / 'PoseArms_Authored.cmo3'
    d.write_new(authored)
    save(out / 'save_spec.json', {'operations': []})
    saved, final = out / 'PoseArms_Saved.cmo3', out / 'Pose_HeadBody_23.cmo3'
    save(out / 'pose_binding_spec.json', {'frozen_snapshot': freeze, 'records': records,
                                        'arm_frame_calibration': [value[1] for value in calibrated.values()],
                                        'imported_model_sha256': sha(imported), 'authored_sha256': sha(authored),
                                        'pose_switch': {'supported_values': [0, 1, 2, 3],
                                                        'method': 'zero-fade expressions or integer snapping before Core evaluation',
                                                        'narrow_raw_editor_blend_intervals': [[.499, .5], [1.499, 1.5], [2.499, 2.5]],
                                                        'continuous_morph_between_poses': False},
                                        'source_pixels_modified': False, 'user_acceptance': False})
    run([ROOT/'tools/cubism_native_hierarchy.py', authored, '--spec', out/'save_spec.json', '--output', saved,
         '--heap-gb', 8, '--timeout-seconds', 900], out/'save_driver.log')
    physics = Path(spec['physics'])
    if sha(physics) != spec['physics_sha256']:
        raise ValueError('Physics candidate changed')
    run([ROOT/'tools/cubism_physics_import.py', saved, '--physics', physics, '--output', final,
         '--replace-existing', '--heap-gb', 8, '--timeout-seconds', 900], out/'physics_driver.log')
    run([ROOT/'tools/cubism_native_export.py', final, '--output-dir', out/'sdk', '--pixels-per-unit', 1280,
         '--heap-gb', 8, '--timeout-seconds', 900], out/'export_driver.log')
    source_folder = Path(spec['source_model']).parent
    old = read(source_folder / 'sdk' / (Path(spec['source_model']).stem + '.model3.json'))
    mp = out / 'sdk/Pose_HeadBody_23.model3.json'
    meta = read(mp)
    for folder in ['motions', 'expressions']:
        shutil.copytree(source_folder / 'sdk' / folder, out / 'sdk' / folder)
    for key in ['Motions', 'Expressions']:
        meta['FileReferences'][key] = old['FileReferences'][key]
    meta['Groups'] = old['Groups']
    poses = [('NeutralArms', 0), ('ChestHand', 1), ('WaveHand', 2), ('PalmsUp', 3)]
    for name, value in poses:
        path = 'expressions/' + name + '.exp3.json'
        save(out/'sdk'/path, {'Type': 'Live2D Expression', 'FadeInTime': 0, 'FadeOutTime': 0,
                             'Parameters': [{'Id': p, 'Value': v, 'Blend': 'Overwrite'} for p, v in
                                            [('ParamArmPose', value), ('ParamArmL', 0), ('ParamArmR', 0)]]})
        meta['FileReferences']['Expressions'].append({'Name': name, 'File': path})
    motions = []
    for name, value, duration, amplitude in [('ChestHand', 1, 2.0, .7), ('WaveHand', 2, 1.6, 1), ('PalmsUp', 3, 2.4, .5)]:
        path = 'motions/' + name + '.motion3.json'
        save(out/'sdk'/path, gesture_motion(value, duration, amplitude))
        motions.append({'File': path})
    meta['FileReferences']['Motions']['Gestures'] = motions
    save(mp, meta)
    materials = read(source_folder/'materials_motion.json')
    materials.update(model=str(final), model_sha256=sha(final))
    for entry in selection['entries']:
        materials['layers'].append({'artmesh_id': entry['id'], 'slot': 'pose_arm_' + entry['side'],
                                   'pose': entry['pose'], 'source': entry['source'], 'image': entry['source'],
                                   'image_sha256': entry['source_sha256'], 'source_kind': 'native_generated',
                                   'native_split_receipt': entry['native_split_receipt'], 'source_pixels_modified': False})
    save(out/'materials_motion.json', materials)
    save(out/'binding.json', {'status': 'native_saved_pending_actual_pose_review', 'model': str(final),
                             'model_sha256': sha(final), 'source_model': spec['source_model'],
                             'source_model_sha256': spec['source_model_sha256'], 'frozen_snapshot': freeze,
                             'pose_count_including_neutral': 4, 'new_arm_meshes': len(selection['entries']),
                             'scope': 'Inherited neck anatomy, eyelid/mouth artistry and subtle inertia remain unaccepted.',
                             'source_pixels_modified': False, 'user_acceptance': False})
    run([ROOT/'tools/cubism_model_capabilities.py', final, '--output', out/'capabilities.json'], out/'capabilities.log')
    if verify_frozen_docs() != freeze:
        raise ValueError('Frozen documents changed')
    print(json.dumps({'model': str(final), 'model_sha256': sha(final), 'arm_branches': len(entries)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True, type=Path)
    main(parser.parse_args().spec.resolve())
