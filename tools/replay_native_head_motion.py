"""Replay one calibrated Cubism head stage and capture its versioned review inputs."""

import argparse
import re
import shutil
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

import audit_native_head_motion as head_audit
import integrate_native_face_keys as integration
import rebind_native_head_rotation as head_binding
import refine_native_face_axes as correction
from audit_head_neck_attachment import mesh_alpha
from audit_native_face_phase import DIAGONALS, capture_editor, provenance, record, render, review_sheet
from capture_neck_roll_editor import open_model
from cubism_doc_api import ModelDocument
from cubism_native_export import ROOT, sha
from frozen_docs import verify_frozen_docs
from integrate_native_face_keys import read, verified
from prepare_head_neck_depth_candidate import api
from run_native_face_phase import run as generate_face


CARDINALS = {
    'X_left': (-30, 0), 'X_left_mid': (-15, 0), 'Neutral': (0, 0),
    'X_right_mid': (15, 0), 'X_right': (30, 0),
    'Y_down': (0, -30), 'Y_down_mid': (0, -15), 'Y_up_mid': (0, 15), 'Y_up': (0, 30),
}
FACE_MESHES = (
    'Native_face', 'Native_hair_front', 'Native_ears_LEFT', 'Native_ears_RIGHT',
    'Native_lash_LEFT', 'Native_lash_RIGHT', 'Native_eye_white_LEFT', 'Native_eye_white_RIGHT',
    'Native_iris_LEFT', 'Native_iris_RIGHT', 'Native_brow_LEFT', 'Native_brow_RIGHT',
    'Native_nose', 'Native_mouth', 'Native_headwear',
)
FACE_CAMERA = ([640, 187], 11.2, 1280)
AXIS_INBETWEENS = ('X_m25', 'X_m20', 'X_p20', 'X_p25', 'Y_m25', 'Y_m20', 'Y_p20', 'Y_p25')


def artifact(path):
    return {'path': str(path), 'sha256': sha(path)}


def stage_plan(profile, key, dest, **inputs):
    if verify_frozen_docs() != profile['frozen_snapshot']:
        raise ValueError('Frozen requirements changed before this stage')
    template = verified(profile['templates'][key])
    plan = read(template)
    if plan['frozen_snapshot'] != profile['frozen_snapshot']:
        raise ValueError(f'The {key} calibration belongs to a different freeze')
    plan.update(inputs, calibration_template=artifact(template))
    record(dest, plan)
    return dest


def exact_form_changes(source, model, edits):
    before, after = ModelDocument(source), ModelDocument(model)
    allowed = {(row['target'], tuple(sorted(row['key'].items()))) for row in edits}
    changed = set()
    for target in before.sources:
        identifier = before.source_id(target)
        old_forms = before.forms(target)
        new_forms = after.forms(after.source(identifier))
        for (key, old), (current_key, new) in zip(old_forms, new_forms, strict=True):
            if key != current_key:
                raise ValueError(f'Calibration changed the grid on {identifier}')
            p, q = before.field(old, 'positions'), after.field(new, 'positions')
            if p is not None and not np.array_equal(
                np.fromstring(p.text, sep=' '), np.fromstring(q.text, sep=' '), equal_nan=True,
            ):
                changed.add((identifier, tuple(sorted(key.items()))))
    if not changed or not changed <= allowed:
        raise ValueError('Calibration changed geometry beyond the specified endpoints')
    return len(changed)


def capture_face_editor(model, states, out, endpoints):
    previous = Path(api({'op': 'status'})['current']['file'])
    open_model(model)
    camera = api({
        'op': 'extension', 'action': 'review_camera', 'file': str(model),
        'center': [640, 193], 'height': 275,
    })
    try:
        capture_editor(model, FACE_MESHES, states, out/'editor_geometry.json', endpoints)
    finally:
        api({'op': 'extension', 'action': 'review_camera', 'file': str(model), 'restore': camera['previous']})
        open_model(previous)


def measure_face(out, model_sha):
    runtime_path = out/'frames/runtime_result.json'
    runtime = read(runtime_path)
    if runtime['model_sha256'] != model_sha or runtime['nonfinite']:
        raise ValueError('Face measurement requires finite frames from this model')
    sdk = out/'sdk'
    settings = read(sdk/'native_settings.json')
    ppu = np.asarray([1, -1])*settings['pixels_per_unit']
    origin = settings['origin_pixels']
    atlas = []
    for texture in runtime['textures']:
        with Image.open(sdk/texture['file']) as image:
            atlas.append(np.array(image.convert('RGBA').getchannel('A')))
    info = {
        key: (np.asarray(row['indices']).reshape(-1, 3), np.asarray(row['uvs']).reshape(-1, 2), row['texture_index'])
        for key, row in runtime['meshInfo'].items()
    }

    def areas(points):
        a, b = points[:, 1]-points[:, 0], points[:, 2]-points[:, 0]
        return a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]

    def vertices(frame, key):
        return np.asarray(frame['meshes'][key]).reshape(-1, 2)*ppu+origin

    def alpha(frame, key, points):
        indices, uv, layer = info[key]
        return mesh_alpha(vertices(frame, key), indices, uv, atlas[layer], points, True)/255

    neutral = next(row for row in runtime['frames'] if row['x'] == row['y'] == 0)
    neutral_areas = {key: areas(vertices(neutral, key)[indices]) for key, (indices, _, _) in info.items()}
    rows = {}
    for frame in runtime['frames']:
        eyes = {}
        for side in ('LEFT', 'RIGHT'):
            lash = f'Native_lash_{side}'
            mesh = vertices(frame, lash)
            queries = head_audit.grid(mesh.min(0), mesh.max(0), .25)
            ink = queries[alpha(frame, lash, queries) >= .55]
            skin = alpha(frame, 'Native_face', ink) >= .35
            hair = alpha(frame, 'Native_hair_front', ink) >= .45
            ear = alpha(frame, f'Native_ears_{side}', ink) >= .6
            eyes[side] = {
                'lash_ear_contact_px2': float(ear.sum()/16),
                'uncovered_lash_outside_face_px2': float((~skin & ~hair).sum()/16),
                'aperture_width_px': float(np.ptp(vertices(frame, f'Native_eye_white_{side}')[:, 0])),
            }
        rows[frame['name']] = {
            'xy': [frame['x'], frame['y']], 'eyes': eyes,
            'triangle_flips': sum(
                int((neutral_areas[key]*areas(vertices(frame, key)[indices]) < -1e-9).sum())
                for key, (indices, _, _) in info.items()
            ),
        }
    path = out/'face_geometry.json'
    record(path, {'model_sha256': model_sha, 'runtime': artifact(runtime_path), 'poses': rows})
    return artifact(path)


def face_review_inputs(stage, model, ids, states, out, port, endpoints, camera):
    out.mkdir()
    frames = render(model, ids, states, out, port, *camera, geometry=FACE_MESHES)
    capture_face_editor(model, states, out, endpoints)
    review_sheet(frames, {name: states[name] for name in endpoints}, out/'imagegen_input.png')
    record(out/'review_frames.json', {
        name: {'xy': list(xy), 'image': artifact(frames/(name+'.png'))} for name, xy in states.items()
    })
    isolated = out/'isolated'
    isolated.mkdir()
    hidden = [k for k in ids if any(part in k for part in ('headwear', 'hair_front', 'hair_back'))]
    isolated_states = {name: states[name] for name in endpoints}
    isolated_frames = render(
        model, ids, isolated_states, isolated, port+2, [640, 177], 12, 1280, sdk=out/'sdk', hide=hidden,
    )
    review_sheet(isolated_frames, isolated_states, out/'isolated_input.png')
    return {
        'stage': stage, 'status': 'awaiting_visual_review', 'model': artifact(model), 'model_sha256': sha(model),
        'editor': artifact(out/'editor_geometry.json'), 'runtime': artifact(frames/'runtime_result.json'),
        'geometry': measure_face(out, sha(model)),
        'frame_index': artifact(out/'review_frames.json'), 'imagegen_input': artifact(out/'imagegen_input.png'),
        'isolated_input': artifact(out/'isolated_input.png'), 'frozen_snapshot': verify_frozen_docs(),
    }


def encode_sweep(frames, label, target):
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-framerate', '24',
        '-i', str(frames/(label+'_%03d.png')), '-c:v', 'libx264',
        '-vf', 'scale=720:720', '-pix_fmt', 'yuv420p', str(target),
    ], check=True)


def run_cardinals(profile, dest, prefix, port):
    static = verified(profile['static_model'])
    creation = verified(profile['creation_receipt'])
    template = read(verified(profile['templates']['cardinals']))
    if template['source_sha256'] != sha(static) or template['creation_receipt_sha256'] != sha(creation):
        raise ValueError('The selected static model differs from the calibration source')
    dest.mkdir()
    model_dir = prefix.with_name(prefix.name+'_native_axes')
    model_dir.mkdir()
    source = model_dir/static.name
    shutil.copyfile(static, source)
    shutil.copyfile(creation, model_dir/'native_create_receipt.json')
    plan = stage_plan(profile, 'cardinals', dest/'cardinals.json', source=str(source))
    native = generate_face(plan)
    model = verified(native['model'])
    ids, check = provenance(source, model, native['targets'], 'cardinals')
    raw = dest/'raw_native_axes'
    raw.mkdir()
    raw_frames = render(model, ids, CARDINALS, raw, port, *FACE_CAMERA, geometry=FACE_MESHES)
    review_sheet(raw_frames, CARDINALS, raw/'imagegen_input.png')
    native_receipt = model.with_name('native_cardinal_receipt.json')
    record(raw/'audit.json', {
        'model': native['model'], 'source_integrity': check, 'native_receipt': artifact(native_receipt),
        'runtime': artifact(raw_frames/'runtime_result.json'), 'imagegen_input': artifact(raw/'imagegen_input.png'),
        'status': 'native_baseline_for_calibration',
    })
    refined = prefix.with_name(prefix.name+'_calibrated_axes')
    plan = stage_plan(
        profile, 'endpoint_refinement', dest/'endpoint_refinement.json',
        source=native['model'], native_receipt=artifact(native_receipt), output=str(refined),
        runtime=artifact(raw_frames/'runtime_result.json'), export_settings=artifact(raw/'sdk/native_settings.json'),
    )
    correction.main(plan)
    receipt = refined/'endpoint_refinement.json'
    saved = read(receipt)
    model = verified(saved['model'])
    shutil.copyfile(creation, refined/'native_create_receipt.json')
    changed = exact_form_changes(verified(native['model']), model, saved['edits'])
    ids, check = provenance(source, model, native['targets'], 'cardinals')

    states = {'Neutral': (0, 0)}
    for index, axis in enumerate('XY'):
        for value in range(-30, 31, 5):
            if value:
                name = f'{axis}_{"m" if value<0 else "p"}{abs(value)}'
                states[name] = (value, 0) if index == 0 else (0, value)
    endpoints = ('X_m30', 'X_m15', 'Neutral', 'X_p15', 'X_p30', 'Y_m30', 'Y_m15', 'Y_p15', 'Y_p30')
    out = dest/'cardinals'
    audit = face_review_inputs('cardinals', model, ids, states, out, port+4, endpoints, FACE_CAMERA)
    inbetweens = out/'intermediate_input.png'
    review_sheet(out/'frames', {name: states[name] for name in AXIS_INBETWEENS}, inbetweens)
    sweep = out/'sweep'
    sweep.mkdir()
    values = [round(float(v), 2) for v in np.r_[
        0, np.linspace(-2.5, -30, 12), np.linspace(-27.5, 30, 24), np.linspace(27.5, 0, 12),
    ]]
    sequence = {f'x_{i:03d}': (v, 0) for i, v in enumerate(values)}
    sequence.update({f'y_{i:03d}': (0, v) for i, v in enumerate(values)})
    frames = render(model, ids, sequence, sweep, port+8, [640, 193], 9.3, 1280, sdk=out/'sdk')
    videos = {}
    for axis in 'xy':
        with Image.open(frames/f'{axis}_000.png') as first, Image.open(frames/f'{axis}_048.png') as last:
            if not np.array_equal(np.asarray(first), np.asarray(last)):
                raise ValueError(f'The {axis} sweep did not return to neutral')
        video = sweep/f'{axis}_sweep.mp4'
        encode_sweep(frames, axis, video)
        videos[axis] = artifact(video)
    record(out/'audit.json', {
        **audit, 'source_integrity': check, 'raw_audit': artifact(raw/'audit.json'),
        'refinement': artifact(receipt), 'changed_endpoint_forms': changed,
        'intermediate_input': artifact(inbetweens),
        'sweep': {'runtime': artifact(frames/'runtime_result.json'), 'videos': videos},
    })


def reviewed_phase(dest, phase, freeze):
    folder = dest/phase
    audit_path, review_path = folder/'audit.json', folder/'review.json'
    audit, review = read(audit_path), read(review_path)
    if (
        audit['frozen_snapshot'] != freeze or review['audit'] != artifact(audit_path)
        or (review['stage'], review['status'], review['model_sha256']) != (phase, 'passed', audit['model_sha256'])
        or review.get('downstream_release') is not False
    ):
        raise ValueError(f'This run requires an original-frame review of its own {phase} model')
    model = verified(audit['model'])
    geometry = read(verified(review['geometry']))
    runtime = read(verified(audit['runtime']))
    if (
        geometry['model_sha256'] != sha(model) or geometry['runtime'] != audit['runtime']
        or runtime['model_sha256'] != sha(model) or runtime['nonfinite']
        or set(geometry['poses']) != {frame['name'] for frame in runtime['frames']}
    ):
        raise ValueError(f'{phase} geometry does not match the captured model')
    for name, pose in geometry['poses'].items():
        if pose['triangle_flips'] or any(
            eye['lash_ear_contact_px2'] or eye['uncovered_lash_outside_face_px2'] for eye in pose['eyes'].values()
        ):
            raise ValueError(f'{phase} geometry has an unresolved anomaly at {name}')
    imagegen = review['imagegen']
    if imagegen['tool'] != 'image_gen.imagegen':
        raise ValueError(f'{phase} requires built-in ImageGen and original-frame review')
    inputs = imagegen['inputs']
    required_inputs = [audit['imagegen_input'], audit['isolated_input']]
    if 'intermediate_input' in audit:
        required_inputs.append(audit['intermediate_input'])
    if any(entry not in inputs for entry in required_inputs) or not review['findings']:
        raise ValueError(f'{phase} needs the captured frames and their review findings')
    for evidence in (*inputs, imagegen['output']):
        if not verified(evidence).is_relative_to(folder):
            raise ValueError(f'{phase} review evidence must come from this run')
    return model, review_path


def run_corners(profile, dest, prefix, port):
    model, review = reviewed_phase(dest, 'cardinals', profile['frozen_snapshot'])
    plan = stage_plan(
        profile, 'corners', dest/'corners.json', source=str(model), source_sha256=sha(model),
        creation_receipt_sha256=sha(model.with_name('native_create_receipt.json')), cardinal_review=artifact(review),
    )
    native = generate_face(plan)
    corners = verified(native['model'])
    ids, check = provenance(model, corners, native['targets'], 'corners')
    states = {'neutral': (0, 0), **DIAGONALS}
    endpoints = ('neutral', *(name for name, (x, y) in DIAGONALS.items() if abs(x) == abs(y)))
    out = dest/'corners'
    audit = face_review_inputs('corners', corners, ids, states, out, port, endpoints, ([640, 188], 10.8, 1280))
    middle = {name: xy for name, xy in DIAGONALS.items() if max(map(abs, xy)) != min(map(abs, xy))}
    inbetweens = out/'intermediate_input.png'
    review_sheet(out/'frames', middle, inbetweens)
    record(out/'audit.json', {
        **audit, 'source_integrity': check, 'native_receipt': artifact(model.with_name('native_corner_receipt.json')),
        'intermediate_input': artifact(inbetweens),
    })


def run_head(profile, dest, prefix, port):
    face, review = reviewed_phase(dest, 'corners', profile['frozen_snapshot'])
    face_audit = read(dest/'corners/audit.json')
    integrated = prefix.with_name(prefix.name+'_integrated')
    plan = stage_plan(
        profile, 'integration', dest/'integration.json', face=artifact(face), review=artifact(review),
        face_targets=face_audit['source_integrity']['targets'], output=str(integrated),
    )
    integration.main(plan)
    integration_receipt = integrated/'integration_receipt.json'
    head = prefix.with_name(prefix.name+'_head')
    plan = stage_plan(
        profile, 'head_binding', dest/'head_binding.json', source=read(integration_receipt)['model'],
        integration_receipt=artifact(integration_receipt), output=str(head),
    )
    head_binding.main(plan)
    plan = stage_plan(
        profile, 'head_audit', dest/'head_audit.json', binding_receipt=artifact(head/'head_rotation_receipt.json'),
    )
    head_audit.main(plan, dest/'head', port, playback_geometry=True)


def main(profile_path, dest, phase, port):
    freeze = verify_frozen_docs()
    profile_path, dest = profile_path.resolve(), dest.resolve()
    config = profile_path.parent
    rig = config.parent
    version = dest.name.removeprefix('head_motion_replay_')
    if (
        config.name != 'config' or rig.name != 'rigging' or not rig.is_relative_to(ROOT/'workspace')
        or dest.parent != config or dest.name == version or not re.fullmatch(r'[A-Za-z0-9_]+', version)
    ):
        raise ValueError('Use a project profile and a head_motion_replay_<version> directory under its config')
    profile = read(profile_path)
    if profile['schema'] != 'cubism-calibrated-head-replay/1' or profile['frozen_snapshot'] != freeze:
        raise ValueError('The profile and frozen documents differ')
    run = {'profile': artifact(profile_path), 'frozen_snapshot': freeze, 'downstream_release': False}
    prefix = rig/f'native_autoface_head_replay_{version}'
    if phase == 'cardinals':
        if any(path.exists() for path in rig.glob(prefix.name+'_*')):
            raise FileExistsError('Select a fresh head replay version')
        run_cardinals(profile, dest, prefix, port)
        record(dest/'run.json', run)
    else:
        if read(dest/'run.json') != run:
            raise ValueError('The replay profile or frozen requirements changed during this run')
        if phase == 'corners':
            run_corners(profile, dest, prefix, port)
        else:
            run_head(profile, dest, prefix, port)
    if verify_frozen_docs() != freeze:
        raise ValueError('Frozen documents changed during head replay')
    print(dest/phase/'audit.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('phase', choices=('cardinals', 'corners', 'head'))
    parser.add_argument('--port', type=int, required=True, help='First port in a free range of ten local ports')
    args = parser.parse_args()
    main(args.profile, args.destination, args.phase, args.port)
