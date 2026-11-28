"""Carry the existing whole-head exposure correction into the neck upper edge.

Only Native_neck changes. The existing face, hair, depth prior and body motion
stay byte-for-byte equivalent at the source/keyform level. This closes a
specific projected attachment constraint; it does not locate an occiput.
"""
from pathlib import Path
import argparse
import itertools
import json
import shutil

import numpy as np

from bind_neck_roll_transition import ROOT, sha, save, points, neutral, parent_guid, run
from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs

AXES = ('ParamAngleX', 'ParamAngleY', 'ParamAngleZ')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def correction(records, values):
    result = np.zeros(2)
    for record in records:
        weight = 1.0
        for key in AXES:
            value = float(values.get(key, 0))
            if not -30 <= value <= 30:
                raise ValueError('Parameter outside measured source keys')
            node = record['parameters'][key]
            if node == 0:
                weight *= 1 - abs(value) / 30
            elif node * value > 0:
                weight *= abs(value) / 30
            else:
                weight = 0
        result += weight * np.asarray(record['whole_head_translation_parent'])
    return result


def common_shift(records, roll_angles, values):
    angle = np.deg2rad(np.interp(values.get('ParamAngleZ', 0),
                                sorted(roll_angles), [roll_angles[z] for z in sorted(roll_angles)]))
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return rotation @ correction(records, values)


def choose_z_keys(records, roll_angles, tolerance=.02):
    trials = []
    # XY interpolation is linear; checking its corners bounds this interpolation error.
    for count in [3, 5, 9, 13, 25]:
        keys = np.linspace(-30, 30, count)
        maximum = 0.
        for x, y in itertools.product([-30, 0, 30], repeat=2):
            nodes = np.array([common_shift(records, roll_angles, dict(zip(AXES, [x, y, z]))) for z in keys])
            for z in np.linspace(-30, 30, 241):
                expected = common_shift(records, roll_angles, dict(zip(AXES, [x, y, z])))
                interpolated = np.array([np.interp(z, keys, nodes[:, i]) for i in range(2)])
                maximum = max(maximum, float(np.linalg.norm(interpolated - expected)))
        trials.append({'z_keys': count, 'max_interpolation_error_parent_px': maximum})
        if maximum <= tolerance:
            return keys.tolist(), trials
    raise ValueError('Bounded interpolation budget cannot preserve the attachment')


def protected_collar(source_folder, local, model_hash):
    from PIL import Image
    from audit_head_neck_attachment import canvas, locate, mesh_alpha
    capture_path = source_folder / 'joint_audit/runtime_result.json'
    data = read(capture_path)
    if data['model_sha256'] != model_hash:
        raise ValueError('Collar capture does not match the source model')
    rest = next(s for s in data['geometry'] if all(v == 0 for v in s['values'].values()))
    nv, cv = [canvas(rest['meshes'][name]) for name in ['Native_neck', 'Native_topwear']]
    n, c = [data['mesh_info'][name] for name in ['Native_neck', 'Native_topwear']]
    ni, ci = [np.array(v['indices']).reshape(-1, 3) for v in [n, c]]
    alphas = [np.asarray(Image.open(source_folder / 'sdk' / t['file']).convert('RGBA'))[:, :, 3] / 255.
              for t in data['textures']]
    lo, hi = nv.min(0), nv.max(0)
    yy, xx = np.mgrid[np.ceil(lo[1]):np.floor(hi[1]), np.ceil(lo[0]):np.floor(hi[0])]
    queries = np.c_[xx.ravel() + .5, yy.ravel() + .5]
    na = mesh_alpha(nv, ni, np.array(n['uvs']).reshape(-1, 2), alphas[n['texture_index']], queries, True)
    ca = mesh_alpha(cv, ci, np.array(c['uvs']).reshape(-1, 2), alphas[c['texture_index']], queries, True)
    queries = queries[(na >= .8) & (ca >= .8)]
    triangles, _, hits = locate(nv, ni, queries)
    if not len(queries) or not hits.all() or len(nv) != len(local):
        raise ValueError('Cannot locate the actual neck/collar contact')
    protected = np.unique(ni[triangles])
    cut = float(local[protected, 1].min())
    if cut - local[:, 1].min() < 20:
        raise ValueError('Too little free upper neck to apply the bounded correction')
    return cut, {'capture': str(capture_path), 'capture_sha256': sha(capture_path),
                 'samples': len(queries), 'protected_vertex_indices': protected.tolist(),
                 'fixed_from_common_parent_y': cut,
                 'method': 'Keep every vertex of each triangle supporting neutral opaque neck/collar overlap fixed.'}


def build(source_folder, output, config, protect_collar=False, model_name='NeckFollow_HeadBody_21'):
    freeze = verify_frozen_docs()
    binding = read(source_folder / 'binding.json')
    source = Path(binding['model'])
    if binding['frozen_snapshot'] != freeze or sha(source) != binding['model_sha256']:
        raise ValueError('Stale source model or frozen documents')
    if output.exists() or config.exists():
        raise FileExistsError('Keep all earlier experiments; choose new destinations')
    records = binding['records']
    if len(records) != 27 or len({tuple(r['parameters'][a] for a in AXES) for r in records}) != 27:
        raise ValueError('Requires the recorded complete 3x3x3 whole-head corrections')
    base = ModelDocument(binding['head_source'])
    if sha(binding['head_source']) != binding['head_source_sha256']:
        raise ValueError('Native pre-correction head source changed')
    doc = ModelDocument(source)
    mesh, warp, roll, head = [doc.source(i) for i in ['Native_neck', 'Warp5', 'Rotation2', 'NativeHeadXY']]
    if parent_guid(doc, mesh) != doc.source_guid(warp).get('uuid') or parent_guid(doc, warp) != parent_guid(doc, roll):
        raise ValueError('Head and neck must share the verified body frame')
    if parent_guid(doc, head) != doc.source_guid(roll).get('uuid'):
        raise ValueError('Whole head is not under the expected rotation')
    if len(doc.forms(mesh)) != 1 or doc.forms(mesh)[0][0]:
        raise ValueError('Existing animated neck needs an explicit merge')
    lattice = points(doc, neutral(doc, warp))
    if any(not np.allclose(points(doc, f), lattice, atol=2e-5, rtol=0) for _, f in doc.forms(warp)):
        raise ValueError('Neck warp is not the expected static rectangle')
    lo, span = lattice.min(0), np.ptp(lattice, axis=0)
    uv = points(doc, neutral(doc, mesh))
    local = lo + uv * span
    upper = np.flatnonzero(np.isclose(local[:, 1], local[:, 1].min(), atol=1e-5))
    lower = np.flatnonzero(np.isclose(local[:, 1], local[:, 1].max(), atol=1e-5))
    if len(upper) < 2 or len(lower) < 2 or np.any(span <= 0):
        raise ValueError('Neck boundary missing')
    roll_angles = {}
    for p, f in doc.forms(roll):
        if set(p) != {'ParamAngleZ'} or f.get('isReflectX') != 'false' or f.get('isReflectY') != 'false' or abs(float(f.get('scale')) - 1) > 1e-6:
            raise ValueError('Unsupported rotation frame')
        roll_angles[p['ParamAngleZ']] = float(f.get('angle'))
    source_forms = {tuple(p[a] for a in AXES): f for p, f in doc.forms(head)}
    base_forms = {(p['ParamAngleX'], p['ParamAngleY']): f for p, f in base.forms(base.source('NativeHeadXY'))}
    source_errors = []
    for r in records:
        key = tuple(r['parameters'][a] for a in AXES)
        delta = points(doc, source_forms[key]) - points(base, base_forms[key[:2]])
        error = float(np.max(abs(delta - r['whole_head_translation_parent'])))
        if error > .001:
            raise ValueError('Recorded head correction does not match actual CMO3 keyforms')
        source_errors.append(error)
    z_keys, trials = choose_z_keys(records, roll_angles)
    fixed_y, collar_record = (protected_collar(source_folder, local, binding['model_sha256'])
                              if protect_collar else (float(local[:, 1].max()), None))
    t = np.clip((fixed_y - local[:, 1]) / (fixed_y - local[:, 1].min()), 0, 1)
    forms = []
    for x, y, z in itertools.product([-30, 0, 30], [-30, 0, 30], z_keys):
        params = dict(zip(AXES, [x, y, z]))
        shift = common_shift(records, roll_angles, params)
        moved = local + t[:, None] * shift
        if moved[lower, 1].mean() - moved[upper, 1].mean() < .75 * np.ptp(local[:, 1]):
            raise ValueError('Neck compression exceeds bounded experiment')
        forms.append({'parameters': params, 'template_parameters': {}, 'positions': ((moved - lo) / span).tolist()})
    doc.apply({'op': 'set_keyform_grid', 'target': 'Native_neck', 'space': 'parent_local',
               'keys': dict(zip(AXES, [[-30, 0, 30], [-30, 0, 30], z_keys])), 'forms': forms})
    output.mkdir(parents=True)
    spec = {'schema': 'neck-follows-existing-head-shift/1', 'frozen_snapshot': freeze,
            'source': str(source), 'source_sha256': sha(source), 'source_binding': str(source_folder / 'binding.json'),
            'source_binding_sha256': sha(source_folder / 'binding.json'), 'output': str(output),
            'changed_sources': ['Native_neck'], 'rest_mesh_common_parent': local.tolist(),
            'upper_indices': upper.tolist(), 'lower_indices': lower.tolist(), 'roll_angles': roll_angles,
            'correction_records': records, 'source_correction_fit_error_px': max(source_errors),
            'joint_canvas': binding['joint_canvas'], 'native_depth_prior_px': binding['native_depth_prior_px'],
            'keys': dict(zip(AXES, [[-30, 0, 30], [-30, 0, 30], z_keys])), 'interpolation_trials': trials,
            'model_name': model_name, 'collar_protection': collar_record,
            'method': 'neck_common_new = neck_common_rest + height_fraction * R_head_Z * existing_head_translation_local',
            'reason': 'The existing head exposure translation had no matching upper-neck translation.',
            'reference': 'https://github.com/tsunehimatoi/psd2live/blob/067ded459b6ed1b7e0d1566ce7b1fd04223bee06/algorithms/binding/src/neckV4/kotlin/io/github/psd2live/algorithms/binding/NeckV4Inputs.kt',
            'head_face_hair_body_forms_modified': False, 'source_pixels_modified': False,
            'anatomical_occiput_measured': False, 'user_acceptance': False, 'tool_sha256': sha(Path(__file__))}
    save(config, spec)
    authored, final = output / 'NeckFollow_Authored.cmo3', output / (model_name + '.cmo3')
    doc.write_new(authored)
    save(output / 'save_spec.json', {'operations': []})
    run([ROOT / 'tools/cubism_native_hierarchy.py', authored, '--spec', output / 'save_spec.json', '--output', final,
         '--heap-gb', 8, '--timeout-seconds', 900], output / 'save_driver.log')
    run([ROOT / 'tools/cubism_native_export.py', final, '--output-dir', output / 'sdk', '--pixels-per-unit', 1280,
         '--heap-gb', 8, '--timeout-seconds', 900], output / 'export_driver.log')
    return finalize(source_folder, output, config)


def finalize(source_folder, output, config):
    freeze = verify_frozen_docs()
    spec = read(config)
    source = Path(spec['source'])
    final = output / (spec.get('model_name', 'NeckFollow_HeadBody_21') + '.cmo3')
    if spec['frozen_snapshot'] != freeze or sha(source) != spec['source_sha256']:
        raise ValueError('Stale source or frozen documents during finalization')
    if source.parent != source_folder or str(output) != spec['output'] or (output / 'binding.json').exists():
        raise ValueError('Wrong output or already finalized experiment')
    before, after = ModelDocument(source), ModelDocument(final)
    unchanged = []
    for src in before.sources:
        ident = before.source_id(src)
        if ident == 'Native_neck':
            continue
        dest = after.source(ident)
        left, right = before.forms(src), after.forms(dest)
        if [(p, f.attrib) for p, f in left] != [(p, f.attrib) for p, f in right] or parent_guid(before, src) != parent_guid(after, dest):
            raise ValueError('Unexpected non-neck change: ' + ident)
        for (_, f), (_, g) in zip(left, right, strict=True):
            a, b = before.field(f, 'positions'), after.field(g, 'positions')
            if a is not None and not np.allclose(np.fromstring(a.text, sep=' '), np.fromstring(b.text, sep=' '), atol=2e-6, rtol=0, equal_nan=True):
                raise ValueError('Unexpected non-neck positions: ' + ident)
        unchanged.append(ident)
    metadata = read(source_folder / 'sdk' / (source.stem + '.model3.json'))
    model_json = output / 'sdk' / (final.stem + '.model3.json')
    fresh = read(model_json)
    for folder in ['motions', 'expressions']:
        shutil.copytree(source_folder / 'sdk' / folder, output / 'sdk' / folder)
    for key in ['Motions', 'Expressions']:
        fresh['FileReferences'][key] = metadata['FileReferences'][key]
    fresh['Groups'] = metadata['Groups']
    save(model_json, fresh)
    mats = read(source_folder / 'materials_motion.json')
    mats.update(model=str(final), model_sha256=sha(final))
    save(output / 'materials_motion.json', mats)
    save(output / 'binding.json', dict(spec, model=str(final), model_sha256=sha(final), unchanged_sources=unchanged,
                                      finalizer_tool_sha256=sha(Path(__file__)),
                                      status='native_saved_pending_coordinate_and_visual_review'))
    if verify_frozen_docs() != freeze:
        raise ValueError('Frozen documents changed')
    print(json.dumps({'model': str(final), 'unchanged_sources': len(unchanged),
                      'neck_keys': len(after.forms(after.source('Native_neck'))),
                      'interpolation_trials': spec['interpolation_trials'],
                      'source_correction_fit_error_px': spec['source_correction_fit_error_px']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-folder', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--resume-native', action='store_true', help='Finalize the already saved/exported native candidate without rebuilding')
    parser.add_argument('--protect-collar', action='store_true')
    parser.add_argument('--model-name', default='NeckFollow_HeadBody_21')
    args = parser.parse_args()
    if args.resume_native:
        finalize(args.source_folder.resolve(), args.output.resolve(), args.config.resolve())
    else:
        if not args.model_name.replace('_', '').isalnum():
            raise ValueError('Model name must contain only letters, digits and underscores')
        build(args.source_folder.resolve(), args.output.resolve(), args.config.resolve(), args.protect_collar, args.model_name)
