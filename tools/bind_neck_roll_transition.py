"""Apply a bounded neck-only roll transition with the existing measured pivot.

The upper neck follows the existing head roll, the lower edge stays with the
body, and intermediate source vertices receive a smooth height weight. This
does not infer anatomy or alter the head's XY projection/depth.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import sys

import numpy as np

from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def points(doc, form):
    return np.fromstring(doc.field(form, 'positions').text, sep=' ').reshape(-1, 2)


def neutral(doc, source):
    return next(form for params, form in doc.forms(source) if all(v == 0 for v in params.values()))


def parent_guid(doc, source):
    ref = doc.named(source, 'targetDeformerGuid', 'CDeformerGuid')
    return doc.resolve(ref).get('uuid') if ref is not None else None


def run(args, log):
    with log.open('x', encoding='utf-8') as stream:
        result = subprocess.run([sys.executable, '-B', *map(str, args)], cwd=ROOT,
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError('Native save/export failed: ' + str(log))


def build(source_folder, output, config):
    freeze = verify_frozen_docs()
    binding = json.loads((source_folder / 'binding.json').read_text(encoding='utf-8'))
    source = Path(binding['model'])
    if sha(source) != binding['model_sha256']:
        raise ValueError('Source model changed')
    if output.exists() or config.exists():
        raise FileExistsError('Use a new output and config; retain earlier experiments')

    doc = ModelDocument(source)
    mesh, warp, roll, head = [doc.source(i) for i in ['Native_neck', 'Warp5', 'Rotation2', 'NativeHeadXY']]
    if parent_guid(doc, mesh) != doc.source_guid(warp).get('uuid'):
        raise ValueError('Unexpected neck mesh parent')
    if parent_guid(doc, warp) != parent_guid(doc, roll):
        raise ValueError('Head and neck do not share the same body frame')
    if parent_guid(doc, head) != doc.source_guid(roll).get('uuid'):
        raise ValueError('Unexpected whole-head parent')
    if len(doc.forms(mesh)) != 1 or doc.forms(mesh)[0][0]:
        raise ValueError('Existing neck mesh controls require an explicit merge')
    lattice = points(doc, neutral(doc, warp))
    if any(not np.allclose(points(doc, form), lattice, atol=2e-5, rtol=0)
           for _, form in doc.forms(warp)):
        raise ValueError('This bounded transition requires an unchanged XY neck lattice')
    lo, span = lattice.min(0), np.ptp(lattice, axis=0)
    if np.any(span <= 0):
        raise ValueError('Invalid neck frame')
    uv = points(doc, neutral(doc, mesh))
    local = lo + uv * span
    origin_form = neutral(doc, roll)
    pivot = np.array([float(origin_form.get('originX')), float(origin_form.get('originY'))])
    rest_angle = float(origin_form.get('angle'))
    upper = np.where(np.isclose(local[:, 1], local[:, 1].min(), atol=1e-5))[0]
    lower = np.where(np.isclose(local[:, 1], local[:, 1].max(), atol=1e-5))[0]
    if len(upper) < 2 or len(lower) < 2 or np.linalg.norm(local[upper].mean(0) - pivot) > .002:
        raise ValueError('Existing pivot is not the measured neck upper-edge center')
    height = float(np.ptp(local[:, 1]))
    t = np.clip((local[:, 1].max() - local[:, 1]) / height, 0, 1)
    weight = t * t * (3 - 2 * t)
    forms, records = [], []
    for params, form in doc.forms(roll):
        if set(params) != {'ParamAngleZ'} or form.get('isReflectX') != 'false' or form.get('isReflectY') != 'false':
            raise ValueError('Unsupported head roll frame')
        if abs(float(form.get('scale')) - 1) > 1e-6:
            raise ValueError('Head roll scaling is not supported')
        origin = np.array([float(form.get('originX')), float(form.get('originY'))])
        if np.linalg.norm(origin - pivot) > .002:
            raise ValueError('Animated roll origin requires a different attachment solve')
        degrees = float(form.get('angle')) - rest_angle
        if abs(degrees) > 10.001:
            raise ValueError('This experiment only supports the existing +/-10 degree roll')
        angle = np.deg2rad(degrees)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        turned = (local - pivot) @ rotation.T + pivot
        moved = local + weight[:, None] * (turned - local)
        forms.append({'parameters': params, 'template_parameters': {},
                      'positions': ((moved - lo) / span).tolist()})
        records.append({'parameters': params, 'actual_roll_degrees': degrees,
                        'upper_center_delta_local': (moved[upper].mean(0) - pivot).tolist(),
                        'bottom_max_delta_local': float(np.max(abs(moved[lower] - local[lower]))),
                        'max_vertex_displacement_local': float(np.max(np.linalg.norm(moved - local, axis=1)))})
    doc.apply({'op': 'set_keyform_grid', 'target': 'Native_neck', 'space': 'parent_local',
               'keys': {'ParamAngleZ': sorted(p['ParamAngleZ'] for p, _ in doc.forms(roll))}, 'forms': forms})

    output.mkdir(parents=True)
    spec = {'schema': 'neck-only-smooth-roll-transition/1', 'frozen_snapshot': freeze,
            'source': str(source), 'source_sha256': sha(source), 'output': str(output),
            'changed_sources': ['Native_neck'], 'upper_indices': upper.tolist(), 'lower_indices': lower.tolist(),
            'rest_mesh_common_parent': local.tolist(), 'pivot_common_parent': pivot.tolist(),
            'joint_canvas': binding['joint_canvas'], 'existing_depth_prior_px': binding['native_depth_prior_px'],
            'method': 'p_new = p + smoothstep((bottom_y-p_y)/height) * (R_head_roll(p-pivot)+pivot-p)',
            'reference': 'https://github.com/tsunehimatoi/psd2live/blob/067ded459b6ed1b7e0d1566ce7b1fd04223bee06/algorithms/binding/src/main/kotlin/io/github/psd2live/algorithms/binding/NeckAlgorithm.kt',
            'reference_scope': 'Height-weighted planar neck tilt; not an anatomical locator or an XY reconstruction.',
            'records': records, 'head_face_hair_body_forms_modified': False, 'source_pixels_modified': False,
            'anatomical_occiput_measured': False, 'user_acceptance': False, 'tool_sha256': sha(Path(__file__))}
    save(config, spec)
    authored = output / 'NeckTransition_Authored.cmo3'
    final = output / 'NeckTransition_HeadBody_20.cmo3'
    doc.write_new(authored)
    save(output / 'save_spec.json', {'operations': []})
    run([ROOT / 'tools/cubism_native_hierarchy.py', authored, '--spec', output / 'save_spec.json',
         '--output', final, '--heap-gb', 8, '--timeout-seconds', 900], output / 'save_driver.log')
    run([ROOT / 'tools/cubism_native_export.py', final, '--output-dir', output / 'sdk',
         '--pixels-per-unit', 1280, '--heap-gb', 8, '--timeout-seconds', 900], output / 'export_driver.log')
    before, after = ModelDocument(source), ModelDocument(final)
    unchanged, differences = [], []
    for src in before.sources:
        ident = before.source_id(src)
        if ident == 'Native_neck':
            continue
        target = after.source(ident)
        if [(p, f.attrib) for p, f in before.forms(src)] != [(p, f.attrib) for p, f in after.forms(target)]:
            differences.append([ident, 'forms'])
        for (_, f), (_, g) in zip(before.forms(src), after.forms(target)):
            a, b = before.field(f, 'positions'), after.field(g, 'positions')
            if a is not None and not np.allclose(np.fromstring(a.text, sep=' '), np.fromstring(b.text, sep=' '),
                                               atol=2e-6, rtol=0, equal_nan=True):
                differences.append([ident, 'positions'])
        if parent_guid(before, src) != parent_guid(after, target):
            differences.append([ident, 'parent'])
        unchanged.append(ident)
    if differences:
        raise ValueError('Unexpected changes outside the neck: ' + str(differences))
    metadata = json.loads((source_folder / 'sdk' / (source.stem + '.model3.json')).read_text(encoding='utf-8'))
    model_path = output / 'sdk' / (final.stem + '.model3.json')
    new = json.loads(model_path.read_text(encoding='utf-8'))
    for folder in ['motions', 'expressions']:
        shutil.copytree(source_folder / 'sdk' / folder, output / 'sdk' / folder)
    for key in ['Motions', 'Expressions']:
        new['FileReferences'][key] = metadata['FileReferences'][key]
    new['Groups'] = metadata['Groups']
    save(model_path, new)
    mats = json.loads((source_folder / 'materials_motion.json').read_text(encoding='utf-8'))
    mats.update(model=str(final), model_sha256=sha(final))
    save(output / 'materials_motion.json', mats)
    save(output / 'binding.json', dict(spec, model=str(final), model_sha256=sha(final),
                                     unchanged_sources=unchanged, status='native_saved_pending_actual_motion_review'))
    if verify_frozen_docs() != freeze:
        raise ValueError('Frozen docs changed')
    print(json.dumps({'model': str(final), 'unchanged_sources': len(unchanged), 'records': records}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-folder', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    build(args.source_folder.resolve(), args.output.resolve(), args.config.resolve())
