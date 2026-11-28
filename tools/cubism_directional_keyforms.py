"""Bind each XY grid node to that pose's actual SeeThrough ArtMeshes.

This is an offline, version-scoped document API, not a public Editor WebSocket
endpoint. It never sends UI input. Separate image-bearing ArtMeshes are needed:
an ArtMesh's ModelImage is not a per-keyform texture property.

This first API verifies source routing and writes real opacity keyforms. It does
NOT solve cross-view mesh correspondence or certify continuous/artistic rigging.
Only isolated source-routing probes are supported until that work is verified.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import math
import re

from PIL import Image
from cubism_doc_api import ModelDocument
from cubism_verify_source_layers import image_mapping

ROOT = Path(__file__).resolve().parents[1]
COMMIT = 'df019de5129d6c4b406587a14c3501669441a783'
CATEGORIES = {
    'face.png': 'face', 'ears.png': 'face', 'eyewhite.png': 'face',
    'irides.png': 'face', 'eyelash.png': 'face', 'eyebrow.png': 'face',
    'nose.png': 'face', 'mouth.png': 'face', 'headwear.png': 'face',
    'earwear.png': 'face', 'front hair.png': 'hair', 'back hair.png': 'hair',
    'neck.png': 'body', 'topwear.png': 'body', 'bottomwear.png': 'body',
    'legwear.png': 'body', 'footwear.png': 'body', 'handwear.png': 'body',
    'wings.png': 'body', 'tail.png': 'body', 'neckwear.png': 'body',
    'objects.png': 'body', 'eyewear.png': 'face',
}
IDENTITY = [1., 0., 0., 0., 1., 0.]


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def require(test, message):
    if not test:
        raise ValueError(message)


def file_record(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha(path)}


def validate_spec(path):
    path = Path(path).resolve()
    spec = read(path)
    require(spec.get('schema') == 'cubism-directional-materials/1', 'Unknown source-routing schema')
    require(spec.get('purpose') == 'source_routing_probe',
            'This API only verifies source routing; it cannot certify complete rigging')
    require(spec.get('geometry_policy') == 'native_source_geometry', 'Implicit projection/retargeting forbidden')
    frozen = ROOT / 'FROZEN_TECH_PATH.md'
    lock = ROOT / 'FROZEN_TECH_PATH.lock.json'
    require(sha(frozen) == read(lock)['sha256'], 'Frozen document hash mismatch')
    watched = [file_record(p) for p in [path, frozen, lock]]
    run = Path(spec['source_run']).resolve()
    plan = read(run / 'plan.json')
    watched.append(file_record(run / 'plan.json'))
    jobs = {j['id']: j for j in plan['jobs'] if j['id'] == 'base_open' or j['id'].startswith('yaw_')}
    require(len(jobs) == 9, 'Source run must contain exactly the formal nine directional jobs')
    axes = spec['axes']
    require(len(axes) == 2 and [a['source_axis'] for a in axes] == ['yaw', 'pitch'], 'Explicit yaw/pitch axes required')
    require(len({a['id'] for a in axes}) == 2, 'Axes must have distinct parameter IDs')
    for a in axes:
        require(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', a['id']) is not None, 'Invalid parameter ID')
        require(type(a['sign']) is int and a['sign'] in [-1, 1], 'Explicit axis sign must be +1 or -1')
        keys = a['keys']
        require(len(keys) == 3 and keys == sorted(set(keys)) and keys[1] == 0 and
                all(type(k) in [int, float] and math.isfinite(k) for k in keys), 'Three finite ordered keys including zero required')
    slots = spec['slots']
    require(len({s['id'] for s in slots}) == len(slots) and slots, 'Unique semantic slots required')
    require({s['category'] for s in slots} == {'face', 'body', 'hair'}, 'Face, body and hair must all be represented')
    for s in slots:
        require(CATEGORIES.get(s['raw']) == s['category'], 'Unregistered raw semantic/category')
    require(len({s['raw'] for s in slots}) == len(slots), 'One raw part cannot fill two semantic slots')
    poses = spec['poses']
    require(len(poses) == 9 and {p['id'] for p in poses} == set(jobs), 'All nine actual poses required; rest_closed is not the center')
    require(spec['center_pose'] == 'base_open', 'Center must use base_open')
    expected = set(itertools.product(*[a['keys'] for a in axes]))
    seen_cells, rows, ids, raw_paths = set(), [], set(), set()
    per_slot_hashes = {s['id']: set() for s in slots}
    for pose in poses:
        job = jobs[pose['id']]
        cell = tuple(job[a['source_axis']] * a['sign'] for a in axes)
        require(cell in expected and cell not in seen_cells, 'Wrong or duplicate pose/parameter cell')
        require(pose['parameters'] == dict(zip([a['id'] for a in axes], cell)), 'Pose parameters disagree with source run and sign mapping')
        require((pose['id'] == 'base_open') == (cell == (0, 0)), 'Frontal image may only own the center')
        seen_cells.add(cell)
        attempt = run / 'jobs' / pose['id'] / f"a{job['attempt']:02d}"
        require(Path(pose['attempt_dir']).resolve() == attempt.resolve(), 'Wrong pose or stale attempt directory')
        raw_manifest_path = attempt / 'raw-parts.json'
        receipt_path = attempt / 'seethrough/execution-receipt.json'
        input_path = attempt / 'qwen.png'
        raw_manifest, receipt = read(raw_manifest_path), read(receipt_path)
        require(raw_manifest['variant'] == pose['id'], 'Raw manifest belongs to another pose')
        require(receipt.get('status') == 'completed' and receipt.get('returncode') == 0 and
                receipt.get('source_commit') == COMMIT, 'Unverified SeeThrough execution')
        require(Path(receipt['input']).resolve() == input_path.resolve(), 'SeeThrough input belongs to another pose')
        input_sha, receipt_sha = sha(input_path), sha(receipt_path)
        require(input_sha == pose['qwen_sha256'] == receipt['input_sha256'] == raw_manifest['qwen_sha256'], 'Qwen/input source mismatch')
        require(receipt_sha == pose['receipt_sha256'] == raw_manifest['seethrough_receipt_sha256'], 'SeeThrough receipt mismatch')
        watched.extend(file_record(p) for p in [raw_manifest_path, receipt_path, input_path])
        parts = {p['source']: p for p in raw_manifest['parts']}
        require(len(pose['layers']) == len(slots) and {l['slot'] for l in pose['layers']} == {s['id'] for s in slots},
                'Missing, duplicate or extra semantic slot in pose')
        layers = {l['slot']: l for l in pose['layers']}
        for slot in slots:
            layer = layers[slot['id']]
            raw = attempt / 'seethrough/qwen' / slot['raw']
            require(Path(layer['source']).resolve() == raw.resolve(), 'Cross-pose/optimized/non-SeeThrough image forbidden')
            require(raw.resolve() not in raw_paths, 'Raw source reused across poses/slots')
            raw_paths.add(raw.resolve())
            digest = sha(raw)
            require(digest == layer['sha256'] == parts[slot['raw']]['sha256'], 'Raw source hash mismatch')
            require(digest not in per_slot_hashes[slot['id']], 'Same image reused for different directional nodes')
            per_slot_hashes[slot['id']].add(digest)
            identifier = layer['artmesh_id']
            require(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', identifier) is not None and identifier not in ids, 'ArtMesh must be unique per pose/slot')
            ids.add(identifier)
            with Image.open(raw) as im:
                require(list(im.size) == spec['canvas'] and im.mode == 'RGBA', 'Raw canvas/mode mismatch')
                require(im.getchannel('A').getbbox() is not None, 'Empty raw image is not a directional part')
            watched.append(file_record(raw))
            rows.append({'pose': pose['id'], 'slot': slot['id'], 'category': slot['category'],
                         'artmesh_id': identifier, 'parameters': pose['parameters'],
                         'source': str(raw.resolve()), 'source_sha256': digest,
                         'qwen_sha256': input_sha, 'receipt_sha256': receipt_sha})
    require(seen_cells == expected, 'Incomplete nine-node grid')
    return spec, rows, watched


def assert_inputs_unchanged(watched):
    for r in watched:
        require(sha(r['path']) == r['sha256'], 'Input changed during operation: ' + r['path'])


def validate_model_sources(doc, rows):
    actual = image_mapping(doc)
    require(set(actual) == {r['artmesh_id'] for r in rows},
            'Unmapped/missing ArtMeshes forbidden: a leftover front-view drawable could leak into new keys')
    for r in rows:
        item = actual[r['artmesh_id']]
        require(item['name'] == r['artmesh_id'] and item['placement'] == IDENTITY and item['optional_placement'] == IDENTITY,
                'Source placement or ModelImage ownership differs')
        with Image.open(r['source']) as im:
            require(item['image'].size == im.size and item['image'].tobytes() == im.tobytes(),
                    'Embedded image is not the registered same-direction raw: ' + r['artmesh_id'])
        r['model_image_guid'] = item['model_image_guid']
        r['archive_image_entry'] = item['archive_entry']
    return actual


def verify_grid(doc, spec, rows):
    keys = {a['id']: a['keys'] for a in spec['axes']}
    nodes = list(itertools.product(*keys.values()))
    active = {node: [] for node in nodes}
    forms = []
    for r in rows:
        source = doc.source(r['artmesh_id'])
        require(doc.named(source, 'isVisible', 'b').text == 'true', 'Visible source flag required for export')
        found = doc.forms(source)
        require(len(found) == 9, 'Every source branch requires all nine real keyforms')
        seen = set()
        for params, form in found:
            require(set(params) == set(keys), 'Unexpected parameter axis')
            node = tuple(params[p] for p in keys)
            require(node in active and node not in seen, 'Wrong/duplicate keyform node')
            seen.add(node)
            opacity = float(doc.field(next(form.iter('ACDrawableForm')), 'opacity').text)
            wanted = float(params == r['parameters'])
            require(opacity == wanted, 'Wrong directional image active at keyform: ' + r['artmesh_id'])
            if opacity:
                active[node].append(r)
            forms.append({'artmesh_id': r['artmesh_id'], 'parameters': params,
                          'keyform_guid': doc.resolve(doc.named(form, 'guid', 'CFormGuid')).get('uuid'), 'opacity': opacity,
                          'owning_pose': r['pose'], 'source_sha256': r['source_sha256']})
    for node, selected in active.items():
        require(len(selected) == len(spec['slots']), 'Wrong number of active parts at node')
        require(len({r['pose'] for r in selected}) == 1, 'Mixed directional sources at node')
        if node != (0, 0):
            require(all(r['pose'] != 'base_open' for r in selected), 'Frontal material leaked into added keyform')
    return forms


def execute(command, model, spec_path, output):
    output = Path(output).resolve()
    require(not output.exists(), 'Output already exists; use a new version')
    if command == 'apply':
        require(not output.with_suffix(output.suffix + '.directional.json').exists(), 'Receipt already exists; use a new version')
    spec, rows, watched = validate_spec(spec_path)
    model = Path(model).resolve()
    watched.append(file_record(model))
    doc = ModelDocument(model)
    validate_model_sources(doc, rows)
    if command == 'apply':
        for r in rows:
            require(doc.forms(doc.source(r['artmesh_id']))[0][0] == {} and len(doc.forms(doc.source(r['artmesh_id']))) == 1,
                    'Expected newly imported unbound source branches; do not overwrite old synthetic keys')
        for a in spec['axes']:
            require(a['id'] in doc.parameters, 'Parameter absent from imported document')
            doc.apply({'op': 'set_parameter', 'parameter': a['id'],
                       'values': {'minValue': a['keys'][0], 'maxValue': a['keys'][-1], 'defaultValue': 0}})
        keys = {a['id']: a['keys'] for a in spec['axes']}
        for r in rows:
            # Layer stack is explicit within each pose, never flattened whole-pose images.
            slot_index = [s['id'] for s in spec['slots']].index(r['slot'])
            cells = [{'parameters': dict(zip(keys, node)), 'template_parameters': {},
                      'opacity': float(dict(zip(keys, node)) == r['parameters']),
                      'draw_order': 100 + slot_index * 50}
                     for node in itertools.product(*keys.values())]
            doc.apply({'op': 'set_keyform_grid', 'target': r['artmesh_id'], 'keys': keys, 'forms': cells})
        verify_grid(doc, spec, rows)
        assert_inputs_unchanged(watched)
        output.parent.mkdir(parents=True, exist_ok=True)
        doc.write_new(output)
        doc = ModelDocument(output)
        validate_model_sources(doc, rows)
    forms = verify_grid(doc, spec, rows)
    assert_inputs_unchanged(watched)
    result = {'schema': 'cubism-directional-keyforms-receipt/1',
              'status': 'source_routing_document_verified_requires_native_runtime_check',
              'purpose': spec['purpose'], 'ui_input_calls': 0,
              'nine_view_artistic_acceptance': False, 'complete_rigging': False,
              'limitation': 'Native source geometry with nodal opacity keys only. No cross-view geometry correspondence; crossfades can ghost. Rejected source material remains rejected.',
              'model': file_record(output if command == 'apply' else model),
              'spec': file_record(spec_path), 'protected_inputs': watched,
              'slots': spec['slots'], 'poses': spec['poses'], 'sources': rows, 'keyforms': forms,
              'keyform_count': len(forms), 'frontal_active_at_noncenter_nodes': 0}
    dest = output.with_suffix(output.suffix + '.directional.json') if command == 'apply' else output
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps({'status': result['status'], 'source_branches': len(rows), 'keyforms': len(forms),
                      'report': str(dest), 'ui_input_calls': 0, 'complete_rigging': False}))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['apply', 'inspect'])
    p.add_argument('model', type=Path)
    p.add_argument('--spec', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    execute(a.command, a.model, a.spec, a.output)
