"""Transfer reviewed native XY forms into the same character's full Cubism rig."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_native_face_phase import record
from bind_fresh_native_head_body import points, run_native
from cubism_doc_api import ModelDocument
from cubism_native_export import ROOT, sha
from cubism_verify_source_layers import image_mapping
from frozen_docs import verify_frozen_docs


def read(path):
    return json.loads(path.read_bytes())


def verified(artifact):
    path = Path(artifact['path']).resolve()
    if sha(path) != artifact['sha256']:
        raise ValueError('Evidence changed: '+str(path))
    return path


def default_form(doc, source):
    return next(form for key, form in doc.forms(source) if all(
        value == float(doc.field(doc.parameters[pid], 'defaultValue').text) for pid, value in key.items()
    ))


def main(spec_path):
    spec_path = spec_path.resolve()
    spec = read(spec_path)
    freeze = verify_frozen_docs()
    if spec['schema'] != 'cubism-native-face-integration/1' or spec['frozen_snapshot'] != freeze:
        raise ValueError('Expected a current integration plan')
    face_file, carrier_file, review_file = (verified(spec[name]) for name in ('face', 'carrier', 'review'))
    rig = face_file.parent.parent
    out = Path(spec['output']).resolve()
    if (
        not rig.is_relative_to(ROOT/'workspace') or rig.name != 'rigging'
        or rig != carrier_file.parent.parent or rig != out.parent
        or not out.name.startswith('native_autoface_')
        or not spec_path.is_relative_to(rig/'config') or not review_file.is_relative_to(rig/'config')
    ):
        raise ValueError('Use matching character files and a fresh native output folder')
    review = read(review_file)
    if (review['stage'], review['status'], review['model_sha256']) != ('corners', 'passed', spec['face']['sha256']):
        raise ValueError('Face corners must pass review before integration')
    if review['imagegen']['tool'] != 'image_gen.imagegen':
        raise ValueError('Face corners lack the required ImageGen review')
    for entry in (review['audit'], *review['imagegen']['inputs'], review['imagegen']['output']):
        verified(entry)
    audit = read(verified(review['audit']))
    if audit['model_sha256'] != spec['face']['sha256'] or audit['source_integrity']['targets'] != spec['face_targets']:
        raise ValueError('Integration targets differ from the reviewed native stage')

    face, carrier = ModelDocument(face_file), ModelDocument(carrier_file)
    face_images, carrier_images = image_mapping(face), image_mapping(carrier)
    for ident, image in face_images.items():
        reference = carrier_images[ident]
        if (
            image['image'].size != reference['image'].size or image['image'].tobytes() != reference['image'].tobytes()
            or any(image[name] != reference[name] for name in ('placement', 'optional_placement'))
        ):
            raise ValueError('The carrier contains different source pixels or registration for '+ident)
    axes = {'ParamAngleX', 'ParamAngleY'}
    face_index = {row['id']: row for row in face.inspect()['sources']}
    carrier_index = {row['id']: row for row in carrier.inspect()['sources']}
    head_id, branch_id = spec['head_parent'], spec['face_branch']
    for identifier in [head_id, branch_id]:
        src, dest = face.source(identifier), carrier.source(identifier)
        if not np.allclose(points(face, default_form(face, src)), points(carrier, default_form(carrier, dest)), atol=3e-5, rtol=0):
            raise ValueError('Head coordinate frame changed at '+identifier)
    carrier_parent_guid = carrier.source_guid(carrier.source(branch_id)).get('uuid')
    face_parent_guid = face.source_guid(face.source(branch_id)).get('uuid')
    native_rotations = {}
    for identifier, expected in (
        (head_id, axes), ('NativeBodyFollowXY', axes), ('NativeBodyXY', {'ParamBodyAngleX', 'ParamBodyAngleY'}),
    ):
        extensions = list(carrier.source(identifier).iter('CRotate3DExtension'))
        if len(extensions) != 1 or set(carrier_index[identifier]['parameter_keys']) != expected:
            raise ValueError('Missing shared native rotation on '+identifier)
        extension = extensions[0]
        native_rotations[identifier] = {
            'axes': sorted(expected),
            'angles': [float(carrier.field(extension, name).text) for name in ('rotationRangeX', 'rotationRangeY')],
        }

    changes = []
    for category, target in spec['face_targets'].items():
        identifier = target['deformer']
        src, dest = face.source(identifier), carrier.source(identifier)
        if face_index[identifier]['parent_guid'] != face_parent_guid or carrier_index[identifier]['parent_guid'] != carrier_parent_guid:
            raise ValueError('Face branch is not a corresponding parent for '+identifier)
        if not np.array_equal(points(face, default_form(face, src)), points(carrier, default_form(carrier, dest))):
            raise ValueError('Neutral shape changed for '+identifier)
        keys = carrier_index[identifier]['parameter_keys']
        if set(keys) != axes or keys != face_index[identifier]['parameter_keys'] or len(carrier.forms(dest)) != len(face.forms(src)):
            raise ValueError('Incompatible native key grid for '+identifier)
        for key, form in face.forms(src):
            carrier.apply({
                'op': 'set_form_positions', 'target': identifier, 'parameters': key,
                'space': 'parent_local', 'positions': points(face, form).tolist(),
            })
        changes.append({'category': category, 'target': identifier, 'forms': len(face.forms(src))})

    out.mkdir()
    authored = out/'NativeFaceIntegration_Authored.cmo3'
    carrier.write_new(authored)
    save_spec = out/'save_spec.json'
    record(save_spec, {'operations': []})
    model = out/'NativeFaceIntegration.cmo3'
    run_native(
        [ROOT/'tools/cubism_native_hierarchy.py', authored, '--spec', save_spec, '--output', model, '--heap-gb', 8],
        out/'native_save.log',
    )
    result = ModelDocument(model)
    after = image_mapping(result)
    if after.keys() != carrier_images.keys() or any(
        after[ident]['image'].tobytes() != item['image'].tobytes()
        or after[ident]['image'].size != item['image'].size
        or any(after[ident][name] != item[name] for name in ('model_image_guid', 'placement', 'optional_placement'))
        for ident, item in carrier_images.items()
    ):
        raise ValueError('Integrated ArtMesh source pixels or placement changed')
    if [(r['id'], r['parent_guid']) for r in result.inspect()['sources']] != [
        (r['id'], r['parent_guid']) for r in carrier_index.values()
    ]:
        raise ValueError('Integration changed the saved parent hierarchy')
    for original in carrier.sources:
        identifier = carrier.source_id(original)
        forms = result.forms(result.source(identifier))
        expected = carrier.forms(original)
        if len(forms) != len(expected):
            raise ValueError('Key count changed at '+identifier)
        for (key, form), (expected_key, expected_form) in zip(forms, expected):
            if key != expected_key:
                raise ValueError('Key coordinates changed at '+identifier)
            positions = result.field(form, 'positions')
            if positions is not None and not np.array_equal(points(result, form), points(carrier, expected_form), equal_nan=True):
                raise ValueError('Save changed the expected geometry at '+identifier)
    if verify_frozen_docs() != freeze:
        raise ValueError('Frozen requirements changed during integration')
    receipt = {
        'status': 'integrated_pending_visual_review', 'model': {'path': str(model), 'sha256': sha(model)},
        'plan_sha256': sha(spec_path), 'face': spec['face'], 'carrier': spec['carrier'], 'face_review': spec['review'],
        'face_forms': changes, 'preserved_image_sources': len(after), 'native_rotation': native_rotations,
        'frozen_snapshot': freeze, 'user_acceptance': False,
    }
    record(out/'integration_receipt.json', receipt)
    print(json.dumps(receipt['model']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path)
    main(parser.parse_args().spec)
