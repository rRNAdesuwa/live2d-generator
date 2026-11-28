"""Capture saved native integration or eye/mouth states for visual review."""
import argparse
from pathlib import Path

from audit_native_face_phase import capture_editor, record, render, review_sheet
from cubism_doc_api import ModelDocument
from cubism_native_export import sha
from frozen_docs import verify_frozen_docs
from integrate_native_face_keys import read, verified


RECEIPTS = {'integration': 'integration_receipt.json', 'eye_mouth': 'eye_mouth_receipt.json'}


def artifact(path):
    return {'path': str(path), 'sha256': sha(path)}


def main(stage, model, states_file, out, port):
    freeze = verify_frozen_docs()
    receipt_path = model.parent / RECEIPTS[stage]
    receipt = read(receipt_path)
    if verified(receipt['model']) != model or receipt['frozen_snapshot'] != freeze:
        raise ValueError('Expected a matching native save receipt and current freeze')
    spec = read(states_file)
    if spec['stage'] != stage or not states_file.is_relative_to(model.parent.parent / 'config'):
        raise ValueError('Expected stage-specific capture states in the same project')
    doc = ModelDocument(model)
    ids = [doc.source_id(source) for source in doc.sources if source.tag == 'CArtMeshSource']
    out.mkdir()
    editor = spec.get('editor', {})
    if editor:
        capture_editor(model, editor['drawables'], editor['states'], out / 'editor_geometry.json')
    groups = {}
    sdk = None
    for index, (name, view) in enumerate(spec['groups'].items()):
        if not name.isidentifier() or not all(state.isidentifier() for state in view['states']):
            raise ValueError('Capture group and state names must be identifiers')
        dest = out / name
        dest.mkdir()
        ppu = spec.get('pixels_per_unit', 1280)
        frames = render(model, ids, view['states'], dest, port + index*2, view['center'], view['scale'], ppu, sdk=sdk)
        if sdk is None:
            sdk = dest / 'sdk'
        sheet = dest / 'sheet.png'
        review_sheet(frames, view['states'], sheet)
        groups[name] = {
            'runtime': artifact(frames / 'runtime_result.json'),
            'sheet': artifact(sheet),
            'frames': [{**artifact(frames / (key+'.png')), 'values': values} for key, values in view['states'].items()],
        }
    if verify_frozen_docs() != freeze or sha(model) != receipt['model']['sha256']:
        raise ValueError('Frozen requirements or model changed during capture')
    report = {'stage': stage, 'status': 'awaiting_visual_review', 'model': receipt['model'],
              'native_save': artifact(receipt_path), 'capture_spec': artifact(states_file),
              'frozen_snapshot': freeze, 'groups': groups}
    if editor:
        report['editor_geometry'] = artifact(out / 'editor_geometry.json')
    record(out / 'audit.json', report)
    print(out / 'audit.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=RECEIPTS)
    parser.add_argument('model', type=Path)
    parser.add_argument('states', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--port', required=True, type=int)
    args = parser.parse_args()
    main(args.stage, args.model.resolve(), args.states.resolve(), args.output.resolve(), args.port)
