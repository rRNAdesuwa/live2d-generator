"""Build a new project's nine-view binding materials from its own exported PSDs.

Reads the project's PSD delivery (one PSD per direction, real layer names), and
publishes one full-canvas PNG per direction/slot plus a materials manifest and a
stack-ordered import PSD. No image is generated, resampled or borrowed from
another direction; every layer is cropped from its own direction's PSD with the
recorded offset, and every crop is re-pasted at its original canvas position and
compared pixel-for-pixel before publication.
"""
from pathlib import Path
import argparse, hashlib, json, re, sys
from PIL import Image
from psd_tools import PSDImage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '.local/psdkit'))

SCHEMA = 'project-nine-view-materials/1'
PORTABLE = re.compile(r'[A-Za-z_][A-Za-z0-9_]*$')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def canvas_of(layer, size):
    image = Image.new('RGBA', size)
    image.paste(layer.topil().convert('RGBA'), (int(layer.left), int(layer.top)))
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-plan', required=True, type=Path,
                        help='raw/config/plan.json of the project; direction yaw/pitch come from its own jobs')
    parser.add_argument('--psd-dir', required=True, type=Path,
                        help='PSD delivery directory of the project (one PSD per direction)')
    parser.add_argument('--export-manifest', required=True, type=Path,
                        help='export manifest that names each direction PSD file')
    parser.add_argument('--output', required=True, type=Path)
    a = parser.parse_args()

    plan = read(a.project_plan)
    export = read(a.export_manifest)
    jobs = {j['id']: j for j in plan['jobs']}
    grid = sorted([j for j in plan['jobs'] if j['id'] == 'base_open' or j['id'].startswith('yaw_')],
                  key=lambda j: (j['pitch'], j['yaw']))
    if len(grid) != 9:
        raise ValueError('Exactly the nine directional jobs are required; found %d' % len(grid))
    poses = [{'id': j['id'], 'yaw': j['yaw'], 'pitch': j['pitch']} for j in grid]
    for pose in poses:
        pose['job'] = jobs[pose['id']]
    files = {row['variant']: row for row in export['files']}
    out = a.output.resolve()
    if out.exists():
        raise FileExistsError('Output directory must be new: ' + str(out))
    out.mkdir(parents=True)

    canvas = None
    rows, omitted, pose_records = [], [], []
    # The center direction owns the canonical draw order; every other direction
    # must be that order with its own absent layers removed.
    center = files['base_open']
    center_psd = PSDImage.open(a.psd_dir / center['file'])
    canvas = (int(center_psd.width), int(center_psd.height))
    stack_order = []
    for layer in center_psd.descendants():
        if layer.is_group():
            continue
        name = str(layer.name)
        image = canvas_of(layer, canvas)
        if image.getchannel('A').getbbox() is None:
            continue
        stack_order.append(name)
        if not PORTABLE.match(name):
            raise ValueError('Portable semantic layer name required: ' + name)
    seen_pairs = set()
    for pose in poses:
        entry = files.get(pose['id'])
        if entry is None:
            raise ValueError('Direction missing from export manifest: ' + pose['id'])
        psd_path = a.psd_dir / entry['file']
        if sha(psd_path) != entry['sha256']:
            raise ValueError('Exported PSD changed since the delivery manifest: ' + str(psd_path))
        psd = PSDImage.open(psd_path)
        size = (int(psd.width), int(psd.height))
        if size != canvas:
            raise ValueError('Direction canvases differ: ' + pose['id'])
        order, layers = [], {}
        for layer in psd.descendants():
            if layer.is_group():
                continue
            name = str(layer.name)
            if not PORTABLE.match(name):
                raise ValueError('Portable semantic layer name required: ' + name)
            if name in layers:
                raise ValueError('Duplicate layer name in one direction: ' + name)
            image = canvas_of(layer, size)
            if image.getchannel('A').getbbox() is None:
                omitted.append({'pose': pose['id'], 'slot': name,
                                'reason': 'Layer has no visible pixels in its own direction PSD.'})
                continue
            order.append(name)
            layers[name] = {'image': image, 'offset': [int(layer.left), int(layer.top)]}
        # A direction may omit a layer that the exporter recorded as missing in
        # that direction; the relative order of its remaining layers must still
        # be the center order with the absent names removed.
        expected = [name for name in stack_order if name in layers]
        if order != expected:
            raise ValueError('Direction PSD stack order is not a center-order subsequence: ' + pose['id'])
        pose_dir = out / pose['id']
        pose_dir.mkdir()
        records = []
        for slot in order:
            image = layers[slot]['image']
            path = pose_dir / (slot + '.png')
            image.save(path)
            if Image.open(path).convert('RGBA').tobytes() != image.tobytes():
                raise ValueError('Published PNG differs from its PSD layer: ' + str(path))
            identifier = 'V_' + pose['id'] + '_' + slot
            if not PORTABLE.match(identifier) or identifier in seen_pairs:
                raise ValueError('ArtMesh identity collision: ' + identifier)
            seen_pairs.add(identifier)
            bbox = list(image.getchannel('A').getbbox())
            rows.append({'artmesh_id': identifier, 'pose': pose['id'], 'slot': slot,
                         'parameters': {'ParamAngleX': pose['yaw'], 'ParamAngleY': pose['pitch']},
                         'position': layers[slot]['offset'], 'alpha_bbox': bbox,
                         'image': str(path), 'image_sha256': sha(path),
                         'rgba_sha256': hashlib.sha256(image.tobytes()).hexdigest()})
            records.append({'slot': slot, 'image': str(path), 'sha256': sha(path),
                            'rgba_sha256': hashlib.sha256(image.tobytes()).hexdigest(), 'bbox': bbox})
        pose_records.append({'id': pose['id'], 'yaw': pose['yaw'], 'pitch': pose['pitch'],
                             'psd': str(psd_path), 'psd_sha256': entry['sha256'],
                             'psd_incomplete_reason': entry.get('missing', []),
                             'layers': records})
        print('Prepared direction ' + pose['id'] + ': ' + str(len(order)) + ' slots', flush=True)

    slots_present = {slot: sorted({r['pose'] for r in rows if r['slot'] == slot}) for slot in stack_order}
    missing = {slot: [p['id'] for p in poses if p['id'] not in present] for slot, present in slots_present.items()}
    missing = {slot: value for slot, value in missing.items() if value}
    if missing:
        print('Slots missing in some directions: ' + json.dumps(missing, ensure_ascii=False), flush=True)

    from psd_builder import build_psd
    ordered = []
    for index, slot in enumerate(stack_order):
        for pose in poses:
            match = next((r for r in rows if r['slot'] == slot and r['pose'] == pose['id']), None)
            if match is None:
                continue
            match['draw_order'] = 10 * (index + 1)
            ordered.append({'name': match['artmesh_id'],
                            'image': Image.open(match['image']).convert('RGBA')})
    if len(ordered) != len(rows):
        raise ValueError('Import layer count differs from prepared rows')
    psd_out = out / 'nine_view_binding_materials.psd'
    built = build_psd(canvas_size=canvas, layers=ordered, out_path=str(psd_out), crop_to_content=True)
    if len(ordered) != built['layer_count']:
        raise ValueError('Written PSD layer count differs: ' + str(built['layer_count']))
    manifest = {'schema': SCHEMA, 'status': 'prepared_for_binding',
                'project_plan': str(a.project_plan.resolve()), 'project_plan_sha256': sha(a.project_plan),
                'export_manifest': str(a.export_manifest.resolve()),
                'export_manifest_sha256': sha(a.export_manifest),
                'psd': str(psd_out), 'psd_sha256': sha(psd_out),
                'canvas': list(canvas), 'poses': pose_records, 'slots': stack_order,
                'draw_order_rule': 'Ascending stack position of the direction PSD, bottom to top, x10.',
                'layers': rows, 'omitted': omitted, 'missing': missing,
                'pixel_policy': 'Each slot image is that direction own exported PSD layer at its recorded offset; no resampling, no cross-direction substitution, no generated pixels.',
                'qwen_calls': 0, 'see_through_calls_this_stage': 0}
    save(out / 'materials.json', manifest)
    print(json.dumps({'status': manifest['status'], 'branches': len(rows), 'slots': len(stack_order),
                      'poses': len(poses), 'psd': str(psd_out),
                      'psd_bytes': psd_out.stat().st_size}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
