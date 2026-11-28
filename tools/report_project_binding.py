"""Assemble this project's own binding delivery records from the stage receipts."""
from pathlib import Path
import argparse, hashlib, json

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binding-dir', required=True, type=Path)
    parser.add_argument('--materials', required=True, type=Path)
    parser.add_argument('--rig-spec', required=True, type=Path)
    parser.add_argument('--motion-policy', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    a = parser.parse_args()
    binding_dir = a.binding_dir.resolve()
    materials = read(a.materials)
    spec = read(a.rig_spec)
    bones = spec['slot_bone']
    hierarchy = read(binding_dir / 'hierarchy_receipt.json')
    author = read(binding_dir / 'author_receipt.json')
    physics = read(binding_dir / 'physics_receipt.json')
    model = binding_dir / 'purple_02_physics.cmo3'
    rows = []
    for row in materials['layers']:
        rows.append({'artmesh_id': row['artmesh_id'], 'pose': row['pose'], 'slot': row['slot'],
                     'bone': bones[row['slot']], 'draw_order': row['draw_order'],
                     'parameters': row['parameters'], 'source': row['image'],
                     'source_sha256': row['image_sha256'],
                     'direction_matrix_forms': 9,
                     'own_node_geometry': 'native imported position',
                     'transition_geometry': 'same slot own silhouette of the neighbouring direction'
                                            ' with the measured positive bbox-affine fallback'})
    binding = {'schema': 'project-nine-view-binding/1',
               'status': 'native_bound_and_exported_needs_motion_review',
               'project': spec['project'],
               'model': str(model), 'model_sha256': sha(model),
               'materials': str(a.materials.resolve()), 'materials_sha256': sha(a.materials),
               'rig_spec': str(a.rig_spec.resolve()), 'rig_spec_sha256': sha(a.rig_spec),
               'motion_policy_snapshot': str(a.motion_policy.resolve()),
               'motion_policy_sha256': sha(a.motion_policy),
               'poses': materials['poses'], 'slots': materials['slots'],
               'draw_order': {slot: min(r['draw_order'] for r in materials['layers'] if r['slot'] == slot)
                              for slot in materials['slots']},
               'deformers': hierarchy['created'],
               'warp_control_canvas_extents': hierarchy['warp_control_canvas_extents'],
               'source_branches': len(rows), 'direction_keyforms': author['direction_keyforms'],
               'transition_geometry': author['transition_geometry'],
               'controls': author['controls'], 'parameters': author['parameters'],
               'physics': {'file': physics['output'], 'settings': physics['settings'],
                           'document': physics['physics'],
                           'outputs': ['ParamHairBack', 'ParamHairFront', 'ParamSkirt']},
               'missing_direction_parts': materials['missing'],
               'omitted_layers': materials['omitted'],
               'methods': ['Installed native PSD import into a new model source (no other character template).',
                           'Explicit source grids inside each own published alpha box.',
                           'Installed native deformer creation and preserving hierarchy conversion.',
                           'Real XY keyform grids with own direction images and bounded transition geometry.',
                           'Native offscreen NORMAL/DISJOINT children inside NORMAL/OVER slot parts.',
                           'Installed native physics3 import and native SDK export.'],
               'unsupported': spec['unsupported'],
               'sources': rows}
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'binding.json').write_text(json.dumps(binding, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lines = ['artmesh_id,pose,slot,bone,draw_order,param_angle_x,param_angle_y,source_sha256']
    for row in rows:
        lines.append(','.join([row['artmesh_id'], row['pose'], row['slot'], row['bone'],
                               str(row['draw_order']), str(row['parameters']['ParamAngleX']),
                               str(row['parameters']['ParamAngleY']), row['source_sha256']]))
    (out / 'layer_bone_map.csv').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'status': binding['status'], 'branches': len(rows),
                      'binding': str(out / 'binding.json')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
