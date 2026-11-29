"""Resolve prepared assets from the central library. Read only."""
from pathlib import Path
import argparse
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT/'assets/library'
SLOTS = ('mouth_inner', 'tongue', 'teeth_upper', 'lip_lower', 'lip_upper')


def read_index():
    return json.loads((LIBRARY/'INDEX.json').read_text(encoding='utf-8'))


def mouth_v2(kind):
    index = read_index()
    art = next(a for a in index['assets'] if a['id'] == 'mouth-art-v2')
    manifest_path = LIBRARY / art['source_manifest']
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if kind not in manifest['kinds']:
        raise ValueError(f'Unknown v2 mouth kind: {kind}')
    folder = LIBRARY / art['path']
    parts = []
    for slot in ('mouth_inner', 'tongue', 'teeth_upper'):
        entry = manifest['kinds'][kind][slot]
        path = folder / entry['png']
        parts.append({'slot': slot, 'png': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    return {'asset_id': 'mouth-art-v2', 'kind': kind, 'architecture': manifest['architecture'],
            'parts_bottom_to_top': parts, 'library_root': str(LIBRARY),
            'source_kind': 'prepared_generic_asset', 'usage': art['usage'], 'generates_images': False}


def mouth(kind, yaw, pitch, state):
    index = read_index()
    art = next(a for a in index['assets'] if a['id'] == 'mouth-art-v1')
    direction = 'yaw_'+('p' if yaw >= 0 else 'm')+str(abs(yaw))+'_pitch_'+('p' if pitch >= 0 else 'm')+str(abs(pitch))
    folder = LIBRARY/art['path']/kind/direction/state/'raw'
    parts = []
    for slot in SLOTS:
        path = folder/(slot+'.png')
        parts.append({'slot': slot, 'png': str(path), 'svg': str(path.with_suffix('.svg')),
                      'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    rig = next((a for a in index['assets'] if a['id'] == 'mouth-rig-v10'),None)
    return {'kind': kind, 'direction': direction, 'state': state, 'parts_bottom_to_top': parts,
            'rig': next((m for m in rig['models'] if m['kind'] == kind),None) if rig else None,
            'library_root': str(LIBRARY), 'source_kind': 'prepared_generic_asset',
            'usage': art['usage'], 'generates_images': False}


def expression(asset_id, yaw, pitch):
    asset = next((a for a in read_index()['assets']
                  if a['id'] == asset_id and a.get('category') == 'expression_overlay'), None)
    if asset is None:
        raise ValueError(f'Unknown expression asset: {asset_id}')
    source = LIBRARY/asset['source_manifest']
    manifest = json.loads(source.read_text(encoding='utf-8'))
    view = next((s for s in manifest['sets'] if (s['yaw'], s['pitch']) == (yaw, pitch)), None)
    if view is None:
        raise ValueError(f'No direction preset for yaw={yaw}, pitch={pitch}')
    folder = LIBRARY/asset['path']
    parts = [{**p, 'svg': str(folder/p['svg']), 'png': str(folder/p['png'])}
             for p in view['parts_bottom_to_top']]
    return {'asset_id': asset_id, 'label': asset['label'], 'direction': view['direction'],
            'canvas': manifest['canvas'], 'nominal_anchors': view['nominal_anchors'],
            'parts_bottom_to_top': parts, 'cubism_integration': manifest['cubism_integration'],
            'source_manifest': str(source), 'source_kind': asset['source_kind'],
            'usage': asset['usage'], 'generates_images': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('list')
    p = sub.add_parser('mouth')
    p.add_argument('--kind', choices=['normal', 'canine', 'shark', 'vampire'], required=True)
    p.add_argument('--yaw', type=int, choices=[-30, 0, 30], default=0)
    p.add_argument('--pitch', type=int, choices=[-20, 0, 20], default=0)
    p.add_argument('--state', choices=['small', 'medium', 'wide'], default='wide')
    p2 = sub.add_parser('mouth-v2')
    p2.add_argument('--kind', choices=['normal', 'canine', 'shark', 'vampire'], required=True)
    p = sub.add_parser('expression')
    p.add_argument('--asset', required=True, help='Expression asset ID from the central index')
    p.add_argument('--yaw', type=int, choices=[-30, 0, 30], default=0)
    p.add_argument('--pitch', type=int, choices=[-20, 0, 20], default=0)
    args = parser.parse_args()
    try:
        if args.command == 'list':
            result = read_index()
        elif args.command == 'mouth':
            result = mouth(args.kind, args.yaw, args.pitch, args.state)
        elif args.command == 'mouth-v2':
            result = mouth_v2(args.kind)
        else:
            result = expression(args.asset, args.yaw, args.pitch)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))
