"""Short check of ownership, nine-direction routing and bounded controls in the real Editor.

Runs against the visible running Editor through its bounded local bridge: it sets
real parameter values, reads the deformed mesh opacity and captures the Editor's
own GL framebuffer. No desktop input is simulated.
"""
from pathlib import Path
import argparse, json, urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binding', required=True, type=Path)
    parser.add_argument('--materials', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--port', type=int, default=47849)
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    binding = json.loads(a.binding.read_text(encoding='utf-8'))
    materials = json.loads(a.materials.read_text(encoding='utf-8'))

    def call(action, **kwargs):
        request = urllib.request.Request(
            'http://127.0.0.1:%d/api' % a.port,
            data=json.dumps({'op': 'extension', 'action': action, **kwargs}).encode(),
            headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.load(response)
        assert data['ok'], data
        return data['result']

    live = call('bindings')
    assert Path(live['file']).resolve() == Path(binding['model']).resolve(), (live['file'], binding['model'])
    expected = {row['artmesh_id']: row['bone'] for row in binding['sources']}
    assert {row['id'] for row in live['sources']} == set(expected), 'live branch set differs'
    wrong = [row for row in live['sources']
             if row['parent'] != expected[row['id']] or row['keyforms'] != 9]
    assert not wrong, wrong[:5]

    control_states = [
        ('head_z', {'ParamAngleZ': 10}),
        ('head_z_negative', {'ParamAngleZ': -10}),
        ('body', {'ParamBodyAngleX': 3, 'ParamBodyAngleZ': 3}),
        ('breath', {'ParamBreath': 1.0}),
        ('gaze', {'ParamEyeBallX': 1, 'ParamEyeBallY': -1}),
        ('hair', {'ParamHairFront': 1, 'ParamHairBack': -1}),
        ('skirt', {'ParamSkirt': 1}),
        ('arm', {'ParamArm': -1}),
    ]
    directions = [(row['id'], {'ParamAngleX': row['yaw'], 'ParamAngleY': row['pitch']})
                  for row in materials['poses']]
    capabilities = json.loads((a.binding.parent / 'capabilities.json').read_text(encoding='utf-8'))
    bounds = {p['id']: (p['min'], p['max']) for p in capabilities['parameters']}
    states, base_geometry, wrong_sources = [], {}, []
    for name, values in directions + control_states:
        for key, value in values.items():
            assert bounds[key][0] <= value <= bounds[key][1], (key, value, bounds[key])
        parameters = call('parameters', values=values)
        capture = call('capture', name=a.output.name + '_' + name)
        mesh = call('mesh_state')
        active = [row for row in mesh['meshes'] if row['opacity'] > 0.0001]
        if name in {row['id'] for row in materials['poses']}:
            pose = name
            expected_active = {row['artmesh_id'] for row in materials['layers'] if row['pose'] == pose}
            if {row['id'] for row in active} != expected_active:
                wrong_sources.append({'state': name, 'extra': sorted({r['id'] for r in active} - expected_active),
                                      'missing': sorted(expected_active - {r['id'] for r in active})})
            changed = None
        else:
            if not base_geometry:
                raise RuntimeError('Centre state must be measured first')
            changed = sum(1 for row in active
                          if row['geometry_sha256'] != base_geometry.get(row['id']))
            if not changed:
                wrong_sources.append({'state': name, 'reason': 'control changed no mesh geometry'})
        if name == 'base_open':
            base_geometry = {row['id']: row['geometry_sha256'] for row in active}
        states.append({'name': name, 'parameters': values,
                       'parameter_readback': {key: parameters['values'][key] for key in values},
                       'active_sources': [row['id'] for row in active],
                       'changed_meshes_vs_base': changed, 'capture': capture,
                       'last_updated_msec': mesh['last_updated_msec']})
        print(json.dumps({'state': name, 'active': len(active), 'changed': changed}), flush=True)
    call('parameters', values={})
    result = {'status': 'actual_editor_directions_and_controls_completed' if not wrong_sources else 'failed',
              'model': live['file'], 'parents_checked': len(expected),
              'parent_or_keyform_mismatch': wrong,
              'wrong_states': wrong_sources, 'states': states,
              'ui_input_calls': 0,
              'scope': 'Installed Editor model and view APIs plus its own native GL framebuffer.'
                       ' Display diagnostics are not a claim of artistic approval.'}
    (a.output / 'editor_result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    assert not wrong_sources, wrong_sources
    print(json.dumps({'status': result['status'], 'states': len(states)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
