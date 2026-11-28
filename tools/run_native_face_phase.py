"""Run one planned stage of Cubism's native face generator in the live Editor."""
import argparse
import json
from pathlib import Path

from capture_neck_roll_editor import open_model
from cubism_native_export import ROOT, sha
from frozen_docs import verify_frozen_docs
from prepare_head_neck_depth_candidate import api


def run(spec_path):
    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_bytes())
    freeze = verify_frozen_docs()
    source = Path(spec['source']).resolve()
    phase = spec['phase']
    workspace = ROOT/'workspace'
    if not source.is_relative_to(workspace) or len(source.relative_to(workspace).parts) != 4:
        raise ValueError('Expected a versioned workspace model')
    project = workspace/source.relative_to(workspace).parts[0]
    if source.parent.parent != project/'rigging' or not source.parent.name.startswith('native_autoface_'):
        raise ValueError('Expected a separate native-face model')
    if (
        phase not in ('cardinals', 'corners')
        or spec['schema'] != 'cubism-native-face-phase/1'
        or not spec_path.is_relative_to(project/'rigging/config')
        or spec['frozen_snapshot'] != freeze
        or sha(source) != spec['source_sha256']
    ):
        raise ValueError('Expected a matching versioned face stage plan')
    if sha(source.with_name('native_create_receipt.json')) != spec['creation_receipt_sha256']:
        raise ValueError('Face creation receipt changed')

    previous = Path(api({'op': 'status'})['current']['file'])
    values = api({'op': 'extension', 'action': 'parameters', 'reset': False, 'values': {}})['values']
    try:
        open_model(source)
        result = api({'op': 'extension', 'action': 'native_autoface', 'phase': phase, 'spec': str(spec_path)})
    finally:
        if source != previous:
            open_model(previous)
        api({'op': 'extension', 'action': 'parameters', 'reset': False, 'values': values})
    model = Path(result['model']['path'])
    if model.parent != source.parent or sha(model) != result['model']['sha256']:
        raise ValueError('Native output does not match the Editor receipt')
    if verify_frozen_docs() != freeze or sha(source) != spec['source_sha256']:
        raise ValueError('Frozen requirements or input changed while generating motion')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase_spec', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.phase_spec), ensure_ascii=False, indent=2))
