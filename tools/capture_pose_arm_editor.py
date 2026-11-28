"""Capture the bounded pose candidate through the native Editor API only."""
from pathlib import Path
import argparse
import json
import shutil
import time

from bind_native_expressions import save, sha
from capture_neck_roll_editor import open_model
from frozen_docs import verify_frozen_docs
from prepare_head_neck_depth_candidate import api


def main(folder):
    freeze = verify_frozen_docs()
    binding = json.loads((folder / 'binding.json').read_text(encoding='utf-8'))
    model = Path(binding['model'])
    if sha(model) != binding['model_sha256']:
        raise ValueError('Candidate changed')
    previous = Path(api({'op': 'status'})['current']['file'])
    out = folder / 'editor_review'
    out.mkdir(exist_ok=False)
    poses = [{'ParamArmPose': value} for value in [0, 1, 2, 3]]
    poses += [{'ParamArmPose': value, 'ParamArmL': 1, 'ParamArmR': -1,
               'ParamAngleX': -30, 'ParamAngleY': 30, 'ParamAngleZ': 30,
               'ParamBodyAngleX': -10, 'ParamBodyAngleY': -10, 'ParamBodyAngleZ': -10,
               'ParamBreath': 1} for value in [2, 3]]
    records = []
    try:
        open_model(model)
        for index, values in enumerate(poses):
            parameters = api({'op': 'extension', 'action': 'parameters', 'values': values, 'reset': True})
            captured = api({'op': 'extension', 'action': 'capture', 'name': 'posearms_' + str(time.time_ns())})
            if Path(captured['file']).resolve() != model.resolve():
                raise ValueError('Native capture belongs to another model')
            for item in captured['captures']:
                destination = out / (str(index) + '_' + Path(item['path']).name)
                shutil.copy2(item['path'], destination)
                item.update(local_copy=str(destination), sha256=sha(destination))
            records.append({'model': str(model), 'model_sha256': sha(model), 'values': values,
                            'parameters': parameters, 'capture': captured})
            save(out / 'capture_receipt.json', records)
    finally:
        open_model(previous)
        api({'op': 'extension', 'action': 'parameters', 'values': {}, 'reset': True})
    if verify_frozen_docs() != freeze:
        raise ValueError('Frozen documents changed')
    save(out / 'status.json', {'captures': len(records), 'restored_model': str(previous),
                               'frozen_snapshot': freeze, 'ui_input_used': False,
                               'scope': 'Native opening and parameter playback; full-body captures do not certify pixel-level joint quality.'})
    print(json.dumps({'captures': len(records), 'restored_model': str(previous)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    main(parser.parse_args().folder.resolve())
