"""Capture the current neck-follow candidate using the native Editor bridge."""
from pathlib import Path
import argparse
import json
import shutil
import time
from bind_neck_roll_transition import save, sha
from bind_neck_follow_head_shift import read
from capture_neck_roll_editor import open_model
from prepare_head_neck_depth_candidate import api
from frozen_docs import verify_frozen_docs


def capture(folder):
    freeze = verify_frozen_docs()
    binding = read(folder / 'binding.json')
    model = Path(binding['model'])
    if sha(model) != binding['model_sha256']:
        raise ValueError('Candidate changed')
    previous = Path(api({'op': 'status'})['current']['file'])
    output = folder / 'editor_review'
    output.mkdir(exist_ok=False)
    records = []
    poses = [{}, {'ParamAngleX': 0, 'ParamAngleY': -30},
             {'ParamAngleX': -30, 'ParamAngleY': 30, 'ParamAngleZ': 30,
              'ParamBodyAngleX': -10, 'ParamBodyAngleY': -10, 'ParamBodyAngleZ': -10, 'ParamBreath': 1}]
    try:
        open_model(model)
        for index, values in enumerate(poses):
            pose = api({'op': 'extension', 'action': 'parameters', 'values': values, 'reset': True})
            captured = api({'op': 'extension', 'action': 'capture', 'name': f'neckfollow_{time.time_ns()}_{index}'})
            if Path(captured['file']).resolve() != model.resolve():
                raise ValueError('Wrong active Editor document')
            for item in captured['captures']:
                target = output / (f'pose{index}_' + Path(item['path']).name)
                shutil.copy2(item['path'], target)
                item.update(local_copy=str(target), sha256=sha(target))
            records.append({'model': str(model), 'model_sha256': sha(model), 'values': values,
                            'pose': pose, 'capture': captured})
            save(output / 'capture_receipt.json', records)
    finally:
        open_model(previous)
        api({'op': 'extension', 'action': 'parameters', 'values': {}, 'reset': True})
    if verify_frozen_docs() != freeze:
        raise ValueError('Frozen documents changed')
    save(output / 'status.json', {'captures': len(records), 'restored_model': str(previous),
                                  'frozen_snapshot': freeze, 'ui_input_used': False,
                                  'scope': 'Native Editor open and parameter playback evidence; full-body capture is not neck-detail art acceptance.'})
    print(json.dumps({'captures': len(records), 'restored_model': str(previous)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    capture(parser.parse_args().folder.resolve())
