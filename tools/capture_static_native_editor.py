"""Capture one actual neutral Editor frame, then restore the previous document."""
from pathlib import Path
import argparse
import json
import shutil
import time

from capture_neck_roll_editor import open_model
from prepare_head_neck_depth_candidate import api
from frozen_docs import verify_frozen_docs
from deepseek_workflow_driver import read, save, sha, ROOT


def main(folder):
    freeze=verify_frozen_docs();materials=read(folder/'materials.json');model=Path(materials['model'])
    if materials['frozen_snapshot']!=freeze or sha(model)!=materials['model_sha256']:
        raise ValueError('Prepared source changed')
    output=folder/'static_editor_review';output.mkdir(exist_ok=False)
    before=api({'op':'status'});previous=Path(before['current']['file'])
    previous_values=api({'op':'extension','action':'parameters','values':{},'reset':False})['values']
    frame=next(w for w in before['windows'] if w['title'].startswith('Live2D Cubism Editor'))
    plan={'frozen_snapshot':freeze,'model':str(model),'model_sha256':sha(model),
          'materials':str(folder/'materials.json'),'materials_sha256':sha(folder/'materials.json'),
          'previous_file':str(previous),'ui_input_used':False,
          'scope':'One actual neutral Editor GL frame. No movement acceptance.',
          'tools':[{'path':str(ROOT/'tools'/n),'sha256':sha(ROOT/'tools'/n)} for n in
                   ['capture_static_native_editor.py','cubism_live_editor_ops.py']]}
    save(output/'execution_plan.json',plan)
    capture=None
    try:
        api({'op':'extension','action':'frame_size','width':1600,'height':1000})
        open_model(model)
        api({'op':'extension','action':'parameters','values':{},'reset':True})
        capture=api({'op':'extension','action':'capture','name':'ds_static_'+str(time.time_ns())})
        if Path(capture['file']).resolve()!=model.resolve():raise ValueError('Wrong live Editor file')
        for row in capture['captures']:
            dest=output/Path(row['path']).name;shutil.copy2(row['path'],dest)
            row.update(local_copy=str(dest),sha256=sha(dest))
        save(output/'capture_receipt.json',capture)
    finally:
        open_model(previous)
        api({'op':'extension','action':'parameters','values':previous_values,'reset':True})
        api({'op':'extension','action':'frame_size','width':frame['width'],'height':frame['height']})
        save(output/'restored_state.json',{'file':str(previous),'values':previous_values,'ui_input_used':False})
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen requirements changed')
    print(json.dumps({'model':str(model),'captures':capture['captures'],'restored_file':str(previous)}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path)
    main(parser.parse_args().folder.resolve())
