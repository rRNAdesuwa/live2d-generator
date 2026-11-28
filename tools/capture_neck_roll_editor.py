"""Capture the existing and candidate neck in Cubism via the local native API."""
from pathlib import Path
import json
import shutil
import time
from bind_neck_roll_transition import ROOT, save, sha
from prepare_head_neck_depth_candidate import api
from frozen_docs import verify_frozen_docs


def open_model(path):
    path = Path(path).resolve()
    active = api({'op':'status'}).get('current')
    if active and active.get('file') and Path(active['file']).resolve()==path:
        return
    if active and path.is_relative_to(ROOT/'workspace'):
        result = api({'op':'extension','action':'activate_open_model','file':str(path)})
        if result['activated']:
            return
    api({'op':'open','file':str(path)})
    deadline = time.monotonic()+45
    while time.monotonic()<deadline:
        current = api({'op':'status'}).get('current',{}).get('file','')
        if current and Path(current).resolve()==path.resolve():
            return
        time.sleep(.25)
    raise RuntimeError('Requested model did not become active')


def main():
    freeze=verify_frozen_docs()
    rig=ROOT/'workspace/single_front_native_20261113/rigging'
    out=rig/'native_neck_roll_transition_v20/editor_review'
    out.mkdir(exist_ok=False)
    models=[rig/'native_integrated_controls_v18/Integrated_HeadBody_18.cmo3',
            rig/'native_neck_roll_transition_v20/NeckTransition_HeadBody_20.cmo3']
    poses=[{}, {'ParamAngleZ':-30}, {'ParamAngleZ':30},
           {'ParamAngleX':-30,'ParamAngleY':30,'ParamAngleZ':-30,
            'ParamBodyAngleX':-10,'ParamBodyAngleY':-10,'ParamBodyAngleZ':-10,'ParamBreath':1}]
    receipt=[]
    unique=str(time.time_ns())
    try:
        for version,model in zip([18,20],models):
            open_model(model)
            for index,values in enumerate(poses):
                pose=api({'op':'extension','action':'parameters','values':values,'reset':True})
                capture=api({'op':'extension','action':'capture','name':f'neck20_{unique}_v{version}_{index}'})
                if Path(capture['file']).resolve()!=model.resolve():
                    raise RuntimeError('Captured the wrong model')
                for item in capture['captures']:
                    source=Path(item['path'])
                    target=out/f'v{version}_pose{index}_{source.name}.png'
                    shutil.copy2(source,target)
                    item['local_copy']=str(target)
                    item['sha256']=sha(target)
                receipt.append({'model':str(model),'model_sha256':sha(model),'pose':pose,'capture':capture})
                save(out/'capture_receipt.json',receipt)
    finally:
        open_model(models[0])
        api({'op':'extension','action':'parameters','values':{},'reset':True})
    if verify_frozen_docs()!=freeze:
        raise ValueError('Frozen docs changed')
    save(out/'status.json',{'captured':len(receipt),'editor_restored_to':str(models[0]),
                            'frozen_snapshot':freeze,'ui_input_used':False,'user_acceptance':False})
    print(json.dumps({'captures':len(receipt),'current':str(models[0])}),flush=True)


if __name__=='__main__':
    main()
