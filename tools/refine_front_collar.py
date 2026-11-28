"""Re-evaluate a same-frame standing collar in SeeThrough's native depth model."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image
from frozen_docs import verify_frozen_docs
from prepare_front_rig_parts import front, registered_raw
from psd_workflow import ROOT, read, sha, under, write


def depth(spec_path):
    cfg=read(spec_path)
    project,job,split,receipt=front(cfg['project'])
    if not spec_path.resolve().is_relative_to(project/'raw/splited/config') or cfg['frozen_snapshot']!=verify_frozen_docs():
        raise ValueError('Current project collar plan required')
    raw=registered_raw(split,receipt,job)
    prior=under(split/cfg['subdivision_receipt'],split)
    if (sha(prior)!=cfg['subdivision_sha256'] or sha(receipt)!=cfg['parent_split_sha256']
            or cfg['topwear_sha256']!=raw['topwear.png']['sha256'] or cfg['neck_sha256']!=raw['neck.png']['sha256']):
        raise ValueError('Changed same-frame neck or garment')
    box=cfg['roi_xyxy']
    w=box[2]-box[0]
    if w!=box[3]-box[1] or not 64<=w<=384 or min(box)<0 or max(box)>1280:
        raise ValueError('Expected a bounded square collar crop in body coordinates')
    out=under(split/cfg['out'],split)
    folder=out/'qwen'
    rp=out/'execution-receipt.json'
    if rp.exists():
        r=read(rp)
        if r['status']=='completed' and r['spec_sha256']==sha(spec_path) and sha(r['depth'])==r['depth_sha256']:
            print(rp)
            return
        raise ValueError('This collar attempt has already been started')
    folder.mkdir(parents=True,exist_ok=False)
    files={}
    for name in [*raw,'src_img.png']:
        source=split/'qwen'/name
        view=Image.open(source).convert('RGBA').crop(tuple(box))
        view.resize((cfg['resolution'],)*2,Image.Resampling.BICUBIC).save(folder/name)
        files[name]={'source':str(source),'source_sha256':sha(source),'conditioning_sha256':sha(folder/name)}
    vendor=ROOT/'vendor/see-through'
    commit=subprocess.check_output(['git','-C',str(vendor),'rev-parse','HEAD'],text=True).strip()
    if commit!=read(receipt)['source_commit']:
        raise ValueError('SeeThrough revision changed')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME=str(ROOT/'.local/cache/see-through-hf'),
                      TORCH_HOME=str(ROOT/'.local/cache/see-through-torch'))
    sys.path[:0]=[str(vendor/'common'),str(vendor)]
    from utils.inference_utils import apply_marigold
    record={'status':'running','frozen_snapshot':verify_frozen_docs(),'spec':str(spec_path),'spec_sha256':sha(spec_path),
            'parent_split_receipt_sha256':sha(receipt),'model_commit':commit,'conditioning':files,'roi_xyxy':box,
            'operator':'SeeThrough apply_marigold','operator_sha256':sha(vendor/'common/utils/inference_utils.py'),
            'steps':cfg['steps'],'resolution':cfg['resolution'],'seed':cfg['seed'],'scale':cfg['resolution']/w,
            'origin_body_xy':box[:2],'pixels_from_input_image_used_as_art':False}
    write(rp,record)
    started=time.monotonic()
    try:
        apply_marigold('qwen.png',str(ROOT/'models/see-through/depth'),seed=cfg['seed'],save_dir=str(out),
                       resolution=cfg['resolution'],num_inference_steps=cfg['steps'],group_offload=True)
        target=folder/'topwear_depth.png'
        if sha(split/'qwen/topwear.png')!=cfg['topwear_sha256'] or verify_frozen_docs()!=record['frozen_snapshot']:
            raise ValueError('Collar source changed during depth inference')
        record.update(status='completed',depth=str(target),depth_sha256=sha(target))
    except BaseException as exc:
        record.update(status='failed',error=str(exc))
        raise
    finally:
        record['elapsed_seconds']=time.monotonic()-started
        write(rp,record)
    print(rp)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    depth(parser.parse_args().spec.resolve())
