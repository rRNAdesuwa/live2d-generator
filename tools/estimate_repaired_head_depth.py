"""Estimate depth of a repaired head part using SeeThrough's registered full-body coordinates."""
import argparse
import os
import shutil
import sys
from pathlib import Path
from frozen_docs import verify_frozen_docs
from psd_workflow import ROOT, RAW_TAGS, read, sha, under, write
from prepare_front_rig_parts import front


def estimate(project, relative):
    project,_,split,body_receipt=front(project)
    repair_path=under(split/relative,split/'head_refine')
    repair=read(repair_path)
    if repair['status']!='completed' or repair['parent_split_receipt_sha256']!=sha(body_receipt):
        raise ValueError('Native head repair changed')
    out=repair_path.parent/'depth_01'
    folder=out/'qwen'
    folder.mkdir(parents=True,exist_ok=False)
    selected=next(t for t in repair['groups'][0]['parts'] if t['tag']=='headwear')
    source=Path(selected['normalized_path'])
    if sha(source)!=selected['normalized_sha256']:
        raise ValueError('Refined headwear changed')
    files={}
    for tag in sorted(RAW_TAGS|{'src_img'}):
        old=source if tag=='headwear' else split/'qwen'/(tag+'.png')
        if old.exists():
            shutil.copy2(old,folder/old.with_name(tag+'.png').name)
            files[tag]={'source':str(old),'sha256':sha(old),'conditioning_only':tag=='src_img'}
    frozen=verify_frozen_docs()
    record={'status':'running','frozen_snapshot':frozen,'repair_receipt_sha256':sha(repair_path),'files':files,
            'upstream_commit':read(body_receipt)['source_commit'],'steps':4,'resolution':768,'seed':42}
    path=out/'execution-receipt.json'
    write(path,record)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME=str(ROOT/'.local/cache/see-through-hf'),TORCH_HOME=str(ROOT/'.local/cache/see-through-torch'))
    sys.path[:0]=[str(ROOT/'vendor/see-through/common'),str(ROOT/'vendor/see-through')]
    from utils.inference_utils import apply_marigold
    try:
        apply_marigold(str(Path(repair['input'])),str(ROOT/'models/see-through/depth'),seed=42,save_dir=str(out),
                       resolution=768,num_inference_steps=4,group_offload=True)
        depth=folder/'headwear_depth.png'
        if verify_frozen_docs()!=frozen or sha(source)!=selected['normalized_sha256']:
            raise ValueError('Source changed during native depth inference')
        record.update(status='completed',depth=str(depth),depth_sha256=sha(depth))
    except Exception as exc:
        record.update(status='failed',error=str(exc))
        raise
    finally:
        write(path,record)
    print(path)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('project',type=Path)
    p.add_argument('repair_receipt')
    a=p.parse_args()
    estimate(a.project,a.repair_receipt)

