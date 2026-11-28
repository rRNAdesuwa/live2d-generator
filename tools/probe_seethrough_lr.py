"""Audit upstream SeeThrough left/right subdivision of retained generated layers.

CPU classification only, using the unchanged official part_lr_split function.
Outputs remain candidates until visually classified. No Qwen/source-image pixels
or generic inpainting enter this operation.
"""
from pathlib import Path
import argparse,hashlib,json,os,sys
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(a):
    os.environ['CUDA_VISIBLE_DEVICES']='-1';sys.dont_write_bytecode=True
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    sys.path[:0]=[str(ROOT/'vendor/see-through/common'),str(ROOT/'vendor/see-through')]
    import numpy as np
    from PIL import Image
    from utils.inference_utils import part_lr_split
    run=a.run.resolve();out=a.output.resolve()
    if not run.is_relative_to(ROOT/'.local/psd_runs'):raise ValueError('Recorded PSD run required')
    plan=json.loads((run/'plan.json').read_text(encoding='utf-8'))
    lock=json.loads((ROOT/'FROZEN_TECH_PATH.lock.json').read_text(encoding='utf-8'))
    if sha(ROOT/'FROZEN_TECH_PATH.md')!=lock['sha256']:raise ValueError('Frozen mismatch')
    out.mkdir(parents=True,exist_ok=False);records=[]
    variants=[j for j in plan['jobs'] if not a.variant or j['id']==a.variant]
    for job in variants:
        attempt=run/'jobs'/job['id']/f"a{job['attempt']:02d}";raw=attempt/'seethrough/qwen'
        index=json.loads((attempt/'raw-parts.json').read_text(encoding='utf-8'));registered={p['source']:p for p in index['parts']}
        rec=json.loads((attempt/'seethrough/execution-receipt.json').read_text(encoding='utf-8'))
        if rec['status']!='completed' or rec['input_sha256']!=sha(attempt/'qwen.png'):raise ValueError('Stale inference source')
        folder=out/job['id'];folder.mkdir()
        for tag in ['handwear','legwear','footwear','ears','eyewhite','irides','eyelash','eyebrow','wings']:
            p=raw/(tag+'.png');original_sha=sha(p)
            if registered[p.name]['sha256']!=original_sha:raise ValueError('Raw layer changed')
            original=np.asarray(Image.open(p).convert('RGBA'));h,w=original.shape[:2]
            dp=raw/(tag+'_depth.png')
            if not dp.exists() and tag in ['eyewhite','irides','eyelash','eyebrow']:dp=raw/'eyes_depth.png'
            if not dp.exists():records.append({'variant':job['id'],'tag':tag,'status':'skipped_missing_depth'});continue
            depth=np.asarray(Image.open(dp)).astype(np.float32)/255
            if depth.ndim==3:depth=depth[:,:,0]
            if depth.shape!=(h,w):raise ValueError('Depth canvas mismatch')
            parts=part_lr_split(tag,{'img':original.copy(),'depth':depth,'mask':original[:,:,3]>15,'xyxy':[0,0,w,h]})
            union=np.zeros((h,w),np.uint8);coverage=np.zeros((h,w),np.uint8);children=[]
            for name,part in parts.items():
                image=part['img'];x0,y0,x1,y1=map(int,part['xyxy']);nz=image[:,:,3]>0
                if image.shape[:2]!=(y1-y0,x1-x0):raise ValueError('Upstream placement mismatch')
                reference=original[y0:y1,x0:x1]
                if not np.array_equal(image[nz],reference[nz]):raise ValueError('Visible pixels changed by upstream split')
                target=folder/(name+'.png');Image.fromarray(image).save(target)
                region=union[y0:y1,x0:x1];region[:]=np.maximum(region,image[:,:,3]);coverage[y0:y1,x0:x1]+=nz
                children.append({'upstream_name':name,'path':str(target),'sha256':sha(target),'position':[x0,y0],
                    'size':[x1-x0,y1-y0],'visible_rgba_exact_parent_subset':True,
                    'side_hint':'image_left / character_right' if name.endswith('-r') else ('image_right / character_left' if name.endswith('-l') else 'unsplit')})
            missing_strong=int(np.count_nonzero((original[:,:,3]>15)&(union!=original[:,:,3])))
            missing_weak=int(np.count_nonzero((original[:,:,3]>0)&(original[:,:,3]<=15)&(union!=original[:,:,3])))
            duplicate=int(np.count_nonzero(coverage>1))
            records.append({'variant':job['id'],'tag':tag,'source':str(p),'source_sha256':original_sha,
                'qwen_sha256':rec['input_sha256'],'children':children,'missing_strong_alpha_pixels':missing_strong,
                'omitted_weak_alpha_pixels':missing_weak,'duplicate_visible_pixels':duplicate,
                'status':'pixel_valid_needs_visual_classification' if len(children)==2 and not missing_strong and not duplicate else 'needs_review_not_admitted'})
    result={'schema':'seethrough-native-lr-audit/1','status':'candidates_not_production_approved','parent_run':str(run),
        'legacy_plan_frozen_sha256':plan['frozen_sha256'],'current_frozen_sha256':lock['sha256'],
        'upstream_function':'utils.inference_utils.part_lr_split','upstream_source_sha256':sha(ROOT/'vendor/see-through/common/utils/inference_utils.py'),
        'method':'Connected-component grouping and crop/mask only inside the official function; no further_extr, no RGB replacement, no inpainting.',
        'pixel_gate':'Each visible child RGBA pixel must equal its parent at original coordinates. All parent alpha>15 pixels must be accounted for once.',
        'records':records,'limitation':'Pixel provenance alone does not establish semantic left/right identity or full limb/cloth separation.'}
    (out/'lr_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':result['status'],'cases':len(records),'pixel_valid':sum(r['status']=='pixel_valid_needs_visual_classification' for r in records)},ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True,type=Path);p.add_argument('--variant');p.add_argument('--output',required=True,type=Path)
    main(p.parse_args())
