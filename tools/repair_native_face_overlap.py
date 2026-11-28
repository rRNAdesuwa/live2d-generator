"""Neural LaMa cleanup of same-source front-hair contamination in a native face.

The mask comes only from the registered front-hair alpha footprint, not colours.
RGB is predicted by the pinned SeeThrough neural inpainter. Face alpha and every
pixel outside the recorded mask stay byte-identical; raw inputs are never changed.
"""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,maximum_filter,distance_transform_edt
from deepseek_workflow_driver import ROOT,read,save,sha
from frozen_docs import verify_frozen_docs


def prepare(project,padding_body_px,attempt=1,mask_mode='hair_footprint',forehead_fraction=.66):
    freeze=verify_frozen_docs()
    if not 0<=padding_body_px<=4:raise ValueError('Bounded mask dilation is 0..4 body pixels')
    materials_path=project/'rigging/native_autoface_fresh_v3/materials_motion.json';materials=read(materials_path)
    rows={r['slot']:r for r in materials['layers']};face=rows['face'];hair=rows['hair_front']
    for row in [face,hair]:
        if sha(row['source'])!=row['image_sha256']:raise ValueError('Actual source changed')
    parent=project/'raw/splited/base_open/a02/head_refine/r01/execution-receipt.json'
    receipt=read(parent)
    if receipt['status']!='completed' or receipt['frozen_snapshot']!=freeze:raise ValueError('Native head receipt is not current')
    actual=next(p for g in receipt['groups'] for p in g['parts'] if Path(p['native_path']).resolve()==Path(face['source']).resolve())
    if actual['native_sha256']!=sha(face['source']):raise ValueError('Face is not the registered native result')
    if type(attempt) is not int or attempt < 1:
        raise ValueError('Attempt number must be a positive integer')
    if attempt>1:
        prior=parent.parent/f'face_cleanup/a{attempt-1:02d}/codex_secondary_review.json'
        if not prior.exists() or read(prior).get('pass_for_model') is not False:raise ValueError('Revision needs actual previous rejection')
    out=parent.parent/f'face_cleanup/a{attempt:02d}';out.mkdir(parents=True,exist_ok=False)
    a=np.asarray(Image.open(face['source']).convert('RGBA'));h=np.asarray(Image.open(hair['source']).convert('RGBA'))
    yy,xx=np.mgrid[:a.shape[0],:a.shape[1]];ft=face['native_to_body'];ht=hair['native_to_body']
    sx=(xx*ft['scale']+ft['translation'][0]-ht['translation'][0])/ht['scale']
    sy=(yy*ft['scale']+ft['translation'][1]-ht['translation'][1])/ht['scale']
    footprint=map_coordinates(h[:,:,3].astype(float),[sy,sx],order=1,mode='constant',cval=0)>=128
    radius=int(np.ceil(padding_body_px/ft['scale']))
    mask=maximum_filter(footprint,size=2*radius+1)&(a[:,:,3]>=128)
    if mask_mode=='solid_forehead':
        if attempt==1 or not .55<=forehead_fraction<=.7:raise ValueError('Bounded forehead band is only for reviewed residue')
        fy=np.where(a[:,:,3]>=128)[0];bottom=float(fy.min()+forehead_fraction*(fy.max()-fy.min()))
        # A continuous semantic forehead region removes disconnected fringe-shaped
        # colour islands; the RGB is still entirely predicted by native LaMa.
        mask=(yy<=bottom)&(distance_transform_edt(a[:,:,3]>=128)>5)
    elif mask_mode!='hair_footprint':raise ValueError('Unknown geometric repair mask')
    if not mask.any() or mask.sum()>.9*(a[:,:,3]>=128).sum():raise ValueError('Mask lacks usable face-skin context')
    Image.fromarray(mask.astype(np.uint8)*255).save(out/'mask.png')
    alpha=a[:,:,3]/255.;background=np.full(a.shape[:2]+(3,),235,dtype=np.uint8)
    rgb=np.rint(a[:,:,:3]*alpha[:,:,None]+background*(1-alpha[:,:,None])).astype(np.uint8)
    qa=rgb.copy();qa[mask]=np.rint(.55*qa[mask]+.45*np.array([25,210,230])).astype(np.uint8)
    yy0,xx0=np.where(a[:,:,3]>=128);box=(max(0,int(xx0.min())-24),max(0,int(yy0.min())-24),min(a.shape[1],int(xx0.max())+25),min(a.shape[0],int(yy0.max())+25))
    Image.fromarray(rgb).crop(box).save(out/'before.png');Image.fromarray(qa).crop(box).save(out/'mask_qa.png')
    plan={'schema':'native-face-overlap-inpaint/1','frozen_snapshot':freeze,'source':face['source'],'source_sha256':sha(face['source']),
        'hair_mask_source':hair['source'],'hair_mask_source_sha256':sha(hair['source']),
        'native_parent_receipt':str(parent),'native_parent_receipt_sha256':sha(parent),
        'materials':str(materials_path),'materials_sha256':sha(materials_path),'face_transform':ft,'hair_transform':ht,
        'mask':str(out/'mask.png'),'mask_sha256':sha(out/'mask.png'),'mask_mode':mask_mode,'forehead_fraction':forehead_fraction,
        'mask_method':('continuous upper face band from visible alpha bounds; preserve a 5-native-pixel contour and all alpha' if mask_mode=='solid_forehead' else 'registered same-image front-hair alpha >=128, geometric dilation, intersect face alpha >=128'),
        'padding_body_px':padding_body_px,'native_dilation_radius':radius,'mask_pixels':int(mask.sum()),
        'opaque_face_pixels':int((a[:,:,3]>=128).sum()),'qa_crop':list(box),'attempt':f'a{attempt:02d}',
        'source_pixels_replaced_only_in_derived_mask':True,'alpha_must_be_unchanged':True,'raw_sources_modified':False,'user_acceptance':False,
        'implementation':str(Path(__file__).resolve()),'implementation_sha256':sha(__file__)}
    save(out/'plan.json',plan);return out,plan


def infer(out):
    plan=read(out/'plan.json');freeze=verify_frozen_docs()
    if plan['frozen_snapshot']!=freeze or sha(plan['source'])!=plan['source_sha256'] or sha(plan['mask'])!=plan['mask_sha256']:raise ValueError('Repair source changed')
    if plan.get('native_parent_receipt_sha256') and sha(plan['native_parent_receipt'])!=plan['native_parent_receipt_sha256']:
        raise ValueError('Native face parent receipt changed')
    rp=out/'execution-receipt.json'
    if rp.exists():raise ValueError('One native execution per attempt; preserve previous outcome')
    commit=subprocess.run(['git','-C',str(ROOT/'vendor/see-through'),'rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
    if commit!='df019de5129d6c4b406587a14c3501669441a783':raise ValueError('Pinned SeeThrough source changed')
    os.environ.update(TORCH_HOME=str(ROOT/'.local/cache/see-through-torch'),HF_HOME=str(ROOT/'.local/cache/see-through-hf'),OMP_NUM_THREADS='8',MKL_NUM_THREADS='8')
    sys.path[:0]=[str(ROOT/'vendor/see-through/common'),str(ROOT/'vendor/see-through')]
    import torch,random,cv2
    from annotators.lama_inpainter import apply_inpaint
    if not torch.cuda.is_available():raise ValueError('Native GPU backend missing')
    cv2.inpaint=lambda *a,**k:(_ for _ in ()).throw(RuntimeError('cv2.inpaint fallback prohibited'))
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    weight=ROOT/'.local/cache/see-through-torch/hub/checkpoints/lama_large_512px.ckpt'
    if not weight.is_file():raise ValueError('Pinned local neural weights missing')
    report=dict(plan,status='running',source_commit=commit,neural_weight=str(weight),neural_weight_sha256=sha(weight),
        native_source_sha256=sha(ROOT/'vendor/see-through/annotators/lama_inpainter/__init__.py'),seed=42,
        operation='Unmodified SeeThrough annotators.lama_inpainter.apply_inpaint, CUDA; alpha preserved')
    save(rp,report);started=time.monotonic()
    try:
        raw=np.array(Image.open(plan['source']).convert('RGBA'));mask=np.array(Image.open(plan['mask']).convert('L'))
        x0,y0,x1,y1=plan['qa_crop'];rgba=raw[y0:y1,x0:x1];alpha=rgba[:,:,3:4]/255.
        rgb=np.rint(rgba[:,:,:3]*alpha+255*(1-alpha)).astype(np.uint8)
        predicted=apply_inpaint(rgb,mask[y0:y1,x0:x1],device='cuda')
        candidate=raw.copy();region=candidate[y0:y1,x0:x1];selected=mask[y0:y1,x0:x1]>0
        region[selected,:3]=predicted[selected,:3]
        if not np.array_equal(candidate[:,:,3],raw[:,:,3]) or not np.array_equal(candidate[mask==0],raw[mask==0]):raise ValueError('Preservation invariant failed')
        result=out/'face_clean.png';Image.fromarray(candidate,'RGBA').save(result)
        bg=Image.new('RGBA',raw.shape[1::-1],(235,235,235,255));bg.alpha_composite(Image.fromarray(candidate,'RGBA'));bg.crop((x0,y0,x1,y1)).convert('RGB').save(out/'after.png')
        report.update(status='native_candidate_needs_visual_review',output=str(result),output_sha256=sha(result),alpha_byte_identical=True,
            outside_mask_byte_identical=True,changed_rgb_pixels=int(np.any(candidate[:,:,:3]!=raw[:,:,:3],axis=2).sum()),
            raw_source_unchanged=sha(plan['source'])==plan['source_sha256'])
    except BaseException as error:report.update(status='failed',error=repr(error));raise
    finally:report['elapsed_seconds']=time.monotonic()-started;save(rp,report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--infer',required=True,type=Path);a=p.parse_args();r=infer(a.infer.resolve())
    print(json.dumps({'status':r['status'],'output':r['output'],'sha256':r['output_sha256']}),flush=True)
