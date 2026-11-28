"""Native neural background repair using another same-pose generated mask.

Image and mask must be registered in one actual head-generation receipt. Only
the native SeeThrough LaMa network supplies replacement RGB. Alpha, jaw boundary
and global placement are preserved. This is not a pixel-painting fallback.
"""
from pathlib import Path
import argparse,functools,hashlib,json,os,sys
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(a):
    if a.device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']='-1'
    os.environ.update(TORCH_HOME=str(ROOT/'.local/cache/see-through-torch'),HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    sys.path[:0]=[str(ROOT/'vendor/see-through/common'),str(ROOT/'vendor/see-through')]
    import cv2,numpy as np,torch
    from PIL import Image
    from annotators import lama_inpainter as native
    rec=json.loads(a.receipt.read_text(encoding='utf-8'));registered={Path(r['path']).resolve():r['sha256'] for r in rec['parts']}
    image=a.image.resolve();maskpath=a.mask.resolve();out=a.output.resolve()
    assert registered[image]==sha(image) and registered[maskpath]==sha(maskpath)
    assert sha(ROOT/'FROZEN_TECH_PATH.md')==json.loads((ROOT/'FROZEN_TECH_PATH.lock.json').read_text(encoding='utf-8'))['sha256']
    native.inpaint_preprocess=functools.partial(native.inpaint_preprocess,device=a.device)
    native.apply_inpaint=functools.partial(native.apply_inpaint,device=a.device)
    torch.set_num_threads(4);torch.manual_seed(42)
    src=np.asarray(Image.open(image).convert('RGBA')).copy();part=np.asarray(Image.open(maskpath).convert('RGBA'));assert src.shape==part.shape
    mask=(part[:,:,3]>15).astype(np.uint8)*255
    size=2*a.mask_grow+1;mask=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size),(a.mask_grow,a.mask_grow)))
    edge=2*a.protect_alpha_margin+1;interior=cv2.erode((src[:,:,3]>250).astype(np.uint8),np.ones((edge,edge),np.uint8));mask[interior==0]=0
    yy,xx=np.nonzero(mask);assert len(xx)
    x0=max(0,int(xx.min())-a.context);x1=min(src.shape[1],int(xx.max())+a.context+1);y0=max(0,int(yy.min())-a.context);y1=min(src.shape[0],int(yy.max())+a.context+1)
    generated=native.apply_inpaint(src[y0:y1,x0:x1,:3],mask[y0:y1,x0:x1],device=a.device);result=src.copy();result[y0:y1,x0:x1,:3]=generated
    assert np.array_equal(src[:,:,3],result[:,:,3]) and np.array_equal(src[mask==0],result[mask==0])
    out.mkdir(parents=True,exist_ok=False);dest=out/image.name;Image.fromarray(result).save(dest);Image.fromarray(mask).save(out/'inference_mask.png')
    result={'status':'native_candidate_needs_semantic_review','pose':rec['id'],'parent_face':str(image),'parent_face_sha256':sha(image),
        'generated_mask_source':str(maskpath),'generated_mask_source_sha256':sha(maskpath),'input_qwen_sha256':rec['input_sha256'],
        'head_generation_receipt':str(a.receipt.resolve()),'head_generation_receipt_sha256':sha(a.receipt),
        'NN_conditioning_ROI':[x0,y0,x1,y1],'mask_grow':a.mask_grow,'context':a.context,'protect_alpha_margin':a.protect_alpha_margin,
        'backend':'SeeThrough native neural LaMa; original layers and weights, explicit native device arguments','runtime_device':a.device,
        'neural_weights_sha256':sha(ROOT/'.local/cache/see-through-torch/hub/checkpoints/lama_large_512px.ckpt'),
        'native_backend_sha256':sha(ROOT/'vendor/see-through/annotators/lama_inpainter/__init__.py'),
        'source_original_pixels_used':False,'alpha_unchanged':True,'unmasked_RGBA_unchanged':True,'qwen_calls':0,'output':str(dest),'output_sha256':sha(dest)}
    (out/'execution-receipt.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({'output':str(dest),'status':result['status']}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--image',type=Path,required=True);p.add_argument('--mask',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--mask-grow',type=int,default=15);p.add_argument('--context',type=int,default=8);p.add_argument('--protect-alpha-margin',type=int,default=3);a=p.parse_args();main(a)
