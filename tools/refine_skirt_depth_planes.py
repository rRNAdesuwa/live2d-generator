"""Separate a native skirt/background depth plane before front/back binding.

The first native depth split is not automatically front/back clothing: in five
observed sources the far component is a rectangular background plane. Keep that
component as excluded background evidence; split the actual near clothing again
with the same unmodified SeeThrough depth/LaMa function. No pixel filtering.
"""
from pathlib import Path
import argparse,hashlib,json,os,sys,functools,time
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(materials,out,device='cuda'):
    if device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']='-1'
    os.environ.update(TORCH_HOME=str(ROOT/'.local/cache/see-through-torch'),HF_HOME=str(ROOT/'.local/cache/see-through-hf'),
        HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    sys.path[:0]=[str(ROOT/'vendor/see-through/common'),str(ROOT/'vendor/see-through'),str(ROOT/'.local/psdkit')]
    import random,numpy as np,torch,cv2
    from PIL import Image,ImageDraw
    from utils.io_utils import load_part
    from utils.torchcv import cluster_inpaint_part
    from psd_builder import build_psd
    cv2.inpaint=lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('CPU inpaint forbidden'))
    torch.set_num_threads(8 if device=='cpu' else 1)
    if device=='cuda':
        from utils.inference_utils import part_lr_split
        print('Initializing native CUDA before LaMa checkpoint allocation',flush=True)
        torch.cuda.init()
        warm=torch.ones(1,device='cuda');torch.cuda.synchronize()
        print('Native CUDA synchronized: '+str(float(warm.cpu()[0])),flush=True)
        del warm
    else:
        from annotators import lama_inpainter as native_lama
        # Native apply_inpaint exposes device, but forgets to forward it to
        # preprocessing. Bind both existing device arguments explicitly. All
        # NN layers, weights, masks, arithmetic and output processing stay native.
        native_apply=native_lama.apply_inpaint
        native_lama.inpaint_preprocess=functools.partial(native_lama.inpaint_preprocess,device='cpu')
        native_lama.apply_inpaint=functools.partial(native_apply,device='cpu')
        print('SeeThrough native neural LaMa / CPU FP32 / original weights and inference logic',flush=True)
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    assert sha(ROOT/'FROZEN_TECH_PATH.md')==json.loads((ROOT/'FROZEN_TECH_PATH.lock.json').read_text(encoding='utf-8'))['sha256']
    m=json.loads(materials.read_text(encoding='utf-8'));out.mkdir(parents=True,exist_ok=False)
    affected=['yaw_p0_pitch_m20','yaw_p0_pitch_p20','yaw_p30_pitch_m20','yaw_p30_pitch_p0','yaw_p30_pitch_p20']
    records=[];gallery=Image.new('RGB',(1200,5*430),'#e7e9ec');draw=ImageDraw.Draw(gallery)
    receipt={'status':'running','runtime_device':device,'qwen_calls':0,'CPU_pixel_painting':False,
        'backend':'SeeThrough unmodified native depth subdivision and neural LaMa',
        'device_adapter':'Explicit apply_inpaint and inpaint_preprocess device arguments; no algorithm or weight changes',
        'native_source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'vendor/see-through/common/utils/torchcv.py',ROOT/'vendor/see-through/annotators/lama_inpainter/__init__.py']},
        'neural_weight_sha256':sha(ROOT/'.local/cache/see-through-torch/hub/checkpoints/lama_large_512px.ckpt'),
        'records':records}
    rp=out/'execution-receipt.json';rp.write_text(json.dumps(receipt,indent=2),encoding='utf-8');started=time.monotonic()
    for row,pose in enumerate(affected):
        old=next(r for r in m['layers'] if r['pose']==pose and r['slot']=='skirt_front')
        raw=Path(old['raw_parent']);assert sha(raw)==old['raw_parent_sha256']
        info=load_part(str(raw),rotate=False)
        print('Native first split: '+pose,flush=True)
        first=sorted(cluster_inpaint_part(**info,inpaint='lama'),key=lambda x:x['depth_median'])
        cloth=first[0]
        # Native cluster results omit the loader's mask field. Reconstruct it
        # exactly as native load_part does, from this generated part's alpha.
        cloth['mask']=cloth['img'][...,-1]>10
        print('Native second split: '+pose,flush=True)
        second=sorted(cluster_inpaint_part(**cloth,inpaint='lama'),key=lambda x:x['depth_median'])
        folder=out/pose;folder.mkdir()
        entries=[]
        for key,value in [('background_plane',first[1]),('clothing_before_second_split',cloth),('skirt_front',second[0]),('skirt_back',second[1])]:
            im=Image.fromarray(value['img']);path=folder/(key+'_native.png');im.save(path)
            pos=list(map(int,info['xyxy'][:2]));full=Image.new('RGBA',(1280,1280));full.paste(im,tuple(pos));fullpath=folder/(key+'.png');full.save(fullpath)
            entries.append({'slot':key,'path':str(path),'position':pos,'sha256':sha(path),'full':str(fullpath),'full_sha256':sha(fullpath),'depth_median':float(value['depth_median'])})
            if key in ['clothing_before_second_split','skirt_front','skirt_back']:
                col={'clothing_before_second_split':0,'skirt_front':1,'skirt_back':2}[key];preview=full.copy();preview.thumbnail((400,400));bg=Image.new('RGBA',(400,400),'#f3f3f3');bg.alpha_composite(preview);gallery.paste(bg.convert('RGB'),(col*400,row*430+26));draw.text((col*400+5,row*430+5),pose+' / '+key,fill='black')
            if key.startswith('skirt_'):
                r=next(r for r in m['layers'] if r['pose']==pose and r['slot']==key)
                r.update(source=str(path),source_sha256=sha(path),position=pos,image=str(fullpath),image_sha256=sha(fullpath),
                    operation='SeeThrough native two-stage depth split plus neural LaMa. First far rectangular background classified outside clothing; front/back from second native split of clothing plane.')
        records.append({'pose':pose,'raw_parent':str(raw),'raw_sha256':sha(raw),'outputs':entries,'excluded':'background_plane: observed rectangular background, not rear skirt'})
        receipt['elapsed_seconds']=time.monotonic()-started;rp.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
        print('Native skirt plane subdivision: '+pose,flush=True)
    gallery.save(out/'native_skirt_subdivision.png')
    m['native_skirt_refinement']={'path':str(out/'native_subdivision.json'),'operation':'Two-stage native depth, no color removal or CPU pixel painting'}
    (out/'native_subdivision.json').write_text(json.dumps({'operation':'Unmodified native SeeThrough cluster_inpaint_part(inpaint=lama), called on actual clothing after background separation','qwen_calls':0,'records':records},ensure_ascii=False,indent=2),encoding='utf-8')
    psd=out/'nine_views_repaired_skirt.psd'
    build_psd(canvas_size=(1280,1280),layers=[{'name':r['artmesh_id'],'image':Image.open(r['image']).convert('RGBA')} for r in sorted(m['layers'],key=lambda r:(r['draw_order'],r['artmesh_id']))],out_path=str(psd),crop_to_content=False)
    m.update(psd=str(psd),psd_sha256=sha(psd));(out/'materials.json').write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8')
    receipt.update(status='native_candidates_generated_need_semantic_review',elapsed_seconds=time.monotonic()-started)
    rp.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print('Ready '+str(out/'materials.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--device',choices=['cuda','cpu'],default='cuda');a=p.parse_args();main(a.materials.resolve(),a.output.resolve(),a.device)
