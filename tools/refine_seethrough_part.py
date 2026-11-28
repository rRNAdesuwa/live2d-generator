"""One bounded, native SeeThrough body pass on a registered generated part.

This is a semantic refinement experiment, never an approved PSD exporter.
Retains all 13 trained labels. No custom cutting, inpainting or pixel pasting.
"""
from pathlib import Path
import argparse,datetime,hashlib,json,os,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1]
LABELS=['front hair','back hair','head','neck','neckwear','topwear','handwear','bottomwear','legwear','footwear','tail','wings','objects']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main(a):
    source=a.input.resolve();out=a.output.resolve()
    if not source.is_relative_to(ROOT/'.local/psd_runs') or source.parent.name!='qwen' or source.parent.parent.name!='seethrough':
        raise ValueError('Use a recorded raw SeeThrough part')
    if source.stem not in ['back hair','topwear','bottomwear','handwear']:raise ValueError('Unsupported refinement target')
    attempt=source.parent.parent.parent
    index=read(attempt/'raw-parts.json');registered={p['source']:p for p in index['parts']}
    st_path=attempt/'seethrough/execution-receipt.json';st=read(st_path)
    qwen_path=attempt/'qwen.png';qwen=read(attempt/'qwen.json')
    if registered[source.name]['sha256']!=sha(source):raise ValueError('Registered raw source mismatch')
    if sha(st_path)!=index['seethrough_receipt_sha256']:raise ValueError('Parent inference receipt mismatch')
    if st['status']!='completed' or qwen['status']!='completed' or st['input_sha256']!=sha(qwen_path) or qwen['output_sha256']!=sha(qwen_path):
        raise ValueError('Parent Qwen/SeeThrough source chain mismatch')
    lock=read(ROOT/'FROZEN_TECH_PATH.lock.json')
    if sha(ROOT/'FROZEN_TECH_PATH.md')!=lock['sha256']:raise ValueError('Frozen mismatch')
    commit=subprocess.run(['git','-C',str(ROOT/'vendor/see-through'),'rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
    if commit!='df019de5129d6c4b406587a14c3501669441a783':raise ValueError('Upstream changed')
    if read(ROOT/'.local/see-through-download-status.json')['status']!='verified':raise ValueError('Model verification missing')
    out.mkdir(parents=True,exist_ok=False)
    rec={'status':'running','started_at':datetime.datetime.now().astimezone().isoformat(),
        'parent_raw':str(source),'parent_raw_sha256':sha(source),'parent_qwen_sha256':sha(qwen_path),
        'parent_seethrough_receipt':str(st_path),'parent_receipt_sha256':sha(st_path),
        'current_frozen_sha256':lock['sha256'],'upstream_commit':commit,
        'resolution':1280,'steps':20,'seed':42,'group_index':0,'labels':LABELS,
        'model_operation':'Native LayerDiff V3 second generation pass, body group only.',
        'input_preparation':'Original part at original 1280 canvas; alpha composited on white for conditioning only. Conditioning PNG is not a PSD asset.',
        'output_processing':'Raw generated RGBA only; no further_extr, CPU inpaint, source-pixel replacement, crop, resize or recoloring.',
        'approval':'None. Semantic review, anchors and PSD QA are required separately.'}
    rp=out/'execution-receipt.json';rp.write_text(json.dumps(rec,indent=2),encoding='utf-8');start=time.monotonic()
    try:
        sys.dont_write_bytecode=True
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME=str(ROOT/'.local/cache/see-through-hf'),
          TORCH_HOME=str(ROOT/'.local/cache/see-through-torch'),XDG_CACHE_HOME=str(ROOT/'.local/cache/see-through'),
          OPENBLAS_NUM_THREADS='8',MKL_NUM_THREADS='8',OMP_NUM_THREADS='8')
        sys.path[:0]=[str(ROOT/'vendor/see-through/common'),str(ROOT/'vendor/see-through')]
        import gc,numpy as np,torch
        from PIL import Image
        from modules.layerdiffuse.diffusers_kdiffusion_sdxl import KDiffusionStableDiffusionXLPipeline,UNetFrameConditionModel
        from modules.layerdiffuse.vae import TransparentVAE
        from utils.torch_utils import seed_everything
        raw=Image.open(source).convert('RGBA')
        if raw.size!=(1280,1280):raise ValueError('Only original 1280 canvas, no implicit transformation')
        condition=Image.new('RGBA',raw.size,(255,255,255,255));condition.alpha_composite(raw)
        cp=out/'conditioning_QA_ONLY.png';condition.save(cp);rec['conditioning_sha256']=sha(cp)
        rec['runtime']={'python':sys.executable,'torch':torch.__version__,'torch_cuda':torch.version.cuda,
                       'torch_source':torch.__file__,'device':torch.cuda.get_device_name(0)}
        seed_everything(42);torch.cuda.reset_peak_memory_stats();model=ROOT/'models/see-through/layerdiff'
        vae=TransparentVAE.from_pretrained(model,subfolder='trans_vae')
        unet=UNetFrameConditionModel.from_pretrained(model,subfolder='unet')
        if unet.get_tag_version()!='v3' or list(unet.config.group_embedding_num)!=[13,11]:raise ValueError('Unexpected trained layout')
        pipe=KDiffusionStableDiffusionXLPipeline.from_pretrained(model,trans_vae=vae,unet=unet,scheduler=None)
        for module in [pipe.vae,pipe.trans_vae,pipe.unet,pipe.text_encoder,pipe.text_encoder_2]:module.to(dtype=torch.bfloat16,device='cuda')
        pipe.enable_group_offload('cuda',num_blocks_per_group=1)
        pe,pooled=pipe.encode_cropped_prompt_77tokens(LABELS)
        for i,prompt in enumerate(LABELS):pipe._cached_prompt_embeds[prompt]=[pe[[i]].cpu(),pooled[[i]].cpu()]
        del pe,pooled
        pipe.text_encoder.cpu();pipe.text_encoder_2.cpu();gc.collect();torch.cuda.empty_cache()
        generator=torch.Generator(device=pipe.unet.device).manual_seed(42)
        result=pipe(strength=1.,num_inference_steps=20,batch_size=1,generator=generator,guidance_scale=1.,
                    prompt=LABELS,negative_prompt='',fullpage=np.asarray(condition),group_index=0)
        if len(result.images)!=13:raise ValueError('Unexpected frame count')
        output=[]
        for label,array in zip(LABELS,result.images):
            im=Image.fromarray(array)
            if im.mode!='RGBA' or im.size!=(1280,1280):raise ValueError('Unexpected raw output')
            p=out/(label+'.png');im.save(p);output.append({'label':label,'path':str(p),'sha256':sha(p)})
        if sha(source)!=rec['parent_raw_sha256'] or sha(ROOT/'FROZEN_TECH_PATH.md')!=lock['sha256']:raise ValueError('Source changed')
        rec.update(status='candidate_generated_needs_semantic_review',outputs=output,source_unchanged=True,
                   peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
    except BaseException as e:rec.update(status='failed',error=str(e));raise
    finally:
        rec['elapsed_seconds']=time.monotonic()-start;rec['finished_at']=datetime.datetime.now().astimezone().isoformat()
        rp.write_text(json.dumps(rec,indent=2),encoding='utf-8')
    print(json.dumps({'status':rec['status'],'output':str(out),'elapsed_seconds':rec['elapsed_seconds']}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    try:main(p.parse_args())
    except BaseException:traceback.print_exc();sys.exit(1)
