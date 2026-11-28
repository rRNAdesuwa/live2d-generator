"""Head-only native SeeThrough V3 generation from existing pose images.

Uses all 11 trained head labels unchanged, with explicit expanded conditioning
crop. Body and hair generation are not repeated. The previous real center head
run is inherited with hashes; eight noncenter heads are regenerated. No Qwen.
"""
from pathlib import Path
import argparse,ast,datetime,gc,hashlib,json,os,shutil,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'.local/psd_runs/20261109T105456Z_5685c4ad'
TAGS=['headwear','face','irides','eyebrow','eyewhite','eyelash','eyewear','ears','earwear','nose','mouth']
CROP=[440,0,840,360]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')

def worker(out):
    os.environ.update(HF_HOME=str(ROOT/'.local/cache/see-through-hf'),TORCH_HOME=str(ROOT/'.local/cache/see-through-torch'),HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    sys.path[:0]=[str(ROOT/'vendor/see-through/common'),str(ROOT/'vendor/see-through')]
    import numpy as np,torch,cv2
    from PIL import Image
    from utils import inference_utils as native
    from utils.cv import center_square_pad_resize,smart_resize
    from utils.torch_utils import seed_everything
    out.mkdir(parents=True,exist_ok=False)
    frozen=sha(ROOT/'FROZEN_TECH_PATH.md');assert frozen==read(ROOT/'FROZEN_TECH_PATH.lock.json')['sha256']
    commit=subprocess.check_output(['git','-C',str(ROOT/'vendor/see-through'),'rev-parse','HEAD'],text=True).strip();assert commit=='df019de5129d6c4b406587a14c3501669441a783'
    cv2.inpaint=lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('CPU pixel inpainting forbidden'))
    rec={'status':'running','operation':'Native V3 head group only, explicit expanded crop, inherited center','source_commit':commit,'crop_ST_xyxy':CROP,'steps':30,'resolution':1280,'seed':42,'qwen_calls':0,'frozen_sha256':frozen,'poses':[]}
    save(out/'execution-receipt.json',rec)
    jobs=sorted([j for j in read(RUN/'plan.json')['jobs'] if j['id']=='base_open' or j['id'].startswith('yaw_')],key=lambda j:(j['pitch'],j['yaw']))
    # Reuse exactly the native model loader, stopping before body inference.
    source=ROOT/'vendor/see-through/common/utils/inference_utils.py'
    tree=ast.parse(source.read_text(encoding='utf-8'));fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='apply_layerdiff')
    stop=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='saved' for t in n.targets))
    fn.name='load_head_pipeline_only';fn.body=fn.body[:stop]+[ast.Return(value=ast.Name(id='pipeline',ctx=ast.Load()))]
    module=ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]));adapter=ast.unparse(module);(out/'loader_adapter.py.txt').write_text(adapter,encoding='utf-8');exec(compile(module,'<native loader only>','exec'),native.__dict__)
    rec['loader_source_sha256']=sha(source);rec['loader_adapter_sha256']=sha(out/'loader_adapter.py.txt')
    pipe=None
    for job in jobs:
        folder=out/job['id'];target=folder/'seethrough/qwen';target.mkdir(parents=True)
        attempt=RUN/'jobs'/job['id']/f"a{job['attempt']:02d}";inp=attempt/'qwen.png';im=np.asarray(Image.open(inp).convert('RGBA'))
        assert sha(inp)==read(attempt/'qwen.json')['output_sha256']
        pose={'id':job['id'],'input':str(inp),'input_sha256':sha(inp),'yaw':job['yaw'],'pitch':job['pitch'],'status':'running'}
        rec['poses'].append(pose);save(out/'execution-receipt.json',rec)
        if job['id']=='base_open':
            previous=ROOT/'.local/rigging_runs/20261110_character_07/expanded_head_trial_01';pr=read(previous/'execution-receipt.json')
            assert pr['status']=='generated_candidates_require_layer_review' and pr['input_sha256']==sha(inp) and pr['crop_fullpage_ST_xyxy']==CROP and pr['steps']==30
            parts={p['source']:p['sha256'] for p in pr['parts']}
            for tag in TAGS:
                p=previous/'seethrough/qwen'/(tag+'.png');assert sha(p)==parts[p.name];shutil.copy2(p,target/p.name)
            for name in ['src_img.png','src_head.png']:shutil.copy2(previous/'seethrough/qwen'/name,target/name)
            pose.update(status='inherited_actual_native_generation',inherited_receipt=str(previous/'execution-receipt.json'),inherited_receipt_sha256=sha(previous/'execution-receipt.json'))
        else:
            if pipe is None:
                print('Loading native SeeThrough model for head-only group',flush=True)
                torch.cuda.init();warm=torch.ones(1,device='cuda');torch.cuda.synchronize();del warm
                pipe=native.load_head_pipeline_only(str(inp),str(ROOT/'models/see-through/layerdiff'),group_offload=True)
                assert pipe.unet.get_tag_version()=='v3' and list(pipe.unet.config.group_embedding_num)==[13,11]
            full,padsize,padpos=center_square_pad_resize(im,1280,return_pad_info=True);scale=padsize[0]/1280
            x0,y0,x1,y1=[round(CROP[0]*scale-padpos[0]),round(CROP[1]*scale-padpos[1]),round(CROP[2]*scale-padpos[0]),round(CROP[3]*scale-padpos[1])]
            assert 0<=x0<x1<=im.shape[1] and 0<=y0<y1<=im.shape[0]
            head=im[y0:y1,x0:x1];ih,iw=head.shape[:2]
            condition,hs,hp=center_square_pad_resize(head,1280,return_pad_info=True)
            Image.fromarray(full).save(target/'src_img.png');Image.fromarray(condition).save(target/'src_head.png')
            pose['original_input_crop_xyxy']=[x0,y0,x1,y1]
            seed_everything(42);generator=torch.Generator(device=pipe.unet.device).manual_seed(42)
            print('Native head generation: '+job['id']+' / 11 labels / 30 steps',flush=True)
            generated=pipe(strength=1.0,num_inference_steps=30,batch_size=1,generator=generator,guidance_scale=1.0,prompt=TAGS,negative_prompt='',fullpage=condition,group_index=1).images
            assert len(generated)==11
            py1,py2,px1,px2=(np.array([hp[1],hp[1]+ih,hp[0],hp[0]+iw])/scale).astype(np.int64)
            size=(int(hs[0]/scale),int(hs[1]/scale));hx=int(x0/scale+padpos[0]/scale);hy=int(y0/scale+padpos[1]/scale)
            for tag,arr in zip(TAGS,generated):
                crop=smart_resize(arr,size)[py1:py2,px1:px2];canvas=np.zeros((1280,1280,4),np.uint8);canvas[hy:hy+crop.shape[0],hx:hx+crop.shape[1]]=crop;Image.fromarray(canvas).save(target/(tag+'.png'))
            pose['status']='generated_native_head_group'
        pose['parts']=[{'tag':tag,'path':str(target/(tag+'.png')),'sha256':sha(target/(tag+'.png'))} for tag in TAGS]
        save(folder/'head-generation.json',pose);save(out/'execution-receipt.json',rec)
        print('Completed head: '+job['id'],flush=True)
    native.layerdiff_pipeline=None;pipe=None;gc.collect();torch.cuda.empty_cache()
    rec.update(status='all_nine_head_groups_generated_or_inherited_need_layer_integration');assert sha(ROOT/'FROZEN_TECH_PATH.md')==frozen;save(out/'execution-receipt.json',rec)
    print('Nine head sets ready; body sources untouched',flush=True)

def main(out):
    if out.exists():raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True);record={'status':'running','qwen_calls':0,'output':str(out),'started_at':datetime.datetime.now().astimezone().isoformat()};rp=out.with_name(out.name+'_driver.json');save(rp,record)
    try:
        command=[sys.executable,'-B','-X','faulthandler','-u',str(Path(__file__).resolve()),'--output',str(out),'--worker']
        with out.with_name(out.name+'_worker.log').open('x',encoding='utf-8') as log:r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=4800)
        record.update(status='completed_need_integration' if r.returncode==0 else 'failed_no_automatic_admission',returncode=r.returncode)
    except BaseException as e:record.update(status='failed',error=repr(e));raise
    finally:save(rp,record)
    return r.returncode

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path);p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS);a=p.parse_args()
    if a.worker:
        try:worker(a.output.resolve());code=0
        except BaseException:traceback.print_exc();code=1
        sys.stdout.flush();sys.stderr.flush();os._exit(code)
    sys.exit(main(a.output.resolve()))
