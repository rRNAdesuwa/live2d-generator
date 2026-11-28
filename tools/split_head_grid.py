"""Wait for one whole grid, then generate native SeeThrough head/hair layers.

The full Qwen images are retained. One recorded similarity crop conditions both
trained native groups. Only generated hair and head semantic outputs are selected;
input crops and intermediate whole heads are never admitted as model layers.
"""
from pathlib import Path
import argparse, ast, gc, hashlib, json, os, subprocess, sys, time, urllib.request
from frozen_docs import verify_frozen_docs

ROOT=Path(__file__).resolve().parents[1]
BODY=['front hair','back hair','head','neck','neckwear','topwear','handwear','bottomwear','legwear','footwear','tail','wings','objects']
HEAD=['headwear','face','irides','eyebrow','eyewhite','eyelash','eyewear','ears','earwear','nose','mouth']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def api(path,data=None):
    req=urllib.request.Request('http://127.0.0.1:47844'+path,data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=30) as r:
        data=r.read()
        return json.loads(data) if data.strip() else {}

def run(spec_path):
    spec_path=Path(spec_path).resolve();spec=read(spec_path);freeze=verify_frozen_docs()
    if spec['frozen_snapshot']!=freeze:raise ValueError('Frozen spec changed')
    out=Path(spec['output']).resolve()
    if not out.is_relative_to(ROOT/'workspace'):raise ValueError('Workspace output required')
    out.mkdir(parents=True,exist_ok=True)
    receipt=out/'execution-receipt.json'
    if receipt.exists():
        prev=read(receipt)
        if prev.get('status')=='completed' and prev.get('spec_sha256')==sha(spec_path):
            for pose in prev['poses']:
                for part in pose['parts']:
                    if sha(part['path'])!=part['sha256']:raise ValueError('Prior generated output changed')
            print('All nine native head splits already completed',flush=True);return
        if prev.get('status')=='waiting_for_whole_qwen_grid' and not prev.get('poses'):
            save(out/('pre_generation_resume_'+str(time.time_ns())+'.json'),prev)
        else:
            raise ValueError('Prior native inference exists; inspect it instead of overwriting')
    rec={'schema':'seethrough-head-grid/1','status':'waiting_for_whole_qwen_grid','spec':str(spec_path),'spec_sha256':sha(spec_path),'frozen_snapshot':freeze,'poses':[],'take_scope':'head_and_hair_only','visual_review_deferred_until_bound_midpoints':True}
    save(receipt,rec)
    deadline=time.monotonic()+5400
    previous=None
    while True:
        ready=[]
        for pose in spec['poses']:
            source=Path(pose['image']);qp=source.with_name('qwen.json')
            if source.is_file() and qp.is_file():
                q=read(qp)
                if q.get('status')=='completed' and sha(source)==q.get('output_sha256'):ready.append(pose['id'])
        if len(ready)!=previous:print('Whole-grid generation: '+str(len(ready))+'/'+str(len(spec['poses'])),flush=True);previous=len(ready)
        if len(ready)==len(spec['poses']):break
        if time.monotonic()>deadline:raise TimeoutError('Generation incomplete; no split or binding started')
        time.sleep(5)
    queue=api('/queue')
    if queue.get('queue_running') or queue.get('queue_pending'):raise ValueError('GPU queue still occupied')
    api('/free',{'unload_models':True,'free_memory':True})
    time.sleep(4)
    if verify_frozen_docs()!=freeze:raise ValueError('Freeze changed before native split')
    os.environ.update(HF_HOME=str(ROOT/'.local/cache/see-through-hf'),TORCH_HOME=str(ROOT/'.local/cache/see-through-torch'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    sys.path[:0]=[str(ROOT/'vendor/see-through/common'),str(ROOT/'vendor/see-through')]
    import numpy as np, torch
    from PIL import Image
    from utils import inference_utils as native
    from utils.cv import center_square_pad_resize
    from utils.torch_utils import seed_everything
    commit=subprocess.check_output(['git','-C',str(ROOT/'vendor/see-through'),'rev-parse','HEAD'],text=True).strip()
    if commit!='df019de5129d6c4b406587a14c3501669441a783':raise ValueError('Native source changed')
    source=ROOT/'vendor/see-through/common/utils/inference_utils.py'
    tree=ast.parse(source.read_text(encoding='utf-8'))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='apply_layerdiff')
    stop=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='saved' for t in n.targets))
    fn.name='load_grid_pipeline';fn.body=fn.body[:stop]+[ast.Return(value=ast.Name(id='pipeline',ctx=ast.Load()))]
    module=ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]))
    (out/'native_loader_adapter.txt').write_text(ast.unparse(module),encoding='utf-8')
    exec(compile(module,'<native model loader>','exec'),native.__dict__)
    rec.update(status='splitting',source_commit=commit,loader_source_sha256=sha(source),loader_adapter_sha256=sha(out/'native_loader_adapter.txt'),resolution=spec['resolution'],steps=spec['steps'],seed=spec['seed'],body_trained_labels=BODY,head_trained_labels=HEAD)
    save(receipt,rec)
    print('Loading SeeThrough for all nine head sets',flush=True)
    pipe=native.load_grid_pipeline(spec['poses'][0]['image'],str(ROOT/'models/see-through/layerdiff'),group_offload=True)
    if pipe.unet.get_tag_version()!='v3' or list(pipe.unet.config.group_embedding_num)!=[13,11]:raise ValueError('Unexpected native group labels')
    for pose in spec['poses']:
        if verify_frozen_docs()!=freeze:raise ValueError('Frozen documents changed during split')
        folder=out/pose['id'];folder.mkdir(exist_ok=False);raw=folder/'raw';raw.mkdir()
        path=Path(pose['image']);q=read(path.with_name('qwen.json'))
        if q['output_sha256']!=sha(path):raise ValueError('Qwen source changed')
        im=Image.open(path).convert('RGBA');box=tuple(spec['conditioning_crop_xyxy'])
        if not (0<=box[0]<box[2]<=im.width and 0<=box[1]<box[3]<=im.height):raise ValueError('Invalid conditioning crop')
        cropped=np.asarray(im.crop(box));condition,pad_size,pad_pos=center_square_pad_resize(cropped,spec['resolution'],return_pad_info=True)
        Image.fromarray(condition).save(folder/'conditioning_only.png')
        scale=spec['resolution']/pad_size[0]
        row={**pose,'input_sha256':sha(path),'qwen_receipt_sha256':sha(path.with_name('qwen.json')),'status':'splitting','conditioning_crop_xyxy':list(box),'condition_sha256':sha(folder/'conditioning_only.png'),'original_to_layer_canvas':{'scale':scale,'translation':[(pad_pos[0]-box[0])*scale,(pad_pos[1]-box[1])*scale]},'parts':[]}
        rec['poses'].append(row);save(receipt,rec)
        for group,tags in [(0,BODY),(1,HEAD)]:
            print(pose['id']+': native group '+str(group)+' / '+str(spec['steps'])+' steps',flush=True)
            seed_everything(spec['seed']);rng=torch.Generator(device=pipe.unet.device).manual_seed(spec['seed'])
            arrays=pipe(strength=1.0,num_inference_steps=spec['steps'],batch_size=1,generator=rng,guidance_scale=1.0,prompt=tags,negative_prompt='',fullpage=condition,group_index=group).images
            if len(arrays)!=len(tags):raise ValueError('Incomplete native semantic output')
            for tag,arr in zip(tags,arrays):
                fn=tag.replace(' ','_')+'.png';dest=raw/fn;Image.fromarray(arr).save(dest)
                if group==1 or tag in ('front hair','back hair'):
                    row['parts'].append({'tag':tag,'path':str(dest),'sha256':sha(dest),'source_kind':'native_generated','group':group,'canvas':list(Image.open(dest).size)})
            del arrays;gc.collect();torch.cuda.empty_cache()
        row['status']='completed_native_layers';save(folder/'head-generation.json',row);save(receipt,rec)
        print(pose['id']+': split completed ('+str(len(rec['poses']))+'/9)',flush=True)
    native.layerdiff_pipeline=None;pipe=None;gc.collect();torch.cuda.empty_cache()
    rec.update(status='completed',visual_acceptance=False);save(receipt,rec)
    print('All nine head sets split; ready for Cubism binding',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',required=True,type=Path)
    run(p.parse_args().spec)
