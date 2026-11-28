"""Prepare existing nine-view SeeThrough materials for native Cubism binding.

No Qwen calls. The only inference is pinned SeeThrough's native depth/LaMa
subdivision of joined clothing. Native left/right subdivision preserves visible
RGBA pixels. Nothing is sampled from the original or Qwen reference image.
"""
from pathlib import Path
import argparse, hashlib, json, os, sys, time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / '.local/psd_runs/20261109T105456Z_5685c4ad'

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p, d): Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding='utf-8')

def prepare(out):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        TORCH_HOME=str(ROOT/'.local/cache/see-through-torch'),
        HF_HOME=str(ROOT/'.local/cache/see-through-hf'), OMP_NUM_THREADS='4',
        MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(ROOT/'vendor/see-through/common'), str(ROOT/'vendor/see-through'),
                    str(ROOT/'.local/psdkit')]
    import random, numpy as np, torch, cv2
    from PIL import Image, ImageDraw
    from utils.inference_utils import part_lr_split
    from utils.io_utils import load_part
    from utils.torchcv import cluster_inpaint_part
    from psd_builder import build_psd
    assert sha(ROOT/'FROZEN_TECH_PATH.md') == read(ROOT/'FROZEN_TECH_PATH.lock.json')['sha256']
    assert torch.cuda.is_available(), 'Native neural completion needs CUDA'
    def blocked(*a, **kw): raise RuntimeError('CPU inpainting is forbidden')
    cv2.inpaint = blocked
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    out.mkdir(parents=True, exist_ok=False)
    manifest = {'schema':'nine-view-rig-materials/1', 'source_run':str(RUN),
        'canvas':[1280,1280], 'qwen_calls':0, 'ui_input_calls':0,
        'mouth_policy':'Keep existing generic mouth rig; no generated mouth images imported.',
        'native_subdivision':'Pinned SeeThrough native LR; clothing depth split plus bundled neural LaMa.',
        'poses':[], 'layers':[], 'omitted':[], 'status':'preparing'}
    save(out/'materials.json', manifest)
    jobs = sorted([j for j in read(RUN/'plan.json')['jobs'] if j['id']=='base_open' or j['id'].startswith('yaw_')], key=lambda j:(j['pitch'],j['yaw']))
    assert len(jobs)==9
    lr_tags = {'handwear':'arm_sleeve', 'legwear':'leg', 'footwear':'shoe',
        'ears':'ear', 'eyewhite':'eye_white', 'irides':'iris', 'eyelash':'lash',
        'eyebrow':'brow', 'wings':'wing', 'earwear':'ear_accessory'}
    single_tags = {'back hair':'hair_back_tail_combined', 'front hair':'hair_front',
        'neck':'neck', 'face':'face', 'nose':'nose', 'headwear':'headwear',
        'tail':'tail', 'neckwear':'neck_accessory', 'objects':'accessory', 'eyewear':'eyewear'}
    order = {'hair_back_tail_combined':50,'tail':55,'wing':70,'topwear_back':90,
        'skirt_back':110,'neck':130,'leg':150,'shoe':170,'topwear':190,
        'skirt_front':210,'arm_sleeve':230,'ear':250,'face':300,'nose':340,
        'eye_white':360,'iris':380,'lash':400,'brow':420,'ear_accessory':435,
        'headwear':440,'hair_front':450,'neck_accessory':460,'accessory':470,'eyewear':480}
    layers=[]
    def add(job, slot, image, position, source, raw, operation):
        if image.getchannel('A').getbbox() is None or (slot in ['tail','neck_accessory','accessory','eyewear'] and image.getchannel('A').getextrema()[1]<=15):
            manifest['omitted'].append({'pose':job['id'],'slot':slot,'reason':'No visible generated part (empty or only alpha<=15 residual); original file retained, no substitute.'}); return
        base=slot.removesuffix('_R').removesuffix('_L')
        identifier='V_'+job['id']+'_'+slot
        full=Image.new('RGBA',(1280,1280)); full.paste(image,tuple(map(int,position)))
        path=out/job['id']/(slot+'.png'); full.save(path)
        row={'pose':job['id'],'slot':slot,'artmesh_id':identifier,'source':str(source),
            'source_sha256':sha(source),'raw_parent':str(raw),'raw_parent_sha256':sha(raw),
            'operation':operation,'position':list(map(int,position)), 'image':str(path),
            'image_sha256':sha(path),'draw_order':order[base],
            'parameters':{'ParamAngleX':job['yaw'],'ParamAngleY':job['pitch']}}
        manifest['layers'].append(row)
        layers.append({'name':identifier,'image':full})
    started=time.monotonic()
    for job in jobs:
        name=job['id']; attempt=RUN/'jobs'/name/f"a{job['attempt']:02d}"; rawdir=attempt/'seethrough/qwen'
        receipt=read(attempt/'seethrough/execution-receipt.json'); index=read(attempt/'raw-parts.json')
        assert receipt['status']=='completed' and receipt['returncode']==0
        assert receipt['source_commit']=='df019de5129d6c4b406587a14c3501669441a783'
        assert receipt['input_sha256']==sha(attempt/'qwen.png')==index['qwen_sha256']
        assert index['seethrough_receipt_sha256']==sha(attempt/'seethrough/execution-receipt.json')
        registered={p['source']:p['sha256'] for p in index['parts']}
        folder=out/name;folder.mkdir()
        pose={'id':name,'yaw':job['yaw'],'pitch':job['pitch'],'attempt':job['attempt'],
            'qwen_sha256':receipt['input_sha256'],'receipt_sha256':sha(attempt/'seethrough/execution-receipt.json')}
        manifest['poses'].append(pose)
        for tag,slot in single_tags.items():
            p=rawdir/(tag+'.png');assert sha(p)==registered[p.name]
            add(job,slot,Image.open(p).convert('RGBA'),[0,0],p,p,'SeeThrough raw; identity placement')
        for tag,slot in lr_tags.items():
            p=rawdir/(tag+'.png')
            if not p.is_file():continue
            assert sha(p)==registered[p.name]
            arr=np.asarray(Image.open(p).convert('RGBA'))
            if not arr[:,:,3].any():continue
            dp=rawdir/(tag+'_depth.png')
            if not dp.exists():dp=rawdir/'eyes_depth.png'
            depth=np.asarray(Image.open(dp)).astype(np.float32)/255
            if depth.ndim==3:depth=depth[:,:,0]
            result=part_lr_split(tag,{'img':arr.copy(),'depth':depth,'mask':arr[:,:,3]>15,'xyxy':[0,0,1280,1280]})
            for key,value in result.items():
                suffix='_R' if key.endswith('-r') else ('_L' if key.endswith('-l') else '')
                x,y,x1,y1=map(int,value['xyxy']); im=Image.fromarray(value['img'])
                nz=value['img'][:,:,3]>0
                assert np.array_equal(value['img'][nz],arr[y:y1,x:x1][nz]), 'Native LR altered visible source pixels'
                child=folder/(tag+suffix+'_native.png');im.save(child)
                add(job,slot+suffix,im,[x,y],child,p,'SeeThrough native part_lr_split; same-pose visible RGBA unchanged')
        for tag,front,back in [('topwear','topwear','topwear_back'),('bottomwear','skirt_front','skirt_back')]:
            p=rawdir/(tag+'.png');assert sha(p)==registered[p.name]
            info=load_part(str(p),rotate=False)
            assert info, 'Clothing layer missing: '+str(p)
            print('Native SeeThrough clothing subdivision: '+name+' / '+tag,flush=True)
            results=sorted(cluster_inpaint_part(**info,inpaint='lama'),key=lambda x:x['depth_median'])
            assert len(results)==2
            for value,slot in zip(results,[front,back]):
                path=folder/(slot+'_native.png');im=Image.fromarray(value['img']);im.save(path)
                add(job,slot,im,info['xyxy'][:2],path,p,'SeeThrough native cluster_inpaint_part(inpaint=lama); native neural completion, not untouched raw')
        save(out/'materials.json',manifest)
        print('Prepared '+name,flush=True)
    # Stack is authored explicitly again in Cubism; PSD keeps original canvas.
    rows={r['artmesh_id']:r for r in manifest['layers']}
    layers.sort(key=lambda r:(rows[r['name']]['draw_order'],r['name']))
    psd=out/'nine_views_existing_sources.psd'
    build_psd(canvas_size=(1280,1280),layers=layers,out_path=str(psd),crop_to_content=False)
    manifest.update(status='prepared_for_binding',psd=str(psd),psd_sha256=sha(psd),
        source_branches=len(layers),elapsed_seconds=time.monotonic()-started,
        protected_frozen_sha256=sha(ROOT/'FROZEN_TECH_PATH.md'))
    save(out/'materials.json',manifest)
    print(json.dumps({'status':manifest['status'],'branches':len(layers),'psd':str(psd)},ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    prepare(p.parse_args().output.resolve())
