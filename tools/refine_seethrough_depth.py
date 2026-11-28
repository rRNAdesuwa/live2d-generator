"""Run pinned SeeThrough's native depth split + its GPU neural LaMa backend.

Candidates only. Never calls further_extr/optimized, never imports the Qwen image
as artwork, and never uses the CPU cv2.inpaint fallback. The native backend can
change RGB/alpha and internally resize; its outputs are NOT untouched raw PNGs.
"""
from pathlib import Path
import argparse,datetime,hashlib,json,os,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def worker(a):
 source=a.input.resolve();depth=source.with_name(source.stem+'_depth.png');out=a.output.resolve()
 if not source.is_relative_to(ROOT/'.local/psd_runs') or source.parent.name!='qwen' or source.parent.parent.name!='seethrough':raise ValueError('Registered raw part required')
 if source.stem not in ['topwear','bottomwear','back hair','front hair']:raise ValueError('Unsupported native refinement target')
 attempt=source.parent.parent.parent;index=read(attempt/'raw-parts.json');entry=next(p for p in index['parts'] if p['source']==source.name)
 receipt=attempt/'seethrough/execution-receipt.json';old=read(receipt);qwen=attempt/'qwen.png';qmeta=read(attempt/'qwen.json')
 if sha(source)!=entry['sha256'] or sha(receipt)!=index['seethrough_receipt_sha256']:raise ValueError('Raw source chain changed')
 if old['status']!='completed' or qmeta['status']!='completed' or old['input_sha256']!=sha(qwen) or qmeta['output_sha256']!=sha(qwen):raise ValueError('Parent inference chain mismatch')
 lock=read(ROOT/'FROZEN_TECH_PATH.lock.json')
 if sha(ROOT/'FROZEN_TECH_PATH.md')!=lock['sha256']:raise ValueError('Frozen mismatch')
 commit=subprocess.run(['git','-C',str(ROOT/'vendor/see-through'),'rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
 if commit!='df019de5129d6c4b406587a14c3501669441a783':raise ValueError('Upstream changed')
 before=sha(source);depth_before=sha(depth);out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
 record={'status':'running','started_at':datetime.datetime.now().astimezone().isoformat(),'upstream_commit':commit,
  'parent_raw':str(source),'parent_raw_sha256':before,'parent_depth':str(depth),'parent_depth_sha256':depth_before,
  'depth_provenance':'Existing SeeThrough Marigold companion depth from the same completed inference directory. Original receipt did not record each depth PNG hash; newly fingerprinted, not claimed historically hash-registered.',
  'parent_receipt_sha256':sha(receipt),'parent_qwen_sha256':sha(qwen),'current_frozen_sha256':lock['sha256'],
  'operation':'Unmodified SeeThrough utils.io_utils.load_part + utils.torchcv.cluster_inpaint_part(inpaint=lama)',
  'user_requirement':'2026-11-10: skirt front and back must actually be split; shared skeleton and sorting alone do not fulfill it.',
  'backend':'Official bundled neural LaMa, CUDA; cv2.inpaint fallback explicitly blocked',
  'raw_unchanged_claim':False,'optimized_used':False,'input_image_pixel_pasting':False,
  'native_processing_notice':'Native depth KMeans masks/edge smoothing and LaMa hole completion. Native LaMa may resize internally to 1024, restore shape and blend only its selected mask. Not a lossless raw subset or a LayerDiff rerun.',
  'admission':'Unreviewed candidates only; no automatic PSD or rig replacement.'}
 rp=out/'execution-receipt.json'
 try:
  rp.write_text(json.dumps(record,indent=2),encoding='utf-8')
  sys.dont_write_bytecode=True
  os.environ.update(TORCH_HOME=str(ROOT/'.local/cache/see-through-torch'),HF_HOME=str(ROOT/'.local/cache/see-through-hf'),OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8')
  sys.path[:0]=[str(ROOT/'vendor/see-through/common'),str(ROOT/'vendor/see-through')]
  import random,numpy as np,torch,cv2
  from PIL import Image
  from utils.io_utils import load_part
  from utils.torchcv import cluster_inpaint_part
  if not torch.cuda.is_available():raise ValueError('Neural GPU backend required')
  def blocked(*args,**kwargs):raise RuntimeError('CPU cv2.inpaint fallback is forbidden')
  cv2.inpaint=blocked
  random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.reset_peak_memory_stats()
  info=load_part(str(source),rotate=False)
  if not info:raise ValueError('Native loader returned no visible part')
  record['native_xyxy']=np.asarray(info['xyxy']).tolist();record['runtime']={'torch':torch.__version__,'device':torch.cuda.get_device_name(0)}
  print('Running native depth/LaMa refinement for '+source.stem,flush=True)
  results=cluster_inpaint_part(**info,inpaint='lama')
  if len(results)!=2:raise ValueError('Expected two native clusters')
  outputs=[]
  for i,r in enumerate(results):
   p=out/f'depth_cluster_{i}.png';im=Image.fromarray(r['img']);im.save(p)
   outputs.append({'path':str(p),'sha256':sha(p),'position':np.asarray(r.get('xyxy',info['xyxy']))[:2].tolist(),
      'size':list(im.size),'depth_median':float(r['depth_median']),'semantic_label':'pending visual front/back classification'})
  ckpt=ROOT/'.local/cache/see-through-torch/hub/checkpoints/lama_large_512px.ckpt'
  record['neural_weights']={'path':str(ckpt),'sha256':sha(ckpt),'source_url':'https://huggingface.co/dreMaz/AnimeMangaInpainting/resolve/main/lama_large_512px.ckpt'}
  record['official_source_sha256']={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'vendor/see-through/common/utils/torchcv.py',ROOT/'vendor/see-through/common/utils/io_utils.py',ROOT/'vendor/see-through/annotators/lama_inpainter/__init__.py']}
  if sha(source)!=before or sha(depth)!=depth_before or sha(ROOT/'FROZEN_TECH_PATH.md')!=lock['sha256']:raise ValueError('Input changed during run')
  record.update(status='candidate_generated_needs_visual_semantic_and_motion_review',outputs=outputs,source_unchanged=True,
    peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
 except BaseException as e:record.update(status='failed',error=str(e));raise
 finally:
  record['elapsed_seconds']=time.monotonic()-started;rp.write_text(json.dumps(record,indent=2),encoding='utf-8')
 print(json.dumps({'status':record['status'],'output':str(out),'elapsed_seconds':record['elapsed_seconds']}),flush=True)
def run_supervised(command,out):
 """Keep a native CUDA crash from leaving a misleading running receipt."""
 out=out.resolve()
 if out.exists():raise ValueError('Output must be a new directory')
 out.parent.mkdir(parents=True,exist_ok=True)
 log=out.with_name(out.name+'_driver.log');driver=out.with_name(out.name+'_driver.json')
 if log.exists() or driver.exists():raise ValueError('Supervisor files already exist')
 started=time.monotonic();state={'status':'running','command':command,'output':str(out),
  'started_at':datetime.datetime.now().astimezone().isoformat(),'log':str(log),'timeout_seconds':600}
 with driver.open('x',encoding='utf-8') as f:json.dump(state,f,indent=2)
 returncode=1
 try:
  with log.open('x',encoding='utf-8') as handle:
   result=subprocess.run(command,stdout=handle,stderr=subprocess.STDOUT,timeout=600)
  returncode=result.returncode;state['worker_returncode']=returncode
  rp=out/'execution-receipt.json'
  receipt=read(rp) if rp.is_file() else None
  successful=(returncode==0 and receipt is not None and receipt.get('status')=='candidate_generated_needs_visual_semantic_and_motion_review')
  if not successful:
   state.update(status='failed',error='Worker did not complete successfully; no candidate admitted')
   if receipt is not None:
    if receipt.get('status')=='running':
     original=out/'execution-receipt.worker-interrupted.original.json'
     with original.open('xb') as handle:handle.write(rp.read_bytes())
     receipt.update(status='failed_worker_terminated_before_completion',error='Worker exited before its finally block could finish')
    receipt['supervisor']={'worker_returncode':returncode,'driver':str(driver),'log':str(log),'candidate_admitted':False}
    rp.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
   returncode=returncode or 1
  else:state.update(status='completed_candidates_still_require_review')
 except BaseException as e:
  state.update(status='failed',error=str(e),candidate_admitted=False)
  rp=out/'execution-receipt.json'
  if rp.is_file():
   receipt=read(rp)
   if receipt.get('status')=='running':
    original=out/'execution-receipt.worker-interrupted.original.json'
    with original.open('xb') as handle:handle.write(rp.read_bytes())
    receipt.update(status='failed_supervisor_exception',error=str(e),candidate_admitted=False)
    rp.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
  raise
 finally:
  state['elapsed_seconds']=time.monotonic()-started
  driver.write_text(json.dumps(state,indent=2),encoding='utf-8')
 print(json.dumps({'status':state['status'],'driver':str(driver),'log':str(log)}),flush=True)
 return returncode

def main(a):
 command=[sys.executable,'-B','-X','faulthandler','-u',str(Path(__file__).resolve()),
  '--input',str(a.input.resolve()),'--output',str(a.output.resolve()),'--worker']
 return run_supervised(command,a.output)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
 try:
  args=p.parse_args()
  if args.worker:
   worker(args);exit_code=0
  else:exit_code=main(args)
 except BaseException:traceback.print_exc();sys.exit(1)
 else:sys.exit(exit_code)
