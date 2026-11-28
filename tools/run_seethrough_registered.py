"""Invoke the existing local SeeThrough inference program on one Qwen output.
Upstream: https://github.com/shitagaki-lab/see-through (see its retained license).
Only raw generated semantic outputs are eligible for the separate PSD exporter.
"""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys, time
from frozen_docs import verify_frozen_docs

ROOT=Path(__file__).resolve().parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--output',required=True)
    p.add_argument('--resolution',type=int,default=1280); p.add_argument('--steps',type=int,default=20); p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); src=Path(a.input).resolve(); out=Path(a.output).resolve()
    frozen_snapshot=verify_frozen_docs(ROOT)
    allowed=(ROOT/'workspace').resolve()
    if not src.is_relative_to(allowed): raise ValueError('New SeeThrough jobs must belong to an explicitly initialized workspace project')
    relative=src.relative_to(allowed)
    if len(relative.parts)!=6 or relative.parts[1:3]!=('raw','generated') or src.name!='qwen.png': raise ValueError('Input must be workspace/<project>/raw/generated/<variant>/aNN/qwen.png')
    project=allowed/relative.parts[0]
    plan=json.loads((project/'raw/config/plan.json').read_text(encoding='utf-8'))
    if plan.get('frozen_sha256')!=frozen_snapshot['bundle_sha256']: raise ValueError('Project document snapshot is stale')
    expected=(project/'raw/splited'/relative.parts[3]/relative.parts[4]).resolve()
    if out!=expected: raise ValueError('SeeThrough output must be this variant/attempt under raw/splited')
    q=json.loads((src.parent/'qwen.json').read_text(encoding='utf-8'))
    if q.get('status')!='completed' or q.get('output_sha256')!=sha(src): raise ValueError('Qwen generation receipt missing or stale')
    if out.exists() and any(out.iterdir()): raise ValueError('Output directory is not empty; do not overwrite a partial or completed attempt')
    verified=json.loads((ROOT/'.local/see-through-download-status.json').read_text(encoding='utf-8'))
    if verified.get('status')!='verified': raise ValueError('SeeThrough weights not verified')
    version=subprocess.run(['git','-C',str(ROOT/'vendor/see-through'),'rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
    if version!='df019de5129d6c4b406587a14c3501669441a783': raise ValueError('Pinned SeeThrough source version changed; review and start a new run')
    env=os.environ.copy(); env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME=str(ROOT/'.local/cache/see-through-hf'),TORCH_HOME=str(ROOT/'.local/cache/see-through-torch'),XDG_CACHE_HOME=str(ROOT/'.local/cache/see-through'),PYTHONPYCACHEPREFIX=str(ROOT/'.local/cache/see-through-pycache'))
    env['PYTHONPATH']=str(ROOT/'vendor/see-through/common')+os.pathsep+str(ROOT/'vendor/see-through')
    cmd=[str(ROOT/'.local/see-through-env/Scripts/python.exe'),str(ROOT/'vendor/see-through/inference/scripts/inference_psd.py'),'--srcp',str(src),'--save_dir',str(out),'--repo_id_layerdiff',str(ROOT/'models/see-through/layerdiff'),'--repo_id_depth',str(ROOT/'models/see-through/depth'),'--tblr_split','--group_offload','--resolution',str(a.resolution),'--inference_steps',str(a.steps),'--seed',str(a.seed)]
    registered=project/'raw/splited/config'/f'head_input_{relative.parts[3]}_{relative.parts[4]}.json'
    head_input=None
    if registered.is_file():
        from native_registered_head_input import measured_crop
        definition=json.loads(registered.read_bytes())
        source_review=project/'processed/config/review.json'
        if (sha(source_review)!=definition['source_review_sha256'] or
                json.loads(source_review.read_bytes())[relative.parts[3]]['status']!='accept'):
            raise ValueError('The head crop refers to a different reviewed drawing')
        box=measured_crop(registered,src)
        adapter=ROOT/'tools/native_registered_head_input.py'
        head_input={'source_xyxy':list(box),'spec':str(registered),'spec_sha256':sha(registered),'adapter_sha256':sha(adapter)}
        cmd[1:2]=[str(adapter),'--registered-crop',str(registered)]
    out.mkdir(parents=True,exist_ok=True)
    rec={'input':str(src),'input_sha256':sha(src),'argv':cmd,'source_commit':version,'status':'running','started_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'peak_vram_bytes':None,'frozen_docs':frozen_snapshot}
    if head_input:rec['registered_head_input']=head_input
    rp=out/'execution-receipt.json'; rp.write_text(json.dumps(rec,indent=2),encoding='utf-8'); start=time.monotonic()
    with (out/'inference.log').open('w',encoding='utf-8') as log:
        result=subprocess.run(cmd,cwd=ROOT/'vendor/see-through',env=env,stdout=log,stderr=subprocess.STDOUT)
    unchanged=verify_frozen_docs(ROOT)['bundle_sha256']==frozen_snapshot['bundle_sha256']
    rec.update(status='completed' if result.returncode==0 and unchanged else 'failed',returncode=result.returncode,elapsed_seconds=time.monotonic()-start,finished_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),frozen_docs_unchanged=unchanged)
    if not unchanged: rec['returncode']=1
    rp.write_text(json.dumps(rec,indent=2),encoding='utf-8'); print(json.dumps({'status':rec['status'],'returncode':rec['returncode']})); return rec['returncode']
if __name__=='__main__':
    try: sys.exit(main())
    except Exception as e: print('STOP: '+str(e),file=sys.stderr); sys.exit(1)
