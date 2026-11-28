"""Serial, immutable Qwen prompt experiments driven by a project-owned spec."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import time
import uuid
from frozen_docs import verify_frozen_docs
from psd_workflow import ROOT, graph, request, sha, read, under, write, MODELS


def cache_reference(ref, digest, prefix):
    name = f'{prefix}_{digest[:24]}.png'
    dest = ROOT/'.local/comfy-runtime/input'/name
    if not dest.exists():
        shutil.copy2(ref, dest)
    elif sha(dest) != digest:
        raise ValueError('Reference collision')
    return name


def run(spec_path):
    spec_path = Path(spec_path).resolve()
    spec = read(spec_path)
    frozen = verify_frozen_docs()
    if spec['frozen_snapshot'] != frozen:
        raise ValueError('Trial spec frozen snapshot changed; create a new trial version')
    out = Path(spec['output']).resolve()
    if not out.is_relative_to(ROOT/'workspace'):
        raise ValueError('Output must be under workspace')
    for job in spec['jobs']:
        if verify_frozen_docs() != frozen:
            raise ValueError('Frozen documents changed during trial')
        if not job['id'].replace('_', '').isalnum():
            raise ValueError('Unsafe trial id')
        folder = out/job['id']
        folder.mkdir(parents=True, exist_ok=True)
        ref = Path(job['reference']).resolve()
        if sha(ref) != job['reference_sha256']:
            raise ValueError('Reference changed')
        ref_name = cache_reference(ref, job['reference_sha256'], 'trial')
        g = graph(ref_name, job['prompt'], spec.get('steps',28), job.get('seed',42), 'trial_'+out.parent.parent.name+'_'+job['id'])
        guide_record = job.get('pose_guide')
        if guide_record:
            guide = under(guide_record['path'], spec_path.parent/'pose_guides')
            if sha(guide) != guide_record['sha256']:
                raise ValueError('Pose guide changed')
            guide_name = cache_reference(guide, guide_record['sha256'], 'trial_guide')
            g['11'] = {'class_type': 'LoadImage', 'inputs': {'image': guide_name}}
            g['6']['inputs']['images.image_2'] = ['11', 0]
        digest = hashlib.sha256(json.dumps(g, sort_keys=True).encode()).hexdigest()
        rp = folder/'qwen.json'
        if rp.exists():
            rec = read(rp)
            if rec['graph_sha256'] != digest or rec['reference_sha256'] != sha(ref):
                raise ValueError('Changed trial request; use a new id')
            if rec['status'] == 'completed':
                if sha(folder/'qwen.png') != rec['output_sha256']:
                    raise ValueError('Output changed')
                print(job['id']+': reused verified trial', flush=True)
                continue
            if not rec.get('prompt_id'):
                raise ValueError('Unknown prior submission; inspect server, do not resubmit')
        else:
            q = request('/queue')
            if q.get('queue_running') or q.get('queue_pending'):
                raise ValueError('GPU queue is occupied; do not interleave another job')
            rec = {'status':'submission_unknown', 'graph_sha256':digest, 'reference':str(ref),
                   'reference_sha256':sha(ref), 'frozen_snapshot':frozen, 'models':MODELS,
                   'spec':str(spec_path), 'spec_sha256':sha(spec_path), 'job':job,
                   'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
            write(folder/'workflow.json',g);write(rp,rec)
            result = request('/prompt',{'prompt':g,'client_id':str(uuid.uuid4())})
            if not result.get('prompt_id'):
                raise ValueError('Submission was not accepted')
            rec.update(status='submitted',prompt_id=result['prompt_id']);write(rp,rec)
        print(job['id']+': waiting on '+rec['prompt_id'],flush=True)
        start=time.monotonic()
        while True:
            history=request('/history/'+rec['prompt_id']).get(rec['prompt_id'])
            if history and history.get('status',{}).get('status_str')=='error':
                write(folder/'history.json',history);raise ValueError('Qwen failed: '+job['id'])
            if history and history.get('status',{}).get('completed'):
                break
            if time.monotonic()-start>3600:
                raise TimeoutError('Existing prompt timed out; inspect it, never resubmit')
            time.sleep(3)
        images=history.get('outputs',{}).get('9',{}).get('images',[])
        if len(images)!=1 or images[0].get('type')!='output':
            raise ValueError('Expected a single native SaveImage output')
        info=images[0];src=(ROOT/'.local/comfy-runtime/output'/info.get('subfolder','')/info['filename']).resolve()
        if not src.is_relative_to(ROOT/'.local/comfy-runtime/output'):
            raise ValueError('Unexpected output path')
        target=folder/'qwen.png'
        if target.exists() and sha(target)!=sha(src):
            raise ValueError('Refusing to overwrite trial image')
        if not target.exists():
            shutil.copy2(src,target)
        write(folder/'history.json',history)
        rec.update(status='completed',output_sha256=sha(target),actual_output=info)
        write(rp,rec)
        print(job['id']+': complete; visual review pending',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',required=True,type=Path)
    run(p.parse_args().spec)
