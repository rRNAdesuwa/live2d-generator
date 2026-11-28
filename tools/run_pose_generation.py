"""Execute explicit full-character pose jobs from a retained direct-DS plan."""
from pathlib import Path
import argparse,hashlib,json,shutil,time,uuid
import hf_spaces
from psd_workflow import completed_qwen,graph,job_dir,request,MODELS,under
from frozen_docs import verify_frozen_docs

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,j):p.write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def main(project, explicit_plan=None):
    project=project.resolve();cfg=project/'raw/config';request_spec=read(cfg/'request.json');freeze=verify_frozen_docs()
    if freeze!=request_spec['frozen_snapshot']:raise ValueError('Frozen instructions changed')
    reference=Path(request_spec['reference'])
    if sha(reference)!=request_spec['reference_sha256']:raise ValueError('Reference changed')
    plan_path=explicit_plan.resolve() if explicit_plan else cfg/'pose_plan.json'
    if explicit_plan and (not plan_path.is_relative_to(cfg) or not plan_path.is_file()):
        raise ValueError('An explicit plan must already exist in this project raw/config')
    if plan_path.exists():plan=read(plan_path)
    else:
        answer_path=cfg/'ds_prompt_reply/answer.json';answer=read(answer_path)
        if [j['id'] for j in answer['jobs']]!=request_spec['ids']:raise ValueError('Unexpected pose IDs')
        jobs=[]
        for row in answer['jobs']:
            prompt=row['prompt']
            if not isinstance(prompt,str) or not all(x in prompt for x in ['960','1664','全身']):raise ValueError('Incomplete full-image prompt')
            # DS described the heterochromatic eyes as a single yellow/orange color.
            # Correct the factual descriptor without changing its pose plan.
            prompt=prompt.replace('黄橙色眼','原有异色双瞳')
            jobs.append(dict(row,prompt=prompt,attempt=1))
        plan=dict(request_spec,schema='full-character-pose-generation/1',jobs=jobs,steps=28,seed=42,
                  ds_answer=str(answer_path),ds_answer_sha256=sha(answer_path),prompt_correction='黄橙色眼 → 原有异色双瞳; no change to planned arm gestures',
                  tool_sha256=sha(Path(__file__)),graph_implementation_sha256=sha(ROOT/'tools/psd_workflow.py'))
        save(plan_path,plan)
        for row in jobs:(cfg/(row['id']+'_prompt.txt')).write_text(row['prompt']+'\n',encoding='utf-8')
    if plan['tool_sha256']!=sha(Path(__file__)) or plan['graph_implementation_sha256']!=sha(ROOT/'tools/psd_workflow.py'):raise ValueError('Do not silently replay changed implementation')
    if plan['frozen_snapshot']!=freeze or plan['reference_sha256']!=sha(reference) or plan['canvas']!=request_spec['canvas']:
        raise ValueError('Explicit plan source/canvas/freeze mismatch')
    if not plan['jobs'] or any(j['id'] not in request_spec['ids'] for j in plan['jobs']):
        raise ValueError('Unexpected or empty pose selection')
    for job in plan['jobs']:
        job_dir(project,job)
        if job.get('pose_reference_first') and not job.get('pose_reference'):
            raise ValueError('A primary pose reference needs an actual guide image')
        if job.get('drawing_reference_attempt') is not None and job.get('pose_reference'):
            raise ValueError('Use either a preceding character drawing or a pose diagram as composition reference.')
    space = hf_spaces.Space('qwen') if hf_spaces.endpoint('qwen') else None
    def input_name(image, prefix):
        checksum = sha(image)
        name = f'{prefix}_{checksum[:20]}.png'
        if space is None:
            destination = ROOT/'.local/comfy-runtime/input'/name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and sha(destination) != checksum:
                raise ValueError('Comfy input identity collision')
            if not destination.exists():
                shutil.copyfile(image, destination)
        return name

    refname = input_name(reference, 'pose')
    for job in plan['jobs']:
        if verify_frozen_docs()!=freeze:raise ValueError('Frozen instructions changed')
        out=job_dir(project,job);out.mkdir(parents=True,exist_ok=True);receipt=out/'qwen.json'
        seed=job.get('seed',plan['seed']+(job['attempt']-1)*10000)
        g=graph(refname,job['prompt'],plan['steps'],seed,f"pose_{project.name}_{job['id']}_a{job['attempt']:02d}")
        guide_record=None
        drawing_record=None
        extra_inputs = {}
        if job.get('pose_reference'):
            guide=Path(job['pose_reference']).resolve()
            if not guide.is_relative_to(cfg/'pose_guides') or sha(guide)!=job['pose_reference_sha256']:
                raise ValueError('Pose guide provenance changed')
            guide_name = input_name(guide, 'pose_guide')
            extra_inputs[guide_name] = guide
            g['11']={'class_type':'LoadImage','inputs':{'image':guide_name}}
            inputs=g['6']['inputs']
            if job.get('pose_reference_first'):
                inputs['images.image_2']=inputs['images.image_1']
                inputs['images.image_1']=['11',0]
            else:
                inputs['images.image_2']=['11',0]
            guide_record={'path':str(guide),'sha256':sha(guide),'role':'pose conditioning only; no character pixels',
                          'image_input':1 if job.get('pose_reference_first') else 2}
        elif 'drawing_reference_attempt' in job:
            prior=job['drawing_reference_attempt']
            if type(prior) is not int or not 1 <= prior < job['attempt']:
                raise ValueError('Composition reference must be an earlier completed attempt of the same full drawing.')
            directory, previous=completed_qwen(project,{**job,'attempt':prior})
            drawing=directory/'qwen.png'
            digest=sha(drawing)
            if digest != job['drawing_reference_sha256']:
                raise ValueError('Preceding drawing changed.')
            name = input_name(drawing, 'pose_drawing')
            extra_inputs[name] = drawing
            g['11']={'class_type':'LoadImage','inputs':{'image':name}}
            g['12']={'class_type':'JoinImageWithAlpha','inputs':{'image':['11',0],'alpha':['11',1]}}
            inputs=g['6']['inputs']
            inputs['images.image_2']=inputs['images.image_1']
            inputs['images.image_1']=['12',0]
            drawing_record={'path':str(drawing),'sha256':digest,'attempt':prior,'prompt_id':previous['prompt_id'],
                            'role':'full previous Qwen drawing for edit conditioning','image_input':1}
        digest=hashlib.sha256(json.dumps(g,sort_keys=True).encode()).hexdigest()
        provenance = {'frozen_snapshot':freeze,'prompt':job['prompt'],'plan':str(plan_path),
                      'plan_sha256':sha(plan_path),'seed':seed,'steps':plan['steps'],'pose_reference':guide_record}
        if drawing_record:
            provenance['composition_reference'] = drawing_record
        if space is not None:
            hf_spaces.remote_qwen(space, out, g, digest, reference, MODELS, extra_inputs=extra_inputs,
                                  provenance=provenance, canvas=plan['canvas'])
            print(json.dumps({'pose':job['id'],'status':'completed_visual_review_pending'}),flush=True)
            continue
        if receipt.exists():
            rec=read(receipt)
            if rec['graph_sha256']!=digest or rec['reference_sha256']!=sha(reference):raise ValueError('Changed request requires a new attempt')
            if rec['status']=='completed':
                if sha(out/'qwen.png')!=rec['output_sha256']:raise ValueError('Changed image')
                continue
            if rec.get('space_url'):raise ValueError('Resume Qwen with the recorded Hugging Face Space')
            if not rec.get('prompt_id'):raise ValueError('Unknown submission; inspect server instead of resubmitting')
        else:
            rec={**provenance,'status':'submission_unknown','graph_sha256':digest,'reference_sha256':sha(reference),'models':MODELS}
            save(out/'workflow.json',g);save(receipt,rec)
            response=request('/prompt',{'prompt':g,'client_id':str(uuid.uuid4())})
            if not response.get('prompt_id'):raise ValueError('Comfy rejected request: '+str(response))
            rec.update(status='submitted',prompt_id=response['prompt_id']);save(receipt,rec)
            print(json.dumps({'pose':job['id'],'prompt_id':rec['prompt_id'],'status':'submitted'}),flush=True)
        started=time.monotonic()
        while True:
            entry=request('/history/'+rec['prompt_id']).get(rec['prompt_id'])
            if entry and entry.get('status',{}).get('status_str')=='error':save(out/'history.json',entry);raise ValueError('Recorded Comfy error')
            if entry and entry.get('status',{}).get('completed'):break
            if time.monotonic()-started>3600:raise TimeoutError('Keep saved prompt ID; query on resume, never resubmit')
            time.sleep(3)
        outputs=entry.get('outputs',{}).get('9',{}).get('images',[])
        if len(outputs)!=1 or outputs[0].get('type')!='output':raise ValueError('Expected one actual image')
        item=outputs[0];source=under(ROOT/'.local/comfy-runtime/output'/item.get('subfolder','')/item['filename'],ROOT/'.local/comfy-runtime/output');target=out/'qwen.png'
        if target.exists() and sha(target)!=sha(source):raise ValueError('No overwrite of output')
        if not target.exists():shutil.copyfile(source,target)
        from PIL import Image
        if list(Image.open(target).size)!=plan['canvas']:raise ValueError('Wrong actual canvas')
        save(out/'history.json',entry);rec.update(status='completed',actual_output=item,output_sha256=sha(target));save(receipt,rec)
        print(json.dumps({'pose':job['id'],'status':'completed_visual_review_pending'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);p.add_argument('--plan',type=Path)
    a=p.parse_args();main(a.project,a.plan)
