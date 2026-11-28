"""Wait for a known pose batch, then ask DS to inspect the actual generated images."""
from pathlib import Path
import argparse,json,time,hashlib
from deepseek_visual_review import call

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(project, plan_path=None, output=None):
    project=project.resolve();cfg=project/'raw/config';plan_path=(plan_path or cfg/'pose_plan.json').resolve();plan=read(plan_path);deadline=time.monotonic()+2400
    if not plan_path.is_relative_to(cfg):raise ValueError('Review plan must be inside this project raw/config')
    while True:
        rows=[]
        for job in plan['jobs']:
            folder=project/'raw/generated'/job['id']/f"a{job['attempt']:02d}";p=folder/'qwen.json'
            if p.exists():
                rec=read(p)
                if rec['status']=='completed':
                    if sha(folder/'qwen.png')!=rec['output_sha256']:raise ValueError('Changed generated image')
                    rows.append((job,folder,rec))
        if len(rows)==len(plan['jobs']):break
        if time.monotonic()>deadline:raise TimeoutError('Known batch has not completed; keep its prompt IDs')
        time.sleep(3)
    out=(output or cfg/'generation_review_a01').resolve()
    if not out.is_relative_to(cfg):raise ValueError('Review output must be inside this project raw/config')
    out.mkdir(exist_ok=False);images=[{'label':'Reference baseline; not a generated gesture','path':plan['reference'],'sha256':plan['reference_sha256']}]
    from PIL import Image
    crops=[]
    for job,folder,rec in rows:
        source=folder/'qwen.png';images.append({'label':job['id']+' full image','path':str(source),'sha256':rec['output_sha256']})
        # QA-only unscaled crop: includes head, shoulders, both arms, wrists and hips.
        # It is never registered as an asset or used as a generation reference.
        im=Image.open(source);box=(40,250,920,930);crop=out/(job['id']+'_upper_body.png');im.crop(box).save(crop)
        images.append({'label':job['id']+' detail crop; original box [40,250,920,930], no resize','path':str(crop),'sha256':sha(crop)})
        crops.append({'id':job['id'],'source':str(source),'source_sha256':sha(source),'crop':str(crop),'box':list(box),'resize':False,'purpose':'visual_review_only'})
    (out/'crop_provenance.json').write_text(json.dumps(crops,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    prompt='''请审核实际Qwen完整输出是否实现了指定手臂姿势，不要从文件名/提示推断成功。Reference是基准。wave要求画面左臂屈肘把掌心朝前的手举到肩旁、另一臂低位；sway_hand要求同侧掌心朝前手指朝上在胸前偏外、肘低，手不挡脸，另臂低位；palms_up要求双肘腰外弯曲、前臂打开、双掌明显朝上。逐图说明实际肩肘腕位置、手掌方向、手指/袖口连续与缺陷；双臂仍下垂就应判未实现，不能因为人物画得完整就通过。仅评估取材手臂、手肘、袖口与手，非取材头脸/衣裙微小差异不拒绝。输出JSON reviews:[{id,ready_for_native_split:boolean,observed_pose,defects,confidence,corrective_prompt}]。若失败，corrective_prompt给一条更短、动作开头的完整英文Qwen图像编辑提示（最多160英文词），明确大幅更换指定手臂姿势；只在后面简短要求同角色/衣装/正面全身/960x1664/固定腿脚，不再堆砌保持原姿势的句子。若通过corrective_prompt为空。不要声称已经运行拆分或通过最终模型验收。'''
    prompt+='\n补充判据：期望被头发/衣袖遮住的上臂或肘部属于拆层后待检区域，不能仅因遮挡而推断源图断肢。请把明确可见的错误和隐藏区域的不确定性分开说明。挥手要求五指展开的掌心，不能把伸两根手指或捏指手势当成挥手。失败纠正可采用第二张无角色像素的姿势骨架示意作为姿态参考：如果你认为有帮助，请另给multi_reference_prompt（英文，明确第一张负责角色，第二张只负责姿势，不复制线条）。不得声称已看过尚未附上的示意图。'
    spec={'model':'deepseek-flash','effort':'high','max_tokens':20000,'prompt':prompt,'images':images,'generation_plan':str(plan_path),'generation_plan_sha256':sha(plan_path)}
    (out/'review_spec.json').write_text(json.dumps(spec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    answer=call(out/'review_spec.json',out/'api')
    if {x['id'] for x in answer['reviews']}!={x['id'] for x in plan['jobs']}:raise ValueError('Review missing a pose')
    print(json.dumps({'review':str(out/'api/answer.json'),'ready':[x['id'] for x in answer['reviews'] if x['ready_for_native_split']]},ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args();main(a.project,a.plan,a.output)
