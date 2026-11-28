"""DeepSeek dispatches complete-character gesture images and reviews actual outputs."""
from pathlib import Path
import argparse
from PIL import Image
from deepseek_workflow_driver import ROOT,STRING,function,image_part,read,save,sha
from deepseek_bounded_tool_loop import run
from frozen_docs import verify_frozen_docs
from run_pose_generation import main as generate

IDS=['wave','sway_hand','palms_up']
JOB={'type':'object','properties':{'id':{'type':'string','enum':IDS},'prompt':STRING},'required':['id','prompt'],'additionalProperties':False}
REVIEW={'type':'object','properties':{'id':{'type':'string','enum':IDS},'ready_for_native_split':{'type':'boolean'},'observed_pose':STRING,'visible_defects':{'type':'array','items':STRING},'correction':STRING},'required':['id','ready_for_native_split','observed_pose','visible_defects','correction'],'additionalProperties':False}
TOOLS=[function('generate_full_pose_batch','Dispatch three full-character Qwen images serially from this approved reference. Pose prompts must change arms explicitly, keep fullbody960x1664. Return actual image bytes when complete.',{'jobs':{'type':'array','items':JOB,'minItems':3,'maxItems':3}}),function('review_pose_batch','Inspect the actual generated arm/hand/cuff pixels. Record readiness for SeeThrough, not final user acceptance.',{'reviews':{'type':'array','items':REVIEW,'minItems':3,'maxItems':3},'summary':STRING})]

class Stage:
    def __init__(self,project):
        self.project=project;self.freeze=verify_frozen_docs();self.session=project/'raw/config/ds_pose_generation_a01';self.session.mkdir(exist_ok=False);self.done=False;self.ref=project/'raw/generated/base_open/a02/qwen.png';self.state={'status':'ready','frozen_snapshot':self.freeze}
        if not read(project/'raw/config/codex_front_review_a02.json'):raise ValueError('Missing reviewed reference')
    def execute(self,name,args):
        images=[]
        if name=='generate_full_pose_batch':
            if self.state['status']!='ready':raise ValueError('Never resubmit a known batch')
            if sorted(r['id'] for r in args['jobs'])!=sorted(IDS):raise ValueError('Wrong pose set')
            for r in args['jobs']:
                if not all(x in r['prompt'] for x in ['960','1664']):raise ValueError('Explicit canvas required')
                if len(r['prompt'])>2200:raise ValueError('Keep pose instruction focused')
            request={'frozen_snapshot':self.freeze,'reference':str(self.ref),'reference_sha256':sha(self.ref),'canvas':[960,1664],'ids':IDS,'scope':'Separately authorized arm pose asset set; full images only, preserve existing head/body rig; take only pose-native sleeve/arm/hand after independent SeeThrough.','user_acceptance':False}
            req=self.project/'raw/config/request.json'
            if req.exists():raise FileExistsError('Existing pose request must be inspected')
            save(req,request);plan=dict(request,schema='full-character-pose-generation/1',jobs=[dict(r,attempt=1) for r in args['jobs']],steps=28,seed=42,tool_sha256=sha(ROOT/'tools/run_pose_generation.py'),graph_implementation_sha256=sha(ROOT/'tools/psd_workflow.py'),prompt_author='DeepSeek actual tool call')
            path=self.project/'raw/config/pose_plan_fresh_a01.json';save(path,plan);self.state.update(status='generating',plan=str(path));save(self.session/'state.json',self.state);generate(self.project,path)
            rows=[]
            for id in IDS:
                folder=self.project/'raw/generated'/id/'a01';r=read(folder/'qwen.json');p=folder/'qwen.png'
                if r['status']!='completed' or sha(p)!=r['output_sha256']:raise ValueError('Unconfirmed generated output')
                crop=self.session/(id+'_upper.png');Image.open(p).crop((20,120,940,1060)).save(crop);images.extend([{'label':id+' actual full image','path':str(p)},{'label':id+' original-resolution upper body crop, QA only','path':str(crop)}]);rows.append({'id':id,'image':str(p),'sha256':sha(p),'receipt':str(folder/'qwen.json')})
            self.state.update(status='needs_actual_review',outputs=rows);result={'images':rows,'source_kind':'Qwen full-character pose; not independent layers yet'}
        elif name=='review_pose_batch':
            if self.state['status']!='needs_actual_review' or sorted(r['id'] for r in args['reviews'])!=sorted(IDS):raise ValueError('Must inspect all actual images')
            result=dict(args,frozen_snapshot=self.freeze,outputs=self.state['outputs'],reviewer='DeepSeek actual direct image input',codex_secondary_review='pending',user_acceptance=False);save(self.session/'ds_review.json',result);self.state['status']='awaiting_codex_secondary_review';self.done=True
        else:raise ValueError('Unknown operation')
        save(self.session/'state.json',self.state);return result,images

def main(project):
    stage=Stage(project)
    prompt='为已经用你选择的新输入完成正面/拆层/原生绑定的粉发白裙角色，继续完成3种独立手臂姿势资产。第一步直接调用generate_full_pose_batch提交三张完整立绘，不能只画部件。参考图是唯一角色来源。三个id依次wave、sway_hand、palms_up。wave：画面左臂明显屈肘，五指展开的掌心朝前举到肩旁；另一臂低位。sway_hand：画面左臂屈肘，张开的手掌在胸前偏外、低于挥手、肘低，手不挡脸，另一臂低位；后续绑定做小幅摆手。palms_up：双肘腰外弯曲、两前臂打开、两只掌心明显朝上。提示词动作放开头，明确更换原来下垂的手臂姿势；保持这个角色自身白色蓬袖/袖口设计、粉发、帽子、白裙和靴。每条最多约160英文词或相当中文；结尾简短保持同角色和衣装，正面完整全身960x1664，站位与腿脚稳定，嘴自然闭合、眼睛自然全睁。此单独姿态集是用户明确要求的例外，不能被“维持原A姿态”压回原站姿。不开新头部九向、不改已有绑定头脸。拿到实际图后仅审核可取材的臂/肘/袖口/手是否实现动作和完整，非取材头脸/衣裙细小差异不是拒绝理由。必须五指展开，不能用V字或捏指当挥手。遮挡区域不凭空断定断肢。先生成所有三图再集中审核，失败保存并给具体修正。不要说已完成SeeThrough或用户验收。'
    messages=[{'role':'system','content':'使用实际有界工具派发Qwen生成和看图审核，无DSH/子代理或shell命令。'},{'role':'user','content':[{'type':'text','text':prompt},image_part(stage.ref)]}]
    plan={'frozen_snapshot':stage.freeze,'reference_sha256':sha(stage.ref),'tools':[{'path':str(ROOT/'tools'/n),'sha256':sha(ROOT/'tools'/n)} for n in ['deepseek_fresh_pose_driver.py','run_pose_generation.py']]}
    run(stage.session,plan,messages,TOOLS,stage.execute,lambda:stage.done,max_rounds=5)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',required=True,type=Path);a=p.parse_args();main(a.project.resolve())
