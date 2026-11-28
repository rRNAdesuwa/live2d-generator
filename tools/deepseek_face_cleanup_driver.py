"""DeepSeek inspects a geometric repair mask, runs native LaMa, and reviews pixels."""
from pathlib import Path
import argparse,json,subprocess,sys
from deepseek_workflow_driver import ROOT,STRING,function,image_part,read,save,sha
from deepseek_bounded_tool_loop import run
from frozen_docs import verify_frozen_docs
from repair_native_face_overlap import prepare

TOOLS=[
 function('prepare_native_mask','Prepare a face cleanup mask from same-source front-hair alpha and actual registration; no colour selection. Return actual face and overlay for inspection.',
          {'padding_body_px':{'type':'number'},'mask_mode':{'type':'string','enum':['hair_footprint','solid_forehead']},'forehead_fraction':{'type':'number'},'reason':STRING}),
 function('run_native_lama','After inspecting the mask, run pinned SeeThrough neural LaMa once. Preserve face alpha and pixels outside mask.',{'mask_observation':STRING}),
 function('record_face_repair_review','Compare actual before/after native face. Look for surviving hair shapes, bad face contour, lost blush or new marks. No model promotion here.',
          {'decision':{'type':'string','enum':['candidate','reject','uncertain']},'observations':STRING,'remaining_problems':{'type':'array','items':STRING}}),
]


def main(project,resume_review=False,revision=1):
 if revision not in [1,2,3]:raise ValueError('Three attempts maximum')
 freeze=verify_frozen_docs();session=project/('raw/splited/config/ds_face_cleanup'+('' if revision==1 else '_r'+str(revision).zfill(2)));session.mkdir(exist_ok=resume_review)
 state=read(session/'state.json') if resume_review else {'frozen_snapshot':freeze,'status':'ready','user_acceptance':False}
 if state['frozen_snapshot']!=freeze:raise ValueError('Requirements changed')
 done=[False]
 if resume_review:
  import numpy as np
  from PIL import Image
  out=Path(state['output']);receipt=read(out/'execution-receipt.json')
  if receipt['status']!='native_candidate_needs_visual_review' or sha(receipt['output'])!=receipt['output_sha256'] or sha(receipt['source'])!=receipt['source_sha256']:
   raise ValueError('No actual completed neural candidate to review')
  original=np.array(Image.open(receipt['source']).convert('RGBA'));candidate=np.array(Image.open(receipt['output']).convert('RGBA'));mask=np.array(Image.open(receipt['mask']).convert('L'))>0
  if not np.array_equal(original[:,:,3],candidate[:,:,3]) or not np.array_equal(original[~mask],candidate[~mask]):raise ValueError('Completed candidate preservation check failed')
  recovery={'previous_state':state['status'],'status':'completed_native_output_recovered_for_review_only','receipt':str(out/'execution-receipt.json'),'receipt_sha256':sha(out/'execution-receipt.json'),
   'cause':'Missing json import in final print after neural output and completed receipt were saved; preserved worker log records NameError.',
   'native_inference_repeated':False,'actual_alpha_and_outside_mask_rechecked':True}
  save(session/'worker_completion_recovery.json',recovery);state['status']='needs_ds_image_review'
 def execute(name,args):
  images=[]
  if name=='prepare_native_mask':
   if state['status']!='ready':raise ValueError('One initial mask; preserve the actual attempt')
   out,plan=prepare(project,args['padding_body_px'],revision,args['mask_mode'],args['forehead_fraction']);save(out/'ds_mask_choice.json',args)
   state.update(status='mask_needs_actual_inspection',output=str(out));result=plan
   images=[{'label':'Actual raw face before neural repair','path':str(out/'before.png')},
           {'label':'Cyan is only a diagnostic overlay for the planned geometric mask; not artwork','path':str(out/'mask_qa.png')}]
  elif name=='run_native_lama':
   if state['status']!='mask_needs_actual_inspection':raise ValueError('Inspect the returned actual mask first')
   out=Path(state['output']);save(out/'ds_mask_review.json',args)
   from psd_workflow import request
   q=request('/queue')
   if q.get('queue_running') or q.get('queue_pending'):raise ValueError('GPU generation queue is active; do not overlap')
   with (out/'worker.log').open('x',encoding='utf-8') as log:
    r=subprocess.run([sys.executable,'-B',str(ROOT/'tools/repair_native_face_overlap.py'),'--infer',str(out)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
   if r.returncode:raise RuntimeError('Native repair failed; keep attempt and inspect worker.log')
   result=read(out/'execution-receipt.json');state['status']='needs_ds_image_review'
   images=[{'label':'Before neural repair, actual native face','path':str(out/'before.png')},
           {'label':'After native neural LaMa, actual derived face; alpha unchanged','path':str(out/'after.png')}]
  elif name=='record_face_repair_review':
   if state['status']!='needs_ds_image_review':raise ValueError('Actual neural output required')
   out=Path(state['output']);result={'frozen_snapshot':freeze,'output':str(out/'face_clean.png'),'output_sha256':sha(out/'face_clean.png'),**args,
          'reviewer':'DeepSeek actual pixels after native tool invocation','codex_secondary_review':'pending','user_acceptance':False}
   save(session/'ds_review.json',result);state['status']='needs_codex_review';done[0]=True
  else:raise ValueError('Unknown bounded repair operation')
  save(session/'state.json',state);return result,images
 audit=project/'rigging/native_autoface_fresh_v3/dynamic_audit'
 prompt=('实际转头让脸底刘海形残影露出，现在只修这一个真实可见问题，保留头身动作。'
  '先查看几何mask再决定运行：mask来自同一正面SeeThrough的前发alpha映射到脸层，绝不按灰色/粉色擦除。'
  'padding_body_px选0..4，只包住已有刘海残影。LaMa使用固定原生神经权重，不手绘补洞、不贴原图。'
  '检查清理后是否仍有刘海形阴影、新的杂色，脸轮廓与腮红是否完整。'
  '另外纠正上轮报告：grid_60_0文件对应实际参数X=30,Y=-30，文件索引不是角度；参数BodyAngle±10映射物理1.5/0.8度，并非身体转10度。'
  '颈4.4像素是相对零位的整体位移，不是扭曲量；25个XY实际网格直角偏差最大0.000117度。'
  '上一轮只给了静态采样图，未把90帧逐帧送你，不能声称你观看了完整连续环。')
 content=[{'type':'text','text':prompt},image_part(audit/'grid_60_0.png'),image_part(audit/'grid_30_30.png')]
 if revision>1:
  prior=project/f'raw/splited/base_open/a02/head_refine/r01/face_cleanup/a{revision-1:02d}'
  content += [{'type':'text','text':'上一轮实际神经修复仍有刘海尖形色带，二审拒绝：'+json.dumps(read(prior/'codex_secondary_review.json'),ensure_ascii=False)+
              '\n本轮可选solid_forehead，按本角色脸alpha范围取连续额面区域，forehead_fraction可选0.55..0.70，保留外轮廓5像素与全部alpha。用原始脸重新预测，不串联上轮生成，不按颜色擦除。先检查mask是否覆盖残影并保留腮红，再运行。'},
              {'type':'text','text':'Previous actual candidate'},image_part(prior/'after.png')]
 if resume_review:
  content += [{'type':'text','text':'LaMa已成功完成。之前只有完成后的打印语句报错，GPU无需重跑。现在只审核以下实际before/after，并调用record_face_repair_review。'},
              {'type':'text','text':'BEFORE'},image_part(out/'before.png'),{'type':'text','text':'AFTER'},image_part(out/'after.png')]
 messages=[{'role':'system','content':'你操作有界图层修复工具，实际看图后记录审查。当前只生成候选，不改变已经保存的模型。'},
           {'role':'user','content':content}]
 plan={'frozen_snapshot':freeze,'project':str(project),'tools':[{'path':str(ROOT/'tools'/n),'sha256':sha(ROOT/'tools'/n)} for n in
      ['deepseek_face_cleanup_driver.py','repair_native_face_overlap.py','deepseek_bounded_tool_loop.py']]}
 save(session/'state.json',state);run(session,plan,messages,TOOLS,execute,lambda:done[0],max_rounds=7)


if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);p.add_argument('--resume-review',action='store_true');p.add_argument('--revision',type=int,default=1);a=p.parse_args();main(a.project.resolve(),a.resume_review,a.revision)
