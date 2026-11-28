"""Bounded DS continuation after the proven native import root-parent failure."""
from pathlib import Path
import argparse
import shutil
import time
from deepseek_workflow_driver import ROOT,STRING,function,read,save,sha
from deepseek_bounded_tool_loop import run
from frozen_docs import verify_frozen_docs
from restore_fresh_pose_import_parent import restore
from audit_fresh_pose_arms import audit
from prepare_head_neck_depth_candidate import api
from capture_neck_roll_editor import open_model

TOOLS=[function('restore_original_root_parent','Restore only the actual old model root relationship changed during native import, save a separate model and verify all other source forms/images.',{}),
       function('render_and_capture','Run actual Core playback/preservation checks and actual native Editor captures on the restored candidate.',{}),
       function('record_pose_review','Record actual visual findings, not assumptions from numeric checks.',
         {'decision':{'type':'string','enum':['candidate','reject','uncertain']},'shoulder_attachment':STRING,'pose_readability':STRING,
          'motion_naturalness':STRING,'head_neck_hair_clothing':STRING,'visible_problems':{'type':'array','items':STRING},'limitations':STRING})]


def main(project):
    freeze=verify_frozen_docs();session=project/'rigging/config/ds_fresh_pose_recovery_v12';session.mkdir(exist_ok=False)
    original=project/'rigging/native_pose_arms_fresh_v12';prior=project/'rigging/config/ds_fresh_pose_binding_v12/state.json'
    if read(prior)['status']!='needs_render':raise ValueError('Unexpected preceding controller state')
    state={'status':'ready','prior_state':str(prior),'prior_state_sha256':sha(prior),'frozen_snapshot':freeze,'user_acceptance':False}
    save(session/'state.json',state)
    def execute(name,args):
        if verify_frozen_docs()!=freeze:raise ValueError('Frozen instructions changed')
        images=[]
        if name=='restore_original_root_parent':
            if state['status']!='ready':raise ValueError('Do not repeat model repair')
            state['status']='restoring';save(session/'state.json',state)
            result=restore(original);state.update(status='needs_render',**result)
        elif name=='render_and_capture':
            if state['status']!='needs_render':raise ValueError('Actual restored model required')
            state['status']='rendering';save(session/'state.json',state)
            out,result=audit(Path(state['folder']),port=48938)
            images=[{'label':'Actual Core '+n,'path':str(out/(n+'.png'))} for n in ['poses_contact','combined_contact','sway_contact','expressions_contact','motion_samples_contact']]
            images += [{'label':'Actual full-resolution pose '+str(i),'path':str(out/f'pose_{i*13:03d}_upper.png')} for i in range(4)]
            open_model(Path(state['model']));caps=[]
            for i,v in enumerate([{'ParamArmPose':0},{'ParamArmPose':1,'ParamArmR':1},{'ParamArmPose':2,'ParamArmR':-1},
                                {'ParamArmPose':3,'ParamArmL':1,'ParamArmR':-1,'ParamAngleX':30,'ParamAngleY':-30,'ParamBodyAngleZ':10,'ParamBreath':1}]):
                actual=api({'op':'extension','action':'parameters','values':v,'reset':True});time.sleep(.35)
                cap=api({'op':'extension','action':'capture','name':'fresh_pose_recovered_'+str(time.time_ns())})
                for row in cap['captures']:
                    dest=session/f'editor_{i}.png';shutil.copy2(row['path'],dest);images.append({'label':'Actual native Editor '+str(v),'path':str(dest)})
                caps.append({'parameters':actual,'capture':cap})
            save(session/'editor_captures.json',caps);state['status']='needs_review'
        elif name=='record_pose_review':
            if state['status']!='needs_review':raise ValueError('Actual images required')
            result=dict(args,model=state['model'],model_sha256=state['model_sha256'],reviewer='DeepSeek actual direct image input',user_acceptance=False,codex_secondary_review='pending')
            save(session/'ds_review.json',result);state['status']='awaiting_codex_secondary_review'
        else:raise ValueError('Unknown bounded operation')
        save(session/'state.json',state);return result,images
    status=api({'op':'status'});old=Path(status['current']['file']);values=api({'op':'extension','action':'parameters','values':{},'reset':False})['values']
    frame=next(w for w in status['windows'] if w['title'].startswith('Live2D Cubism Editor'))
    prompt=('你已实际导入并绑定三套新角色原生袖臂，33条参数。上一回合Core已实际渲染52状态与三段动作，'
      '但严格源保留检查发现原本在ROOT的ExpressionsImport_Rotation被原生导入放到新的FreshPoseArmsImport_Warp下，所以没有把图片送给你。'
      '不能把此前工具异常误报为未发生渲染，也不能说此前看过画面。原始失败候选与实际截图全部保留。'
      '现只恢复这一条已实读确认的原始父级关系，不改素材、参数、关键形、其他父级或肩摆2度，不重新生成。'
      '依次调用restore_original_root_parent、render_and_capture、record_pose_review。'
      '画面到达后检查肩端接缝、手腕指形、袖口与衣身，四个离散姿态是否清楚，有无双臂、头发脸部连动回归。'
      '15张时间顺序采样不等于观看每帧；0额外位移不等于人物完全不动。单手固定肘形、附加小幅整体摆动，不是独立肘关节。'
      'ParamArmPose只支持整数/零淡入淡出切换，不能声称原生Editor任意小数无重影。隐藏枕骨未测，不能宣称解剖自然度通过。'
      '不删除失败目录，不重复动作，质量只能候选/拒绝/不确定，不代表用户验收。')
    messages=[{'role':'system','content':'使用有界工具修复真实技术失败并审核真实像素，不用DSH、子代理或鼠标键盘。'},
              {'role':'user','content':prompt}]
    plan={'frozen_snapshot':freeze,'prior_state':str(prior),'prior_state_sha256':sha(prior),'tools':[{'path':str(ROOT/'tools'/n),'sha256':sha(ROOT/'tools'/n)} for n in ['deepseek_fresh_pose_recovery_driver.py','restore_fresh_pose_import_parent.py','audit_fresh_pose_arms.py','deepseek_bounded_tool_loop.py']]}
    try:
        api({'op':'extension','action':'frame_size','width':1600,'height':1000})
        run(session,plan,messages,TOOLS,execute,lambda:state['status']=='awaiting_codex_secondary_review',max_rounds=6)
    finally:
        open_model(old);api({'op':'extension','action':'parameters','values':values,'reset':True});api({'op':'extension','action':'frame_size','width':frame['width'],'height':frame['height']})
        save(session/'restored_editor.json',{'file':str(old),'values':values,'ui_input_used':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',required=True,type=Path)
    main(p.parse_args().project.resolve())
