"""Direct DeepSeek selection, execution and visual review of native head/body motion."""
from pathlib import Path
import argparse
import json
import shutil
import time
from audit_fresh_native_motion import main as audit
from bind_fresh_native_head_body import bind,measure
from capture_neck_roll_editor import open_model
from deepseek_bounded_tool_loop import run
from deepseek_workflow_driver import ROOT,STRING,function,image_part,read,save,sha
from frozen_docs import verify_frozen_docs
from prepare_head_neck_depth_candidate import api

NUMBER={'type':'number'}
SETTINGS={k:NUMBER for k in ['head_yaw_deg','head_pitch_deg','head_depth_width_ratio','body_yaw_deg','body_pitch_deg','follow_yaw_deg','follow_pitch_deg']}
TOOLS=[
    function('read_joint_measurement','Read this character\'s actual Editor world geometry and common-parent fit. Returns 2D proxy, never a measured occiput.',{}),
    function('generate_native_motion','Run native face and 3D generators once, limit combined body angles, fix feet, and align a tracked face/neck material point by translating the whole head. Source artwork is unchanged.',
             {'face_level':{'type':'integer'},**SETTINGS,'reason':STRING}),
    function('render_and_inspect_motion','Render 9 native keys, 16 intermediate positions, 9 body tests, 4 combinations and a 90-frame loop using official Core; also capture actual Editor. Return real images and measurements.',{}),
    function('record_motion_review','Assess real image pixels separately from coordinate success. Be specific about neck twisting, collar, hair roots, head movement and intermediate blur.',
             {'decision':{'type':'string','enum':['candidate','reject','uncertain']},'neck_and_collar':STRING,
              'hair_and_face':STRING,'body_and_clothes':STRING,'intermediate_blur':STRING,
              'visible_problems':{'type':'array','items':STRING},'next_action':STRING}),
]


class Stage:
    def __init__(self,project,complete=False):
        self.project=project;self.freeze=verify_frozen_docs();self.done=False
        self.complete=complete
        self.static=project/('rigging/native_autoface_fresh_complete_v2r1' if complete else 'rigging/native_autoface_fresh_v2')
        self.output=project/('rigging/native_autoface_fresh_complete_v3' if complete else 'rigging/native_autoface_fresh_v3')
        self.session=project/('rigging/config/ds_fresh_complete_motion_v3' if complete else 'rigging/config/ds_native_motion');self.session.mkdir(exist_ok=False)
        self.hierarchy=project/('rigging/config/ds_fresh_complete_hierarchy_v2r1' if complete else 'rigging/config/ds_native_hierarchy')
        approval=read(self.hierarchy/'codex_secondary_review.json')
        if approval['frozen_snapshot']!=self.freeze or not approval['pass_for_motion_trial']:raise ValueError('Need actual static secondary review')
        self.state={'frozen_snapshot':self.freeze,'source':approval['model'],'source_sha256':approval['model_sha256'],'status':'ready','user_acceptance':False}
        self.persist()

    def persist(self):save(self.session/'state.json',self.state)

    def execute(self,name,args):
        images=[]
        if name=='read_joint_measurement':
            result=measure(self.static);self.state['measurement']=result
            save(self.session/'measurement.json',result)
        elif name=='generate_native_motion':
            if 'measurement' not in self.state:raise ValueError('Read measured current coordinates first')
            if self.output.exists():raise ValueError('The initial motion attempt already exists; preserve it and await actual secondary feedback')
            if self.complete:
                original=read(self.project/'rigging/config/ds_native_motion/motion_spec.json')
                if original['frozen_snapshot']!=self.freeze or any(args[k]!=original['settings'][k] for k in ['face_level',*SETTINGS]):
                    raise ValueError('Complete lineage reuses the exact recorded same-character motion recipe')
            plan={'schema':'ds-native-motion-execution/1','frozen_snapshot':self.freeze,'source':self.state['source'],'source_sha256':self.state['source_sha256'],
                'measurement':self.state['measurement'],'settings':args,'output':str(self.output),
                'selection_author':'DeepSeek actual tool call','user_acceptance':False,
                'tools':[{'path':str(ROOT/'tools'/n),'sha256':sha(ROOT/'tools'/n)} for n in
                         ['bind_fresh_native_head_body.py','cubism_native_body_ops.py','cubism_native_autoface_ops.py']]}
            spec=self.session/'motion_spec.json';save(spec,plan)
            receipt=bind(spec);self.state.update(status='native_motion_needs_actual_audit',model=receipt['model'],model_sha256=receipt['model_sha256'])
            result={'model':receipt['model'],'model_sha256':receipt['model_sha256'],'attachment_corrections':receipt['attachment_corrections'],
                    'anatomical_occiput_recovered':False,'next':'Render actual intermediate and continuous motion before judging'}
        elif name=='render_and_inspect_motion':
            if self.state['status']!='native_motion_needs_actual_audit':raise ValueError('Generate one actual motion candidate first')
            out,result=audit(self.output,port=48954 if self.complete else 48908)
            for n in ['nine_keys.png','sixteen_intermediates.png','body_combined.png','grid_30_30.png','grid_0_60.png','grid_60_0.png','grid_15_45.png']:
                images.append({'label':'Actual official Core render '+n,'path':str(out/n)})
            open_model(Path(self.state['model']));caps=[]
            for i,values in enumerate([{}, {'ParamAngleX':-30,'ParamAngleY':30},{'ParamAngleX':15,'ParamAngleY':-15,'ParamBodyAngleX':10}]):
                api({'op':'extension','action':'parameters','values':values,'reset':True})
                cap=api({'op':'extension','action':'capture','name':'ds_fresh_motion_'+str(time.time_ns())})
                for row in cap['captures']:
                    dest=self.session/('editor_'+str(i)+'.png');shutil.copy2(row['path'],dest)
                    row.update(local_copy=str(dest),sha256=sha(dest));images.append({'label':'Actual native Editor GL '+str(values),'path':str(dest)})
                caps.append({'values':values,'capture':cap})
            save(self.session/'editor_captures.json',caps)
            self.state.update(status='awaiting_ds_visual_decision',audit=str(out))
        elif name=='record_motion_review':
            if self.state['status']!='awaiting_ds_visual_decision':raise ValueError('Actual rendered evidence required')
            result={'schema':'ds-native-dynamic-review/1','frozen_snapshot':self.freeze,'model':self.state['model'],'model_sha256':self.state['model_sha256'],
                **args,'reviewer':'DeepSeek direct image input after actual native generation and runtime capture',
                'anatomical_occiput_recovered':False,'codex_secondary_review':'pending','user_acceptance':False}
            save(self.session/'ds_review.json',result);self.state['status']='awaiting_codex_dynamic_review';self.done=True
        else:raise ValueError('Unknown bounded motion operation')
        self.persist();return result,images


def main(project,complete=False):
    stage=Stage(project,complete=complete);status=api({'op':'status'});previous=Path(status['current']['file'])
    values=api({'op':'extension','action':'parameters','reset':False,'values':{}})['values']
    frame=next(w for w in status['windows'] if w['title'].startswith('Live2D Cubism Editor'))
    plan={'frozen_snapshot':stage.freeze,'tools':[{'path':str(ROOT/'tools'/n),'sha256':sha(ROOT/'tools'/n)} for n in
        ['deepseek_native_motion_driver.py','bind_fresh_native_head_body.py','audit_fresh_native_motion.py','deepseek_bounded_tool_loop.py']]}
    text=('继续你刚建立的全身与整头层级。先读真实坐标，再选原生脸部强度1..10和整头左右/上下角度(最多30/20度)。'
          '目标是自然且明显的头部转动，头发必须随整头移动；不要为了容易通过而把运动缩成几乎不动。'
          '身体独立yaw加随头yaw总和<=3度，pitch总和<=2度，均为正数。全身跟随会渐弱到鞋上方锁定区。'
          'head_depth_width_ratio在0..0.5，是脸宽比例的工程先验，绝非真实枕骨深度。'
          '工具会先让原生脸、整头、身体一起生成，再用原生网格实际三角形追踪同一二维接合材质点，'
          '把整头所有层统一平移使之对齐颈部点，不单独拉脸，也不改变PNG。只对9键做初次约束，'
          '必须实际检验16个中间位置和连续环，不能由关键点吻合推断全部平滑。'
          '静态脸底存在未清理的刘海形残影，运动若露出才报告，不无故重跑图。'
          '看实际图像分别评估头颈/衣领是否扭曲，发根是否脱离、产生空腔，脸是否移位，'
          '服装是否异常改变，关键帧间是否模糊。数值失败/成功不是视觉判定的替代。'
          '\n层级审查：'+json.dumps(read(stage.hierarchy/'codex_secondary_review.json'),ensure_ascii=False))
    if complete:
        recipe=project/'rigging/config/ds_native_motion/motion_spec.json'
        text+='\n这是新静态导入起点的完整来源分支，沿用已定同角色运动设置，不新增美术配方：'+json.dumps(read(recipe)['settings'],ensure_ascii=False)
        text+='。请仍实际读取新模型坐标、原生生成和审核；grid文件数字为偏移索引，不是角度，实际参数是索引减30。已有脸底修补素材随后接入，不重新生成。'
        plan.update(recorded_recipe=str(recipe),recorded_recipe_sha256=sha(recipe),new_static_source=stage.state['source'],new_static_source_sha256=stage.state['source_sha256'])
    hierarchy_approval=read(stage.hierarchy/'codex_secondary_review.json')
    cap=read(hierarchy_approval.get('capture_receipt',str(stage.hierarchy/'capture.json')))
    content=[{'type':'text','text':text}]+[image_part(r['local_copy']) for r in cap['captures']]
    messages=[{'role':'system','content':'你实际调用有界Cubism原生API并审图，不调用shell/子代理。不得冒称用户验收。'}, {'role':'user','content':content}]
    try:
        api({'op':'extension','action':'frame_size','width':1600,'height':1000})
        run(stage.session,plan,messages,TOOLS,stage.execute,lambda:stage.done,max_rounds=10)
    finally:
        open_model(previous);api({'op':'extension','action':'parameters','values':values,'reset':True})
        api({'op':'extension','action':'frame_size','width':frame['width'],'height':frame['height']})
        save(stage.session/'restored_editor.json',{'file':str(previous),'values':values,'ui_input_used':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);p.add_argument('--complete-lineage',action='store_true');a=p.parse_args();main(a.project.resolve(),complete=a.complete_lineage)
