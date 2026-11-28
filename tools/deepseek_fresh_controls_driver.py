"""DeepSeek authors bounded controls on its freshly generated character and reviews pixels."""
from pathlib import Path
import argparse,json,shutil,time
from bind_fresh_native_controls import measure,bind
from audit_fresh_native_controls import main as audit
from capture_neck_roll_editor import open_model
from deepseek_bounded_tool_loop import run
from deepseek_workflow_driver import ROOT,STRING,function,image_part,read,save,sha
from frozen_docs import verify_frozen_docs
from prepare_head_neck_depth_candidate import api

SETTINGS={k:{'type':'number'} for k in ['head_roll_deg','body_roll_deg','head_roll_follow_deg','breath_lift_px','cloth_sway_px','gaze_width_fraction','gaze_height_fraction','brow_width_fraction','brow_angle_deg']}
TOOLS=[function('read_measured_controls','Read this character actual eye alpha, brow geometry and saved shared-joint coordinates. No old-character landmarks.',{}),
 function('bind_fresh_controls','Create one new candidate with blink/smile, clipped gaze, eight brow controls, shared-joint head roll, foot-locked body sway, breath and clothing motion. No artwork changes.',{**SETTINGS,'reason':STRING}),
 function('render_controls','Render actual keys, intermediates, maximal combinations and 126 packaged idle playback frames. Capture real native Editor and return review sheets plus full-resolution frames.',{}),
 function('record_control_review','Record visual findings from image pixels. Coordinate success does not prove visible quality. Only supplied image samples have been visually seen.',
  {'decision':{'type':'string','enum':['candidate','reject','uncertain']},'eyelids_and_gaze':STRING,'brows':STRING,'neck_collar_hair':STRING,'body_breath_clothes':STRING,
   'intermediate_quality':STRING,'visible_problems':{'type':'array','items':STRING},'next_action':STRING})]


class Stage:
    def __init__(self,project,revision=5):
        self.project=project;self.freeze=verify_frozen_docs();self.done=False;self.revision=revision
        self.session=project/('rigging/config/ds_fresh_controls'+('' if revision==5 else '_v'+str(revision)));self.session.mkdir(exist_ok=False)
        self.output=project/('rigging/native_controls_fresh_v'+str(revision));self.state={'frozen_snapshot':self.freeze,'status':'ready','user_acceptance':False};self.persist()

    def persist(self):save(self.session/'state.json',self.state)

    def execute(self,name,args):
        images=[]
        if name=='read_measured_controls':
            result=measure(self.project);self.state['measurement']=result
            images=[{'label':'Current native eye components; pixels unchanged','path':str(self.project/'rigging/controls_measurement_v1/native_eye_components.png')}]
        elif name=='bind_fresh_controls':
            if 'measurement' not in self.state:raise ValueError('Read actual current measurements first')
            if self.revision==7:
                if read(self.project/'rigging/config/ds_fresh_controls_v6/codex_secondary_review.json')['pass_for_model']:raise ValueError('A recorded rejection is required for this repair')
                args={**read(self.project/'rigging/native_controls_fresh_v6/binding.json')['settings'],**args}
            cfg={'schema':'ds-fresh-controls/1','frozen_snapshot':self.freeze,'measurement':self.state['measurement'],'settings':args,'output':str(self.output),
                'author':'DeepSeek actual tool call','implementation_sha256':sha(ROOT/'tools/bind_fresh_native_controls.py'),'user_acceptance':False}
            spec=self.session/'controls_spec.json';save(spec,cfg);receipt=bind(spec)
            self.state.update(status='needs_actual_review',model=receipt['model'],model_sha256=receipt['model_sha256'])
            result={'model':receipt['model'],'model_sha256':receipt['model_sha256'],'status':'actual native saved and exported; visual quality not yet assessed'}
        elif name=='render_controls':
            if self.state['status']!='needs_actual_review':raise ValueError('One actual model required')
            out,result=audit(self.output)
            for n in ['eyes_contact','gaze_contact','brows_contact','roll_contact','breath_contact','combined_contact','idle_contact','eye_0_0','eye_1_0','combined_2_2']:
                images.append({'label':'Actual official Core '+n+(' (12 selected frames of 126; not the whole video)' if n=='idle_contact' else ''),'path':str(out/(n+'.png'))})
            open_model(Path(self.state['model']));caps=[]
            for i,values in enumerate([{'ParamEyeLOpen':0,'ParamEyeROpen':0},
                {'ParamAngleX':30,'ParamAngleY':-30,'ParamAngleZ':30,'ParamBodyAngleZ':10,'ParamBreath':1,'ParamClothSway':1}]):
                api({'op':'extension','action':'parameters','values':values,'reset':True});cap=api({'op':'extension','action':'capture','name':'fresh_controls_'+str(time.time_ns())})
                for row in cap['captures']:
                    dest=self.session/('editor_'+str(i)+'.png');shutil.copy2(row['path'],dest);row.update(local_copy=str(dest),sha256=sha(dest))
                    images.append({'label':'Actual native Editor GL '+str(values),'path':str(dest)})
                caps.append({'values':values,'capture':cap})
            save(self.session/'editor_captures.json',caps);self.state['status']='needs_ds_visual_decision'
        elif name=='record_control_review':
            if self.state['status']!='needs_ds_visual_decision':raise ValueError('Actual rendered image evidence required')
            result={'frozen_snapshot':self.freeze,'model':self.state['model'],'model_sha256':self.state['model_sha256'],**args,
                'reviewer':'DeepSeek direct image input','anatomical_occiput_recovered':False,'codex_secondary_review':'pending','user_acceptance':False}
            save(self.session/'ds_review.json',result);self.state['status']='needs_codex_secondary_review';self.done=True
        else:raise ValueError('Unknown bounded operation')
        self.persist();return result,images


def main(project,revision=5):
    stage=Stage(project,revision);status=api({'op':'status'});previous=Path(status['current']['file'])
    values=api({'op':'extension','action':'parameters','values':{},'reset':False})['values']
    frame=next(w for w in status['windows'] if w['title'].startswith('Live2D Cubism Editor'))
    prompt=('继续你选图生成的粉发白裙角色。现在用当前素材给眨眼/笑眼、眼球视线、八个眉参数、头身体侧倾、呼吸服装轻摆绑定真实关键形。'
      '先读测量。整头当前接点是2D重叠代理，不是已测出的枕骨。保留已通过的XY头身联动和清理后脸底，不重新生成图。'
      '选择 head_roll_deg=6..12，body_roll_deg=1..2.5，head_roll_follow_deg=0..0.5，身体两者总和不超过3度。'
      'breath_lift_px=1..3，cloth_sway_px=0.5..2。gaze_width_fraction=0.06..0.14，gaze_height_fraction=0.04..0.12。'
      'brow_width_fraction=0.04..0.12，brow_angle_deg=4..10。坐标/幅度来自当前角色，不用紫发角色坐标。'
      '绑定后必须实际render_controls，看眼白/虹膜是否按眼缝遮住，闭眼有无残留，嘴鼻不随眼球动，眉弯是否自然，'
      '头颈/领口是否扭曲分离，发根是否空腔，服装/脚是否稳定，中间姿态有没有尖刺或模糊。'
      '自动待机8.4秒是官方CubismMotion实际播放；只给你的12个选帧可作视觉依据，不声称完整看过126帧视频。'
      '数值是测量不是验收。具体可见问题照实报告；保留失败候选，不循环重跑。此次仍不含嘴、圈圈眼、瞳孔缩小、发梢物理和手臂姿态。'
      '上一次技术失败已定位：父级拟合残差为2.1到2.8e-6，小于0.001画布像素，UV正常。已在本阶段明确把父级舍入容差设为5e-6，默认工具容差不变。不需要改脸、UV或重生成图。')
    source=project/'rigging/native_autoface_fresh_v4'
    selected_tools=TOOLS
    extra=[]
    if revision==7:
        selected_tools=[TOOLS[0],function('bind_fresh_controls','Repair only the smile aperture profile in a new candidate. Other accepted control settings are fixed to v6. No new artwork.',
            {k:{'type':'number'} for k in ['smile_lower_lift_fraction','smile_lower_curve_fraction','smile_aperture_fraction']}),*TOOLS[2:]]
        prompt+='\n本次二审拒绝v6的睁眼笑眼：下眼睑上移过多形成硬直切边，同时上眼睑反而抬高，呈现惊讶而非柔和笑眼。修复只改笑眼几何，其他幅度自动保留v6。选择smile_lower_lift_fraction=0.12..0.25，smile_lower_curve_fraction=0.05..0.15，smile_aperture_fraction=0.4..0.65。使用两睑共同收拢和柔和弧线，保留虹膜尺寸。此前把Editor参数AngleZ30/BodyZ10当成越界是错误：它们正是有效端点，对应当前8度头倾和2.1度身体总倾，必须评估，不得豁免。眉毛被原有刘海遮挡本身无需拆图。'
        extra=[image_part(project/'rigging/native_controls_fresh_v6/controls_audit/eye_1_100.png'),image_part(project/'rigging/config/ds_fresh_controls_v6/editor_1.png')]
    messages=[{'role':'system','content':'你实际调用有界模型绑定与审图工具，无shell，无子代理。不得把结构成功或数值成功当作美术验收。'},
        {'role':'user','content':[{'type':'text','text':prompt},image_part(source/'dynamic_audit/grid_30_30.png'),*extra]}]
    plan={'frozen_snapshot':stage.freeze,'source_model_sha256':read(source/'materials_motion.json')['model_sha256'],
        'tools':[{'path':str(ROOT/'tools'/n),'sha256':sha(ROOT/'tools'/n)} for n in ['deepseek_fresh_controls_driver.py','bind_fresh_native_controls.py','audit_fresh_native_controls.py']]}
    try:
        api({'op':'extension','action':'frame_size','width':1600,'height':1000})
        run(stage.session,plan,messages,selected_tools,stage.execute,lambda:stage.done,max_rounds=8)
    finally:
        open_model(previous);api({'op':'extension','action':'parameters','values':values,'reset':True})
        api({'op':'extension','action':'frame_size','width':frame['width'],'height':frame['height']})
        save(stage.session/'restored_editor.json',{'file':str(previous),'values':values,'ui_input_used':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);p.add_argument('--revision',type=int,choices=[5,6,7],default=5);a=p.parse_args();main(a.project.resolve(),a.revision)
