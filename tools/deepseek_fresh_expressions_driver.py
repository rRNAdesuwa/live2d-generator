"""DeepSeek selection, native binding and actual visual review of fresh expressions."""
from pathlib import Path
import argparse,json,shutil,time
from bind_fresh_native_expressions import measure,prepare,bind
from audit_fresh_native_expressions import main as audit
from capture_neck_roll_editor import open_model
from deepseek_bounded_tool_loop import run
from deepseek_workflow_driver import ROOT,STRING,function,image_part,read,save,sha
from frozen_docs import verify_frozen_docs
from prepare_head_neck_depth_candidate import api

TOOLS=[function('read_expression_measurements','Read actual current native iris dark components, mouth alpha, category parents, and indexed asset availability. Geometry measurements never cut artwork.',{}),
 function('bind_indexed_expressions','Choose indexed mouth type and bounded expression strengths; import actual library pixels natively and bind one new candidate.',
  {'mouth_kind':{'type':'string','enum':['normal','canine','shark','vampire']},**{k:{'type':'number'} for k in ['mouth_width_ratio','mouth_height_width_ratio','pupil_min_scale','spiral_radius_fraction','cheek_opacity']},'reason':STRING}),
 function('render_expression_review','Render actual closed/open mouth transitions, pupil shrink, spiral/blink/gaze combinations, native Editor captures and 90 continuous frames. Also play packaged expression files.',{}),
 function('record_expression_review','Give actual visual opinion with separate observations for mouth style/closure, pupil shrink, spiral/normal replacement and preserved neck/hair.',
  {'decision':{'type':'string','enum':['candidate','reject','uncertain']},'mouth_transition':STRING,'pupil_shrink':STRING,'spiral_blink_gaze':STRING,'cheek_and_style':STRING,'neck_hair_preservation':STRING,
   'visible_problems':{'type':'array','items':STRING},'next_action':STRING})]


class Stage:
    def __init__(self,project,resume_review=False,repair_mouth=False):
        self.project=project;self.freeze=verify_frozen_docs();self.done=False;self.resume_review=resume_review;self.repair_mouth=repair_mouth
        self.session=project/('rigging/config/ds_fresh_mouth_repair_v9' if repair_mouth else 'rigging/config/ds_fresh_expressions_v8')
        self.output=project/('rigging/native_expressions_fresh_v9' if repair_mouth else 'rigging/native_expressions_fresh_v8')
        if resume_review:
            self.state=read(self.session/'state.json');b=read(self.output/'binding.json')
            if self.state['frozen_snapshot']!=self.freeze or sha(b['model'])!=b['model_sha256']:raise ValueError('Completed candidate changed')
            self.state.update(status='needs_actual_render',model=b['model'],model_sha256=b['model_sha256'])
        else:
            self.session.mkdir(exist_ok=False);self.state={'frozen_snapshot':self.freeze,'status':'ready','user_acceptance':False}
        self.persist()
    def persist(self):save(self.session/'state.json',self.state)
    def execute(self,name,args):
        images=[]
        if name=='read_expression_measurements':
            result=measure(self.project);self.state['measurement']=result;images=[{'label':'Native iris-only measurement overlay. Red center/green ring are diagnostic, never model pixels.','path':str(self.project/'rigging/expression_measurement_v1/pupil_measurement.png')}]
        elif name=='bind_indexed_expressions':
            if self.resume_review or self.output.exists():raise ValueError('An existing candidate/import is preserved; binding cannot be resubmitted')
            if 'measurement' not in self.state:raise ValueError('Read actual current measurements first')
            plan={'schema':'ds-fresh-expression-binding/1','frozen_snapshot':self.freeze,'measurement':self.state['measurement'],'settings':args,'output':str(self.output),
                'selection_author':'DeepSeek actual tool call','implementation_sha256':sha(ROOT/'tools/bind_fresh_native_expressions.py'),'user_acceptance':False}
            spec=self.session/'expression_spec.json';save(spec,plan);prepare(spec);receipt=bind(spec)
            self.state.update(status='needs_actual_render',model=receipt['model'],model_sha256=receipt['model_sha256']);result={'model':receipt['model'],'model_sha256':receipt['model_sha256'],'status':'actual native import, saved binding and export; no visual approval yet'}
        elif name=='repair_mouth_transition':
            if not self.repair_mouth or self.output.exists():raise ValueError('Existing outputs are immutable; repair invocation unavailable')
            from repair_fresh_mouth_transition import repair
            source=self.project/'rigging/native_expressions_fresh_v8/FreshExpressions.cmo3'
            cfg={'frozen_snapshot':self.freeze,'source':str(source),'source_sha256':sha(source),'output':str(self.output),'settings':args,'author':'DeepSeek actual tool call','implementation_sha256':sha(ROOT/'tools/repair_fresh_mouth_transition.py')}
            spec=self.session/'mouth_repair_spec.json';save(spec,cfg);receipt=repair(spec);self.state.update(status='needs_actual_render',model=receipt['model'],model_sha256=receipt['model_sha256']);result={'model':receipt['model'],'model_sha256':receipt['model_sha256'],'only_mouth_keyforms_changed':True,'visual_review':'pending'}
        elif name=='render_expression_review':
            if self.state['status']!='needs_actual_render':raise ValueError('One native candidate must exist')
            out,result=audit(self.output,output_name='expression_audit_r02' if self.resume_review else 'expression_audit');self.state['audit']=str(out)
            for n in ['mouth_contact','pupil_contact','spiral_contact','cheek_contact','combined_contact','continuous_contact','mouth_1_10000','pupil_100','spiral_1_100_30']:
                images.append({'label':'Actual Core '+n+(' —12 selected frames from90; not the whole video' if n=='continuous_contact' else ''),'path':str(out/(n+'.png'))})
            open_model(Path(self.state['model']));caps=[]
            for i,values in enumerate([{'ParamMouthOpenY':1,'ParamPupilSmall':1},{'ParamEyeSpiral':1,'ParamEyeLOpen':1/3,'ParamEyeROpen':1/3,'ParamAngleX':30},{'ParamMouthOpenY':0,'ParamEyeSpiral':1,'ParamEyeLOpen':0,'ParamEyeROpen':0}]):
                actual=api({'op':'extension','action':'parameters','values':values,'reset':True});time.sleep(.35);cap=api({'op':'extension','action':'capture','name':'fresh_expression_'+str(time.time_ns())})
                for row in cap['captures']:
                    dest=self.session/('editor_'+str(i)+'.png');shutil.copy2(row['path'],dest);row.update(local_copy=str(dest),sha256=sha(dest));images.append({'label':'Actual native Editor GL '+str(values),'path':str(dest)})
                caps.append({'actual_parameters':actual,'capture':cap})
            save(self.session/'editor_captures.json',caps);self.state['status']='awaiting_ds_visual_review'
        elif name=='record_expression_review':
            if self.state['status']!='awaiting_ds_visual_review':raise ValueError('Actual image evidence required')
            result={'frozen_snapshot':self.freeze,'model':self.state['model'],'model_sha256':self.state['model_sha256'],**args,'reviewer':'DeepSeek actual direct image input','codex_secondary_review':'pending','user_acceptance':False};save(self.session/'ds_review.json',result);self.state['status']='awaiting_codex_secondary_review';self.done=True
        else:raise ValueError('Unknown operation')
        self.persist();return result,images


def main(project,resume_review=False,repair_mouth=False):
    stage=Stage(project,resume_review,repair_mouth);status=api({'op':'status'});previous=Path(status['current']['file']);values=api({'op':'extension','action':'parameters','values':{},'reset':False})['values'];frame=next(w for w in status['windows'] if w['title'].startswith('Live2D Cubism Editor'))
    prompt=('继续你选择并生成的粉发白裙角色v7，不改已通过的头身/眼睑/眉毛/呼吸关键形。先读嘴和瞳孔实测，然后选择现有库嘴型normal/canine/shark/vampire（按角色自然外观选，不凭空加尖牙）。'
      '嘴张开最宽为原嘴宽比例 mouth_width_ratio=1..1.5，高宽比例 mouth_height_width_ratio=.3.. .6；pupil_min_scale=.25.. .55；spiral_radius_fraction=.7..1；cheek_opacity=.2.. .65。'
      '工具用当前Native嘴父级和眼球父级定位，瞳孔只局部收缩，圈圈眼使用库像素且跟随视线/眼睑遮罩。闭嘴显示角色自身嘴线，整组通用嘴缩至原生脸下，不能仅靠透明消失冒称皮肤遮挡。'
      '必须实际render_expression_review。检查原嘴到张嘴是否跳跃/重影/两张嘴、舌牙有没有越界和闭合残牙，通用嘴的画风是否突兀，瞳孔是否可见地缩小且虹膜外圈/高光不被拉扯，圈圈眼是否完整替换原虹膜并在闭眼时彻底隐藏，腮红自然度，头颈/头发是否保持连接。'
      '脸部放大图是原始纹理的实际渲染，源图固有软边与新变形模糊要区分。30/10是参数端点，不是实际头身体转角。12个连续选帧不是完整90帧视频。坐标、透明度、文件存在都不是视觉通过。'
      '眉毛被原有刘海遮挡不是本次拆图理由。若发现问题具体报告，保留候选不无故重跑。此阶段尚不含头发物理和手臂姿态。')
    if resume_review:prompt+='\n模型已实际保存导出，本次只恢复审核，不准重新生成或绑定。上次审核在浏览器fetch NormalEyes.exp3.json时失败；当前把相同导出文件的原始字节（有SHA记录）直接送入官方表情解析器，继续实际模型渲染。恢复不代表HTTP下载已通过，也不沿用任何失败审核结论。先调用render_expression_review，再看图记录意见。'
    chosen_tools=TOOLS[2:] if resume_review else TOOLS;extra=[]
    if repair_mouth:
        chosen_tools=[function('repair_mouth_transition','Repair only the native/generic mouth handover. Reuse v8 model, preserve all other controls/images, no new import or generation.',{k:{'type':'number'} for k in ['fade_end','crossover_height_ratio','upper_anchor_fraction']}),*TOOLS[2:]]
        prompt+='\n本次是v8嘴切换的定点返修。Codex二审看到Open=.049到.05时，原生灰色嘴轮廓突然变成近乎消失的细横线。旧接触表因float等值筛选只含0/.5/1，遗漏阈值；这次已修复证据筛选。不要把此问题误称位置跳动。只调用repair_mouth_transition：fade_end=.12.. .3（从.05开始原生嘴线与张嘴逐渐交接），crossover_height_ratio=.8..1.2（交接末端高度相对本角色原生嘴高），upper_anchor_fraction=0.. .3（上唇锚点位于原生嘴alpha框顶以下高度比例）。保持完整闭嘴时通用嘴缩在原生脸下且非零透明度，原闭嘴像素不变。其他眼睛/头身/腮红/物理无改动。之后重新审阈值和连续帧，不只看0/.5/1。'
        extra=[image_part(project/'rigging/native_expressions_fresh_v8/mouth_threshold_contact.png')]
    messages=[{'role':'system','content':'你使用实际有界Cubism工具完成工作并审核实际像素，无shell/子代理，不冒称用户验收。'},
        {'role':'user','content':[{'type':'text','text':prompt},image_part(project/'rigging/native_controls_fresh_v7/controls_audit/neutral.png'),*extra]}]
    plan={'frozen_snapshot':stage.freeze,'tools':[{'path':str(ROOT/'tools'/n),'sha256':sha(ROOT/'tools'/n)} for n in ['deepseek_fresh_expressions_driver.py','bind_fresh_native_expressions.py','audit_fresh_native_expressions.py']]}
    try:
        api({'op':'extension','action':'frame_size','width':1600,'height':1000});run(stage.session,plan,messages,chosen_tools,stage.execute,lambda:stage.done,max_rounds=8)
    finally:
        open_model(previous);api({'op':'extension','action':'parameters','values':values,'reset':True});api({'op':'extension','action':'frame_size','width':frame['width'],'height':frame['height']});save(stage.session/'restored_editor.json',{'file':str(previous),'values':values,'ui_input_used':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);p.add_argument('--resume-review',action='store_true');p.add_argument('--repair-mouth',action='store_true');a=p.parse_args();main(a.project.resolve(),a.resume_review,a.repair_mouth)
