"""One final bounded mouth repair selected and reviewed by direct DeepSeek tools."""
from pathlib import Path
import argparse,shutil,time
from deepseek_workflow_driver import ROOT,STRING,function,image_part,read,save,sha
from deepseek_bounded_tool_loop import run
from frozen_docs import verify_frozen_docs
from prepare_head_neck_depth_candidate import api
from capture_neck_roll_editor import open_model
from align_fresh_mouth_contours import bind
from review_fresh_expression_details import main as audit

TOOLS=[function('align_mouth_contours','Align original native mouth mesh to measured generic lip contours before fading. Native mouth pixels and all other model sources remain unchanged. Save one final visual-repair candidate.',{'fade_end':{'type':'number'},'initial_height_ratio':{'type':'number'},'reason':STRING}),
 function('render_focused_review','Render actual mouth intermediate values,60 continuous crossover frames,15 spiral/gaze/blink states and native Editor captures.',{}),
 function('record_review','Record only what the supplied images show; explicitly separate numerical gaze movement from visual certainty.',{'decision':{'type':'string','enum':['candidate','reject','uncertain']},'mouth':STRING,'gaze':STRING,'visible_problems':{'type':'array','items':STRING},'limits':STRING})]

class Stage:
    def __init__(self,project):
        self.freeze=verify_frozen_docs();self.project=project;self.session=project/'rigging/config/ds_fresh_mouth_alignment_v10';self.session.mkdir(exist_ok=False)
        self.output=project/'rigging/native_expressions_fresh_v10';self.source=project/'rigging/native_expressions_fresh_v9/FreshExpressions.cmo3';self.state={'status':'ready','frozen_snapshot':self.freeze};self.done=False
    def execute(self,name,args):
        images=[]
        if name=='align_mouth_contours':
            if self.state['status']!='ready' or self.output.exists():raise ValueError('One candidate only')
            spec={'frozen_snapshot':self.freeze,'source':str(self.source),'source_sha256':sha(self.source),'output':str(self.output),'settings':args,'selection_author':'DeepSeek actual tool call','script_sha256':sha(ROOT/'tools/align_fresh_mouth_contours.py')}
            path=self.session/'spec.json';save(path,spec);r=bind(path);self.state.update(status='needs_render',model=r['model'],model_sha256=r['model_sha256']);result={'model':r['model'],'sha256':r['model_sha256'],'status':'saved; actual visual review pending'}
        elif name=='render_focused_review':
            if self.state['status']!='needs_render':raise ValueError('Need saved candidate')
            out,summary=audit(self.output,port=48930,crossover_motion=True)
            images=[{'label':n,'path':str(out/(n+'.png'))} for n in ['mouth_detail','gaze_detail','crossover_detail']]
            open_model(Path(self.state['model']));caps=[]
            for i,v in enumerate([{'ParamMouthOpenY':.12},{'ParamMouthOpenY':.2,'ParamAngleX':30,'ParamAngleY':-30},{'ParamMouthOpenY':0,'ParamEyeSpiral':1,'ParamEyeBallX':1,'ParamEyeBallY':1}]):
                actual=api({'op':'extension','action':'parameters','values':v,'reset':True});time.sleep(.35);cap=api({'op':'extension','action':'capture','name':'fresh_mouth_aligned_'+str(time.time_ns())})
                for row in cap['captures']:
                    dest=self.session/('editor_'+str(i)+'.png');shutil.copy2(row['path'],dest);images.append({'label':'Native Editor '+str(v),'path':str(dest)})
                caps.append({'parameters':actual,'capture':cap})
            save(self.session/'editor_captures.json',caps)
            gaze=next(r for r in summary['gaze'] if r['state']=='gaze_100_0_0');result={'states':summary['states'],'nonfinite':summary['nonfinite'],'flipped_triangles':summary['flipped_triangles'],'native_sources_unchanged':summary['native_sources_unchanged'],'actual_gaze_example':gaze['sides'],'meaning':'Spiral moves about2.8px in X and1.7px in Y in source canvas; tiny difference from original iris means matched movement, NOT zero movement.13 continuous contact frames are selected from60.'};self.state['status']='needs_review'
        elif name=='record_review':
            if self.state['status']!='needs_review':raise ValueError('Need actual evidence')
            result=dict(args,model=self.state['model'],model_sha256=self.state['model_sha256'],reviewer='DeepSeek actual direct image input',user_acceptance=False,codex_secondary_review='pending');save(self.session/'ds_review.json',result);self.state['status']='awaiting_codex_secondary_review';self.done=True
        else:raise ValueError('Unknown tool')
        save(self.session/'state.json',self.state);return result,images

def main(project):
    stage=Stage(project);status=api({'op':'status'});old=Path(status['current']['file']);oldvalues=api({'op':'extension','action':'parameters','values':{},'reset':False})['values'];frame=next(w for w in status['windows'] if w['title'].startswith('Live2D Cubism Editor'))
    prompt='v9嘴部细审确认.10/.12/.15有旧灰嘴轮廓与新红嘴错位。本次是第二次、最后一次视觉返修，不能反复重生素材。工具只改六个嘴对象：先让原生灰嘴网格按实际alpha轮廓对齐到新嘴，再渐变交接颜色；闭合0位置/原图像素保持。请选择fade_end=.12.. .25、initial_height_ratio=.8..1.2（首次新嘴高度相对原生灰嘴高度，防止又变细线），解释选择，调用实际绑定然后render_focused_review再审图。不要提前宣称通过。区分灰色旧轮廓真实残留与图像固有软边。圈圈眼前报把两种眼球位移差约0误解为没动，正确实际位移约(-2.8,+1.7)画布像素；本次仍给四角眼球图，目测不确定应说不确定，不能否定实际位移。头发物理和手势是后续阶段，无需用户手动操作。'
    messages=[{'role':'system','content':'通过实际有界工具选择和审核，独立看图，不冒称用户验收。最终评价简短、具体。'},{'role':'user','content':[{'type':'text','text':prompt},image_part(stage.source.parent/'focused_details/mouth_detail.png')]}]
    plan={'frozen_snapshot':stage.freeze,'tools':[{'path':str(ROOT/'tools'/n),'sha256':sha(ROOT/'tools'/n)} for n in ['deepseek_fresh_mouth_alignment_driver.py','align_fresh_mouth_contours.py','review_fresh_expression_details.py']]}
    try:
        api({'op':'extension','action':'frame_size','width':1600,'height':1000});run(stage.session,plan,messages,TOOLS,stage.execute,lambda:stage.done,max_rounds=7)
    finally:
        open_model(old);api({'op':'extension','action':'parameters','values':oldvalues,'reset':True});api({'op':'extension','action':'frame_size','width':frame['width'],'height':frame['height']});save(stage.session/'restored_editor.json',{'file':str(old),'values':oldvalues,'ui_input_used':False})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',required=True,type=Path);a=p.parse_args();main(a.project.resolve())
