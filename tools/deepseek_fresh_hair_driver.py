"""Direct DeepSeek measured hair binding, native physics and actual image review."""
from pathlib import Path
import argparse,shutil,time
from deepseek_workflow_driver import ROOT,STRING,function,image_part,read,save,sha
from deepseek_bounded_tool_loop import run
from frozen_docs import verify_frozen_docs
from prepare_head_neck_depth_candidate import api
from capture_neck_roll_editor import open_model
from bind_fresh_hair_motion import measure,bind
from audit_fresh_hair_motion import calibrate,audit

TOOLS=[function('measure_and_calibrate_hair','Measure this character hair roots from actual source geometry, face/eye positions; run official physics1800time samples to select scales.',{}),
 function('bind_hair_motion','Choose bounded native-canvas tip sway amplitudes. Root weights and calibrated physics are measured separately; face/body source forms are preserved.',{'front_px':{'type':'number'},'side_px':{'type':'number'},'back_px':{'type':'number'},'reason':STRING}),
 function('render_hair_review','Render manual controls/extreme combinations and8seconds of official physics; input stops at3seconds to show settling. Capture native Editor manual endpoints.',{}),
 function('record_hair_review','Give concrete actual image opinion. Distinguish inertial movement and root deformation, and report uncertainty.',{'decision':{'type':'string','enum':['candidate','reject','uncertain']},'hair_roots':STRING,'hair_amplitude':STRING,'neck_face_clothes':STRING,'settling':STRING,'visible_problems':{'type':'array','items':STRING},'limits':STRING})]

class Stage:
    def __init__(self,project):
        self.project=project;self.freeze=verify_frozen_docs();self.session=project/'rigging/config/ds_fresh_hair_v11';self.session.mkdir(exist_ok=False);self.output=project/'rigging/native_hair_fresh_v11';self.state={'status':'ready','frozen_snapshot':self.freeze};self.done=False
    def execute(self,name,args):
        images=[]
        if name=='measure_and_calibrate_hair':
            if self.state['status']!='ready':raise ValueError('Measurements already exist')
            m=measure(self.project);c=calibrate(self.project,m);self.state.update(status='measured',measurement=m,calibration=c);result={'measurement':m,'calibration':c};images=[{'label':'Current hair-only root diagnostic: red lines are fixed root limits, not artwork.','path':str(self.project/'rigging/hair_measurement_v1/root_diagnostic.png')}]
        elif name=='bind_hair_motion':
            if self.state['status']!='measured' or self.output.exists():raise ValueError('One measured candidate only')
            cfg={'frozen_snapshot':self.freeze,'measurement':self.state['measurement'],'calibration':self.state['calibration'],'settings':dict(args,physics_scales=self.state['calibration']['recommended_scales']),'output':str(self.output),'author':'DeepSeek actual tool call','implementation_sha256':sha(ROOT/'tools/bind_fresh_hair_motion.py')};spec=self.session/'hair_spec.json';save(spec,cfg);b=bind(spec);self.state.update(status='needs_render',model=b['model'],model_sha256=b['model_sha256']);result={'model':b['model'],'sha256':b['model_sha256'],'status':'Native hair forms and physics saved/exported; needs actual review'}
        elif name=='render_hair_review':
            if self.state['status']!='needs_render':raise ValueError('Need saved hair candidate')
            out,result=audit(self.output);images=[{'label':'Official Core '+n+(' —14 chronological samples, not the full240frames' if n=='physics_contact' else ''),'path':str(out/(n+'.png'))} for n in ['manual_contact','extreme_contact','physics_contact','neutral','physics_045','physics_095','physics_150']]
            open_model(Path(self.state['model']));caps=[]
            for i,v in enumerate([{'ParamHairFront':1,'ParamHairSide':1,'ParamHairBack':1},{'ParamHairFront':-1,'ParamHairSide':-1,'ParamHairBack':-1,'ParamAngleX':30,'ParamAngleY':-30},{'ParamHairSide':1,'ParamAngleX':-30,'ParamAngleY':30,'ParamBodyAngleZ':10}]):
                actual=api({'op':'extension','action':'parameters','values':v,'reset':True});time.sleep(.35);cap=api({'op':'extension','action':'capture','name':'fresh_hair_'+str(time.time_ns())})
                for row in cap['captures']:
                    dest=self.session/('editor_'+str(i)+'.png');shutil.copy2(row['path'],dest);images.append({'label':'Native Editor manual endpoint '+str(v),'path':str(dest)})
                caps.append({'parameters':actual,'capture':cap})
            save(self.session/'editor_captures.json',caps);self.state['status']='needs_review'
        elif name=='record_hair_review':
            if self.state['status']!='needs_review':raise ValueError('Need actual image evidence')
            result=dict(args,model=self.state['model'],model_sha256=self.state['model_sha256'],reviewer='DeepSeek actual direct image input',codex_secondary_review='pending',user_acceptance=False);save(self.session/'ds_review.json',result);self.state['status']='awaiting_codex_secondary_review';self.done=True
        else:raise ValueError('Unknown tool')
        save(self.session/'state.json',self.state);return result,images

def main(project):
    stage=Stage(project);status=api({'op':'status'});old=Path(status['current']['file']);values=api({'op':'extension','action':'parameters','values':{},'reset':False})['values'];frame=next(w for w in status['windows'] if w['title'].startswith('Live2D Cubism Editor'))
    prompt='继续你生成并绑定的粉发白裙角色。当前v10已有27/30可用控制，最后3个默认发摆尚未绑定。先调用measure_and_calibrate_hair，以本角色眼睛/脸和头发alpha/网格测固定发根范围，官方物理实际计算1800采样后确定输出倍率，不可复制旧紫发角色坐标。然后选刘海front_px=2..5、侧发side_px=6..12、后发back_px=10..20，都是1280画布像素的附加摆幅，整头原有转动保持。用户曾指出头发不跟头、幅度太小且不许把脸一起摇：本工具只给前后发ArtMesh写3组摆动，固定发根，脸/颈/衣服不随附加物理变形。不要把衣服变化作为重生理由。随后render_hair_review真实检查，输入3秒停止，后5秒应回摆收敛。评价动作是否可见、发根是否脱离、脸身是否误动，根部零位移仅是几何证据，仍要看图。14连续抽样不是完整240帧视频。30/10是API参数而非真实旋转角度。对已通过嘴眼只观察组合不修改。阶段不含手势，后续会继续，不要求用户手动操作。'
    messages=[{'role':'system','content':'使用实际有界工具选参数和审图，不以文件存在代替画面，不冒称用户验收。'},{'role':'user','content':[{'type':'text','text':prompt},image_part(project/'rigging/native_controls_fresh_v7/controls_audit/neutral.png')]}]
    plan={'frozen_snapshot':stage.freeze,'tools':[{'path':str(ROOT/'tools'/n),'sha256':sha(ROOT/'tools'/n)} for n in ['deepseek_fresh_hair_driver.py','bind_fresh_hair_motion.py','audit_fresh_hair_motion.py']]}
    try:
        api({'op':'extension','action':'frame_size','width':1600,'height':1000});run(stage.session,plan,messages,TOOLS,stage.execute,lambda:stage.done,max_rounds=8)
    finally:
        open_model(old);api({'op':'extension','action':'parameters','values':values,'reset':True});api({'op':'extension','action':'frame_size','width':frame['width'],'height':frame['height']});save(stage.session/'restored_editor.json',{'file':str(old),'values':values,'ui_input_used':False})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',required=True,type=Path);a=p.parse_args();main(a.project.resolve())
