"""Direct DeepSeek imports, binds and reviews the approved native gesture assets."""
from pathlib import Path
import argparse
import json
import shutil
import time
from deepseek_workflow_driver import ROOT,STRING,function,image_part,read,save,sha
from deepseek_bounded_tool_loop import run
from frozen_docs import verify_frozen_docs
from measure_fresh_pose_arms import measure
from prepare_fresh_pose_arm_import import prepare
from bind_fresh_pose_arms import bind
from audit_fresh_pose_arms import audit
from prepare_head_neck_depth_candidate import api
from capture_neck_roll_editor import open_model


TOOLS=[function('read_measured_arm_frames','Read this source model actual sleeve/torso overlap anchors, parent frames and source approvals.',{}),
       function('import_and_bind_pose_arms','Register approved native pose arms by actual current torso ink features, verify PSD pixels, import through Cubism and bind three controls.',
                {'arm_sway_deg':{'type':'number'},'reason':STRING}),
       function('render_pose_review','Render actual Core pose branches, intermediate arm swings, combined head/body/breath, gesture motion and zero-fade expression files; capture actual native Editor.',{}),
       function('record_pose_review','Review actual pixels and movement samples; identify shoulder seams, hair/face/body regressions, branch doubling and uncertainty.',
                {'decision':{'type':'string','enum':['candidate','reject','uncertain']},'shoulder_attachment':STRING,
                 'pose_readability':STRING,'motion_naturalness':STRING,'head_neck_hair_clothing':STRING,
                 'visible_problems':{'type':'array','items':STRING},'limitations':STRING})]


class Stage:
    def __init__(self,project,assets_path):
        self.project=project;self.freeze=verify_frozen_docs();self.assets_path=assets_path;self.assets=read(assets_path)
        if self.assets['frozen_snapshot']!=self.freeze or not self.assets['all_pose_sources_cleared_for_binding_trial']:
            raise ValueError('All actual pose layer secondary reviews are required')
        self.session=project/'rigging/config/ds_fresh_pose_binding_v12';self.session.mkdir(exist_ok=False)
        self.out=project/'rigging/native_pose_arms_fresh_v12';self.measurement_path=project/'rigging/pose_measurement_v1/measurement.json'
        self.state={'status':'ready','frozen_snapshot':self.freeze,'assets':str(assets_path),'assets_sha256':sha(assets_path)};self.done=False
        save(self.session/'state.json',self.state)

    def execute(self,name,args):
        if verify_frozen_docs()!=self.freeze:raise ValueError('Frozen instructions changed')
        images=[]
        if name=='read_measured_arm_frames':
            if self.state['status']!='ready':raise ValueError('Frames already read')
            m=read(self.measurement_path) if self.measurement_path.exists() else measure(self.project)
            if m['frozen_snapshot']!=self.freeze or sha(m['source_model'])!=m['source_model_sha256']:
                raise ValueError('Actual current model differs from measured source')
            self.state.update(status='measured',measurement_sha256=sha(self.measurement_path))
            result={'measurement':m,'approved_assets':self.assets,'scope':'The circles mark measured source alpha overlap; not anatomical shoulder-joint recovery.'}
            images=[{'label':'Current-character actual sleeve/torso attachment regions; red QA only','path':str(self.measurement_path.with_name('shoulder_attachment_diagnostic.png'))}]
        elif name=='import_and_bind_pose_arms':
            if self.state['status']!='measured' or self.out.exists():raise ValueError('Only one bounded candidate; preserve any existing output')
            if not .5<=args['arm_sway_deg']<=2.5:raise ValueError('Bounded additional planar swing required')
            files=['prepare_fresh_pose_arm_import.py','measure_fresh_pose_arms.py','fresh_arm_correspondence.py','bind_fresh_pose_arms.py',
                   'bind_native_pose_arms.py','cubism_bootstrap.py','cubism_compact_mesh.py']
            spec={'schema':'fresh-arm-pose-import/1','scope':'fresh_native_measured_pose_arms/1','frozen_snapshot':self.freeze,
                  'measurement':str(self.measurement_path),'measurement_sha256':sha(self.measurement_path),'output':str(self.out),
                  'poses':self.assets['poses'],'author':'DeepSeek actual direct tool call','tools':[{'path':str(ROOT/'tools'/n),'sha256':sha(ROOT/'tools'/n)} for n in files],
                  'source_review':str(self.assets_path),'source_review_sha256':sha(self.assets_path),'user_acceptance':False}
            import_path=self.session/'import_spec.json';save(import_path,spec)
            self.state.update(status='importing',import_spec=str(import_path));save(self.session/'state.json',self.state)
            imported=prepare(import_path)
            bind_path=self.session/'binding_spec.json';binding_spec=dict(spec,import_spec_sha256=sha(import_path),arm_sway_deg=args['arm_sway_deg'],selection_reason=args['reason']);save(bind_path,binding_spec)
            self.state.update(status='binding',binding_spec=str(bind_path),imported=imported['imported']);save(self.session/'state.json',self.state)
            result=bind(bind_path);self.state.update(status='needs_render',model=result['model'],model_sha256=result['model_sha256'])
        elif name=='render_pose_review':
            if self.state['status']!='needs_render':raise ValueError('Actual saved candidate required')
            out,result=audit(self.out)
            images=[{'label':'Official Core '+n+(' — 15 chronological samples across three gesture motions' if n=='motion_samples_contact' else ''),'path':str(out/(n+'.png'))} for n in ['poses_contact','combined_contact','sway_contact','expressions_contact','motion_samples_contact']]
            images += [{'label':'Actual full-resolution pose '+str(i),'path':str(out/(f'pose_{i*13:03d}_upper.png'))} for i in range(4)]
            open_model(Path(self.state['model']));caps=[]
            for i,v in enumerate([{'ParamArmPose':0},{'ParamArmPose':1,'ParamArmR':1},{'ParamArmPose':2,'ParamArmR':-1},
                                  {'ParamArmPose':3,'ParamArmL':1,'ParamArmR':-1,'ParamAngleX':30,'ParamAngleY':-30,'ParamBodyAngleZ':10,'ParamBreath':1}]):
                actual=api({'op':'extension','action':'parameters','values':v,'reset':True});time.sleep(.35)
                cap=api({'op':'extension','action':'capture','name':'fresh_pose_'+str(time.time_ns())})
                for row in cap['captures']:
                    dest=self.session/('editor_'+str(i)+'.png');shutil.copy2(row['path'],dest);images.append({'label':'Actual native Editor '+str(v),'path':str(dest)})
                caps.append({'parameters':actual,'capture':cap})
            save(self.session/'editor_captures.json',caps);self.state['status']='needs_review'
        elif name=='record_pose_review':
            if self.state['status']!='needs_review':raise ValueError('Actual model pixels must precede review')
            result=dict(args,model=self.state['model'],model_sha256=self.state['model_sha256'],reviewer='DeepSeek actual direct image input',codex_secondary_review='pending',user_acceptance=False)
            save(self.session/'ds_review.json',result);self.state['status']='awaiting_codex_secondary_review';self.done=True
        else:raise ValueError('Unknown bounded operation')
        save(self.session/'state.json',self.state)
        return result,images


def main(project,assets):
    stage=Stage(project,assets);status=api({'op':'status'});old=Path(status['current']['file']);values=api({'op':'extension','action':'parameters','values':{},'reset':False})['values'];frame=next(w for w in status['windows'] if w['title'].startswith('Live2D Cubism Editor'))
    prompt=('三张手势整图及各24个原生层已由你实际生成并逐层审核，Codex二审通过取材袖臂。现在完成本新角色姿势分支。'
            '先read_measured_arm_frames，坐标来自这个角色当前原生袖臂/衣身，不复制紫发角色的骨架坐标或图层顺序。'
            '然后选附加纸面内肩摆幅度0.5..2.5度（建议2度），现有身体roll总幅2.1度，合成须<=5度。'
            'import_and_bind_pose_arms会原生导入完整原生RGBA、用互不重叠网格分左右、用当前衣身实测纹理锚点做有界相似配准。'
            '0原站姿、1低位摆手、2挥手、3双掌朝上。整条袖臂切换，嘴眼头颈发和身体原有控制保留。'
            '不是用拉长原手臂伪造姿势。肩端重叠处固定、小幅摆动向远端渐增。'
            '完成后render_pose_review查看实际Core52状态、三段官方动作文件播放以及四份零淡入淡出的表情切换，还会捕捉实际Editor。'
            '判断肩缝、袖口、手形、身体衣服是否误动，有无双臂重影。几何0位移不能代替画面。'
            '新的ParamArmPose是离散姿态控制，播放前取整；原生Editor只有窄过渡区，不能宣称任意小数都没有重影。'
            '不宣称独立肘关节、翻掌、出平面大动作，也不把15张顺序采样当作看过每帧。原有隐藏枕骨未被测出，不能宣称解剖自然度通过。'
            '只记录候选/拒绝/不确定，不代表用户验收。')
    messages=[{'role':'system','content':'直接使用有界工具进行实际绑定和视觉审核，不用DSH、子代理、鼠标键盘或shell。'},
              {'role':'user','content':[{'type':'text','text':prompt},image_part(project/'raw/generated/base_open/a02/qwen.png')]}]
    plan={'frozen_snapshot':stage.freeze,'assets':str(assets),'assets_sha256':sha(assets),'tools':[{'path':str(ROOT/'tools'/n),'sha256':sha(ROOT/'tools'/n)} for n in ['deepseek_fresh_pose_binding_driver.py','prepare_fresh_pose_arm_import.py','bind_fresh_pose_arms.py','audit_fresh_pose_arms.py','deepseek_bounded_tool_loop.py']]}
    try:
        api({'op':'extension','action':'frame_size','width':1600,'height':1000})
        run(stage.session,plan,messages,TOOLS,stage.execute,lambda:stage.done,max_rounds=8)
    finally:
        open_model(old);api({'op':'extension','action':'parameters','values':values,'reset':True});api({'op':'extension','action':'frame_size','width':frame['width'],'height':frame['height']})
        save(stage.session/'restored_editor.json',{'file':str(old),'values':values,'ui_input_used':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',required=True,type=Path);p.add_argument('--assets',required=True,type=Path)
    a=p.parse_args();main(a.project.resolve(),a.assets.resolve())
