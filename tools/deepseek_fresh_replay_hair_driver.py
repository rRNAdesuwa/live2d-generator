"""Actual DS continuation from replayed expressions through native hair physics."""
from pathlib import Path
import argparse, copy, shutil, time
from deepseek_workflow_driver import ROOT, STRING, function, image_part, read, save, sha
from deepseek_bounded_tool_loop import run
from frozen_docs import verify_frozen_docs
from verify_fresh_replay_source import verify
from bind_fresh_hair_motion import bind
from audit_fresh_hair_motion import audit
from prepare_head_neck_depth_candidate import api
from capture_neck_roll_editor import open_model

TOOLS=[function('bind_recorded_hair','Rebuild native hair tip keyforms and import/export actual physics on the new DS expression branch using its recorded same-character recipe.',{}),
       function('render_hair_review','Render manual hair endpoints, head/body combinations and actual eight-second official physics including settling, then capture native Editor.',{}),
       function('record_hair_review','Record an independent visual opinion from actual new images.',
                {'decision':{'type':'string','enum':['candidate','reject','uncertain']},'hair_roots':STRING,'hair_amplitude':STRING,
                 'neck_face_clothes':STRING,'settling':STRING,'visible_problems':{'type':'array','items':STRING},'limitations':STRING})]


def main(project,complete=False):
    freeze=verify_frozen_docs();rig=project/'rigging';branch='complete' if complete else 'replay'
    source=rig/f'native_expressions_fresh_{branch}_v10/FreshExpressions.cmo3'
    review_path=source.parent/'codex_secondary_review.json';review=read(review_path)
    if not review['pass_for_model'] or review['model_sha256']!=sha(source) or review['frozen_snapshot']!=freeze:raise ValueError('Current expression secondary review required')
    if read(rig/f'config/ds_fresh_{branch}_expressions_v10/state.json')['status']!='reviewed_for_hair':raise ValueError('Previous actual DS stage not complete')
    recipe=rig/'config/ds_fresh_hair_v11/hair_spec.json';old=read(recipe)
    proof=verify(Path(old['measurement']['source']),source)
    session=rig/f'config/ds_fresh_{branch}_hair_v11';session.mkdir(exist_ok=False);output=rig/f'native_hair_fresh_{branch}_v11'
    save(session/'source_equivalence.json',proof)
    state={'frozen_snapshot':freeze,'status':'ready','source':str(source),'source_sha256':sha(source),'user_acceptance':False};save(session/'state.json',state)
    plan={'frozen_snapshot':freeze,'source':str(source),'source_sha256':sha(source),'recipe':str(recipe),'recipe_sha256':sha(recipe),
          'current_secondary_review':str(review_path),'current_secondary_review_sha256':sha(review_path),'settings':old['settings'],
          'calibration_reused_from_same_geometry':old['calibration'],'new_calibration_run':False,
          'tools':[{'path':str(ROOT/'tools'/n),'sha256':sha(ROOT/'tools'/n)} for n in ['deepseek_fresh_replay_hair_driver.py','bind_fresh_hair_motion.py','audit_fresh_hair_motion.py','verify_fresh_replay_source.py','deepseek_bounded_tool_loop.py']]}
    save(session/'plan.json',plan)
    def execute(name,args):
        if verify_frozen_docs()!=freeze or sha(source)!=state['source_sha256']:raise ValueError('Source/freeze changed')
        images=[]
        if name=='bind_recorded_hair':
            if state['status']!='ready':raise ValueError('Keep existing output; do not repeat binding')
            state['status']='binding';save(session/'state.json',state)
            cfg=copy.deepcopy(old);cfg['measurement'].update(source=str(source),source_sha256=sha(source))
            cfg.update(output=str(output),author='DeepSeek actual replay tool call',implementation_sha256=sha(ROOT/'tools/bind_fresh_hair_motion.py'),
                       recorded_recipe_replay={'spec':str(recipe),'spec_sha256':sha(recipe)},user_acceptance=False)
            spec=session/'hair_spec.json';save(spec,cfg);b=bind(spec)
            same=verify(rig/'native_hair_fresh_v11/FreshHair.cmo3',Path(b['model']));save(output/'same_character_reference_equivalence.json',same)
            old_meta=read(rig/'native_hair_fresh_v11/sdk/FreshHair.model3.json');new_meta=read(output/'sdk/FreshHair.model3.json')
            old_ph=rig/'native_hair_fresh_v11/sdk'/old_meta['FileReferences']['Physics'];new_ph=output/'sdk'/new_meta['FileReferences']['Physics']
            if read(old_ph)!=read(new_ph):raise ValueError('Replayed native physics differs from recorded settings')
            save(output/'physics_recipe_equivalence.json',{'reference':str(old_ph),'reference_sha256':sha(old_ph),'actual':str(new_ph),'actual_sha256':sha(new_ph),'native_exported_physics_values_equal':True})
            state.update(status='needs_render',model=b['model'],model_sha256=b['model_sha256'])
            result={'model':b['model'],'model_sha256':b['model_sha256'],'source_equivalence':same,'native_physics_rebuilt':True,'visual_approval_transferred':False}
        elif name=='render_hair_review':
            if state['status']!='needs_render':raise ValueError('New native hair model required')
            state['status']='rendering';save(session/'state.json',state)
            out,result=audit(output,port=48964 if complete else 48948)
            images=[{'label':'Actual new Core '+n+(' —14 chronological samples from240frames, input stops at3s' if n=='physics_contact' else ''),'path':str(out/(n+'.png'))} for n in ['manual_contact','extreme_contact','physics_contact','neutral','physics_045','physics_095','physics_150']]
            open_model(Path(state['model']));captures=[]
            for i,values in enumerate([{'ParamHairFront':1,'ParamHairSide':1,'ParamHairBack':1},
                    {'ParamHairFront':-1,'ParamHairSide':-1,'ParamHairBack':-1,'ParamAngleX':30,'ParamAngleY':-30},
                    {'ParamHairSide':1,'ParamAngleX':-30,'ParamAngleY':30,'ParamBodyAngleZ':10}]):
                actual=api({'op':'extension','action':'parameters','values':values,'reset':True});time.sleep(.35)
                cap=api({'op':'extension','action':'capture','name':'fresh_replay_hair_'+str(time.time_ns())})
                for j,row in enumerate(cap['captures']):
                    dest=session/f'editor_{i}_{j}.png';shutil.copy2(row['path'],dest)
                    images.append({'label':'Actual native Editor manual parameter values '+str(values),'path':str(dest)})
                captures.append({'parameters':actual,'capture':cap})
            save(session/'editor_captures.json',captures);state['status']='needs_review'
        elif name=='record_hair_review':
            if state['status']!='needs_review':raise ValueError('Actual images required')
            result=dict(args,model=state['model'],model_sha256=state['model_sha256'],reviewer='DeepSeek actual direct image input',codex_secondary_review='pending',user_acceptance=False)
            save(session/'ds_review.json',result);state['status']='needs_codex_secondary_review'
        else:raise ValueError('Unknown bounded operation')
        save(session/'state.json',state);return result,images
    status=api({'op':'status'});previous=Path(status['current']['file']);values=api({'op':'extension','action':'parameters','values':{},'reset':False})['values'];frame=next(w for w in status['windows'] if w['title'].startswith('Live2D Cubism Editor'))
    prompt=('继续你实际复现到v10的新模型，亲自执行头发局部运动和物理。调用bind_recorded_hair、render_hair_review、再根据本次图像record_hair_review。'
            '测量与1800采样校准来自你此前对同角色的实际执行，经新旧源35张图/几何/关键形/父级精确比对才复用，不声称本次重新校准。'
            '前/侧/后发附加摆幅沿用4.5/10.5/17画布像素，整头原有移动保留，额外物理只作用头发，脸颈衣服不得一起摇。'
            '核对发根是否空腔、头发是否脱头、幅度是否可见、输入停止后的回摆是否收敛；既有运动偏克制应如实说，不能因数值通过就保证自然。'
            '14个时间顺序采样只对应240帧8秒物理，3秒停止输入；原生Editor图是手动参数端点，不是原生物理视频。'
            '参数值/文件索引不是旋转度数；上一轮把crossover_004..059当0.004..0.059开口度是误读，实际开口在0..0.3范围。'
            '嘴眼已有二审，保留粗睫毛、硬眼角、灰色刘海阴影、灰红嘴风格及未校准枕骨的限制。手势尚未接入此分支；不称全部完成。')
    messages=[{'role':'system','content':'使用有界API和真实图像，不使用DSH、子代理或UI输入；记录具体视觉意见而非用户验收。'},
              {'role':'user','content':[{'type':'text','text':prompt},image_part(source.parent/'expression_audit/pupil_100.png')]}]
    try:
        api({'op':'extension','action':'frame_size','width':1600,'height':1000});run(session,plan,messages,TOOLS,execute,lambda:state['status']=='needs_codex_secondary_review',max_rounds=7)
    finally:
        open_model(previous);api({'op':'extension','action':'parameters','values':values,'reset':True});api({'op':'extension','action':'frame_size','width':frame['width'],'height':frame['height']})
        save(session/'restored_editor.json',{'file':str(previous),'values':values,'ui_input_used':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',required=True,type=Path);p.add_argument('--complete-lineage',action='store_true');a=p.parse_args();main(a.project.resolve(),complete=a.complete_lineage)
