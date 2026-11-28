"""DS executes the previously Codex-owned static import into a new lineage."""
from pathlib import Path
import argparse
from deepseek_workflow_driver import ROOT, STRING, function, image_part, read, save, sha
from deepseek_bounded_tool_loop import run
from frozen_docs import verify_frozen_docs
from prepare_ds_native_static import main as prepare
from measure_native_static_joint import main as measure
from capture_static_native_editor import main as capture
from verify_fresh_replay_source import verify

TOOLS=[function('import_reviewed_static_materials','Measure current sources, build the PSD texture-import layout and create a real new static Cubism model; do not copy the old CMO.',{}),
       function('capture_and_measure_static','Measure projected overlap from this model sources, capture actual native Editor and return real pixels; no movement yet.',{}),
       function('record_static_review','Review this actual static model, separately from source equivalence and future dynamic quality.',
                {'decision':{'type':'string','enum':['candidate','reject','uncertain']},'visible_parts':STRING,
                 'head_neck_hair':STRING,'skirt_legs':STRING,'visible_problems':{'type':'array','items':STRING},'limitations':STRING})]


def main(project):
    freeze=verify_frozen_docs();rig=project/'rigging';session=rig/'config/ds_fresh_complete_static_v1'
    approval=project/'processed/config/ds_material_selection_r02/codex_secondary_review.json';gate=read(approval)
    if gate['frozen_snapshot']!=freeze or not gate['pass_for_static_import']:raise ValueError('Actual material secondary review required')
    session.mkdir(exist_ok=False);output=rig/'native_autoface_fresh_complete_v1'
    state={'status':'ready','frozen_snapshot':freeze,'material_approval':str(approval),'material_approval_sha256':sha(approval),'user_acceptance':False}
    save(session/'state.json',state)
    plan={'frozen_snapshot':freeze,'source_candidate':gate['candidate'],'source_candidate_sha256':gate['candidate_sha256'],
          'material_approval':str(approval),'material_approval_sha256':sha(approval),'output':str(output),
          'tools':[{'path':str(ROOT/'tools'/n),'sha256':sha(ROOT/'tools'/n)} for n in ['deepseek_fresh_complete_static_driver.py',
          'prepare_ds_native_static.py','prepare_single_front_native.py','measure_native_static_joint.py','capture_static_native_editor.py',
          'verify_fresh_replay_source.py','deepseek_bounded_tool_loop.py']],
          'historical_codex_import_retained':True,'new_ds_static_import_required':True,'full_independent_run_already_complete':False}
    save(session/'plan.json',plan)
    def execute(name,args):
        if verify_frozen_docs()!=freeze or sha(approval)!=state['material_approval_sha256']:raise ValueError('Frozen instructions or source approval changed')
        images=[]
        if name=='import_reviewed_static_materials':
            if state['status']!='ready' or output.exists():raise ValueError('Preserve existing output; no repeat import')
            state['status']='importing';save(session/'state.json',state)
            result=prepare(project,approval,output=output,config_dir=session/'import_config')
            proof=verify(rig/'native_autoface_fresh_v1/NativeFullPrepared.cmo3',Path(result['model']))
            save(output/'same_character_reference_equivalence.json',proof)
            state.update(status='needs_capture',model=result['model'],model_sha256=result['model_sha256'])
            result.update(source_equivalence=proof,static_only=True,old_cmo_copied=False)
        elif name=='capture_and_measure_static':
            if state['status']!='needs_capture':raise ValueError('New static model required')
            state['status']='measuring_and_capturing';save(session/'state.json',state)
            measure(output);capture(output)
            receipt=read(output/'static_editor_review/capture_receipt.json')
            images=[{'label':'Actual new native Editor neutral static model','path':row['local_copy']} for row in receipt['captures']]
            result={'model':state['model'],'model_sha256':state['model_sha256'],
                    'projected_overlap_measurement':read(output/'static_joint_measurement/measurement.json'),
                    'movement_implemented':False,'anatomical_occiput_recovered':False}
            state['status']='needs_review'
        elif name=='record_static_review':
            if state['status']!='needs_review':raise ValueError('Actual new Editor pixels must precede review')
            result=dict(args,frozen_snapshot=freeze,model=state['model'],model_sha256=state['model_sha256'],
                        reviewer='DeepSeek actual static import tool call and image input',codex_secondary_review='pending',user_acceptance=False)
            save(session/'ds_review.json',result);state['status']='needs_codex_secondary_review'
        else:raise ValueError('Unknown bounded operation')
        save(session/'state.json',state);return result,images
    candidate=Path(gate['candidate'])
    prompt=('最初静态Cubism导入曾由Codex执行，不能改写历史操作人。现在请你亲自调用import_reviewed_static_materials，'
            '从你已经选择并经逐层二审的当前粉发角色原生素材重新创建PSD取材布局与真实静态CMO，输出新分支，绝不复制旧CMO。'
            '之后capture_and_measure_static读取真实颈/领口重叠位置并看本次Editor画面，再record_static_review。'
            '同角色源完全一致的比对只确认制作复现，不转移视觉批准。头颈重叠点不是枕骨，静态图不能证明运动自然或完整流程完成。'
            '检查帽子头发、五官、手袖、白裙前层与蓝褶在腿前后关系；灰色刘海残影等既有缺陷保留如实记录。'
            '新分支仍需继续原生头身、嘴眼、物理和姿势；不因静态导入成功宣称从零完整流程完成。')
    content=[{'type':'text','text':prompt}]
    for n in ['composite_checker.png','head_and_neck_checker.png']:
        content.append(image_part(candidate.parent/n))
    messages=[{'role':'system','content':'通过明确的项目API工具执行实际静态制作并看真实图像；禁止DSH、子代理、鼠标键盘、shell。'},
              {'role':'user','content':content}]
    run(session,plan,messages,TOOLS,execute,lambda:state['status']=='needs_codex_secondary_review',max_rounds=7)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',required=True,type=Path);main(p.parse_args().project.resolve())
