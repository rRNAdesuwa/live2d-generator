"""Repair observed omitted static connections through actual DS native API calls."""
from pathlib import Path
import argparse, shutil, time
import numpy as np
from cubism_doc_api import ModelDocument
from deepseek_workflow_driver import ROOT, STRING, function, image_part, read, save, sha
from deepseek_bounded_tool_loop import run
from frozen_docs import verify_frozen_docs
from verify_fresh_replay_source import verify
from prepare_head_neck_depth_candidate import api
from capture_neck_roll_editor import open_model


def parents(doc):
    names={doc.source_guid(s).get('uuid'):doc.source_id(s) for s in doc.sources};result={}
    for s in doc.sources:
        node=doc.named(s,'targetDeformerGuid','CDeformerGuid');target=doc.resolve(node) if node is not None else None
        result[doc.source_id(s)]=names.get(target.get('uuid'),target.get('note') or target.get('uuid')) if target is not None else None
    return result


TOOLS=[function('repair_observed_connections','Repair only the eleven observed missing face/brow static connections using native coordinate-preserving reparenting, then measure actual Editor geometry and capture.',{}),
       function('record_static_repair_review','Review the actual new static image and coordinate preservation; no dynamic or anatomical acceptance.',
                {'decision':{'type':'string','enum':['candidate','reject','uncertain']},'static_image':STRING,'remaining':{'type':'array','items':STRING}})]


def main(project):
    f=verify_frozen_docs();rig=project/'rigging';folder=rig/'native_autoface_fresh_complete_v2'
    origin_session=rig/'config/ds_fresh_complete_hierarchy_v2';old_state=read(origin_session/'state.json')
    source=Path(old_state['current_model']);reference=rig/'native_autoface_fresh_v2/NativeNeckBody_Static.cmo3'
    if source!=folder/'NativeNeckBody_Static.cmo3' or sha(source)!=old_state['current_model_sha256'] or old_state['frozen_snapshot']!=f:
        raise ValueError('Observed incomplete static source changed')
    a,b=parents(ModelDocument(reference)),parents(ModelDocument(source))
    changes=[{'id':k,'parent':a[k]} for k in a if a[k]!=b.get(k)]
    expected={'Native_brow_RIGHT':'Warp31','Native_brow_LEFT':'Warp28',**{k:'Warp6' for k in ['Warp21','Warp22','Warp23','Warp26','Warp29','Warp32','Warp33','Warp34','Warp35']}}
    if {r['id']:r['parent'] for r in changes}!=expected:raise ValueError('Different issue; do not apply a guessed hierarchy repair')
    session=rig/'config/ds_fresh_complete_hierarchy_repair_v2';session.mkdir(exist_ok=False)
    state={'status':'ready','frozen_snapshot':f,'source':str(source),'source_sha256':sha(source),'user_acceptance':False};save(session/'state.json',state)
    plan={'frozen_snapshot':f,'source':str(source),'source_sha256':sha(source),'reference':str(reference),'reference_sha256':sha(reference),
          'connections':changes,'prior_ds_review':str(origin_session/'ds_review.json'),'prior_ds_review_sha256':sha(origin_session/'ds_review.json'),
          'tools':[{'path':str(ROOT/'tools'/n),'sha256':sha(ROOT/'tools'/n)} for n in ['deepseek_fresh_complete_hierarchy_repair.py','cubism_native_body_ops.py','verify_fresh_replay_source.py','deepseek_bounded_tool_loop.py']],
          'technical_repair':True,'new_visual_recipe':False};save(session/'plan.json',plan)
    ids=[r['artmesh_id'] for r in read(folder/'materials.json')['layers']]
    def execute(name,args):
        if verify_frozen_docs()!=f or sha(source)!=state['source_sha256']:raise ValueError('Source or frozen instructions changed')
        images=[]
        if name=='repair_observed_connections':
            if state['status']!='ready':raise ValueError('Keep existing repair; no repeat')
            state['status']='repairing';save(session/'state.json',state);open_model(source)
            api({'op':'extension','action':'parameters','values':{},'reset':True})
            before=api({'op':'extension','action':'native_body','phase':'inspect','mesh_ids':ids})
            spec=dict(plan,phase='connect_hierarchy',technical_revision=2,
                      prior_connection_receipt_sha256=sha(folder/'native_body_connections.json'))
            sp=session/'repair_spec.json';save(sp,spec)
            result=api({'op':'extension','action':'native_body','phase':'connect_hierarchy','spec':str(sp)})
            model=Path(result['model']['path']);open_model(model)
            after=api({'op':'extension','action':'native_body','phase':'inspect','mesh_ids':ids})
            bb={r['id']:np.asarray(r['positions']) for r in before['mesh_geometry']}
            deltas={r['id']:float(np.max(abs(np.asarray(r['positions'])-bb[r['id']]))) for r in after['mesh_geometry']}
            if max(deltas.values())>.002:raise ValueError('Native static reparent changed visible geometry')
            if parents(ModelDocument(model))!=a:raise ValueError('Repair did not restore the intended full static hierarchy')
            proof=verify(reference,model);save(folder/'reconnected_reference_equivalence.json',proof)
            after.update(frozen_snapshot=f,model=str(model),model_sha256=sha(model));geometry=folder/'rest_native_geometry_reconnected.json';save(geometry,after)
            save(session/'world_geometry_preservation.json',{'source':str(source),'target':str(model),'max_delta_px':max(deltas.values()),'mesh_deltas_px':deltas})
            cap=api({'op':'extension','action':'capture','name':'ds_static_reconnected_'+str(time.time_ns())})
            for row in cap['captures']:
                dest=session/Path(row['path']).name;shutil.copy2(row['path'],dest);row.update(local_copy=str(dest),sha256=sha(dest))
                images.append({'label':'Actual native Editor after eleven static parent corrections','path':str(dest)})
            save(session/'capture.json',cap)
            state.update(status='needs_review',model=str(model),model_sha256=sha(model),rest_geometry=str(geometry))
            result.update(world_preservation_max_px=max(deltas.values()),reference_equivalence=proof,anatomical_occiput_recovered=False)
        elif name=='record_static_repair_review':
            if state['status']!='needs_review':raise ValueError('Actual new static pixels required')
            result=dict(args,frozen_snapshot=f,model=state['model'],model_sha256=state['model_sha256'],
                        reviewer='DeepSeek actual native repair and image review',codex_secondary_review='pending',user_acceptance=False)
            save(session/'ds_review.json',result);state['status']='needs_codex_secondary_review'
            current=read(origin_session/'state.json');current.update(current_model=state['model'],current_model_sha256=state['model_sha256'],
                    rest_geometry=state['rest_geometry'],technical_recovery=str(session),status='repaired_static_hierarchy_pending_codex_review')
            save(origin_session/'state.json',current)
        else:raise ValueError('Unknown bounded operation')
        save(session/'state.json',state);return result,images
    status=api({'op':'status'});previous=Path(status['current']['file']);values=api({'op':'extension','action':'parameters','values':{},'reset':False})['values']
    frame=next(w for w in status['windows'] if w['title'].startswith('Live2D Cubism Editor'))
    oldcap=read(origin_session/'capture.json')
    text=('你刚创建的新静态层级遗漏11处连接，实际旧/新树差异已逐项读取：'+str(changes)+
          '。这是当前同角色明确的静态结构修复，不新增美术配方。调用repair_observed_connections，工具只修这些差异并原生保持画布位置，'
          '保存新文件和旧失败证据，不重复导入或自动生成。先前第二次连接因已有连接回执被接口拒绝，现在使用只允许此已知缺口的修复入口。'
          '收到新Editor图片后record_static_repair_review。正确层级是FACE_ROT之下NativeHeadXY，再有面部Warp6与前后发并列；不能反说NativeHeadXY在FACE_ROT之上。'
          '数值保持和静态画面都不能证明运动自然或枕骨位置正确，后续仍需完整运动流程。')
    messages=[{'role':'system','content':'仅使用有界原生API修复已观察静态父级差异并审核实际图像。'},
              {'role':'user','content':[{'type':'text','text':text}]+[image_part(x['local_copy']) for x in oldcap['captures']]}]
    try:
        api({'op':'extension','action':'frame_size','width':1600,'height':1000});run(session,plan,messages,TOOLS,execute,lambda:state['status']=='needs_codex_secondary_review',max_rounds=5)
    finally:
        open_model(previous);api({'op':'extension','action':'parameters','values':values,'reset':True})
        api({'op':'extension','action':'frame_size','width':frame['width'],'height':frame['height']})
        save(session/'restored_editor.json',{'file':str(previous),'values':values,'ui_input_used':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',required=True,type=Path);main(p.parse_args().project.resolve())
