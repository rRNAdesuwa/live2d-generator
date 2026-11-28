"""Let DeepSeek operate native static body/face hierarchy through bounded tools.

This stage preserves source artwork and never claims anatomical or motion quality.
Every mutation gets an immutable project plan and a separately saved native model.
"""
from pathlib import Path
import argparse
import json
import shutil
import time
import numpy as np

from capture_neck_roll_editor import open_model
from cubism_doc_api import ModelDocument
from deepseek_bounded_tool_loop import run
from deepseek_workflow_driver import ROOT, STRING, function, image_part, read, save, sha
from frozen_docs import verify_frozen_docs
from prepare_head_neck_depth_candidate import api

CONNECTION={'type':'object','additionalProperties':False,'properties':{'id':STRING,'parent':STRING},'required':['id','parent']}
TOOLS=[
    function('inspect_native_model','Read actual current native category IDs, parents and geometry-preservation metrics. IDs are model-specific.',{}),
    function('create_native_deformers','Invoke installed native generator, body first and face second; saves a new static CMO.',
             {'kind':{'type':'string','enum':['body','face']},'reason':STRING}),
    function('connect_static_hierarchy','Native preserving reparent for actual static source IDs. Plan all corrections once; no mesh position painting.',
             {'connections':{'type':'array','items':CONNECTION},'reason':STRING}),
    function('create_shared_motion_roots','Create unanimated whole-body and whole-head containers from actual native category receipt; then body follow/sway roots. Do this before any motion.',{'reason':STRING}),
    function('capture_static_editor','Capture actual Editor GL after hierarchy setup and return the full image. No mock preview.',{}),
    function('record_hierarchy_review','Record real static image findings after both native generators, all shared roots and capture. Dynamic quality is still untested.',
             {'decision':{'type':'string','enum':['candidate','incomplete']},'observed_image':STRING,'head_neck_hair_risks':STRING,'remaining':{'type':'array','items':STRING}}),
]


class Stage:
    def __init__(self, project, source_folder, complete=False, replay_connections=False):
        self.project=project;self.freeze=verify_frozen_docs();self.done=False
        approval=read(source_folder/'quality_decision.json');materials=read(source_folder/'materials.json')
        source=Path(materials['model'])
        if (not source.is_relative_to(project/'rigging') or sha(source)!=materials['model_sha256']
                or approval['model_sha256']!=sha(source) or approval['frozen_snapshot']!=self.freeze
                or not approval['codex_actual_editor_image_review']['reviewed']):raise ValueError('Static source is not currently reviewed')
        self.complete=complete
        self.replay_connections=replay_connections
        if replay_connections and not complete:raise ValueError('Connection replay is limited to the complete same-character lineage')
        if complete and source_folder!=project/'rigging/native_autoface_fresh_complete_v1':
            raise ValueError('The complete DS lineage must start at its own new static import')
        self.folder=project/('rigging/native_autoface_fresh_complete_v2' if complete else 'rigging/native_autoface_fresh_v2')
        self.session=project/('rigging/config/ds_fresh_complete_hierarchy_v2' if complete else 'rigging/config/ds_native_hierarchy')
        if replay_connections:
            self.folder=project/'rigging/native_autoface_fresh_complete_v2r1'
            self.session=project/'rigging/config/ds_fresh_complete_hierarchy_v2r1'
        self.session.mkdir(exist_ok=False);self.folder.mkdir(exist_ok=False)
        current=self.folder/source.name;shutil.copy2(source,current)
        materials.update(model=str(current),model_sha256=sha(current));save(self.folder/'materials.json',materials)
        self.state={'frozen_snapshot':self.freeze,'source':str(source),'source_sha256':sha(source),
            'current_model':str(current),'current_model_sha256':sha(current),'operations':[],
            'status':'ready','capture':None,'user_acceptance':False}
        self.materials=materials;self.source_folder=source_folder;self.persist()

    def persist(self):save(self.session/'state.json',self.state)

    def native(self,action,phase,extra=None):
        if verify_frozen_docs()!=self.freeze:raise ValueError('Frozen requirements changed')
        current=Path(self.state['current_model'])
        if sha(current)!=self.state['current_model_sha256']:raise ValueError('Current source changed')
        index=len(self.state['operations'])
        cfg={'frozen_snapshot':self.freeze,'source':str(current),'source_sha256':sha(current),
             'phase':phase,'action':action,'source_pixels_modified':False,'user_acceptance':False,**(extra or {})}
        spec=self.session/f'{index:02d}_{phase}.json'
        if spec.exists():raise FileExistsError('Invocation already exists; inspect actual state instead of restarting')
        save(spec,cfg);open_model(current)
        result=api({'op':'extension','action':action,'phase':phase,'spec':str(spec)})
        target=Path(result['model']['path'])
        if not target.is_relative_to(self.folder) or sha(target)!=result['model']['sha256']:raise ValueError('Native save mismatch')
        self.state['operations'].append({'action':action,'phase':phase,'spec':str(spec),'spec_sha256':sha(spec),
             'result':result})
        self.state.update(current_model=str(target),current_model_sha256=sha(target));self.persist();open_model(target)
        return result

    def inspect(self):
        current=Path(self.state['current_model']);open_model(current)
        doc=ModelDocument(current);data=doc.inspect();sources=data['sources']
        # Resolve native GUIDs into current IDs, without guessing Warp suffixes.
        by_guid={doc.source_guid(s).get('uuid'):doc.source_id(s) for s in doc.sources if doc.source_guid(s) is not None}
        for row in sources:row['parent_id']=by_guid.get(row.get('parent_guid'),row.get('parent_guid'))
        native=api({'op':'extension','action':'native_body','phase':'inspect'})
        result={'file':str(current),'sha256':sha(current),'sources':sources,'native_categories':native['native_categories'],
            'body_receipt':read(self.folder/'native_body_deformer_receipt.json') if (self.folder/'native_body_deformer_receipt.json').exists() else None,
            'face_receipt':read(self.folder/'native_create_receipt.json') if (self.folder/'native_create_receipt.json').exists() else None}
        save(self.session/f'inventory_{len(self.state["operations"]):02d}.json',result)
        return result

    def execute(self,name,args):
        images=[]
        if name=='inspect_native_model':result=self.inspect()
        elif name=='create_native_deformers':
            if args['kind']=='body':
                if self.state['operations']:raise ValueError('Native whole-body creation must be first')
                result=self.native('native_body','auto_deformers',{'reason':args['reason']})
            else:
                if not (self.folder/'native_body_deformer_receipt.json').exists():raise ValueError('Generate body hierarchy first')
                result=self.native('native_autoface','create',{'reason':args['reason']})
        elif name=='connect_static_hierarchy':
            if not (self.folder/'native_create_receipt.json').exists():raise ValueError('Create both native hierarchies first')
            doc=ModelDocument(Path(self.state['current_model']));rows=doc.inspect()['sources'];ids={r['id']:r for r in rows}
            if len(args['connections'])>40 or len({r['id'] for r in args['connections']})!=len(args['connections']):raise ValueError('Duplicate/excessive connections')
            if self.replay_connections:
                recorded=read(self.project/'rigging/config/ds_native_hierarchy/02_connect_hierarchy.json')
                if args['connections']!=recorded['connections']:
                    raise ValueError('Replay the exact ordered same-character native connections supplied in the request')
            for row in args['connections']:
                child=ids[row['id']];parent=ids[row['parent']]
                if child['keyforms']!=1 or parent['keyforms']!=1 or parent['type'] not in ['CWarpDeformerSource','CRotationDeformerSource']:
                    raise ValueError('Only static geometry and real deformer parents')
            result=self.native('native_body','connect_hierarchy',args)
        elif name=='create_shared_motion_roots':
            if not (self.folder/'native_create_receipt.json').exists() or not (self.folder/'native_body_connections.json').exists():
                raise ValueError('Inspect and connect the complete head/hair/neck/body hierarchy first')
            first=self.native('native_body','motion_roots',args)
            second=self.native('native_body','coupled_body_roots',args)
            result={'whole_roots':first,'coupled_body_roots':second,'inventory':self.inspect()}
        elif name=='capture_static_editor':
            if not (self.folder/'coupled_body_roots.json').exists():raise ValueError('Create complete static motion roots first')
            if self.state['capture']:raise ValueError('Static capture already available')
            current=Path(self.state['current_model']);open_model(current)
            api({'op':'extension','action':'parameters','values':{},'reset':True})
            cap=api({'op':'extension','action':'capture','name':'ds_hierarchy_'+str(time.time_ns())})
            if Path(cap['file']).resolve()!=current:raise ValueError('Wrong Editor document')
            for row in cap['captures']:
                dest=self.session/Path(row['path']).name;shutil.copy2(row['path'],dest)
                row.update(local_copy=str(dest),sha256=sha(dest));images.append({'label':'Actual static Editor GL after native hierarchy creation','path':str(dest)})
            self.state['capture']=cap;save(self.session/'capture.json',cap);result=cap
            if self.complete:
                ids=[row['artmesh_id'] for row in self.materials['layers']]
                actual=api({'op':'extension','action':'native_body','phase':'inspect','mesh_ids':ids})
                actual.update(model=str(current),model_sha256=sha(current),frozen_snapshot=self.freeze)
                save(self.folder/'rest_native_geometry.json',actual)
        elif name=='record_hierarchy_review':
            if not self.state['capture']:raise ValueError('Inspect the actual Editor image first')
            result={'frozen_snapshot':self.freeze,'model':self.state['current_model'],'model_sha256':self.state['current_model_sha256'],
                **args,'reviewer':'DeepSeek actual native tool calls and image input','motion_tested':False,'anatomical_occiput_recovered':False,'user_acceptance':False}
            save(self.session/'ds_review.json',result);self.done=True;self.state['status']='static_hierarchy_pending_codex_review'
        else:raise ValueError('Unknown bounded native hierarchy operation')
        self.persist();return result,images


def main(project,source_folder,complete=False,replay_connections=False):
    stage=Stage(project,source_folder,complete=complete,replay_connections=replay_connections)
    # Save and restore the actual active Editor state, not a historical default.
    status=api({'op':'status'});previous=Path(status['current']['file'])
    values=api({'op':'extension','action':'parameters','values':{},'reset':False})['values']
    frame=next(w for w in status['windows'] if w['title'].startswith('Live2D Cubism Editor'))
    plan={'frozen_snapshot':stage.freeze,'source':stage.state['source'],'source_sha256':stage.state['source_sha256'],
          'scope':'Native static hierarchy with DeepSeek decisions; no animated acceptance',
          'tools':[{'path':str(ROOT/'tools'/n),'sha256':sha(ROOT/'tools'/n)} for n in
                   ['deepseek_native_hierarchy_driver.py','cubism_native_body_ops.py','cubism_native_autoface_ops.py','deepseek_bounded_tool_loop.py']]}
    rules='\n\n'.join((ROOT/n).read_text(encoding='utf-8-sig') for n in ['AGENTS.md','RIGGING.md'])
    text=('在这张新角色的实际静态Cubism工程上操作软件自带功能，先建全身自动变形器，再建面部自动变形器。'
          '随后检查实际父级，把整张头、面部、头发和帽子放在同一个头运动容器内，颈部与头的父级共同跟随身体。'
          '本阶段只有静态层级，不生成动画。面部自动变形器、整头容器是不同层；不要把头发固定在静止身体上。'
          '用inspect_native_model获取本角色真实类别与ID，禁止照搬旧角色Warp后缀或枕骨坐标。'
          '头部最上层应连接本角色原生FACE_ROT，FACE_ROT与NECK属于UPPER_BODY_XY的共同子级；'
          '面部FACE容器内应有面部各子变形器和脸，前后发/帽子在FACE_ROT下与面部FACE并列，避免局部脸形变化把全部长发挤成脸形。'
          '这些是层级意图而非具体ID，必须先检查当前实际树，只补需要的静态连接。'
          'create_shared_motion_roots随后会在FACE_ROT下面包住全部头部子节点，给上下身建立共用跟随根。'
          '实际看图再记意见，不能把静态连接判成动态/枕骨验收通过。'
          '\n源素材语义：'+json.dumps(stage.materials['parts'],ensure_ascii=False)+
          '\n实际静态关节测量：'+json.dumps(read(source_folder/'static_joint_measurement/measurement.json'),ensure_ascii=False))
    content=[{'type':'text','text':text}]
    if replay_connections:
        recipe=project/'rigging/config/ds_native_hierarchy/02_connect_hierarchy.json'
        plan.update(recorded_connections=str(recipe),recorded_connections_sha256=sha(recipe),technical_retry=True)
        content.append({'type':'text','text':'本次是保留失败输出后的同配方技术重放：上次只接了一部分关系，后补连接虽保持世界位置，但局部浮点结果与原配方不同。因此从你自己的新静态导入重新执行一次相同原生步骤，不复制旧CMO、不重新生成图片。必须在创建shared roots之前一次性提交下面同角色已记录的完整有序connections；先检查本次生成IDs一致，不照搬其他角色。参数reason可以自行写：'+json.dumps(read(recipe)['connections'],ensure_ascii=False)})
    cap=read(source_folder/'static_editor_review/capture_receipt.json')
    for im in cap['captures']:content+=[image_part(im['local_copy'])]
    messages=[{'role':'system','content':'你通过有界原生API操作新角色，不执行shell、不调用子代理。项目规范：\n'+rules},
              {'role':'user','content':content}]
    try:
        api({'op':'extension','action':'frame_size','width':1600,'height':1000})
        run(stage.session,plan,messages,TOOLS,stage.execute,lambda:stage.done,max_rounds=14)
    finally:
        open_model(previous);api({'op':'extension','action':'parameters','values':values,'reset':True})
        api({'op':'extension','action':'frame_size','width':frame['width'],'height':frame['height']})
        save(stage.session/'restored_editor.json',{'file':str(previous),'values':values,'ui_input_used':False})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--source-folder',type=Path,required=True);parser.add_argument('--complete-lineage',action='store_true');parser.add_argument('--replay-connections',action='store_true');args=parser.parse_args()
    main(args.project.resolve(),args.source_folder.resolve(),complete=args.complete_lineage,replay_connections=args.replay_connections)
