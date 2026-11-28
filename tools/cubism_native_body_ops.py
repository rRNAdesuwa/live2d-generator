"""Bounded calls to installed whole-body deformer and 3D-rotation generators."""
from pathlib import Path
import hashlib,json,math,re

P='com.live2d.cubism.doc.model.deformer.autoDeformerCreate.'
R='com.live2d.cubism.doc.model.extension.rotate3d.'

def apply(j,ctrl,body,out):
    root=Path(__file__).resolve().parents[1];doc=ctrl.getCurrentDoc();ctx=ctrl.getCurrentViewContext()
    path=Path(str(doc.getFile())).resolve()
    workspace=root/'workspace'
    if not path.is_relative_to(workspace):raise ValueError('Project workspace model required')
    relative=path.relative_to(workspace)
    if (len(relative.parts)<4 or relative.parts[1]!='rigging' or not relative.parts[2].startswith('native_')
            or (body['phase']!='inspect' and not path.parent.name.startswith('native_'))):
        raise ValueError('Separate project-native experiment required')
    project=workspace/relative.parts[0]
    cfg=None
    from frozen_docs import verify_frozen_docs
    freeze=verify_frozen_docs();model=ctx.getModel();source=doc.getModelSource();pack=doc.getCompletePack();edit=doc.getEditMode_modeling()
    # New projects must carry a current, explicit invocation plan. Older receipts
    # are not transferred to another character or silently given a new hash.
    if project.name!='single_front_native_20261113' and body['phase']!='inspect':
        spec_path=Path(body['spec']).resolve()
        if not spec_path.is_relative_to(project/'rigging/config'):raise ValueError('Project stage spec required')
        cfg=json.loads(spec_path.read_text(encoding='utf-8-sig'))
        if (cfg['frozen_snapshot']!=freeze or Path(cfg['source']).resolve()!=path
                or cfg['source_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest()
                or cfg.get('phase')!=body['phase']):raise ValueError('Stale native operation plan')
    def save_json(name,value):(path.parent/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    def invoke(owner,name,types,args):
        method=owner.getClass().getDeclaredMethod(name,*[j.JClass(t).class_ if isinstance(t,str) else t for t in types]);method.setAccessible(True)
        return method.invoke(owner,*args)
    def save_model(name):
        dest=path.parent/name
        if dest.exists():raise FileExistsError(dest)
        source.updateModelInstances();model.getParameterSet().setDefaultValues();ctx.getCameraManager().repaintCanvas()
        if not source.saveModel(j.JClass('java.io.File')(str(dest)),False):raise RuntimeError('Native save failed')
        return {'path':str(dest),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}
    def end_edit():
        for method in edit.getClass().getMethods():
            if str(method.getName())!='endEdit':continue
            types=[str(t.getName()) for t in method.getParameterTypes()]
            if types==['boolean','kotlin.jvm.functions.Function0']:method.invoke(edit,j.JBoolean(False),None);return
            if len(types)==2 and types[0]=='boolean':method.invoke(edit,j.JBoolean(False),None);return
        raise ValueError('Native endEdit signature changed')
    def inventory():
        return [{'id':str(v.getId().getIdString()),'name':str(v.getLocalName()),'guid':str(v.getGuid()),'parent_guid':str(v.getTargetDeformerGuid()),'class':str(v.getClass().getSimpleName()),'keys':len(v.getKeyforms())} for v in source.getAllDeformers()]
    if body['phase']=='create_branch':
        # Bounds and reparenting are computed by this Editor instance. Never
        # assume a child's normalized warp domain uses canvas-pixel units.
        objects={str(v.getId().getIdString()):v for v in source.getAllObjects()}
        ident=cfg['id'];ids=cfg['targets'];kind=cfg.get('kind','warp')
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',ident) or ident in objects:
            raise ValueError('New portable unique branch ID required')
        if kind not in ('warp','rotation') or not ids or len(ids)>128 or len(set(ids))!=len(ids):
            raise ValueError('Choose warp/rotation and distinct actual target IDs')
        targets=[objects[x] for x in ids]
        if any(not hasattr(v,'getTargetDeformerGuid') for v in targets):
            raise ValueError('Targets must be ArtMeshes or deformers')
        parent=targets[0].getTargetDeformerGuid()
        if any(not v.getTargetDeformerGuid().equals(parent) for v in targets):
            raise ValueError('Targets need one common immediate parent; create separate branches for different parents')
        if any(len(v.getKeyforms())!=1 for v in targets):
            raise ValueError('Insert branch parents before animating the selected targets')
        deformers={str(v.getGuid()):v for v in source.getAllDeformers()}
        chosen={str(v.getGuid()) for v in targets}
        def below(mesh):
            guid=mesh.getSource().getGuid()
            if str(guid) in chosen:return True
            guid=mesh.getSource().getTargetDeformerGuid();seen=set()
            while str(guid) in deformers:
                if str(guid) in chosen:return True
                if str(guid) in seen:raise ValueError('Existing hierarchy cycle')
                seen.add(str(guid));guid=deformers[str(guid)].getTargetDeformerGuid()
            return False
        model.getParameterSet().setDefaultValues();source.updateModelInstances()
        meshes=[v for v in model.getAllArtMeshes() if below(v)]
        if not meshes:raise ValueError('Selected branch contains no actual ArtMeshes')
        def geometry():
            return {str(v.getSource().getId().getIdString()):list(map(float,v.getDeformedForm().getPositions())) for v in model.getAllArtMeshes() if below(v)}
        before=geometry();native_meshes=j.JClass('java.util.ArrayList')()
        for v in meshes:native_meshes.add(v)
        bounds=invoke(j.JClass(P+'B')(model,pack,edit),'a',
                      ['com.live2d.type.CDeformerGuid','java.util.List'],[parent,native_meshes])
        rect=[float(bounds.getX()),float(bounds.getY()),float(bounds.getWidth()),float(bounds.getHeight())]
        if not all(math.isfinite(v) for v in rect) or min(rect[2:])<=0:raise ValueError('Native bounds are empty or nonfinite')
        fraction=float(cfg.get('padding_fraction',.06))
        if not 0<=fraction<=.5:raise ValueError('Padding fraction must be between 0 and 0.5')
        pad=max(rect[2:])*fraction;rect=[rect[0]-pad,rect[1]-pad,rect[2]+2*pad,rect[3]+2*pad]
        helper=j.JClass('com.live2d.cubism.doc.model.deformer.j').class_.getField('a').get(None)
        parenting=j.JClass('com.live2d.cubism.doc.model.deformer.k').class_.getField('a').get(None)
        undo=edit.beginEdit('Create measured static branch without changing neutral artwork')
        if kind=='warp':
            bezier=cfg.get('bezier',[3,3])
            if len(bezier)!=2 or any(type(v) is not int or not 1<=v<=8 for v in bezier):raise ValueError('Bezier divisions must be 1..8')
            Rect=j.JClass('com.live2d.graphics3d.type.GRectF')
            target=invoke(helper,'a',['com.live2d.cubism.doc.model.CModel','java.lang.String','com.live2d.cubism.doc.model.parts.CPartSource',j.JInt.class_,'com.live2d.type.CDeformerGuid',j.JInt.class_,j.JInt.class_,j.JInt.class_,j.JInt.class_,Rect.class_],
                [model,j.JString(cfg.get('name',ident)),source.getRootPart(),j.JInt(0),parent,*[j.JInt(v) for v in [*[4*v for v in bezier],*bezier]],Rect(*rect)]).component1()
            target.setId(j.JClass('com.live2d.cubism.doc.model.id.CDeformerId')(ident))
        else:
            # Native bounds are expressed in the old parent's local space. The
            # native creator handles its rotation-child coordinate conversion.
            pivot=cfg.get('pivot_fraction',[.5,.5])
            if len(pivot)!=2 or any(not 0<=float(v)<=1 for v in pivot):raise ValueError('Pivot fractions must be 0..1')
            Vec=j.JClass('com.live2d.graphics3d.type.GVector2')
            center=[rect[i]+float(pivot[i])*rect[i+2] for i in range(2)]
            target=invoke(helper,'a',['com.live2d.cubism.doc.model.CModel','java.lang.String','com.live2d.cubism.doc.model.parts.CPartSource',j.JInt.class_,'com.live2d.type.CDeformerGuid','java.lang.String',j.JFloat.class_,j.JFloat.class_,'java.lang.Float','java.lang.Float','java.lang.Float',Vec.class_],
                [model,j.JString(cfg.get('name',ident)),source.getRootPart(),j.JInt(0),parent,j.JString(ident),j.JFloat(0),j.JFloat(1),None,None,None,Vec(*center)]).component1()
        source.getDeformerSourceSet().updateMap();source.updateModelInstances()
        for child in targets:
            invoke(parenting,'a',['com.live2d.cubism.doc.model.CModel','com.live2d.cubism.doc.model.ACParameterControllableSource','com.live2d.type.CDeformerGuid','com.live2d.undo.GroupUndo',j.JBoolean.class_,j.JBoolean.class_],
                [model,child,target.getGuid(),undo,j.JBoolean(False),j.JBoolean(False)])
            source.updateModelInstances()
        end_edit();after=geometry()
        if set(before)!=set(after) or any(len(before[k])!=len(after[k]) for k in before):raise ValueError('Native reparent changed the mesh inventory')
        delta=max([0.0]+[math.hypot(after[k][i]-before[k][i],after[k][i+1]-before[k][i+1]) for k in before for i in range(0,len(before[k]),2)])
        if not math.isfinite(delta) or delta>.02:raise ValueError('Neutral geometry changed by '+str(delta)+' native canvas units; reopen the saved input before retrying')
        saved=save_model(cfg['output_name'])
        result={'status':'measured_static_branch_created','model':saved,'id':ident,'kind':kind,'targets':ids,
                'rect_parent_local':rect,'parent_guid':str(parent),'neutral_max_canvas_delta':delta,
                'geometry_space':'native evaluated Editor canvas coordinates','rect_space':'immediate parent local; never canvas pixels unless basic parent',
                'source_pixels_modified':False,'frozen_snapshot':freeze,'user_acceptance':False}
        save_json(ident+'_branch_receipt.json',result);return result
    if body['phase']=='inspect':
        inspection=dict(body)
        if body.get('spec'):
            inspection.update(json.loads(Path(body['spec']).read_text(encoding='utf-8-sig')))
        result={'file':str(path),'deformers':inventory(),'native_categories':[{'name':str(v.name()),'index':i,'label':str(invoke(v,'a',[],[]))} for i,v in enumerate(j.JClass(P+'G').values())]}
        if inspection.get('mesh_ids'):
            requested=set(inspection['mesh_ids']);available={str(v.getSource().getId().getIdString()):v for v in model.getAllArtMeshes()}
            if len(requested)>32 or requested-set(available):raise ValueError('Unknown or excessive mesh coordinate request')
            if inspection.get('evaluated_values',False):
                result['evaluated_values']={str(p.getId().getIdString()):float(p.getValue())
                    for p in model.getLastUpdatedParameterSet().getParameters()}
            result['mesh_geometry']=[{'id':ident,'positions':list(map(float,available[ident].getDeformedForm().getPositions())),
                'space':'actual Editor deformed coordinates; calibrate against current canvas before use'} for ident in sorted(requested)]
        return result
    if body['phase']=='coupled_body_roots':
        spec_path=Path(body['spec']).resolve()
        if not spec_path.is_relative_to(project/'rigging/config'):raise ValueError('Project stage spec required')
        cfg=json.loads(spec_path.read_text(encoding='utf-8-sig'))
        if cfg['frozen_snapshot']!=freeze or cfg['source_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest():raise ValueError('Stale coupled-body source')
        objects={str(v.getId().getIdString()):v for v in source.getAllObjects()};parent=objects['NativeBodyXY']
        helper=j.JClass('com.live2d.cubism.doc.model.deformer.j').class_.getField('a').get(None);parenting=j.JClass('com.live2d.cubism.doc.model.deformer.k').class_.getField('a').get(None);Rect=j.JClass('com.live2d.graphics3d.type.GRectF')
        model.getParameterSet().setDefaultValues();undo=edit.beginEdit('Coupled body motion with anchored feet')
        for ident in ['NativeBodyFollowXY','NativeBodySwayZ']:
            if ident in objects:raise ValueError('Coupled body root already exists')
            target=invoke(helper,'a',['com.live2d.cubism.doc.model.CModel','java.lang.String','com.live2d.cubism.doc.model.parts.CPartSource',j.JInt.class_,'com.live2d.type.CDeformerGuid',j.JInt.class_,j.JInt.class_,j.JInt.class_,j.JInt.class_,Rect.class_],[model,j.JString(ident),source.getRootPart(),j.JInt(0),parent.getGuid(),j.JInt(12),j.JInt(12),j.JInt(3),j.JInt(3),Rect(0,0,1,1)]).component1()
            target.setId(j.JClass('com.live2d.cubism.doc.model.id.CDeformerId')(ident));source.getDeformerSourceSet().updateMap();source.updateModelInstances();parent=target
        categories=json.loads((path.parent/'native_body_deformer_receipt.json').read_text(encoding='utf-8'))['category_deformers']
        children=cfg.get('children',[categories[c] for c in ['UPPER_BODY_Z','LOWER_BODY']])
        if len(set(children))!=2 or set(children)!={categories[c] for c in ['UPPER_BODY_Z','LOWER_BODY']}:raise ValueError('Use this model\'s actual native upper/lower body categories')
        for ident in children:
            child=objects[ident]
            if len(child.getKeyforms())!=1 or not child.getTargetDeformerGuid().equals(objects['NativeBodyXY'].getGuid()):raise ValueError('Unexpected body hierarchy')
            invoke(parenting,'a',['com.live2d.cubism.doc.model.CModel','com.live2d.cubism.doc.model.ACParameterControllableSource','com.live2d.type.CDeformerGuid','com.live2d.undo.GroupUndo',j.JBoolean.class_,j.JBoolean.class_],[model,child,parent.getGuid(),undo,j.JBoolean(False),j.JBoolean(False)]);source.updateModelInstances()
        end_edit();saved=save_model('NativeNeckBody_Static.cmo3');result={'status':'coupled_body_roots_created','model':saved,'new_deformers':['NativeBodyFollowXY','NativeBodySwayZ'],'children':children,'frozen_snapshot':freeze,'user_acceptance':False};save_json('coupled_body_roots.json',result);return result
    if body['phase']=='hair_only_root':
        spec_path=Path(body['spec']).resolve()
        if not spec_path.is_relative_to(project/'rigging/config'):raise ValueError('Project stage spec required')
        cfg=json.loads(spec_path.read_text(encoding='utf-8-sig'))
        if cfg['frozen_snapshot']!=freeze or cfg['source_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest():raise ValueError('Stale hair source')
        objects={str(v.getId().getIdString()):v for v in source.getAllObjects()}
        if 'NativeHairOnlyXY' in objects:raise ValueError('Hair-only root exists')
        ids=['Native_hair_front','Native_hair_back','Native_headwear','Native_ears_LEFT','Native_ears_RIGHT','Native_ear_accessory_LEFT','Native_ear_accessory_RIGHT']
        parent=objects['NativeHeadXY'];helper=j.JClass('com.live2d.cubism.doc.model.deformer.j').class_.getField('a').get(None);parenting=j.JClass('com.live2d.cubism.doc.model.deformer.k').class_.getField('a').get(None)
        model.getParameterSet().setDefaultValues();undo=edit.beginEdit('Hair-only motion without changing face or body')
        Rect=j.JClass('com.live2d.graphics3d.type.GRectF')
        target=invoke(helper,'a',['com.live2d.cubism.doc.model.CModel','java.lang.String','com.live2d.cubism.doc.model.parts.CPartSource',j.JInt.class_,'com.live2d.type.CDeformerGuid',j.JInt.class_,j.JInt.class_,j.JInt.class_,j.JInt.class_,Rect.class_],[model,j.JString('NativeHairOnlyXY'),source.getRootPart(),j.JInt(0),parent.getGuid(),j.JInt(12),j.JInt(12),j.JInt(3),j.JInt(3),Rect(0,0,1,1)]).component1()
        target.setId(j.JClass('com.live2d.cubism.doc.model.id.CDeformerId')('NativeHairOnlyXY'));source.getDeformerSourceSet().updateMap();source.updateModelInstances()
        for ident in ids:
            child=objects[ident]
            if len(child.getKeyforms())!=1 or not child.getTargetDeformerGuid().equals(parent.getGuid()):raise ValueError('Expected static hair child of original skull')
            invoke(parenting,'a',['com.live2d.cubism.doc.model.CModel','com.live2d.cubism.doc.model.ACParameterControllableSource','com.live2d.type.CDeformerGuid','com.live2d.undo.GroupUndo',j.JBoolean.class_,j.JBoolean.class_],[model,child,target.getGuid(),undo,j.JBoolean(False),j.JBoolean(False)])
            source.updateModelInstances()
        end_edit();saved=save_model('NativeHairOnly_Static.cmo3')
        result={'status':'hair_only_child_created','model':saved,'children':ids,'face_and_body_sources_targeted':False,'original_head_motion_changed':False,'frozen_snapshot':freeze,'user_acceptance':False}
        save_json('hair_only_root_receipt.json',result);return result
    if body['phase']=='motion_roots':
        if (path.parent/'native_motion_roots.json').exists():raise ValueError('Motion roots already recorded')
        body_receipt=json.loads((path.parent/'native_body_deformer_receipt.json').read_text(encoding='utf-8'));categories=body_receipt['category_deformers']
        objects={str(v.getId().getIdString()):v for v in source.getAllObjects()};helper=j.JClass('com.live2d.cubism.doc.model.deformer.j').class_.getField('a').get(None);parenting=j.JClass('com.live2d.cubism.doc.model.deformer.k').class_.getField('a').get(None)
        Guid=j.JClass('com.live2d.type.CDeformerGuid');basic=invoke(Guid.Companion,'a',[],[]);Rect=j.JClass('com.live2d.graphics3d.type.GRectF')
        undo=edit.beginEdit('Common native head and body motion roots');rows=[]
        def reparent(target,parent):
            if len(target.getKeyforms())!=1 or len(parent.getKeyforms())!=1:raise ValueError('Add roots before motion')
            invoke(parenting,'a',['com.live2d.cubism.doc.model.CModel','com.live2d.cubism.doc.model.ACParameterControllableSource','com.live2d.type.CDeformerGuid','com.live2d.undo.GroupUndo',j.JBoolean.class_,j.JBoolean.class_],[model,target,parent.getGuid(),undo,j.JBoolean(False),j.JBoolean(False)])
            source.updateModelInstances()
        def create(ident,parent,rect):
            if ident in objects:raise ValueError('Root already exists')
            target=invoke(helper,'a',['com.live2d.cubism.doc.model.CModel','java.lang.String','com.live2d.cubism.doc.model.parts.CPartSource',j.JInt.class_,'com.live2d.type.CDeformerGuid',j.JInt.class_,j.JInt.class_,j.JInt.class_,j.JInt.class_,Rect.class_],[model,j.JString(ident),source.getRootPart(),j.JInt(0),parent,j.JInt(12),j.JInt(12),j.JInt(3),j.JInt(3),rect]).component1()
            target.setId(j.JClass('com.live2d.cubism.doc.model.id.CDeformerId')(ident));source.getDeformerSourceSet().updateMap();source.updateModelInstances();return target
        whole=create('NativeBodyXY',basic,Rect(0,0,1280,1280))
        for category in ['UPPER_BODY_Z','LOWER_BODY']:reparent(objects[categories[category]],whole)
        head_parent=objects[categories['FACE_ROT']];children=[v for v in source.getAllObjects() if hasattr(v,'getTargetDeformerGuid') and v.getTargetDeformerGuid().equals(head_parent.getGuid())]
        mats=json.loads((path.parent/'materials.json').read_text(encoding='utf-8'));meshes=j.JClass('java.util.ArrayList')()
        for item in mats['layers']:
            if item['part']!='BODY':meshes.add(model.getArtMesh(objects[item['artmesh_id']].getGuid()))
        bounds_helper=j.JClass(P+'B')(model,pack,edit);bounds=invoke(bounds_helper,'a',['com.live2d.type.CDeformerGuid','java.util.List'],[head_parent.getGuid(),meshes])
        pad=max(float(bounds.getWidth()),float(bounds.getHeight()))*.06
        rect=Rect(bounds.getX()-pad,bounds.getY()-pad,bounds.getWidth()+2*pad,bounds.getHeight()+2*pad)
        head=create('NativeHeadXY',head_parent.getGuid(),rect)
        for child in children:reparent(child,head)
        end_edit();saved=save_model('NativeMotionRoots.cmo3')
        result={'status':'static_motion_roots_created','model':saved,'head_children':[str(v.getId().getIdString()) for v in children],'head_rect_parent_local':[float(rect.getX()),float(rect.getY()),float(rect.getWidth()),float(rect.getHeight())],'body_children':[categories[c] for c in ['UPPER_BODY_Z','LOWER_BODY']],'source_pixels_modified':False,'user_acceptance':False}
        save_json('native_motion_roots.json',result);return result
    if body['phase']=='connect_hierarchy':
        spec_path=Path(body['spec']).resolve()
        if not spec_path.is_relative_to(project/'rigging/config'):raise ValueError('Project stage spec required')
        cfg=json.loads(spec_path.read_text(encoding='utf-8-sig'))
        if cfg['source_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest():raise ValueError('Saved source changed')
        prior=path.parent/'native_body_connections.json'
        reconnect=cfg.get('technical_revision')==2
        receipt_name='native_body_connections_repair.json' if reconnect else 'native_body_connections.json'
        if reconnect:
            if (path.parent.name!='native_autoface_fresh_complete_v2' or path.name!='NativeNeckBody_Static.cmo3'
                    or not prior.exists() or hashlib.sha256(prior.read_bytes()).hexdigest()!=cfg.get('prior_connection_receipt_sha256')):
                raise ValueError('Only the observed complete-lineage static connection repair is supported')
            if (path.parent/receipt_name).exists():raise ValueError('Static connection repair already recorded')
        elif prior.exists():raise ValueError('Connection run already recorded')
        objects={str(v.getId().getIdString()):v for v in source.getAllObjects()};k=j.JClass('com.live2d.cubism.doc.model.deformer.k').class_.getField('a').get(None)
        undo=edit.beginEdit('Connect native generated static hierarchy');records=[]
        for item in cfg['connections']:
            target=objects[item['id']];parent=objects[item['parent']]
            if len(target.getKeyforms())!=1 or len(parent.getKeyforms())!=1:raise ValueError('Connect static geometry before motion')
            invoke(k,'a',['com.live2d.cubism.doc.model.CModel','com.live2d.cubism.doc.model.ACParameterControllableSource','com.live2d.type.CDeformerGuid','com.live2d.undo.GroupUndo',j.JBoolean.class_,j.JBoolean.class_],[model,target,parent.getGuid(),undo,j.JBoolean(False),j.JBoolean(False)])
            source.updateModelInstances();records.append(item)
        end_edit();saved=save_model('NativeNeckBody_Static_Reconnected.cmo3' if reconnect else 'NativeBody_Connected.cmo3');result={'status':'static_native_hierarchy_connected','model':saved,'connections':records,'frozen_snapshot':freeze,'user_acceptance':False}
        if reconnect:result.update(technical_revision=2,prior_connection_receipt_sha256=cfg['prior_connection_receipt_sha256'])
        save_json(receipt_name,result);return result
    if body['phase']=='auto_deformers':
        receipt=path.parent/'native_body_deformer_receipt.json'
        if receipt.exists():raise ValueError('Native deformer run already recorded')
        before={str(v.getGuid()) for v in source.getAllDeformers()}
        classifier=j.JClass(P+'F')(model);prediction=invoke(classifier,'a',['java.util.Set'],[j.JClass('java.util.LinkedHashSet')()]);mapping=prediction.component1()
        predictions=[{'mesh_guid':str(e.getKey()),'native_category':str(e.getValue().name()),'label':str(invoke(e.getValue(),'a',[],[]))} for e in mapping.entrySet()]
        corrections=[]
        if cfg and cfg.get('verified_categories'):
            mapping=j.JClass('java.util.LinkedHashMap')(mapping)
            enums={str(v.name()):v for v in mapping.values().iterator().next().getDeclaringClass().getEnumConstants()}
            meshes={str(v.getId().getIdString()):v for v in source.getAllObjects() if str(v.getClass().getSimpleName())=='CArtMeshSource'}
            for ident,category in cfg['verified_categories'].items():
                if ident not in meshes or category not in enums:raise ValueError('Unknown verified mesh or whole-body category')
                guid=meshes[ident].getGuid()
                prior=mapping.put(guid,enums[category])
                corrections.append({'id':ident,'predicted':str(prior.name()) if prior is not None else None,'assigned':category})
        undo=edit.beginEdit('Native whole-body automatic deformers')
        creator=j.JClass(P+'B')(model,pack,edit);tree=j.JClass(P+'D')(mapping,creator,model,pack)
        tree.d();invoke(tree,'a',[j.JBoolean.class_],[j.JBoolean(False)]);source.updateModelInstances()
        category_field=tree.getClass().getDeclaredField('f');category_field.setAccessible(True);category_nodes=category_field.get(tree)
        category_deformers={}
        for entry in category_nodes.entrySet():
            deformer=invoke(entry.getValue(),'c',[],[])
            if deformer is not None:category_deformers[str(entry.getKey().name())]=str(deformer.getId().getIdString())
        # Native preview creation leaves the meshes in their previous parents.
        objects={str(v.getId().getIdString()):v for v in source.getAllObjects()};parenting=j.JClass('com.live2d.cubism.doc.model.deformer.k').class_.getField('a').get(None);attachments=[]
        for entry in mapping.entrySet():
            category=str(entry.getValue().name())
            if category not in category_deformers:continue
            target=next(v for v in source.getAllObjects() if v.getGuid().equals(entry.getKey()));parent=objects[category_deformers[category]]
            if len(target.getKeyforms())!=1 or len(parent.getKeyforms())!=1:raise ValueError('Native initial hierarchy must be static')
            invoke(parenting,'a',['com.live2d.cubism.doc.model.CModel','com.live2d.cubism.doc.model.ACParameterControllableSource','com.live2d.type.CDeformerGuid','com.live2d.undo.GroupUndo',j.JBoolean.class_,j.JBoolean.class_],[model,target,parent.getGuid(),undo,j.JBoolean(False),j.JBoolean(False)])
            source.updateModelInstances();attachments.append({'id':str(target.getId().getIdString()),'parent':str(parent.getId().getIdString()),'category':category})
        end_edit();saved=save_model('NativeBody_Deformers.cmo3')
        result={'status':'native_generated_connected_pending_visual_review','model':saved,'frozen_snapshot':freeze,'classifier':P+'F','generator':P+'D','predictions':predictions,'category_deformers':category_deformers,'native_attachments':attachments,'unclassified':[str(v) for v in prediction.component2()],'generated':[v for v in inventory() if v['guid'] not in before],'user_acceptance':False}
        if corrections:result['verified_categories']=corrections
        save_json(receipt.name,result);return result
    if body['phase']=='rotate3d':
        spec_path=Path(body['spec']).resolve()
        if not spec_path.is_relative_to(project/'rigging/config'):raise ValueError('Project stage spec required')
        cfg=json.loads(spec_path.read_text(encoding='utf-8-sig'))
        if cfg['frozen_snapshot']!=freeze or cfg['source_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest():raise ValueError('Stale generation spec')
        if (path.parent/'native_3d_receipt.json').exists():raise ValueError('3D generation already recorded')
        objects={str(v.getId().getIdString()):v for v in source.getAllObjects()};parameters={str(v.getId().getIdString()):v for v in model.getParameterSet().getParameters()}
        rows=[];edit.beginEdit('Native 3D rotation expression')
        for item in cfg['objects']:
            target=objects[item['id']]
            if len(target.getKeyforms())<3:raise ValueError('Prepare parameter keys before native generation to avoid interactive prompts')
            extension=j.JClass(R+'CRotate3DExtension')(target)
            previous=[v for v in target.getExtensions() if str(v.getClass().getName())==R+'CRotate3DExtension']
            if previous and not item.get('replace_existing',False):
                raise ValueError('Existing native rotation extension requires explicit replacement')
            if len(previous)>1:raise ValueError('Ambiguous duplicate native rotation extensions')
            for old in previous:target.getExtensions().remove(old)
            px,py=item['parameters'];extension.setMappedParameterGuid0(parameters[px].getGuid());extension.setMappedParameterGuid1(parameters[py].getGuid())
            cx,cy=item['pivot'];rx,ry=item['angle_limits'];z=item.get('z_offset',0);perspective=item.get('perspective',0)
            if not all(math.isfinite(v) for v in [cx,cy,rx,ry,z,perspective]) or max(abs(rx),abs(ry))>30:raise ValueError('Unbounded rotation settings')
            if px.startswith('ParamBody') and (abs(rx)>3 or abs(ry)>2):raise ValueError('Body limit exceeds current project policy')
            extension.setCenterX(cx);extension.setCenterY(cy);extension.setCameraX(cx);extension.setCameraY(cy)
            extension.setRotationRangeX(rx);extension.setRotationRangeY(ry);extension.setZOffset(z);extension.setPerspective(perspective)
            extension.setDepthEstimationEnabled(False);target.getExtensions().add(extension)
            model.getParameterSet().setDefaultValues();extension.updateKeyforms(pack);source.updateModelInstances()
            rows.append({'id':item['id'],'parameters':[px,py],'angle_limits':[rx,ry],'pivot':[cx,cy],'z_offset':z,'perspective':perspective,'keys_after':len(target.getKeyforms()),'replaced_extension_count':len(previous),'native_engine':R+'CRotate3DExtension.updateKeyforms','depth_mode':'plane_with_authored_offset'})
        end_edit();saved=save_model(cfg['output_name'])
        result={'status':'native_3d_keyforms_generated_pending_visual_review','model':saved,'objects':rows,'frozen_snapshot':freeze,'spec_sha256':hashlib.sha256(spec_path.read_bytes()).hexdigest(),'user_acceptance':False}
        save_json('native_3d_receipt.json',result);return result
    raise ValueError('Unknown bounded body phase')
