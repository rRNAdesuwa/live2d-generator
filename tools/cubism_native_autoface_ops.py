"""Bounded access to the installed Cubism 5.3.04 automatic facial-motion engine.

Uses the very same native creation, ONNX motion calculators and corner generator
as its dialog. It omits notification dialogs, not the generator's algorithms.
"""
from pathlib import Path
import hashlib,json

P='com.live2d.cubism.doc.model.deformer.autoface.'
REVIEWER_TOOLS={'image_gen.imagegen','dsh.session_image_review'}
CREATE=['FACE','LEFT_EYE','RIGHT_EYE','LEFT_EYE_BALL','RIGHT_EYE_BALL','LEFT_BROW','RIGHT_BROW','LEFT_EAR','RIGHT_EAR','MOUTH','NOSE']
SLIDER_GROUPS={'FACE','EYE','BROW','EAR','MOUTH','NOSE_MINUS','NOSE_PLUS'}
PHASE_OUTPUTS={
    'motion': ('NativeAutoFace_Bound.cmo3','native_motion_receipt.json'),
    'cardinals': ('NativeAutoFace_Cardinals.cmo3','native_cardinal_receipt.json'),
    'corners': ('NativeAutoFace_Corners.cmo3','native_corner_receipt.json'),
}

def eye_follow_plan(parents, meshes, parts, static):
    """Keep the original gaze branch inside its own moving eye before AutoFace authors XY."""
    def path(identifier):
        chain=[]
        while identifier is not None:
            if identifier in chain:
                raise ValueError('Cycle in the original eye hierarchy')
            chain.append(identifier)
            identifier=parents[identifier]
        return chain

    mesh_paths={item:path(item) for item in meshes}
    plans={}
    for side in ('LEFT','RIGHT'):
        eye=parts[side+'_EYE'][0]['id']
        ball=parts[side+'_EYE_BALL'][0]['id']
        ball_path=path(ball)
        material={item for item,chain in mesh_paths.items() if ball in chain}
        lids={item for item,chain in mesh_paths.items() if eye in chain} - material
        if not material or not lids:
            raise ValueError(f'{side}: assign the iris and eye opening to their registered native parts before binding')
        record={'eye':eye,'eyeball':ball,'iris_materials':sorted(material),'eye_materials':sorted(lids)}
        if eye in ball_path:
            plans[side]=dict(record,status='already_nested')
            continue
        eye_path=path(eye)
        if ball in eye_path:
            raise ValueError(f'{side}: the whole eye cannot descend from its gaze control')
        common=next((item for item in ball_path if item in eye_path),None)
        branch=ball
        for candidate in ball_path[1:]:
            if candidate==common or any(candidate in mesh_paths[m] for m in meshes-material):
                break
            branch=candidate
        # Moving an exclusive subtree preserves all of its gaze descendants and keys.
        # Any transforms it stops inheriting or newly inherits must be neutral static
        # frames at this pre-cardinal step, apart from its new whole-eye anchor.
        removed=path(parents[branch])
        added=eye_path
        for route in (removed,added):
            for item in route:
                if item==common:
                    break
                if item not in static:
                    raise ValueError(f'{side}: preserve the animated ancestor {item} when registering the gaze branch')
        plans[side]=dict(record,status='nest_gaze_branch',branch=branch,previous_parent=parents[branch])
    return plans


def apply(j,ctrl,body,out):
    doc=ctrl.getCurrentDoc();ctx=ctrl.getCurrentViewContext()
    if not doc or not ctx:raise ValueError('A test modeling document must be open')
    path=Path(str(doc.getFile())).resolve()
    root=Path(__file__).resolve().parents[1]
    if not path.is_relative_to(root/'workspace') or not path.parent.name.startswith('native_autoface_'):
        raise ValueError('Only the separately prepared native-autoface experiment may be modified')
    from frozen_docs import verify_frozen_docs
    freeze=verify_frozen_docs()
    phase=body['phase'];cfg=None
    if body.get('spec'):
        spec_path=Path(body['spec']).resolve();project=root/'workspace'/path.relative_to(root/'workspace').parts[0]
        if not spec_path.is_relative_to(project/'rigging/config'):raise ValueError('Project stage plan required')
        cfg=json.loads(spec_path.read_text(encoding='utf-8-sig'))
        if (cfg['frozen_snapshot']!=freeze or Path(cfg['source']).resolve()!=path or cfg['source_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest()
                or cfg['phase']!=phase):raise ValueError('Stale facial operation plan')
    model=ctx.getModel();source=doc.getModelSource();edit=doc.getEditMode_modeling();pack=doc.getCompletePack()
    def save_json(name,value):(path.parent/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    def singleton(name):return j.JClass(name).class_.getField('a').get(None)
    def invoke(owner,name,types,args):
        m=owner.getClass().getDeclaredMethod(name,*[j.JClass(t).class_ if isinstance(t,str) else t for t in types])
        m.setAccessible(True);return m.invoke(owner,*args)
    def end_edit():
        methods=[m for m in edit.getClass().getMethods() if str(m.getName())=='endEdit']
        for m in methods:
            types=[str(t.getName()) for t in m.getParameterTypes()]
            if len(types)==2 and types[0]=='boolean':m.invoke(edit,j.JBoolean(False),None);return
            if len(types)==0:m.invoke(edit);return
        raise ValueError('Unexpected native endEdit interface: '+str([str(m) for m in methods]))
    def save_model(name):
        target=path.parent/name
        if target.exists():raise FileExistsError(target)
        source.updateModelInstances();model.getParameterSet().setDefaultValues()
        ctx.getCameraManager().repaintCanvas();getattr(ctrl,'forceRepaintCanvas$cubism')()
        if not source.saveModel(j.JClass('java.io.File')(str(target)),False):raise RuntimeError('Native save failed')
        return {'path':str(target),'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
    if body['phase']=='inspect':
        return {'edit_class':str(edit.getClass().getName()),'edit_methods':[str(m) for m in edit.getClass().getMethods() if str(m.getName()) in ['beginEdit','endEdit']],
                'deformers':[{'id':str(v.getId().getIdString()),'name':str(v.getLocalName()),'part':str(v.getParent().getId().getIdString()),'keys':len(v.getKeyforms())} for v in source.getAllDeformers()]}
    if body['phase']=='attach_hair':
        objects={str(v.getId().getIdString()):v for v in source.getAllObjects()}
        created=json.loads((path.parent/'native_create_receipt.json').read_text(encoding='utf-8'))
        parent=objects[created['parts']['FACE'][0]['id']]
        if len(parent.getKeyforms())!=1 or len(parent.getKeyformGridSource().getKeyformBindings()):raise ValueError('Attach to the saved static face deformer before generating motion')
        undo=edit.beginEdit('Attach front hair, back hair and headwear to the head')
        records=[]
        for identifier in ['Native_hair_front','Native_hair_back','Native_headwear']:
            target=objects[identifier]
            if len(target.getKeyforms())!=1:raise ValueError('Expected static original hair geometry')
            before=str(target.getTargetDeformerGuid())
            invoke(singleton('com.live2d.cubism.doc.model.deformer.k'),'a',
                   ['com.live2d.cubism.doc.model.CModel','com.live2d.cubism.doc.model.ACParameterControllableSource','com.live2d.type.CDeformerGuid','com.live2d.undo.GroupUndo',j.JBoolean.class_,j.JBoolean.class_],
                   [model,target,parent.getGuid(),undo,j.JBoolean(False),j.JBoolean(False)])
            source.updateModelInstances()
            records.append({'id':identifier,'previous_parent':before,'parent':str(parent.getId().getIdString()),'native_preserving_reparent':True})
        end_edit();saved=save_model('NativeAutoFace_Hair_Static.cmo3')
        result={'status':'hair_attached_to_native_face_deformer','meshes':records,'model':saved,'source_pixels_modified':False}
        save_json('hair_follow_receipt.json',result);return result
    if body['phase']=='create':
        if (path.parent/'native_create_receipt.json').exists():raise ValueError('Creation already recorded')
        parts={str(v.getId().getIdString()):v for v in source.getAllObjects() if str(v.getClass().getName()).endswith('CPartSource')}
        mapping=j.JClass('java.util.LinkedHashMap')();U=j.JClass(P+'U');undo_type='com.live2d.undo.GroupUndo'
        optional={'LEFT_EAR','RIGHT_EAR','NOSE'}
        missing=[label for label in CREATE if 'Part_'+label not in parts]
        if set(missing)-optional:raise ValueError('Missing required facial parts: '+', '.join(missing))
        for idx,label in enumerate(CREATE):
            if label not in missing:mapping.put(U.values()[idx],parts['Part_'+label])
        creator=j.JClass(P+'d')(pack,model,edit,mapping,j.JClass('java.util.LinkedHashMap')())
        undo=edit.beginEdit('Native automatic face-deformer test');record={}
        for idx,label in enumerate(CREATE):
            if label in missing:continue
            before={str(v.getGuid()) for v in source.getAllDeformers()}
            invoke(creator,'a',[P+'U',undo_type],[U.values()[idx],undo])
            source.updateModelInstances()
            added=[v for v in source.getAllDeformers() if str(v.getGuid()) not in before]
            record[label]=[{'id':str(v.getId().getIdString()),'guid':str(v.getGuid()),'name':str(v.getLocalName())} for v in added]
        end_edit();saved=save_model('NativeAutoFace_Static.cmo3')
        result={'status':'native_automatic_deformers_created','parts':record,'model':saved,'creation_engine':P+'d','divisions':[5,5],'bezier':[2,2],'source_pixels_modified':False}
        if missing:result['excluded_motion_parts']=missing
        save_json('native_create_receipt.json',result);return result
    if phase in PHASE_OUTPUTS:
        model_name,receipt_name=PHASE_OUTPUTS[phase]
        for name in (model_name,receipt_name):
            if (path.parent/name).exists():raise FileExistsError(path.parent/name)
        creation_bytes=(path.parent/'native_create_receipt.json').read_bytes()
        created=json.loads(creation_bytes)
        if phase!='motion':
            if cfg is None or cfg.get('schema')!='cubism-native-face-phase/1':
                raise ValueError('A versioned project phase plan is required')
            if cfg['creation_receipt_sha256']!=hashlib.sha256(creation_bytes).hexdigest():
                raise ValueError('Creation receipt differs from the phase plan')
        sources={str(v.getId().getIdString()):v for v in source.getAllDeformers()}
        V=j.JClass(P+'V');mapping=j.JClass('java.util.LinkedHashMap')()
        targets={}
        for category in V.values():
            label=str(category.name())
            if label in created.get('excluded_motion_parts',[]):continue
            target=sources[created['parts'][label][0]['id']]
            targets[label]=target
            mapping.put(category,target.getGuid())
        params={str(v.getId().getIdString()):v for v in model.getParameterSet().getParameters()}
        if phase!='motion':
            if not {'FACE','LEFT_EYE','RIGHT_EYE','LEFT_BROW','RIGHT_BROW','MOUTH'}<=targets.keys():
                raise ValueError('All six required face targets must be mapped')
            for axis in ('X','Y'):
                definition=params['ParamAngle'+axis].getSource()
                if [float(definition.getMinValue()),float(definition.getDefaultValue()),float(definition.getMaxValue())]!=[-30,0,30]:
                    raise ValueError('Native facial axes must have range and default -30,0,+30')
            bindings=0 if phase=='cardinals' else 2
            for target in targets.values():
                if len(target.getKeyforms())!=(1 if phase=='cardinals' else 9) or len(target.getKeyformGridSource().getKeyformBindings())!=bindings:
                    raise ValueError('Unexpected native grid on '+str(target.getId().getIdString()))
        eye_follow={}
        if phase!='corners':
            meshes={str(m.getId().getIdString()):m for m in source.getAllArtMeshes()}
            guid_ids={str(v.getGuid()):k for k,v in sources.items()}
            nodes={**sources,**meshes}
            parent_ids={k:guid_ids.get(str(v.getTargetDeformerGuid())) for k,v in nodes.items()}
            static={k for k,v in sources.items() if len(v.getKeyforms())==1 and not len(v.getKeyformGridSource().getKeyformBindings())}
            eye_follow=eye_follow_plan(parent_ids,set(meshes),created['parts'],static)
            updates=[row for row in eye_follow.values() if row['status']=='nest_gaze_branch']
            if updates:
                model.getParameterSet().setDefaultValues()
                source.updateModelInstances()
                undo=edit.beginEdit('Register the gaze controls inside each moving eye')
                try:
                    for row in updates:
                        branch,eye=sources[row['branch']],sources[row['eye']]
                        invoke(singleton('com.live2d.cubism.doc.model.deformer.k'),'a',
                               ['com.live2d.cubism.doc.model.CModel','com.live2d.cubism.doc.model.ACParameterControllableSource',
                                'com.live2d.type.CDeformerGuid','com.live2d.undo.GroupUndo',j.JBoolean.class_,j.JBoolean.class_],
                               [model,branch,eye.getGuid(),undo,j.JBoolean(False),j.JBoolean(False)])
                        source.updateModelInstances()
                        if not branch.getTargetDeformerGuid().equals(eye.getGuid()):
                            raise ValueError('Native preserving reparent failed on '+row['branch'])
                finally:
                    end_edit()
        face_set=j.JClass(P+'T')(model,mapping,params['ParamAngleX'],params['ParamAngleY'])
        if phase=='corners':
            review_path=Path(cfg['cardinal_review']['path']).resolve()
            if not review_path.is_relative_to(project/'rigging/config'):
                raise ValueError('Cardinal review must be within the project configuration')
            review_bytes=review_path.read_bytes()
            if hashlib.sha256(review_bytes).hexdigest()!=cfg['cardinal_review']['sha256']:
                raise ValueError('Cardinal review differs from the phase plan')
            review=json.loads(review_bytes)
            if (review['stage'],review['status'],review['model_sha256'])!=('cardinals','passed',cfg['source_sha256']):
                raise ValueError('Cardinal frames for this model have not passed review')
            # The reviewer identity is an interface, not a fixed product: a session that has the
            # built-in ImageGen records image_gen.imagegen, and a session without it records the
            # image-model review it actually performed. Both must bind the same real artifacts.
            if review['imagegen']['tool'] not in REVIEWER_TOOLS:
                raise ValueError('Cardinal review must record the image-model review that was actually performed: '+str(review['imagegen']['tool']))
            for artifact in (review['audit'],review['imagegen']['input'],review['imagegen']['output']):
                file=Path(artifact['path']).resolve()
                if not file.is_relative_to(review_path.parent) or hashlib.sha256(file.read_bytes()).hexdigest()!=artifact['sha256']:
                    raise ValueError('Cardinal review evidence differs from its receipt')
        else:
            if phase=='motion':
                level=int(body.get('motion_level',10))
                if not 1<=level<=10:raise ValueError('Native facial motion level outside 1..10')
                defaults={name:level for name in SLIDER_GROUPS}
                settings={axis:{'shift':defaults,'deformation':defaults} for axis in ('X','Y')}
            else:
                settings=cfg['settings']
                if set(settings)!={'X','Y'}:
                    raise ValueError('Set both axes explicitly')
                for pair in settings.values():
                    if set(pair)!={'shift','deformation'}:
                        raise ValueError('Set shift and deformation independently')
                    for values in pair.values():
                        if set(values)!=SLIDER_GROUPS or any(type(v) is not int or not 0<=v<=25 for v in values.values()):
                            raise ValueError('Set each native slider group to an integer in 0..25')
        generators=[]
        for axis in (() if phase=='corners' else ('X','Y')):
            levels=[]
            for mode in ('shift','deformation'):
                mapped=j.JClass('java.util.LinkedHashMap')()
                for value in j.JClass(P+'ae').values():
                    mapped.put(value,j.JInt(settings[axis][mode][str(value.name())]))
                levels.append(mapped)
            generator=j.JClass(P+'G')(model,edit,face_set,axis=='X')
            sliders=invoke(singleton(P+'y'),'a',[P+'G','com.live2d.cubism.doc.modeling.CModelingEditMode_Main','java.util.Map','java.util.Map'],[generator,edit,*levels])
            manipulators=invoke(singleton(P+'N'),'a',['java.util.Map',P+'T',j.JBoolean.class_],[sliders,face_set,j.JBoolean(axis=='X')])
            if len(manipulators)==0:raise RuntimeError('Native ONNX calculator returned no movements')
            for field,value in [('f',sliders),('g',manipulators)]:
                f=generator.getClass().getDeclaredField(field);f.setAccessible(True);f.set(generator,value)
            undo=edit.beginEdit('Native automatic face angle '+axis)
            if not invoke(face_set,'a',['com.live2d.undo.GroupUndo'],[undo]):raise RuntimeError('Native key initialization failed')
            invoke(generator,'a',[j.JArray(V).class_,'com.live2d.undo.GroupUndo'],[V.values(),undo])
            end_edit();generators.append({'axis':axis,'native_calculators':len(manipulators)})
        if phase!='cardinals':
            corners=j.JClass(P+'A')(model,edit,face_set);undo=edit.beginEdit('Native automatic facial corners')
            invoke(corners,'a',['com.live2d.undo.GroupUndo'],[undo]);end_edit()
        saved=save_model(model_name)
        if phase!='motion':
            result={'status':'native_'+phase+'_generated','phase':phase,'model':saved,'axes':generators,
                    'engines':[P+'A'] if phase=='corners' else [P+'G',P+'N'],
                    'targets':{label:str(target.getId().getIdString()) for label,target in targets.items()},
                    'phase_spec_sha256':hashlib.sha256(spec_path.read_bytes()).hexdigest(),'source_sha256':cfg['source_sha256'],
                    'source_pixels_modified':False,'visual_acceptance':False}
            if phase=='cardinals':
                result['settings']=settings
                result['eye_follow']=eye_follow
            save_json(receipt_name,result);return result
        result={'status':'native_automatic_facial_motion_generated','model':saved,'engines':[P+'G',P+'N',P+'A'],'axes':generators,'shift_level':level,'deformation_level':level,'eye_follow':eye_follow,
                'source_pixels_modified':False,'independent_direction_crossfade':False,'visual_acceptance':False,
                'hair_follows_head':(path.parent/'hair_follow_receipt.json').exists(),
                'limitation':'Hair follows the generated face warp; inspect large-angle extrapolation and ear/hair alignment.' if (path.parent/'hair_follow_receipt.json').exists() else 'Native facial generator targets face, eyes, brows, ears, nose and mouth. Hair remains static in this isolated default-feature comparison.'}
        save_json(receipt_name,result);return result
    raise ValueError('Unknown bounded native facial-motion phase')
