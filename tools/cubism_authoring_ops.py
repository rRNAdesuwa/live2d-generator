"""Version-scoped source creation and conservative hierarchy editing.

This works on new user-owned 5.3.04 documents. A native Editor reopen/export
and runtime proof are required independently of successful XML serialization.
"""
import copy,math,re,uuid
import xml.etree.ElementTree as ET
import numpy as np

def ref(doc,node,obj):
    if obj.get('xs.id') is None:raise ValueError('Expected a shared identity')
    doc.set_ref(node,obj)

def root_part(doc):
    return doc.source('__RootPart__')

def part_by_guid(doc,guid):
    found=[s for s in doc.sources if s.tag=='CPartSource' and doc.source_guid(s).get('uuid')==guid.get('uuid')]
    if len(found)!=1:raise ValueError('Unknown or duplicate owning part')
    return found[0]

def owner_part(doc,source):
    node=doc.named(source,'parentGuid')
    return part_by_guid(doc,doc.resolve(node)) if node is not None and node.tag!='null' else None

def deformer_parent_guid(doc,source):
    node=doc.named(source,'targetDeformerGuid','CDeformerGuid')
    if node is None:raise ValueError('Source does not have a deformer parent')
    return doc.resolve(node)

def by_deformer_guid(doc,guid):
    found=[s for s in doc.sources if s.tag in ('CRotationDeformerSource','CWarpDeformerSource') and doc.source_guid(s).get('uuid')==guid.get('uuid')]
    if len(found)!=1:raise ValueError('Parent is not an editable warp/rotation deformer')
    return found[0]

def remap_inline_ids(doc,node):
    mapping={e.get('xs.id'):doc.fresh_id() for e in node.iter() if e.get('xs.id')}
    for e in node.iter():
        e.attrib.pop('xs.idx',None)
        if e.get('xs.id'):e.set('xs.id',mapping[e.get('xs.id')])
        if e.get('xs.ref') in mapping:e.set('xs.ref',mapping[e.get('xs.ref')])
        if e.tag=='CExtensionGuid' and e.get('uuid'):e.set('uuid',str(uuid.uuid4()))

def direct_named(doc,owner,name):
    return next(e for e in owner if e.get('xs.n')==name)

def append_member(doc,part,guid):
    members=doc.field(part,'_childGuids')
    if any(doc.resolve(e).get('uuid')==guid.get('uuid') for e in members):raise ValueError('Duplicate part membership')
    ET.SubElement(members,guid.tag,{'xs.ref':guid.get('xs.id')});members.set('count',str(len(members)))

def set_parent_part(doc,source,new_part):
    if new_part.tag!='CPartSource':raise ValueError('Owning group must be a part')
    if source is new_part:raise ValueError('Part cannot own itself')
    cursor=new_part;seen=set()
    while cursor is not None:
        uid=doc.source_guid(cursor).get('uuid')
        if uid in seen or cursor is source:raise ValueError('Part ownership cycle')
        seen.add(uid);cursor=owner_part(doc,cursor)
    old=owner_part(doc,source)
    if old is None:raise ValueError('Root part cannot be reparented')
    if old is new_part:return []
    uid=doc.source_guid(source).get('uuid');members=doc.field(old,'_childGuids')
    matches=[e for e in members if doc.resolve(e).get('uuid')==uid]
    if len(matches)!=1:raise ValueError('Existing part membership is inconsistent')
    members.remove(matches[0]);members.set('count',str(len(members)))
    append_member(doc,new_part,doc.source_guid(source))
    ref(doc,doc.named(source,'parentGuid','CPartGuid'),doc.source_guid(new_part))
    return [{'property':'parent_part','before':doc.source_id(old),'after':doc.source_id(new_part)}]

def default_form(doc,source,op):
    if 'template_parameters' in op:return doc.select_forms(source,op['template_parameters'])[0]
    matches=[]
    for params,form in doc.forms(source):
        if all(math.isclose(v,float(doc.field(doc.parameters[pid],'defaultValue').text),abs_tol=1e-6) for pid,v in params.items()):matches.append(form)
    if len(matches)!=1:raise ValueError('Template has no unique keyform at its defaults; specify template_parameters')
    return matches[0]

def install_single_form(doc,node,template_form):
    form=copy.deepcopy(template_form);remap_inline_ids(doc,form)
    guid=doc.shared_object('CFormGuid',{'uuid':str(uuid.uuid4()),'note':doc.label(node) or ''})
    ref(doc,doc.named(form,'guid','CFormGuid'),guid)
    ref(doc,doc.named(form,'_source'),node)
    position=next((e for e in form if e.get('xs.n')=='positions'),None)
    if position is not None and position.get('xs.ref'):
        resolved=copy.deepcopy(doc.resolve(position));resolved.attrib={'xs.n':'positions','count':resolved.get('count')}
        form.remove(position);form.append(resolved)
    forms=doc.field(node,'keyforms')
    # New clones do not retain old form identities or their old parameter grid.
    for e in list(forms):forms.remove(e)
    forms.set('count','1');forms.append(form)
    grid=doc.named(node,'keyformGridSource','KeyformGridSource');grid.clear();grid.set('xs.n','keyformGridSource')
    on_grid=ET.SubElement(grid,'array_list',{'xs.n':'keyformsOnGrid','count':'1'})
    entry=ET.SubElement(on_grid,'KeyformOnGrid')
    access=ET.SubElement(entry,'KeyformGridAccessKey',{'xs.n':'accessKey'})
    ET.SubElement(access,'array_list',{'xs.n':'_keyOnParameterList','count':'0'})
    ET.SubElement(entry,'CFormGuid',{'xs.n':'keyformGuid','xs.ref':guid.get('xs.id')})
    ET.SubElement(grid,'array_list',{'xs.n':'keyformBindings','count':'0'})
    return form

def create_source(doc,op,tag):
    allowed={'op','id','name','parent','part','template','template_parameters','origin','angle','scale','rect','divisions','bezier'}
    if set(op)-allowed:raise ValueError('Unknown source creation option')
    identifier=op['id']
    if not isinstance(identifier,str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',identifier):raise ValueError('New source ID must be portable ASCII')
    if any(doc.source_id(s)==identifier or doc.label(s)==op.get('name',identifier) for s in doc.sources):raise ValueError('New source ID/name is already in use')
    candidates=[s for s in doc.sources if s.tag==tag]
    template=doc.source(op['template']) if op.get('template') else (candidates[0] if candidates else None)
    if template is None or template.tag!=tag:raise ValueError('A matching source template is required')
    initial=default_form(doc,template,op)
    node=copy.deepcopy(template);remap_inline_ids(doc,node)
    if node.get('xs.id') is None:node.set('xs.id',doc.fresh_id())
    # Original-shape caches must not be copied from the unrelated template.
    extensions=doc.named(node,'_extensions','carray_list')
    for child in list(extensions):extensions.remove(child)
    extensions.set('count','0')
    morph=doc.named(node,'keyformMorphTargetSet','KeyFormMorphTargetSet')
    for item in morph.iter('carray_list'):
        for child in list(item):item.remove(child)
        item.set('count','0')
    doc.named(node,'localName','s').text=op.get('name',identifier)
    doc.named(node,'isVisible','b').text='true';doc.named(node,'isLocked','b').text='false'
    id_tag='CPartId' if tag=='CPartSource' else 'CDeformerId'
    guid_tag='CPartGuid' if tag=='CPartSource' else 'CDeformerGuid'
    identity=doc.shared_object(id_tag,{'idstr':identifier})
    guid=doc.shared_object(guid_tag,{'uuid':str(uuid.uuid4()),'note':identifier})
    ref(doc,doc.named(node,'id',id_tag),identity);ref(doc,doc.named(node,'guid',guid_tag),guid)
    part=doc.source(op['part']) if op.get('part') else root_part(doc)
    if tag=='CPartSource':
        part=doc.source(op['parent']) if op.get('parent') else root_part(doc)
        children=doc.field(node,'_childGuids')
        for e in list(children):children.remove(e)
        children.set('count','0')
        parent_ref=doc.named(node,'parentGuid');parent_ref.tag='CPartGuid';ref(doc,parent_ref,doc.source_guid(part))
    else:
        if not op.get('parent'):raise ValueError('New deformer requires an explicit existing parent')
        parent=doc.source(op['parent'])
        if parent.tag not in ('CRotationDeformerSource','CWarpDeformerSource'):raise ValueError('Unsupported parent deformer type')
        ref(doc,doc.named(node,'targetDeformerGuid','CDeformerGuid'),doc.source_guid(parent))
        ref(doc,doc.named(node,'parentGuid','CPartGuid'),doc.source_guid(part))
    if part.tag!='CPartSource':raise ValueError('Owning group must be a part')
    # Add the definition before resolving its newly remapped local references.
    doc.root.find('shared').append(node);doc.refresh_index()
    form=install_single_form(doc,node,initial)
    if tag=='CRotationDeformerSource':
        origin=np.asarray(op.get('origin',[0,0]),dtype=float)
        angle=float(op.get('angle',0));scale=float(op.get('scale',1))
        if origin.shape!=(2,) or not np.all(np.isfinite(origin)) or not math.isfinite(angle) or not math.isfinite(scale) or scale<=0:raise ValueError('Invalid rotation origin/angle/scale')
        for key,value in {'originX':origin[0],'originY':origin[1],'angle':angle,'scale':scale,'isReflectX':'false','isReflectY':'false'}.items():form.set(key,str(value))
        doc.field(node,'baseAngle').text='0.0'
    elif tag=='CWarpDeformerSource':
        rect=np.asarray(op['rect'],dtype=float);divisions=op.get('divisions',[12,8])
        if rect.shape!=(4,) or not np.all(np.isfinite(rect)) or np.any(rect[2:]<=0):raise ValueError('Warp rect is [x,y,width,height] in parent-local coordinates')
        if len(divisions)!=2 or any(not isinstance(v,int) or not 1<=v<=32 for v in divisions):raise ValueError('Warp subdivisions must be integers 1..32')
        col,row=divisions
        doc.field(node,'col').text=str(col);doc.field(node,'row').text=str(row);doc.field(node,'isQuadTransform').text='true'
        if 'bezier' in op:
            bezier=op['bezier']
            if len(bezier)!=2 or any(not isinstance(v,int) or v<1 for v in bezier) or [4*bezier[0],4*bezier[1]]!=divisions:
                raise ValueError('This verified Bezier layout needs four fine-grid subdivisions per Bezier division')
            old_extensions=doc.named(template,'_extensions','carray_list')
            for old_extension in old_extensions:
                if old_extension.tag!='CWarpDeformerBezierExtension':continue
                extension=copy.deepcopy(old_extension);remap_inline_ids(doc,extension)
                ref(doc,doc.named(extension,'_owner'),node)
                if int(doc.field(extension,'editLevel').text)==2:
                    doc.field(extension,'bezierCol').text=str(bezier[0]);doc.field(extension,'bezierRow').text=str(bezier[1])
                extensions.append(extension)
            if len(extensions)!=2:raise ValueError('Template must contain the two native Bezier editing extensions')
            extensions.set('count',str(len(extensions)))
        points=np.array([[rect[0]+rect[2]*x/col,rect[1]+rect[3]*y/row] for y in range(row+1) for x in range(col+1)])
        position=doc.field(form,'positions');position.set('count',str(points.size));position.text=' '.join(f'{v:.10g}' for v in points.ravel())
    else:
        doc.field(form,'opacity').text='1.0';doc.field(form,'drawOrder').text='500'
        doc.field(node,'isSketch').text='false';doc.field(node,'useOffscreen').text='false'
    set_tag='CPartSourceSet' if tag=='CPartSource' else 'CDeformerSourceSet'
    owner=next(e for e in doc.root.iter(set_tag) if not e.get('xs.ref'));members=doc.field(owner,'_sources')
    ET.SubElement(members,tag,{'xs.ref':node.get('xs.id')});members.set('count',str(len(members)))
    append_member(doc,part,guid);doc.sources.append(node);doc.refresh_index();doc.validate_references()
    return [{'property':'created_source','type':tag,'id':identifier,'parent':op.get('parent'),'part':doc.source_id(part)}]

def static_frame(doc,source):
    forms=doc.forms(source)
    if len(forms)!=1 or forms[0][0]:raise ValueError('Preserving reparent requires newly inserted static frames; author their parameter keys afterwards')
    form=forms[0][1];matrix=np.eye(3)
    if source.tag=='CRotationDeformerSource':
        parent_guid=deformer_parent_guid(doc,source)
        parent=next((s for s in doc.sources if s.tag in ('CRotationDeformerSource','CWarpDeformerSource')
            and doc.source_guid(s).get('uuid')==parent_guid.get('uuid')),None)
        if parent is not None and parent.tag=='CWarpDeformerSource':
            raise ValueError('A rotation directly below a warp has native pixel-scale coordinates; use cubism_native_hierarchy.py for preserving reparenting')
        if form.get('isReflectX')=='true' or form.get('isReflectY')=='true':raise ValueError('Reflected insertion frames are not supported')
        a=math.radians(float(form.get('angle'))+float(doc.field(source,'baseAngle').text));scale=float(form.get('scale'))
        if scale<=0:raise ValueError('Singular insertion frame')
        matrix[:2,:2]=scale*np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
        matrix[:2,2]=[float(form.get('originX')),float(form.get('originY'))]
    elif source.tag=='CWarpDeformerSource':
        col=int(doc.field(source,'col').text);row=int(doc.field(source,'row').text)
        points=np.fromstring(doc.field(form,'positions').text,sep=' ').reshape(-1,2)
        units=np.array([[x/col,y/row,1] for y in range(row+1) for x in range(col+1)])
        fitted=np.linalg.lstsq(units,points,rcond=None)[0]
        if np.max(np.abs(units@fitted-points))>1e-6:raise ValueError('New warp must be an affine regular frame before reparenting')
        matrix[:2,:]=fitted.T
    else:raise ValueError('Unsupported insertion frame')
    if abs(np.linalg.det(matrix[:2,:2]))<1e-12:raise ValueError('Singular insertion frame')
    return matrix

def reparent_preserve(doc,source,new_parent):
    if source.tag=='CPartSource':raise ValueError('Parts have ownership, not a deformer parent')
    old_guid=deformer_parent_guid(doc,source);target_guid=doc.source_guid(new_parent)
    if old_guid.get('uuid')==target_guid.get('uuid'):return []
    relative=np.eye(3);cursor=new_parent;seen=set()
    while True:
        uid=doc.source_guid(cursor).get('uuid')
        if uid in seen or uid==doc.source_guid(source).get('uuid'):raise ValueError('Deformer hierarchy cycle')
        seen.add(uid);relative=static_frame(doc,cursor)@relative
        guid=deformer_parent_guid(doc,cursor)
        if guid.get('uuid')==old_guid.get('uuid'):break
        cursor=by_deformer_guid(doc,guid)
    inverse=np.linalg.inv(relative)
    if source.tag=='CRotationDeformerSource':
        linear=relative[:2,:2];sx=np.linalg.norm(linear[:,0]);sy=np.linalg.norm(linear[:,1])
        if np.linalg.det(linear)<=0 or not math.isclose(sx,sy,rel_tol=1e-7) or abs(np.dot(linear[:,0],linear[:,1]))>1e-7*sx*sy:
            raise ValueError('Rotation reparenting requires a positive uniform similarity frame')
        angle=math.degrees(math.atan2(linear[1,0],linear[0,0]))
        for _,form in doc.forms(source):
            origin=inverse@np.array([float(form.get('originX')),float(form.get('originY')),1])
            form.set('originX',f'{origin[0]:.10g}');form.set('originY',f'{origin[1]:.10g}')
            form.set('angle',f'{float(form.get("angle"))-angle:.10g}');form.set('scale',f'{float(form.get("scale"))/sx:.10g}')
    elif source.tag in ('CArtMeshSource','CWarpDeformerSource'):
        for _,form in doc.forms(source):
            node=doc.field(form,'positions');points=np.fromstring(node.text,sep=' ').reshape(-1,2)
            converted=np.c_[points,np.ones(len(points))]@inverse[:2,:].T
            # Detach shared data so unrelated forms and original-shape caches
            # cannot be mutated by changing this keyform's coordinate frame.
            original=next(e for e in form if e.get('xs.n')=='positions')
            form.remove(original);ET.SubElement(form,'float-array',{'xs.n':'positions','count':str(converted.size)}).text=' '.join(f'{v:.10g}' for v in converted.ravel())
    else:raise ValueError('Unsupported source type')
    ref(doc,doc.named(source,'targetDeformerGuid','CDeformerGuid'),target_guid)
    return [{'property':'parent_deformer','after':doc.source_id(new_parent),'coordinate_map_old_to_new':inverse[:2,:].tolist(),'forms_preserved':len(doc.forms(source))}]

def apply_authoring(doc,op):
    kind=op['op']
    if kind in ('create_rotation','create_warp','create_part'):
        return create_source(doc,op,{'create_rotation':'CRotationDeformerSource','create_warp':'CWarpDeformerSource','create_part':'CPartSource'}[kind])
    if kind=='set_part_stack':
        if set(op)-{'op','target','front_to_back'}:raise ValueError('Unknown part stack option')
        part=doc.source(op['target'])
        if part.tag!='CPartSource':raise ValueError('Stack target must be a part')
        members=doc.field(part,'_childGuids');current={doc.resolve(e).get('uuid'):e for e in members}
        requested=[doc.source_guid(doc.source(name)).get('uuid') for name in op['front_to_back']]
        if len(requested)!=len(set(requested)) or len(requested)!=len(current) or set(requested)!=set(current):
            raise ValueError('front_to_back must list every direct member exactly once')
        for e in list(members):members.remove(e)
        for uid in requested:members.append(current[uid])
        return [{'property':'part_stack_front_to_back','members':op['front_to_back']}]
    if set(op)-{'op','target','parent'}:raise ValueError('Unknown hierarchy option')
    source=doc.source(op['target']);parent=doc.source(op['parent'])
    if kind=='set_parent_part':return set_parent_part(doc,source,parent)
    if kind=='reparent_preserve':return reparent_preserve(doc,source,parent)
    raise ValueError('Unsupported authoring operation')
