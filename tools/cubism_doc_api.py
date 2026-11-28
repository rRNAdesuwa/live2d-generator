"""Small offline editing API for the verified Cubism 5.3.04 document schema.

Inputs and outputs are user-owned CMO3 documents. Edits are written to a new
file without overwriting; installed code, licensing and frozen documents are untouched.
An accepted XML graph is not proof of an accepted Editor or runtime model.
"""
from pathlib import Path
import argparse,copy,hashlib,itertools,json,math,re,uuid
import xml.etree.ElementTree as ET
import numpy as np
from cubism_archive import read_archive

SOURCE_IDENTITIES={
    'CArtMeshSource':('CDrawableId','CDrawableGuid'),
    'CWarpDeformerSource':('CDeformerId','CDeformerGuid'),
    'CRotationDeformerSource':('CDeformerId','CDeformerGuid'),
    'CPartSource':('CPartId','CPartGuid'),
}
SOURCE_TAGS=tuple(SOURCE_IDENTITIES)

# A freshly imported PSD has no bound parameters, so its native XML header does
# not import these classes. Merely adding tags/IDs passes graph checks but the
# native reader cannot allocate the unimported binding objects. Existing rigged
# fixtures already had the imports and did not expose this bootstrap case.
AUTHORING_IMPORTS={
    'InterpolationType':'com.live2d.cubism.doc.model.interpolator.InterpolationType',
    'KeyOnParameter':'com.live2d.cubism.doc.model.interpolator.KeyOnParameter',
    'KeyformBindingSource':'com.live2d.cubism.doc.model.interpolator.KeyformBindingSource',
    'ExtendedInterpolationType':'com.live2d.cubism.doc.model.interpolator.extendedInterpolation.ExtendedInterpolationType',
}

class ModelDocument:
    def __init__(self,path):
        self.path=Path(path)
        self.archive=read_archive(self.path)
        xml=self.archive.get('main.xml')
        self.prefix=xml[:xml.index(b'<root ')]
        self.root=ET.fromstring(xml)
        if self.root.get('fileFormatVersion')!='503040001':
            raise ValueError('Only the locally verified 5.3.04 schema 503040001 is admitted')
        self.ids={e.get('xs.id'):e for e in self.root.iter() if e.get('xs.id')}
        self.sources=[e for e in self.root.iter() if e.tag in SOURCE_TAGS and not e.get('xs.ref')]
        self.parameters={}
        self.parameter_guids={}
        for e in self.root.iter('CParameterSource'):
            if e.get('xs.ref'):continue
            pid=self.field(e,'id').get('idstr')
            guid=self.field(e,'guid').get('uuid')
            if pid in self.parameters:raise ValueError('Duplicate parameter ID '+pid+'; repair template-import duplicates before editing')
            if guid in self.parameter_guids:raise ValueError('Duplicate parameter GUID '+guid)
            self.parameters[pid]=e;self.parameter_guids[guid]=pid
        self.validate_references()

    def refresh_index(self):
        self.ids={e.get('xs.id'):e for e in self.root.iter() if e.get('xs.id')}

    def fresh_id(self):
        if not hasattr(self,'_next_id'):
            self._next_id=1+max((int(v[1:]) for v in self.ids if re.fullmatch(r'#\d+',v)),default=0)
        value=f'#{self._next_id}';self._next_id+=1
        return value

    def shared_object(self,tag,attributes=None):
        obj=ET.SubElement(self.root.find('shared'),tag,{'xs.id':self.fresh_id(),**(attributes or {})})
        self.ids[obj.get('xs.id')]=obj
        return obj

    @staticmethod
    def set_ref(node,obj):
        name=node.get('xs.n');node.clear()
        if name is not None:node.set('xs.n',name)
        node.set('xs.ref',obj.get('xs.id'))

    def create_parameter(self,op):
        if set(op)-{'op','parameter','name','description','minValue','maxValue','defaultValue','template','after'}:
            raise ValueError('Unknown create_parameter option')
        pid=op['parameter']
        if not isinstance(pid,str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',pid) or pid in self.parameters:
            raise ValueError('Parameter ID must be new and use a portable ASCII identifier')
        values={n:float(op[n]) for n in ('minValue','maxValue','defaultValue')}
        if not all(math.isfinite(v) for v in values.values()) or not values['minValue']<values['maxValue'] or not values['minValue']<=values['defaultValue']<=values['maxValue']:
            raise ValueError('Invalid new parameter range/default')
        template=self.parameters[op.get('template','ParamMouthForm')]
        if self.field(template,'paramType').get('v')!='NORMAL':raise ValueError('Only normal parameters are supported')
        parent=next(p for p in self.root.iter() if any(c is template for c in p))
        node=copy.deepcopy(template)
        # This local schema stores CParameterSource inline and identities shared.
        if any(e.get('xs.id') for e in node.iter()):raise ValueError('Unsupported inline parameter identity layout')
        guid=self.shared_object('CParameterGuid',{'uuid':str(uuid.uuid4()),'note':pid})
        identity=self.shared_object('CParameterId',{'idstr':pid})
        self.set_ref(next(e for e in node if e.get('xs.n')=='guid'),guid)
        self.set_ref(next(e for e in node if e.get('xs.n')=='id'),identity)
        for name,value in values.items():self.field(node,name).text=str(value)
        self.field(node,'name').text=op.get('name',pid)
        self.field(node,'description').text=op.get('description','')
        self.field(node,'isRepeat').text='false';self.field(node,'combined').text='false'
        after=self.parameters.get(op.get('after',op.get('template','ParamMouthForm')))
        if after is None:raise ValueError('Unknown insertion anchor')
        group_guid=self.field(after,'parentGroupGuid')
        group=next(g for g in self.root.iter('CParameterGroup') if not g.get('xs.ref') and self.field(g,'guid').get('uuid')==group_guid.get('uuid'))
        self.set_ref(next(e for e in node if e.get('xs.n')=='parentGroupGuid'),group_guid)
        children=self.field(group,'_childGuids');anchor=self.field(after,'guid').get('uuid')
        at=next(i for i,e in enumerate(children) if self.resolve(e).get('uuid')==anchor)+1
        children.insert(at,ET.Element('CParameterGuid',{'xs.ref':guid.get('xs.id')}));children.set('count',str(len(children)))
        parent.insert(list(parent).index(after)+1,node);parent.set('count',str(len(parent)))
        self.parameters[pid]=node;self.parameter_guids[guid.get('uuid')]=pid
        self.refresh_index()
        return [{'property':'new_parameter','id':pid,'name':self.field(node,'name').text,**values}]

    def set_keyform_grid(self,source,op):
        if source.tag=='CPartSource':
            enabled=self.field(source,'useOffscreen')
            if enabled is None or enabled.text!='true':
                raise ValueError('Ordinary parts are grouping/stack containers here; animated part opacity requires explicit offscreen drawing')
        if set(op)-{'op','target','keys','forms','space'}:raise ValueError('Unknown set_keyform_grid option')
        axes=op['keys'];cells=op['forms']
        if not isinstance(axes,dict) or not axes or not isinstance(cells,list):raise ValueError('Explicit parameter axes and forms required')
        if source.tag=='CPartSource' and any(set(c)-{'parameters','template_parameters','opacity'} for c in cells):
            raise ValueError('Offscreen part keyform grids currently expose opacity only')
        axes={pid:[float(v) for v in keys] for pid,keys in axes.items()}
        for pid,keys in axes.items():
            parameter=self.parameters[pid]
            if not keys or not all(math.isfinite(v) for v in keys) or keys!=sorted(set(keys)):raise ValueError('Keys must be finite, sorted and unique')
            lo=float(self.field(parameter,'minValue').text);hi=float(self.field(parameter,'maxValue').text)
            if keys[0]<lo or keys[-1]>hi:raise ValueError('Key outside parameter range')
        combinations=set(itertools.product(*axes.values()))
        if len(combinations)>4096 or len(cells)!=len(combinations):raise ValueError('Expected a complete grid with at most 4096 forms')
        ordered=[];seen=set()
        for cell in cells:
            if set(cell)-{'parameters','template_parameters','positions','values','opacity','draw_order'}:
                raise ValueError('Unknown keyform property')
            params=cell['parameters']
            if set(params)!=set(axes):raise ValueError('Each form must specify all grid parameters')
            key=tuple(float(params[pid]) for pid in axes)
            if key not in combinations or key in seen:raise ValueError('Missing, duplicate or off-grid form')
            seen.add(key)
            old=self.select_forms(source,cell['template_parameters'])[0]
            ordered.append((key,cell,old))
        # 5.3's compiled grid expects axis zero to change fastest. Explicit
        # KeyformGridAccessKey entries alone do not repair a permuted form list.
        ordered.sort(key=lambda item:tuple(axes[pid].index(value) for pid,value in reversed(list(zip(axes,item[0])))))
        # Preserve definitions nested in the forms being replaced, in case an
        # unknown extension references them. They must not become dangling refs.
        forms=self.field(source,'keyforms');shared=self.root.find('shared')
        def preserve_ids(node):
            for child in list(node):
                if child.get('xs.id'):shared.append(copy.deepcopy(child))
                else:preserve_ids(child)
        old_copies=[copy.deepcopy(old) for _,_,old in ordered]
        for old in list(forms):
            if old.get('xs.id'):shared.append(copy.deepcopy(old))
            else:preserve_ids(old)
            forms.remove(old)
        grid=self.shared_object('KeyformGridSource')
        grid_list=ET.SubElement(grid,'array_list',{'xs.n':'keyformsOnGrid','count':str(len(cells))})
        binding_list=ET.SubElement(grid,'array_list',{'xs.n':'keyformBindings','count':str(len(axes))})
        binding_ids=[]
        for pid,keys in axes.items():
            binding=self.shared_object('KeyformBindingSource')
            ET.SubElement(binding,'KeyformGridSource',{'xs.n':'_gridSource','xs.ref':grid.get('xs.id')})
            ET.SubElement(binding,'CParameterGuid',{'xs.n':'parameterGuid','xs.ref':self.field(self.parameters[pid],'guid').get('xs.id')})
            key_list=ET.SubElement(binding,'array_list',{'xs.n':'keys','count':str(len(keys))})
            for v in keys:ET.SubElement(key_list,'f').text=str(v)
            ET.SubElement(binding,'InterpolationType',{'xs.n':'interpolationType','v':'LINEAR'})
            ET.SubElement(binding,'ExtendedInterpolationType',{'xs.n':'extendedInterpolationType','v':'LINEAR'})
            ET.SubElement(binding,'i',{'xs.n':'insertPointCount'}).text='1'
            ET.SubElement(binding,'f',{'xs.n':'extendedInterpolationScale'}).text='1.0'
            ET.SubElement(binding,'s',{'xs.n':'description'})
            ET.SubElement(binding_list,'KeyformBindingSource',{'xs.ref':binding.get('xs.id')});binding_ids.append(binding.get('xs.id'))
        grid_ref=next(e for e in source.iter('KeyformGridSource') if e.get('xs.n')=='keyformGridSource')
        self.set_ref(grid_ref,grid)
        for (key,cell,_),form in zip(ordered,old_copies):
            # Give copied in-form objects fresh identities, preserving local refs.
            remap={e.get('xs.id'):self.fresh_id() for e in form.iter() if e.get('xs.id')}
            for e in form.iter():
                e.attrib.pop('xs.idx',None)
                if e.get('xs.id'):e.set('xs.id',remap[e.get('xs.id')])
                if e.get('xs.ref') in remap:e.set('xs.ref',remap[e.get('xs.ref')])
            guid=self.shared_object('CFormGuid',{'uuid':str(uuid.uuid4()),'note':self.label(source) or ''})
            self.set_ref(next(e for e in form.iter('CFormGuid') if e.get('xs.n')=='guid'),guid)
            # A shared positions array must be detached before any coordinate edit.
            position=next((e for e in form if e.get('xs.n')=='positions'),None)
            if position is not None and position.get('xs.ref'):
                replacement=copy.deepcopy(self.resolve(position));replacement.attrib={'xs.n':'positions','count':replacement.get('count')}
                form.remove(position);form.append(replacement)
            forms.append(form)
            entry=ET.SubElement(grid_list,'KeyformOnGrid')
            access=ET.SubElement(entry,'KeyformGridAccessKey',{'xs.n':'accessKey'})
            indices=ET.SubElement(access,'array_list',{'xs.n':'_keyOnParameterList','count':str(len(axes))})
            for n,(pid,value) in enumerate(zip(axes,key)):
                k=ET.SubElement(indices,'KeyOnParameter')
                ET.SubElement(k,'KeyformBindingSource',{'xs.n':'binding','xs.ref':binding_ids[n]})
                ET.SubElement(k,'i',{'xs.n':'keyIndex'}).text=str(axes[pid].index(value))
            ET.SubElement(entry,'CFormGuid',{'xs.n':'keyformGuid','xs.ref':guid.get('xs.id')})
        forms.set('count',str(len(cells)));self.refresh_index()
        # Reuse the existing property validation on each newly installed keyform.
        for _,cell,_ in ordered:
            common={'target':self.source_id(source),'parameters':cell['parameters']}
            if 'positions' in cell:self.apply({'op':'set_form_positions',**common,'space':op.get('space'),'positions':cell['positions']})
            if 'values' in cell:self.apply({'op':'set_rotation_key',**common,'values':cell['values']})
            if 'opacity' in cell:self.apply({'op':'set_offscreen_opacity' if source.tag=='CPartSource' else 'set_key_opacity',**common,'value':cell['opacity']})
            if 'draw_order' in cell:self.apply({'op':'set_draw_order',**common,'value':cell['draw_order']})
        return [{'property':'new_keyform_grid','axes':axes,'forms':len(cells)}]

    def resolve(self,e):
        return self.ids[e.get('xs.ref')] if e is not None and e.get('xs.ref') else e

    def field(self,e,name):
        e=self.resolve(e)
        return self.resolve(next((c for c in e if c.get('xs.n')==name),None)) if e is not None else None

    @staticmethod
    def named(e,name,tag=None):
        return next((c for c in e.iter(tag) if c.get('xs.n')==name),None)

    def label(self,e):
        n=self.named(e,'localName','s');return n.text if n is not None else None

    def source_id(self,e):
        tag=SOURCE_IDENTITIES[e.tag][0]
        node=self.resolve(self.named(e,'id',tag))
        return node.get('idstr') if node is not None else None

    def source(self,name):
        found=[s for s in self.sources if name in (self.label(s),self.source_id(s))]
        if len(found)!=1:raise ValueError(f'Expected one source {name!r}, found {len(found)}')
        return found[0]

    def source_guid(self,e):
        tag=SOURCE_IDENTITIES[e.tag][1]
        return self.resolve(self.named(e,'guid',tag))

    def forms(self,source):
        grid=self.resolve(self.named(source,'keyformGridSource','KeyformGridSource'))
        by_guid={self.resolve(self.named(f,'guid','CFormGuid')).get('uuid'):f for f in self.field(source,'keyforms')}
        result=[]
        for entry in self.field(grid,'keyformsOnGrid'):
            params={}
            for key in self.field(self.field(entry,'accessKey'),'_keyOnParameterList'):
                binding=self.field(key,'binding')
                guid=self.field(binding,'parameterGuid').get('uuid')
                parameter=self.parameter_guids[guid]
                index=int(self.field(key,'keyIndex').text)
                params[parameter]=float(list(self.field(binding,'keys'))[index].text)
            guid=self.field(entry,'keyformGuid').get('uuid')
            if guid not in by_guid:raise ValueError('Grid references absent form')
            result.append((params,by_guid[guid]))
        return result

    def select_forms(self,source,parameters=None):
        forms=self.forms(source)
        if parameters is None:return [f for _,f in forms]
        found=[f for p,f in forms if set(p)==set(parameters) and all(math.isclose(p[k],float(v),abs_tol=1e-7) for k,v in parameters.items())]
        if len(found)!=1:raise ValueError(f'Expected exactly one keyform for {parameters}, found {len(found)}')
        return found

    def validate_references(self):
        identifiers=[e.get('xs.id') for e in self.root.iter() if e.get('xs.id')]
        if len(set(identifiers))!=len(identifiers):raise ValueError('Duplicate object reference identifier')
        for e in self.root.iter():
            if e.get('xs.ref') and e.get('xs.ref') not in self.ids:raise ValueError('Dangling object reference')

    def inspect(self):
        sources=[]
        for s in self.sources:
            row={'type':s.tag,'name':self.label(s),'id':self.source_id(s),'keyforms':len(self.forms(s))}
            parent=self.resolve(self.named(s,'targetDeformerGuid','CDeformerGuid'))
            row['parent_guid']=parent.get('uuid') if parent is not None else None
            row['parameter_keys']={}
            for params,_ in self.forms(s):
                for pid,v in params.items():row['parameter_keys'].setdefault(pid,[]).append(v)
            row['parameter_keys']={pid:sorted(set(v)) for pid,v in row['parameter_keys'].items()}
            if s.tag=='CArtMeshSource':
                row['vertices']=int(self.field(s,'positions').get('count'))//2
                row['triangles']=int(self.field(s,'indices').get('count'))//3
                mask_list=self.field(next(s.iter('ACDrawableSource')),'clipGuidList')
                row['mask_guids']=[self.resolve(g).get('uuid') for g in mask_list]
            sources.append(row)
        return {'path':str(self.path),'sha256':hashlib.sha256(self.path.read_bytes()).hexdigest(),
                'schema':self.root.get('fileFormatVersion'),'sources':sources,
                'parameters':[{'id':pid,**{n:float(self.field(e,n).text) for n in ('minValue','maxValue','defaultValue')}} for pid,e in self.parameters.items()]}

    def apply(self,operation):
        kind=operation['op'];changes=[]
        if kind in ('create_rotation','create_warp','create_part','reparent_preserve','set_parent_part','set_part_stack'):
            from cubism_authoring_ops import apply_authoring
            return apply_authoring(self,operation)
        if kind=='create_parameter':return self.create_parameter(operation)
        if kind=='set_parameter_label':
            if set(operation)-{'op','parameter','name','description'}:raise ValueError('Unknown parameter label property')
            source=self.parameters[operation['parameter']]
            for n in ['name','description']:
                if n not in operation:continue
                v=operation[n]
                if not isinstance(v,str) or '\x00' in v or any(0xd800<=ord(c)<=0xdfff for c in v):raise ValueError('Parameter label must be valid text')
                if n=='name' and not v.strip():raise ValueError('Parameter name must not be empty')
                e=self.field(source,n)
                if e is None or e.tag!='s':raise ValueError('Expected native string field '+n)
                changes.append({'property':n,'before':e.text,'after':v});e.text=v
            if not changes:raise ValueError('Supply a name or description')
            return changes
        if kind=='set_parameter':
            source=self.parameters[operation['parameter']]
            proposed={n:float(self.field(source,n).text) for n in ('minValue','maxValue','defaultValue')}
            values=operation['values']
            if set(values)-set(proposed):raise ValueError('Unknown parameter property')
            proposed.update({n:float(v) for n,v in values.items()})
            if not all(math.isfinite(v) for v in proposed.values()) or not proposed['minValue']<=proposed['defaultValue']<=proposed['maxValue']:
                raise ValueError('Invalid parameter range/default')
            for e in self.root.iter('KeyformBindingSource'):
                if e.get('xs.ref'):continue
                guid=self.field(e,'parameterGuid').get('uuid')
                if self.parameter_guids[guid]!=operation['parameter']:continue
                if any(not proposed['minValue']<=float(v.text)<=proposed['maxValue'] for v in self.field(e,'keys')):
                    raise ValueError('Existing bound key lies outside proposed parameter range')
            for n,v in values.items():
                e=self.field(source,n);changes.append({'property':n,'before':e.text,'after':str(float(v))});e.text=str(float(v))
            return changes
        source=self.source(operation['target'])
        if kind=='set_offscreen_part':
            if set(operation)-{'op','target','enabled','color_composition','alpha_composition'}:
                raise ValueError('Unknown offscreen part option')
            if source.tag!='CPartSource' or self.source_id(source)=='__RootPart__':
                raise ValueError('Explicit non-root part required for offscreen drawing')
            if operation.get('enabled') is not True:
                raise ValueError('This version-scoped operation only enables offscreen drawing; disabling animated groups requires separate review')
            color=operation.get('color_composition','NORMAL');alpha=operation.get('alpha_composition','OVER')
            if color!='NORMAL' or alpha not in ('OVER','DISJOINT'):
                raise ValueError('Only the inspected NORMAL color and OVER/DISJOINT alpha modes are exposed')
            for field,value in [('useOffscreen','true'),('enableDrawOrderGroup','true')]:
                node=self.field(source,field)
                if node is None or node.tag!='b':raise ValueError('Native offscreen schema field absent: '+field)
                changes.append({'property':field,'before':node.text,'after':value});node.text=value
            for field,value in [('colorComposition',color),('alphaComposition',alpha)]:
                node=self.field(source,field)
                if node is None:raise ValueError('Native composition field absent')
                changes.append({'property':field,'before':node.get('v'),'after':value});node.set('v',value)
            return changes
        if kind=='set_keyform_grid':return self.set_keyform_grid(source,operation)
        if kind=='set_visibility':
            if not isinstance(operation['value'],bool):raise TypeError('Visibility must be boolean')
            e=self.named(source,'isVisible','b');old=e.text;e.text=str(operation['value']).lower()
            return [{'property':'isVisible','before':old,'after':e.text}]
        if kind=='set_clipping':
            if source.tag!='CArtMeshSource':raise ValueError('Clipping target must be an ArtMesh')
            owner=next(source.iter('ACDrawableSource'));mask_list=self.field(owner,'clipGuidList')
            mask_guids=[]
            for name in operation['masks']:
                mask=self.source(name)
                if mask is source or mask.tag!='CArtMeshSource':raise ValueError('Invalid clipping source')
                g=self.source_guid(mask);mask_guids.append(g)
            if len({g.get('uuid') for g in mask_guids})!=len(mask_guids):raise ValueError('Duplicate clipping source')
            for c in list(mask_list):mask_list.remove(c)
            for g in mask_guids:
                attrs={'xs.ref':g.get('xs.id')} if g.get('xs.id') else {k:v for k,v in g.attrib.items() if not k.startswith('xs.')}
                ET.SubElement(mask_list,'CDrawableGuid',attrs)
            mask_list.set('count',str(len(mask_guids)))
            self.field(owner,'invertClippingMask').text=str(bool(operation.get('invert',False))).lower()
            return [{'property':'clipGuidList','after':[g.get('uuid') for g in mask_guids]}]
        forms=self.select_forms(source,operation.get('parameters'))
        for form in forms:
            if kind=='set_rotation_key':
                if source.tag!='CRotationDeformerSource':raise ValueError('Rotation key requires a rotation deformer')
                allowed={'angle','originX','originY','scale','isReflectX','isReflectY'}
                if set(operation['values'])-allowed:raise ValueError('Unknown rotation property')
                for n,value in operation['values'].items():
                    if n.startswith('isReflect'):
                        if not isinstance(value,bool):raise TypeError('Reflection must be boolean')
                        value=str(value).lower()
                    else:
                        value=float(value)
                        if not math.isfinite(value) or n=='scale' and value<0:raise ValueError('Invalid rotation value')
                        value=str(value)
                    changes.append({'property':n,'before':form.get(n),'after':value});form.set(n,value)
            elif kind=='set_offscreen_opacity':
                if source.tag!='CPartSource' or self.field(source,'useOffscreen').text!='true':
                    raise ValueError('Animated part opacity requires an explicitly enabled offscreen part')
                value=operation['value']
                if type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=1:
                    raise ValueError('Offscreen opacity must be finite in 0..1')
                e=self.field(form,'opacity')
                if e is None or e.tag!='f':raise ValueError('Native CPartForm opacity field absent')
                changes.append({'property':'offscreen_opacity','before':e.text,'after':str(value)});e.text=str(value)
            elif kind in ('set_draw_order','set_key_opacity'):
                if source.tag!='CArtMeshSource':raise ValueError('This operation currently accepts ArtMeshes only; part form opacity does not drive ordinary child rendering')
                n='drawOrder' if kind=='set_draw_order' else 'opacity'
                value=operation['value']
                if kind=='set_draw_order':
                    if type(value) is not int:raise TypeError('Draw order must be integer')
                    if not 0<=value<=1000:raise ValueError('Native draw order must be 0..1000; values outside this range are clamped by Cubism')
                elif not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:raise ValueError('Invalid opacity')
                e=self.field(next(form.iter('ACDrawableForm')),n)
                changes.append({'property':n,'before':e.text,'after':str(value)});e.text=str(value)
            elif kind=='set_form_positions':
                if operation.get('space')!='parent_local':raise ValueError('Position coordinates must explicitly use parent_local')
                e=self.field(form,'positions');values=np.asarray(operation['positions'],dtype=np.float64)
                if values.shape!=(int(e.get('count'))//2,2) or not np.all(np.isfinite(values)):raise ValueError('Position count/coordinates mismatch')
                e.text=' '.join(f'{v:.9g}' for v in values.ravel());changes.append({'property':'positions','points':len(values)})
            else:raise ValueError(f'Unsupported operation {kind}')
        return changes

    def write_new(self,path):
        path=Path(path)
        if path.suffix.lower()!='.cmo3':raise ValueError('Output must be a new .cmo3 document')
        self.validate_references()
        tags={e.tag for e in self.root.iter()}
        prefix=self.prefix
        for tag,classname in AUTHORING_IMPORTS.items():
            declaration=('<?import '+classname+'?>').encode('utf-8')
            if tag in tags and declaration not in prefix:prefix+=declaration+b'\n'
        return self.archive.write_new(path,{'main.xml':prefix+ET.tostring(self.root,encoding='utf-8')})

def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
    view=sub.add_parser('inspect');view.add_argument('model',type=Path);view.add_argument('--output',type=Path)
    edit=sub.add_parser('apply');edit.add_argument('model',type=Path);edit.add_argument('--spec',type=Path,required=True);edit.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();doc=ModelDocument(args.model)
    if args.command=='inspect':
        result=doc.inspect()
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf-8')
            result={'sources':len(result['sources']),'parameters':len(result['parameters']),'output':str(args.output)}
    else:
        spec=json.loads(args.spec.read_text(encoding='utf-8-sig'))
        operations=spec['operations']
        if not isinstance(operations,list) or not operations:raise ValueError('Expected a nonempty operations list')
        changes=[{'op':op['op'],'target':op.get('target',op.get('parameter')),'changes':doc.apply(op)} for op in operations]
        doc.write_new(args.output)
        result={'input':str(args.model),'output':str(args.output),'output_sha256':hashlib.sha256(args.output.read_bytes()).hexdigest(),
                'changes':changes,'validation_scope':'Document graph/reference validation only; actual Editor reopen/export and runtime checks required.'}
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
