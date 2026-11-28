"""Repair PSD-template default-parameter duplication, retaining template GUIDs.

Version-scoped document adaptation, not an installed-program change. It removes
only duplicate parameter definitions and group memberships, and redirects their
binding GUID references. Source images and geometry are retained byte for byte.
"""
from pathlib import Path
import argparse,collections,hashlib,json
import xml.etree.ElementTree as ET
from cubism_archive import read_archive
from cubism_doc_api import ModelDocument

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def deduplicate(source,template,output):
    source=Path(source);template=Path(template);output=Path(output)
    template_doc=ModelDocument(template);archive=read_archive(source);xml=archive.get('main.xml')
    prefix=xml[:xml.index(b'<root ')];root=ET.fromstring(xml)
    if root.get('fileFormatVersion')!='503040001':raise ValueError('Only the verified schema is supported')
    ids={n.get('xs.id'):n for n in root.iter() if n.get('xs.id')}
    def resolve(n):
        if n is None:raise ValueError('Required reference absent')
        return ids[n.get('xs.ref')] if n.get('xs.ref') else n
    def field(n,name):return resolve(next(c for c in n if c.get('xs.n')==name))
    params=collections.defaultdict(list)
    for n in root.iter('CParameterSource'):
        if not n.get('xs.ref'):params[field(n,'id').get('idstr')].append(n)
    replacements={};removed=[];kept={}
    for pid,candidates in params.items():
        if len(candidates)==1:kept[pid]=candidates[0];continue
        if pid not in template_doc.parameters:raise ValueError('Template does not identify canonical duplicate '+pid)
        canonical_uuid=template_doc.field(template_doc.parameters[pid],'guid').get('uuid')
        canonical=[n for n in candidates if field(n,'guid').get('uuid')==canonical_uuid]
        if len(canonical)!=1:raise ValueError('Canonical template GUID is absent or duplicated for '+pid)
        kept[pid]=canonical[0];target=field(canonical[0],'guid')
        for n in candidates:
            if n is canonical[0]:continue
            guid=field(n,'guid')
            if not guid.get('xs.id') or not target.get('xs.id'):raise ValueError('Shared GUID identity required')
            replacements[guid.get('xs.id')]=target.get('xs.id')
            removed.append({'id':pid,'removed_guid':guid.get('uuid'),'canonical_guid':canonical_uuid,
                            'removed_default':float(field(n,'defaultValue').text),
                            'canonical_default':float(field(canonical[0],'defaultValue').text)})
            parent=next(p for p in root.iter() if n in list(p));parent.remove(n);parent.set('count',str(len(parent)))
    removed_members=0
    for g in root.iter('CParameterGroup'):
        if g.get('xs.ref'):continue
        children=field(g,'_childGuids')
        for n in list(children):
            if n.tag=='CParameterGuid' and n.get('xs.ref') in replacements:children.remove(n);removed_members+=1
        children.set('count',str(len(children)))
    redirected=0
    for n in root.iter():
        if n.get('xs.ref') in replacements:n.set('xs.ref',replacements[n.get('xs.ref')]);redirected+=1
    # Imported new bindings must fit the retained template ranges.
    canonical_by_guid={field(n,'guid').get('uuid'):n for n in kept.values()}
    for binding in root.iter('KeyformBindingSource'):
        if binding.get('xs.ref'):continue
        p=canonical_by_guid[field(binding,'parameterGuid').get('uuid')]
        lo=float(field(p,'minValue').text);hi=float(field(p,'maxValue').text)
        if any(not lo<=float(k.text)<=hi for k in field(binding,'keys')):raise ValueError('Imported key exceeds retained parameter range')
    archive.write_new(output,{'main.xml':prefix+ET.tostring(root,encoding='utf-8')})
    doc=ModelDocument(output)
    if len(doc.parameters)!=len(params):raise ValueError('Parameter count differs after repair')
    return {'status':'deduplicated_needs_native_and_ui_qa','source':str(source),'source_sha256':sha(source),
        'canonical_template':str(template),'template_sha256':sha(template),'output':str(output),'output_sha256':sha(output),
        'removed_parameters':removed,'removed_group_memberships':removed_members,'redirected_binding_references':redirected,
        'parameter_count':len(doc.parameters),'only_archive_entry_changed':'main.xml','artwork_and_geometry_changed':False}
def main(a):
    record=deduplicate(a.source.resolve(),a.template.resolve(),a.output.resolve())
    p=a.output.with_suffix('.parameter_dedup.json')
    if p.exists():raise FileExistsError(p)
    p.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'output':record['output'],'removed':len(record['removed_parameters']),'parameters':record['parameter_count']}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--template',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    main(p.parse_args())
