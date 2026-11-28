"""List actual parameter bindings reachable from visible model drawables.

This prevents an LLM from treating the Editor's unused default parameters as
working controls. It does not claim artistic acceptance or test animation.
"""
from pathlib import Path
import argparse,hashlib,json
from cubism_doc_api import ModelDocument
def inspect(source,output):
    d=ModelDocument(source);deformers={d.source_guid(s).get('uuid'):s for s in d.sources if s.tag in ['CRotationDeformerSource','CWarpDeformerSource']}
    live={};drawables=[]
    for s in d.sources:
        if s.tag!='CArtMeshSource' or d.named(s,'isVisible','b').text!='true':continue
        drawables.append(d.source_id(s));live[d.source_id(s)]=s
        parent=d.resolve(d.named(s,'targetDeformerGuid','CDeformerGuid')).get('uuid');seen=set()
        while parent in deformers:
            if parent in seen:raise ValueError('Deformer cycle')
            seen.add(parent);obj=deformers[parent];live[d.source_id(obj)]=obj
            parent=d.resolve(d.named(obj,'targetDeformerGuid','CDeformerGuid')).get('uuid')
    usage={pid:[] for pid in d.parameters}
    for identifier,s in live.items():
        forms=d.forms(s);axes={p for params,_ in forms for p in params}
        for pid in axes:usage[pid].append({'id':identifier,'type':s.tag,'keyforms':len(forms)})
    params=[]
    for pid,p in d.parameters.items():
        params.append({'id':pid,'name':d.field(p,'name').text,'min':float(d.field(p,'minValue').text),'max':float(d.field(p,'maxValue').text),'default':float(d.field(p,'defaultValue').text),
                       'bound_in_live_model':bool(usage[pid]),'targets':usage[pid]})
    data={'schema':'cubism-live-capabilities/1','model':str(source),'model_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
          'visible_source_drawables':len(drawables),'parameters':params,
          'unused_default_parameter_ids':[r['id'] for r in params if not r['bound_in_live_model']],
          'runtime_api':'Official Cubism SDK model.setParameterValueById(id,value) then model.update(); or Editor public SetParameterValues.',
          'authoring_api':'tools/cubism_doc_api.py apply --spec ... --output ... edits CMO documents. Its set_parameter changes min/max/default metadata, not live playback.',
          'scope':'Reachable source bindings only. Actual rendered behavior, transition quality, and user acceptance require separate evidence.'}
    with output.open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2)
    print(json.dumps({'parameters':len(params),'working_controls':sum(r['bound_in_live_model'] for r in params),'unused_ids':data['unused_default_parameter_ids']},ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();inspect(a.source.resolve(),a.output.resolve())
