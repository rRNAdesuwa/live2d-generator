"""Read-only post-first-exit verification of an unattended DSH diagnostic delivery."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from psd_tools import PSDImage
from cubism_doc_api import ModelDocument
from cubism_model_capabilities import inspect as capabilities
from frozen_docs import verify_frozen_docs


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def audit(task, evidence, project, pack):
    end = read(evidence/'first_end.json')
    output = evidence/'postrun_audit'
    output.mkdir(exist_ok=True)
    if (output/'artifact_audit.json').exists():
        raise FileExistsError('Preserve the completed audit report')
    manifest = read(pack/'manifest.json')
    integrity = []
    for item in manifest['files']:
        file = (pack/item['path']).resolve()
        if not file.is_relative_to(pack.resolve()):
            raise ValueError('Delivery manifest escapes its own folder')
        good = file.is_file() and file.stat().st_size == item['bytes'] and sha(file) == item['sha256']
        integrity.append({'path': item['path'], 'matches': good})
    generation = []
    for path in sorted(project.glob('raw/generated/*/*/qwen.json')):
        rec = read(path)
        image = path.parent/'qwen.png'
        generation.append({'job':path.parent.parent.name,'attempt':path.parent.name,
                           'status':rec.get('status'),'prompt_id':rec.get('prompt_id'),
                           'output_matches': image.is_file() and sha(image)==rec.get('output_sha256')})
    splits = []
    for path in sorted(project.glob('raw/splited/*/*/execution-receipt.json')):
        rec = read(path)
        argv = rec.get('argv',[])
        def option(name):
            return argv[argv.index(name)+1] if name in argv else None
        splits.append({'job':path.parent.parent.name,'attempt':path.parent.name,
                       'status':rec.get('status'),'returncode':rec.get('returncode'),
                       'resolution':option('--resolution'),'steps':option('--inference_steps'),
                       'input_sha256':rec.get('input_sha256'),'source_commit':rec.get('source_commit')})
    psds=[]
    for path in sorted((pack/'psd/export_001').glob('*.psd')):
        psd = PSDImage.open(path)
        layers=[layer for layer in psd.descendants() if not layer.is_group()]
        psds.append({'file':path.name,'size':list(psd.size),'depth':psd.depth,
                     'pixel_layers':len(layers),'names':[l.name for l in layers],
                     'flagged_incomplete':'INCOMPLETE' in path.name})
        if path.stem=='base_open':
            psd.composite(force=True).save(output/'base_psd_readback.png')
    model=pack/'cmO3/Bound_Controls2.cmo3'
    doc=ModelDocument(model)
    capabilities(model,output/'independent_capabilities.json')
    cap=read(output/'independent_capabilities.json')
    metadata_path=pack/'sdk/Bound_Controls2.model3.json'
    metadata=read(metadata_path);refs=metadata['FileReferences']
    sdk_refs=[refs['Moc'],*refs['Textures'],refs.get('DisplayInfo')]
    sdk_refs += [v['File'] for values in refs.get('Motions',{}).values() for v in values]
    sdk_refs += [v['File'] for v in refs.get('Expressions',[])]
    sdk_refs=[{'path':v,'exists':(metadata_path.parent/v).is_file()} for v in sdk_refs if v]
    motions=[]
    for group,values in refs.get('Motions',{}).items():
        for item in values:
            path=metadata_path.parent/item['File'];motion=read(path)
            segments=points=0;errors=[]
            for curve in motion['Curves']:
                values=curve['Segments'];i=2;points+=1;previous=float(values[0])
                while i<len(values):
                    kind=values[i];width=6 if kind==1 else 2 if kind in (0,2,3) else None
                    if width is None or i+width>=len(values):errors.append('invalid segment');break
                    last_time=float(values[i+width-1])
                    if last_time<previous:errors.append('time went backwards')
                    previous=last_time;segments+=1;points+=3 if kind==1 else 1;i+=width+1
            meta=motion['Meta']
            if (len(motion['Curves']),segments,points)!=(meta['CurveCount'],meta['TotalSegmentCount'],meta['TotalPointCount']):
                errors.append('meta counts differ')
            motions.append({'group':group,'file':item['File'],'duration':meta['Duration'],
                            'loop':meta.get('Loop'), 'curves':len(motion['Curves']),'errors':errors})
    snapshots=read(evidence/'launch_snapshot.json')
    changed=[]
    for item in snapshots['files']:
        path=task/item['path']
        if not path.is_file() or sha(path)!=item['sha256']:changed.append(item['path'])
    report={'schema':'independent-unattended-connectivity-audit/1','phase':'after_first_exit',
            'first_run':{'returncode':end['returncode'],'duration_seconds':end['ended_at_unix']-end['started_at_unix'],
                         'resumed_session_id':end.get('resumed_session_id'),'resume_invocations':len(list(evidence.glob('invocation_resume_*.json')))},
            'task_frozen_snapshot':verify_frozen_docs(task),'worker_frozen_snapshot':verify_frozen_docs(project.parents[1]),
            'sealed_input_files_changed_by_worker':changed,
            'delivery_integrity':{'declared_files':len(integrity),'matching':sum(r['matches'] for r in integrity),'failed':[r for r in integrity if not r['matches']]},
            'generation':generation,'splits':splits,'psds':psds,
            'model':{'path':str(model),'sha256':sha(model),'sources':len(doc.sources),'parameters':len(doc.parameters)},
            'bound_parameters':[r['id'] for r in cap['parameters'] if r['bound_in_live_model']],
            'sdk_references':sdk_refs,'motion_syntax':motions,
            'connectivity_verdict':'partial_only','complete_workflow_accepted':False,'user_acceptance':False,
            'blocking_findings':['SeeThrough changed from 1280/30 to 768/10',
                                 'Skirt layers are upper/lower, not the required front/back recovered cloth',
                                 'Only five parameters have reachable bindings; body/hair/physics absent',
                                 'The worker did not verify official Framework/WebGL playback']}
    write(output/'artifact_audit.json',report)
    print(json.dumps({'integrity':report['delivery_integrity'],'qwen':len(generation),
                      'completed_splits':sum(r['status']=='completed' for r in splits),
                      'settings':dict(Counter((str(r['resolution'])+'/'+str(r['steps'])) for r in splits if r['status']=='completed')),
                      'psds':len(psds),'incomplete':[r['file'] for r in psds if r['flagged_incomplete']],
                      'bound_parameters':report['bound_parameters'],'sdk_missing':[r for r in sdk_refs if not r['exists']],
                      'sealed_files_changed':changed,'output':str(output)},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['task','evidence','project','pack']:p.add_argument(name,type=Path)
    args=p.parse_args()
    audit(args.task.resolve(),args.evidence.resolve(),args.project.resolve(),args.pack.resolve())
