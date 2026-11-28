"""Compact read-only progress of the current head-grid execution chain."""
from pathlib import Path
import argparse,json,re

def get(path):
    if not path.is_file():return {}
    return json.loads(path.read_text(encoding='utf-8-sig'))

def status(project):
    p=Path(project)
    generation=get(p/'raw/config/nine_complete_v2.json')
    jobs=generation.get('jobs',[])
    complete=sum(get(Path(generation['output'])/j['id']/'qwen.json').get('status')=='completed' for j in jobs) if jobs else 0
    split=get(p/'raw/splited/head_grid_v1/execution-receipt.json')
    log=p/'raw/splited/config/head_grid_v1_resume1.log'
    text=log.read_text(encoding='utf-8',errors='replace') if log.is_file() else ''
    group=re.findall(r'([a-z_]+): native group (\d)',text)
    step=re.findall(r'(\d+)/30\s*\[([^\]]+)\]',text)
    bind=get(p/'rigging/head_grid_v1/binding.json')
    runtime=get(p/'rigging/head_grid_midpoints_v1/stage.json')
    errors=[]
    for name in ['head_grid_v1_resume1.log','bind_head_grid_v1.log','head_grid_runtime_v1.log']:
        path=p/'raw/splited/config'/name
        if path.is_file():
            s=path.read_text(encoding='utf-8',errors='replace')
            if 'Traceback' in s:errors.append({'log':str(path),'tail':s[-1600:]})
    return {'generated':complete+2,'total':9,'split_stage':split.get('status'),'split_completed':sum(r.get('status')=='completed_native_layers' for r in split.get('poses',[])),
            'current_group':group[-1] if group else None,'step':step[-1] if step else None,
            'binding':bind.get('status','queued'),'runtime':runtime.get('status','queued'),'errors':errors}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path)
    print(json.dumps(status(p.parse_args().project),ensure_ascii=True))
