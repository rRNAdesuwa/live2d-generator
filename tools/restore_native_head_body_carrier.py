"""Convert native canvas-space head generation into a body-relative head motion.

Cubism's generator evaluates animated ancestors at each key. Multiplying the
generated local grid by T_pose * inverse(T_rest) restores the shared body carrier
that canvas-space generation otherwise cancels. Matrices use row vectors.
"""
from pathlib import Path
import argparse, hashlib, json, subprocess, sys
import numpy as np
from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def pts(d,f):return np.fromstring(d.field(f,'positions').text,sep=' ').reshape(-1,2)
def run(args,log):
    with log.open('x',encoding='utf-8') as stream:r=subprocess.run([sys.executable,'-B',*[str(a) for a in args]],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError(str(log))

def main(folder):
    freeze=verify_frozen_docs();spec=json.loads((folder/'binding.json').read_text());source=Path(spec['model'])
    if sha(source)!=spec['model_sha256'] or spec['frozen_snapshot']!=freeze:raise ValueError('Stale source/freeze')
    runtime=folder.parent/'native_eyes_v11/neck_depth_baseline/runtime_result.json';data=json.loads(runtime.read_text())
    if data['model_sha256']!=spec['baseline_sha256']:raise ValueError('Stale body carrier coordinates')
    d=ModelDocument(source);head=d.source('NativeHeadXY');rotation=d.source('Rotation2')
    rf=next(f for p,f in d.forms(rotation) if p.get('ParamAngleZ',0)==0)
    a=np.deg2rad(float(rf.get('angle')));R=np.array([[np.cos(a),np.sin(a),0],[-np.sin(a),np.cos(a),0],[float(rf.get('originX')),float(rf.get('originY')),1]])
    neck_grid=next(pts(d,f) for p,f in d.forms(d.source('Warp5')) if all(v==0 for v in p.values()))
    mesh=pts(d,d.forms(d.source('Native_neck'))[0][1]);local=neck_grid.min(0)+mesh*np.ptp(neck_grid,axis=0);design=np.c_[local,np.ones(len(local))]
    frames={};errors=[]
    for s in data['geometry']:
        if s['kind']!='xy_grid' or s['values']['ParamAngleX'] not in [-30,0,30] or s['values']['ParamAngleY'] not in [-30,0,30]:continue
        world=(np.array(s['meshes']['Native_neck']).reshape(-1,2)*[1,-1]+.5)*1280
        m=np.linalg.lstsq(design,world,rcond=None)[0];error=float(np.max(abs(design@m-world)))
        if error>.002:raise ValueError('Non-affine body carrier cannot use this bounded solver')
        M=np.eye(3);M[:,:2]=m;frames[(s['values']['ParamAngleX'],s['values']['ParamAngleY'])]=R@M;errors.append(error)
    if len(frames)!=9:raise ValueError('Missing measured body frames')
    inv0=np.linalg.inv(frames[(0,0)]);records=[]
    for params,f in d.forms(head):
        old=pts(d,f);key=(params['ParamAngleX'],params['ParamAngleY']);comp=frames[key]@inv0
        new=(np.c_[old,np.ones(len(old))]@comp)[:,:2]
        d.apply({'op':'set_form_positions','target':'NativeHeadXY','parameters':params,'space':'parent_local','positions':new.tolist()})
        records.append({'parameters':params,'body_compensation_local':comp.tolist(),'max_point_change_px':float(np.max(np.linalg.norm(new-old,axis=1)))})
    out=folder/'body_relative';out.mkdir(exist_ok=False)
    authored=out/'BodyRelative_Authored.cmo3';d.write_new(authored);save(out/'save_spec.json',{'operations':[]})
    final=out/'HeadNeck_BodyRelative.cmo3'
    run([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',out/'save_spec.json','--output',final,'--heap-gb',8,'--timeout-seconds',900],out/'save_driver.log')
    run([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'export_driver.log')
    mats=json.loads((folder/'materials_motion.json').read_text());mats.update(model=str(final),model_sha256=sha(final));save(out/'materials_motion.json',mats)
    binding=dict(spec,source=str(source),source_sha256=sha(source),model=str(final),model_sha256=sha(final),
        status='body_relative_depth_candidate_pending_visual_review',body_carrier_restored=True,coordinate_capture=str(runtime),coordinate_capture_sha256=sha(runtime),
        max_carrier_fit_error_px=max(errors),compensation_records=records,tool_sha256=sha(Path(__file__)))
    save(out/'binding.json',binding)
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen docs changed')
    print(json.dumps({'model':str(final),'sha256':sha(final),'depth':spec['objects'][0]['z_offset'],'frame_fit_error_px':max(errors)}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);a=p.parse_args();main(a.folder.resolve())
