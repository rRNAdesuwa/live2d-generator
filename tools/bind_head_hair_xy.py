"""Separate, perspective-aware XY deformers for hair around the native face rig.

The depth profiles are authored modeling assumptions, not measured 3D geometry.
This changes native Cubism geometry only; all texture pixels remain original.
"""
from pathlib import Path
import argparse,hashlib,json,math,subprocess,sys
import numpy as np
from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def run(args,log):
    with Path(log).open('x',encoding='utf-8') as f:r=subprocess.run([sys.executable,'-B',*[str(v) for v in args]],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError('Native operation failed: '+str(log))

def transform(points,slot,x,y,spec):
    cx,cy=spec['pivot'];yaw=math.radians(spec['yaw_at_limit']*x/30);pitch=math.radians(spec['pitch_at_limit']*y/30)
    dx=points[:,0]-cx;dy=points[:,1]-cy
    if slot=='hair_back':
        depth=-10-55*np.sqrt(np.maximum(0,1-(dx/320)**2))
    else:
        depth=55+100*np.sqrt(np.maximum(0,1-(dx/250)**2))
        if slot=='hair_front':depth*=np.clip(1-np.maximum(0,np.abs(points[:,1]-580)-120)/600,.4,1)
    rotated_x=dx*math.cos(yaw)+depth*math.sin(yaw)
    rotated_z=depth*math.cos(yaw)-dx*math.sin(yaw)
    rotated_y=dy*math.cos(pitch)-rotated_z*math.sin(pitch)
    desired=np.c_[cx+rotated_x,cy+rotated_y]
    weight=np.ones(len(points))
    if slot in ['hair_front','hair_back']:
        t=np.clip((points[:,1]-740)/440,0,1);weight=1-.55*t*t*(3-2*t)
    return points+(desired-points)*weight[:,None]

def main(spec_path):
    cfg=read(spec_path);freeze=verify_frozen_docs()
    if freeze!=cfg['frozen_snapshot']:raise ValueError('Frozen requirements changed')
    source=Path(cfg['source']).resolve();out=Path(cfg['output']).resolve()
    if not out.is_relative_to(ROOT/'workspace'):raise ValueError('Project output required')
    if sha(source)!=cfg['source_sha256']:raise ValueError('Source changed')
    out.mkdir(parents=True,exist_ok=False)
    mats=read(cfg['materials']);operations=[];rows=[]
    for slot,bez in [('hair_front',[3,3]),('hair_back',[4,3]),('headwear',[2,2])]:
        row=next(v for v in mats['layers'] if v['slot']==slot)
        x,y,w,h=row['mesh_rect'];x0=max(0,x-8);y0=max(0,y-8);x1=min(1280,x+w+8);y1=min(1280,y+h+8)
        ident='HeadHair_'+slot+'_XY';rect=[v/1280 for v in [x0,y0,x1-x0,y1-y0]]
        operations += [{'op':'create_warp','id':ident,'name':ident,'part':'Part_HAIR','parent':'NativeFrontRoot_Warp','rect':rect,'bezier':bez,'divisions':[4*v for v in bez]},
                       {'op':'reparent_preserve','target':row['artmesh_id'],'parent':ident}]
        rows.append({'slot':slot,'mesh':row['artmesh_id'],'deformer':ident,'rect_parent_local':rect})
    hierarchy=out/'hierarchy.json';save(hierarchy,{'operations':operations})
    static=out/'HeadHair_Static.cmo3'
    run([ROOT/'tools/cubism_native_hierarchy.py',source,'--spec',hierarchy,'--output',static,'--heap-gb',8,'--timeout-seconds',900],out/'hierarchy_driver.log')
    doc=ModelDocument(static);records=[]
    for row in rows:
        s=doc.source(row['deformer']);form=doc.forms(s)[0][1]
        base=np.fromstring(doc.field(form,'positions').text,sep=' ').reshape(-1,2);canvas=base*1280
        forms=[];extents=[]
        for y in [-30,0,30]:
            for x in [-30,0,30]:
                moved=transform(canvas,row['slot'],x,y,cfg['geometry'])
                if not np.isfinite(moved).all():raise ValueError('Nonfinite hair geometry')
                forms.append({'parameters':{'ParamAngleX':x,'ParamAngleY':y},'template_parameters':{},'positions':(moved/1280).tolist()})
                extents.append({'x':x,'y':y,'bounds':[moved.min(axis=0).tolist(),moved.max(axis=0).tolist()]})
        doc.apply({'op':'set_keyform_grid','target':row['deformer'],'space':'parent_local','keys':{'ParamAngleX':[-30,0,30],'ParamAngleY':[-30,0,30]},'forms':forms})
        records.append({**row,'keys':9,'extents':extents})
    authored=out/'HeadHair_Authored.cmo3';doc.write_new(authored)
    empty=out/'save_spec.json';save(empty,{'operations':[]});final=out/'HeadHair_XY_03.cmo3'
    run([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',empty,'--output',final,'--heap-gb',8,'--timeout-seconds',900],out/'save_driver.log')
    run([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'export_driver.log')
    mats['hair_motion']=records;mats['model']=str(final);mats['model_sha256']=sha(final);mats['poses']=[{'id':'native_x'+str(x)+'_y'+str(y),'yaw':x,'pitch':y,'source_pose':'center_level'} for y in [-30,0,30] for x in [-30,0,30]]
    save(out/'materials.json',mats)
    save(out/'binding.json',{'status':'native_saved_exported_pending_motion_review','source':str(source),'source_sha256':sha(source),'model':str(final),'model_sha256':sha(final),'frozen_snapshot':freeze,'hair_deformers':records,'source_pixels_modified':False,'geometry_assumptions':cfg['geometry'],'user_acceptance':False})
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen requirements changed before completion')
    print(json.dumps({'model':str(final),'hair_xy_deformers':3,'hair_xy_forms':27}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',required=True,type=Path);a=p.parse_args();main(a.spec)
