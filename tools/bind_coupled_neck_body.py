"""Couple head/body movement and attach native neck geometry to the actual chin."""
from pathlib import Path
import argparse,hashlib,json,math,subprocess,sys
import numpy as np
from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs

ROOT=Path(__file__).resolve().parents[1]
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def positions(d,form):return np.fromstring(d.field(form,'positions').text,sep=' ').reshape(-1,2)
def native(args,log):
    with log.open('x',encoding='utf-8') as f:r=subprocess.run([sys.executable,'-B',*[str(v) for v in args]],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError('Native operation failed: '+str(log))
def main(project):
    freeze=verify_frozen_docs();rig=project/'rigging';old=rig/'native_autoface_full_v4';out=rig/'native_neck_body_v5'
    cfg=json.loads((rig/'config/08_coupled_neck_body.json').read_text(encoding='utf-8-sig'))
    if cfg['frozen_snapshot']!=freeze:raise ValueError('Stale frozen snapshot')
    geometry=json.loads((old/'attachment_geometry/runtime_result.json').read_text());baseline=old/'NativeHairOnly_04.cmo3'
    if geometry['model_sha256']!=sha(baseline):raise ValueError('Attachment geometry is from another model')
    d=ModelDocument(out/'NativeNeckBody_Static.cmo3');body=d.source('NativeBodyXY')
    grids={(k['ParamBodyAngleX'],k['ParamBodyAngleY']):positions(d,f) for k,f in d.forms(body)};base=grids[(0,0)]
    def sample(x,y):
        x0,x1=(-10,0) if x<0 else (0,10);y0,y1=(-10,0) if y<0 else (0,10);u=(x-x0)/10;v=(y-y0)/10
        return (1-u)*(1-v)*grids[(x0,y0)]+u*(1-v)*grids[(x1,y0)]+(1-u)*v*grids[(x0,y1)]+u*v*grids[(x1,y1)]
    t=np.clip((base[:,1]-420)/430,0,1);weight=1-t*t*(3-2*t)
    def roll(points,degrees):
        a=math.radians(degrees);v=points-np.array([640,640]);return np.c_[v[:,0]*math.cos(a)-v[:,1]*math.sin(a),v[:,0]*math.sin(a)+v[:,1]*math.cos(a)]+[640,640]
    for ident,px,py,limit,mode in [('NativeBodyXY','ParamBodyAngleX','ParamBodyAngleY',10,'manual'),('NativeBodyFollowXY','ParamAngleX','ParamAngleY',30,'follow')]:
        forms=[]
        for y in [-limit,0,limit]:
            for x in [-limit,0,limit]:
                if mode=='manual':desired=sample(.2*x,.5*y);template={'ParamBodyAngleX':0,'ParamBodyAngleY':0};scale=1
                else:desired=roll(sample(.8*x/3,.5*y/3),.7*x/30);template={};scale=1280
                moved=(base+(desired-base)*weight[:,None])/scale
                forms.append({'parameters':{px:x,py:y},'template_parameters':template,'positions':moved.tolist()})
        d.apply({'op':'set_keyform_grid','target':ident,'space':'parent_local','keys':{px:[-limit,0,limit],py:[-limit,0,limit]},'forms':forms})
    d.apply({'op':'set_keyform_grid','target':'NativeBodySwayZ','space':'parent_local','keys':{'ParamBodyAngleZ':[-10,0,10]},'forms':[{'parameters':{'ParamBodyAngleZ':v},'template_parameters':{},'positions':((base+(roll(base,2.3*v/10)-base)*weight[:,None])/1280).tolist()} for v in [-10,0,10]]})
    rest=next(v for v in geometry['geometry'] if v['x']==v['y']==0)
    face=np.array(rest['meshes']['Native_face']).reshape(-1,2);point=[(face[:,0].min()+face[:,0].max())/2,face[:,1].min()];chin_index=int(np.argmin(((face-point)**2).sum(1)))
    neck_world=np.array(rest['meshes']['Native_neck']).reshape(-1,2);neck_y=(.5-neck_world[:,1])*1280
    neck_source=d.source('Native_neck');neck_local=positions(d,d.forms(neck_source)[0][1]);warp=d.source('Warp5');neck_base=positions(d,d.forms(warp)[0][1])
    offset=float(neck_y.min()-(neck_base[:,1].min()+neck_local[:,1].min()*np.ptp(neck_base[:,1])))
    world_y=neck_base[:,1]+offset;bottom=float(neck_y.max());t=np.clip((world_y-(bottom-35))/35,0,1);neck_weight=1-t*t*(3-2*t)
    forms=[];deltas=[]
    for state in geometry['geometry']:
        delta=(np.array(state['meshes']['Native_face']).reshape(-1,2)[chin_index]-face[chin_index])*[1280,-1280]
        moved=neck_base+neck_weight[:,None]*delta
        forms.append({'parameters':{'ParamAngleX':state['x'],'ParamAngleY':state['y']},'template_parameters':{},'positions':moved.tolist()});deltas.append({'x':state['x'],'y':state['y'],'chin_delta_canvas':delta.tolist()})
    d.apply({'op':'set_keyform_grid','target':'Warp5','space':'parent_local','keys':{'ParamAngleX':[-30,0,30],'ParamAngleY':[-30,0,30]},'forms':forms})
    authored=out/'NeckBody_Authored.cmo3';d.write_new(authored);save(out/'save_spec.json',{'operations':[]});final=out/'NeckBody_Coupled_05.cmo3'
    native([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',out/'save_spec.json','--output',final,'--heap-gb',8,'--timeout-seconds',900],out/'save_driver.log')
    native([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'export_driver.log')
    m=json.loads((out/'materials_motion.json').read_text());m.update(model=str(final),model_sha256=sha(final),body_follows_head_in_model=True);save(out/'materials_motion.json',m)
    save(out/'binding.json',{'status':'native_saved_pending_coupled_motion_review','model':str(final),'model_sha256':sha(final),'frozen_snapshot':freeze,'baseline':str(baseline),'baseline_sha256':sha(baseline),'neck_deltas':deltas,'chin_vertex_index':chin_index,'feet_taper_canvas_y':[420,850],'body_follow_allocation':{'head_yaw_deg':2.4,'manual_yaw_deg':.6,'head_pitch_deg':1,'manual_pitch_deg':1,'head_roll_deg':.7,'manual_roll_deg':2.3},'body_motion_provenance':'Bounded remapping of actual native 3D keyforms, plus authored planar sway and foot anchoring','face_and_hair_local_motion_changed':False,'source_pixels_modified':False,'user_acceptance':False})
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen content changed')
    print(json.dumps({'model':str(final),'neck_keys':9,'body_follow_keys':9,'body_sway_keys':3}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);a=p.parse_args();main(a.project.resolve())
