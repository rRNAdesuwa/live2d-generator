"""Bind a finished nine-head split as a fresh native Cubism XY test model.

No visual acceptance is implied. Native source pixels remain unchanged. The
purpose is to inspect non-key positions before deciding whether to add 25 views.
"""
from pathlib import Path
import argparse,hashlib,json,math,subprocess,sys,time
import numpy as np
from PIL import Image
from frozen_docs import verify_frozen_docs
from cubism_doc_api import ModelDocument
from cubism_contour_keyforms import profile,fit,FIT_MODES
from cubism_compact_mesh import apply as compact
ROOT=Path(__file__).resolve().parents[1]
SLOTS={'back hair':('hair_back',100),'ears':('ears',150),'face':('face',200),
       'nose':('nose',260),'eyewhite':('eye_white',300),'irides':('iris',320),
       'mouth':('mouth',330),'eyelash':('lash',350),'eyebrow':('brow',370),
       'front hair':('hair_front',400),'headwear':('headwear',420),
       'earwear':('ear_accessory',440),'eyewear':('eyewear',460)}
KEYS={'ParamAngleX':[-30,0,30],'ParamAngleY':[-20,0,20]}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def run_tool(argv,log):
    with Path(log).open('x',encoding='utf-8') as f:
        result=subprocess.run([sys.executable,'-B',*[str(x) for x in argv]],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('Native stage failed: '+str(log))

def run(split_receipt,out):
    split_receipt=Path(split_receipt).resolve();out=Path(out).resolve()
    if not out.is_relative_to(ROOT/'workspace'):raise ValueError('Project output required')
    freeze=verify_frozen_docs();deadline=time.monotonic()+4*3600
    print('Binding queued after all nine splits',flush=True)
    while True:
        if split_receipt.is_file():
            split=read(split_receipt)
            if split.get('status')=='completed':break
            if split.get('status')=='failed':raise ValueError('Split failed; binding not started')
        if time.monotonic()>deadline:raise TimeoutError('All nine splits have not completed')
        time.sleep(10)
    if split['frozen_snapshot']!=freeze or verify_frozen_docs()!=freeze:raise ValueError('Requirements changed')
    if len(split['poses'])!=9 or {(p['yaw'],p['pitch']) for p in split['poses']}!={(x,y) for x in [-30,0,30] for y in [-20,0,20]}:raise ValueError('Exactly one complete 3x3 grid required')
    out.mkdir(parents=True,exist_ok=False)
    rec={'schema':'native-head-grid-binding/1','status':'preparing_head_psd','frozen_snapshot':freeze,'split_receipt':str(split_receipt),'split_receipt_sha256':sha(split_receipt),'visual_acceptance':False,'scope':'head and hair XY only; no clothing'}
    save(out/'binding.json',rec)
    sys.path.insert(0,str(ROOT/'.local/psdkit'));from psd_builder import build_psd
    rows=[];omitted=[];layers=[]
    for pose in split['poses']:
        if pose['status']!='completed_native_layers':raise ValueError('Incomplete pose')
        for part in pose['parts']:
            if sha(part['path'])!=part['sha256']:raise ValueError('Generated source changed')
            image=Image.open(part['path']).convert('RGBA');alpha=np.asarray(image)[:,:,3]
            slot,order=SLOTS[part['tag']]
            if int(alpha.max())<16:
                omitted.append({'pose':pose['id'],'slot':slot,'reason':'native output has no alpha >=16','path':part['path'],'sha256':part['sha256']});continue
            box=image.getchannel('A').getbbox();identifier='V_'+pose['id']+'_'+slot
            row={'pose':pose['id'],'slot':slot,'artmesh_id':identifier,'source':part['path'],'image':part['path'],'image_sha256':part['sha256'],'source_kind':'native_generated','draw_order':order,'alpha_bbox':list(box),'parameters':{'ParamAngleX':pose['yaw'],'ParamAngleY':pose['pitch']}}
            rows.append(row);layers.append({'name':identifier,'image':image,'visible':True})
    ordermap={r['artmesh_id']:r['draw_order'] for r in rows};layers.sort(key=lambda v:(ordermap[v['name']],v['name']))
    psd=out/'head_grid.psd'
    build_psd(canvas_size=(1280,1280),layers=layers,out_path=psd,crop_to_content=True,keep_channels=True,overwrite=False)
    materials={'schema':'head-grid-materials/1','canvas':[1280,1280],'psd':str(psd),'psd_sha256':sha(psd),'poses':[{k:p[k] for k in ['id','yaw','pitch']} for p in split['poses']],'layers':rows,'slots':sorted({r['slot'] for r in rows}),'omitted':omitted,'user_acceptance':False}
    material_path=out/'materials.json';save(material_path,materials)
    print('All nine splits complete; importing '+str(len(rows))+' head layers into Cubism',flush=True)
    run_tool([ROOT/'tools/cubism_bootstrap.py',psd,'--output-dir',out/'import','--name','HeadGrid_Imported','--root-prefix','HeadGridRoot','--atlas-size',4096,'--no-auto-mesh','--heap-gb',8,'--timeout-seconds',900],out/'import_driver.log')
    imported=out/'import/HeadGrid_Imported.cmo3';doc=ModelDocument(imported);meshes=[]
    for row in rows:
        x0,y0,x1,y1=row['alpha_bbox'];op={'target':row['artmesh_id'],'rect':[x0,y0,x1-x0,y1-y0],'divisions':[max(2,min(32,math.ceil((x1-x0)/20))),max(2,min(32,math.ceil((y1-y0)/20)))]}
        meshes.append(compact(doc,op))
    gridded=out/'HeadGrid_Static.cmo3';doc.write_new(gridded);save(out/'mesh_receipt.json',meshes)
    doc=ModelDocument(gridded)
    for pid,values in [('ParamAngleX',(-30,30)),('ParamAngleY',(-20,20))]:
        doc.apply({'op':'set_parameter','parameter':pid,'values':{'minValue':values[0],'maxValue':values[1],'defaultValue':0}})
    for slot in materials['slots']:
        doc.apply({'op':'create_part','id':'Group_'+slot,'name':slot,'parent':'__RootPart__'})
        for row in rows:
            if row['slot']==slot:doc.apply({'op':'set_parent_part','target':row['artmesh_id'],'parent':'Group_'+slot})
    profiles={r['artmesh_id']:profile(r['image']) for r in rows};by_key={(r['pose'],r['slot']):r for r in rows}
    poses={(p['yaw'],p['pitch']):p['id'] for p in materials['poses']}
    for row in rows:
        source=doc.source(row['artmesh_id']);own=np.fromstring(doc.field(doc.forms(source)[0][1],'positions').text,sep=' ').reshape(-1,2)
        forms=[]
        for y in KEYS['ParamAngleY']:
            for x in KEYS['ParamAngleX']:
                active=row['parameters']=={'ParamAngleX':x,'ParamAngleY':y}
                cell={'parameters':{'ParamAngleX':x,'ParamAngleY':y},'template_parameters':{},'opacity':1 if active else 0,'draw_order':row['draw_order'],'positions':own.tolist()}
                other=by_key.get((poses[(x,y)],row['slot']))
                if not active and other and profiles[row['artmesh_id']] and profiles[other['artmesh_id']]:
                    cell['positions']=fit(doc,source,profiles[row['artmesh_id']],profiles[other['artmesh_id']])
                forms.append(cell)
        doc.apply({'op':'set_keyform_grid','target':row['artmesh_id'],'space':'parent_local','keys':KEYS,'forms':forms})
        if row['slot']=='iris' and (row['pose'],'eye_white') in by_key:
            doc.apply({'op':'set_clipping','target':row['artmesh_id'],'masks':[by_key[(row['pose'],'eye_white')]['artmesh_id']]})
    authored=out/'HeadGrid_Authored.cmo3';doc.write_new(authored)
    blended=out/'HeadGrid_Blend.cmo3'
    run_tool([ROOT/'tools/cubism_direction_blend.py',authored,'--materials',material_path,'--output',blended],out/'blend_driver.log')
    empty=out/'native_save_spec.json';save(empty,{'operations':[]})
    final=out/'HeadGrid_NineViews.cmo3'
    run_tool([ROOT/'tools/cubism_native_hierarchy.py',blended,'--spec',empty,'--output',final,'--heap-gb',8,'--timeout-seconds',900],out/'native_save_driver.log')
    run_tool([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'export_driver.log')
    if verify_frozen_docs()!=freeze:raise ValueError('Freeze changed before binding completion')
    rec.update(status='bound_exported_ready_for_midpoint_inspection',model=str(final),model_sha256=sha(final),materials=str(material_path),materials_sha256=sha(material_path),sdk=str(out/'sdk'),source_branches=len(rows),xy_keyforms=9*len(rows),geometry_fit=dict(FIT_MODES),source_pixels_changed=False)
    save(out/'binding.json',rec)
    print('Nine head directions bound and exported: '+str(final),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--split-receipt',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();run(a.split_receipt,a.output)
