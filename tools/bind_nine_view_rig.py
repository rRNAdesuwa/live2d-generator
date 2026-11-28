"""Bind existing nine-view generated layers to the existing character skeleton.

Pure API execution, no image generation and no user-interface input. Each
direction owns independent image-bearing ArtMeshes and real XY keyforms. Shared
secondary-motion bones are reused; old frontal projection keyforms are removed.
"""
from pathlib import Path
import argparse, copy, hashlib, itertools, json, os, subprocess, sys, time
from cubism_doc_api import ModelDocument
from cubism_contour_keyforms import profile,fit,FIT_MODES
import numpy as np
from PIL import Image
from frozen_docs import verify_frozen_docs, generation_policy

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'assets/library/rig_templates/character_03'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
def run(args,log):
    with Path(log).open('x',encoding='utf-8') as f:
        subprocess.run([sys.executable,'-B',*[str(a) for a in args]],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True,
                       env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})

def bone(slot):
    for prefix,name in [('wing','Rig_WingWarp'),('leg','Rig_Leg'),('shoe','Rig_Leg'),
            ('arm_sleeve','Rig_ArmWarp'),('ear_accessory','Rig_Ear'),('ear','Rig_Ear'),
            ('iris','Rig_EyeGaze'),('brow','Rig_Brow')]:
        if slot in (prefix+'_R',prefix+'_L'):return name+slot[-1]
    if slot in ['hair_back_tail_combined','tail']:return 'Rig_BackTail'
    if slot=='hair_front':return 'Rig_HairFront'
    if slot in ['skirt_front','skirt_back']:return 'Rig_Skirt'
    if slot=='neck':return 'Rig_Neck'
    if slot in ['face','nose','headwear','ear','eye_white','iris','lash','brow','ear_accessory','eyewear'] or slot.startswith(('eye_white_','lash_')):
        return 'Rig_HeadXY'
    return 'Rig_BodyXY'

def bind(material_path,out):
    verify_frozen_docs(ROOT)
    started=time.monotonic();out.mkdir(parents=True,exist_ok=False)
    m=read(material_path);assert m['status']=='prepared_for_binding'
    frozen=sha(ROOT/'FROZEN_TECH_PATH.md');assert frozen==read(ROOT/'FROZEN_TECH_PATH.lock.json')['sha256']
    assert sha(m['psd'])==m['psd_sha256']
    for r in m['layers']:assert sha(r['image'])==r['image_sha256']
    template=BASE/'character_hierarchy_static_01_DRAFT.cmo3'
    doc=ModelDocument(template)
    old_ids=[doc.source_id(s) for s in doc.sources if s.tag=='CArtMeshSource' and doc.source_id(s).startswith('char_')]
    for identifier in old_ids:doc.apply({'op':'set_visibility','target':identifier,'value':False})
    clean=out/'static_template_without_old_character.cmo3';doc.write_new(clean)
    print('Native import: '+str(len(m['layers']))+' source branches',flush=True)
    import_args=[ROOT/'tools/cubism_bootstrap.py',m['psd'],'--template',clean,'--output-dir',out/'import',
        '--name','character_nine_views','--root-prefix','NineViewRoot','--atlas-size','4096',
        '--no-auto-mesh','--heap-gb','12','--timeout-seconds','900']
    run(import_args,out/'import_driver.log')
    imported=out/'import/character_nine_views.cmo3'
    # A deterministic source grid avoids the native contour mesher dropping
    # thin brows/noses. It changes topology only, never source PNG pixels.
    meshes=[]
    for r in m['layers']:
        alpha=np.asarray(Image.open(r['image']))[:,:,3]
        yy,xx=np.nonzero(alpha>15)
        if not len(xx):yy,xx=np.nonzero(alpha)
        x0=max(0,int(xx.min())-12);y0=max(0,int(yy.min())-12)
        x1=min(1280,int(xx.max())+13);y1=min(1280,int(yy.max())+13)
        meshes.append({'target':r['artmesh_id'],'rect':[x0,y0,x1-x0,y1-y0],
            'divisions':[max(2,min(32,int(np.ceil((x1-x0)/24)))),max(2,min(32,int(np.ceil((y1-y0)/24))))]})
    grid_spec=out/'source_mesh_grids.json';save(grid_spec,{'meshes':meshes})
    gridded=out/'character_nine_views_gridded.cmo3'
    run([ROOT/'tools/cubism_compact_mesh.py',imported,'--spec',grid_spec,'--output',gridded],out/'mesh_driver.log')
    operations=[]
    # Native preserving conversion inserts the original static character chain
    # below the newly imported common root. Author animation only afterwards.
    for r in m['layers']:
        r['bone']=bone(r['slot'])
        operations.append({'op':'reparent_preserve','target':r['artmesh_id'],'parent':r['bone']})
    spec=out/'hierarchy.json';save(spec,{'operations':operations})
    static=out/'character_nine_views_static.cmo3'
    run([ROOT/'tools/cubism_native_hierarchy.py',gridded,'--spec',spec,'--output',static,
        '--heap-gb','12','--timeout-seconds','900'],out/'hierarchy_driver.log')
    return finish(material_path,out,m,static,old_ids,frozen,started)

def finish(material_path,out,m,static,old_ids,frozen,started):
    policy_snapshot=generation_policy(ROOT)
    doc=ModelDocument(static);report=[]
    for row in m['layers']:row['bone']=bone(row['slot'])
    original=read(BASE/'character_binding_01_spec.json')['operations']
    no_front_projection={'Rig_HeadXY','Rig_HairHeadXY','Rig_EarR','Rig_EarL','Rig_Neck'}
    for operation in original:
        op=copy.deepcopy(operation)
        if op['op']=='create_parameter':
            if op['parameter'] not in doc.parameters:report+=doc.apply(op)
            continue
        target=op.get('target','')
        if target.startswith('char_') or target in no_front_projection:continue
        if target=='Rig_BackTail':
            # Z is the legitimate head-roll field for the upper portion of the
            # combined back-hair/tail source. Only the old fake XY turn goes.
            op['keys']={k:v for k,v in op['keys'].items() if k not in ['ParamAngleX','ParamAngleY']}
            op['forms']=[c for c in op['forms'] if all(c['parameters'].get(p,0)==0 for p in ['ParamAngleX','ParamAngleY'])]
            for cell in op['forms']:cell['parameters']={k:v for k,v in cell['parameters'].items() if k in op['keys']}
        report+=doc.apply(op)
    axes={'ParamAngleX':[-30,0,30],'ParamAngleY':[-20,0,20]}
    by_key={(r['pose'],r['slot']):r for r in m['layers']}
    pose_by_cell={(r['yaw'],r['pitch']):r['id'] for r in m['poses']}
    profiles={r['artmesh_id']:profile(r['image']) for r in m['layers']}
    geometry_fit_count=0
    # One semantic grouping tree for convenient DSH editing, with explicit draw
    # orders so rear clothing never sits above legs because of import order.
    groups={}
    for r in m['layers']:
        slot=r['slot'];parent='Group_'+slot
        if slot not in groups:
            doc.apply({'op':'create_part','id':parent,'name':slot,'parent':'__RootPart__'})
            groups[slot]=parent
        doc.apply({'op':'set_parent_part','target':r['artmesh_id'],'parent':parent})
        forms=[]
        for y in axes['ParamAngleY']:
            for x in axes['ParamAngleX']:
                own=r['parameters']=={'ParamAngleX':x,'ParamAngleY':y}
                cell={'parameters':{'ParamAngleX':x,'ParamAngleY':y},'template_parameters':{},
                      'opacity':float(own),'draw_order':r['draw_order']}
                target=by_key.get((pose_by_cell[(x,y)],slot))
                if not own and target and profiles[r['artmesh_id']] and profiles[target['artmesh_id']]:
                    cell['positions']=fit(doc,doc.source(r['artmesh_id']),profiles[r['artmesh_id']],profiles[target['artmesh_id']])
                    geometry_fit_count+=1
                forms.append(cell)
        doc.apply({'op':'set_keyform_grid','target':r['artmesh_id'],'space':'parent_local','keys':axes,'forms':forms})
    # Iris clipping uses the same direction and same side's eye-white.
    for r in m['layers']:
        if r['slot'].startswith('iris'):
            suffix=r['slot'][len('iris'):];white=by_key.get((r['pose'],'eye_white'+suffix))
            if white:doc.apply({'op':'set_clipping','target':r['artmesh_id'],'masks':[white['artmesh_id']]})
    labels=read(BASE/'parameter_label_spec.json')['operations']
    for op in labels:
        if op['parameter'] in doc.parameters:doc.apply(op)
    bound=out/'character_nine_views_bound.cmo3';doc.write_new(bound)
    from cubism_direction_blend import apply as apply_blend
    blended=out/'character_nine_views_blended.cmo3'
    apply_blend(bound,material_path,blended)
    physics=BASE/'character_secondary_03.physics3.json'
    final=out/'character_nine_views_physics.cmo3'
    run([ROOT/'tools/cubism_physics_import.py',blended,'--physics',physics,'--output',final,'--heap-gb','12','--timeout-seconds','900'],out/'physics_driver.log')
    run([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit','1280','--heap-gb','12','--timeout-seconds','900'],out/'export_driver.log')
    record={'schema':'nine-view-character-binding/1','status':'native_bound_and_exported_needs_motion_check',
        'materials':str(material_path),'materials_sha256':sha(material_path),'model':str(final),
        'model_sha256':sha(final),'sdk':str(out/'sdk'),'poses':m['poses'],'sources':m['layers'],
        'mouth_policy':'Existing generic mouth and its keyforms preserved; no new mouth work.',
        'old_character_meshes_hidden':old_ids,'front_projection_removed':sorted(no_front_projection),
        'direction_keyforms':len(m['layers'])*9,'source_branches':len(m['layers']),
        'transition_geometry_forms':geometry_fit_count,
        'transition_geometry_method':'Bounded same-slot silhouette correspondence. Headwear and escaping contour fits use a positive bbox-affine fallback to prevent visible spikes. Native own-node geometry and texture pixels unchanged; not measured 3D or anatomical anchors.',
        'transition_geometry_fit_modes':dict(FIT_MODES),
        'common_secondary_motion':'body, head Z, arms, elbows, legs, wings, gaze, brows, front/back hair, skirt, tail, breathing',
        'qwen_calls':0,'ui_input_calls':0,'elapsed_seconds':time.monotonic()-started,
        'frozen_sha256':frozen,'frozen_docs':policy_snapshot['freeze'],
        'motion_policy_requirement':policy_snapshot['motion'],
        'motion_policy_applied':False,
        'limitations':[
            'The historical template movement has not automatically been clamped to the new LAYER motion policy. Do not claim the new limits are implemented.',
            'Existing directional source artwork is reused with its original missing/combined elements; no new artwork is fabricated.',
            'XY nodes select corresponding actual images. Transition geometry uses measured same-slot silhouettes; texture crossfade can still show detail differences or transparency and requires the short motion review.',
            'Arm/sleeve and some hair/tail materials remain combined where native subdivision cannot separate them.',
            'No claim of final user artistic acceptance.']}
    assert sha(ROOT/'FROZEN_TECH_PATH.md')==frozen
    assert verify_frozen_docs(ROOT)['bundle_sha256']==policy_snapshot['freeze']['bundle_sha256']
    save(out/'binding.json',record)
    print(json.dumps({k:record[k] for k in ['status','model','source_branches','direction_keyforms','qwen_calls','ui_input_calls']},ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--resume-static',type=Path,help='Reuse a completed native static hierarchy after a later authoring failure; never re-import or infer images')
    a=p.parse_args()
    verify_frozen_docs(ROOT)
    if a.resume_static:
        material=a.materials.resolve();m=read(material);static=a.resume_static.resolve();out=a.output.resolve()
        out.mkdir(parents=True,exist_ok=True)
        frozen=sha(ROOT/'FROZEN_TECH_PATH.md');assert frozen==read(ROOT/'FROZEN_TECH_PATH.lock.json')['sha256']
        assert sha(m['psd'])==m['psd_sha256']
        for r in m['layers']:assert sha(r['image'])==r['image_sha256']
        d=ModelDocument(static)
        assert {d.source_id(s) for s in d.sources if s.tag=='CArtMeshSource' and d.source_id(s).startswith('V_')}=={r['artmesh_id'] for r in m['layers']}
        old_ids=[d.source_id(s) for s in d.sources if s.tag=='CArtMeshSource' and d.source_id(s).startswith('char_')]
        finish(material,out,m,static,old_ids,frozen,time.monotonic())
    else:bind(a.materials.resolve(),a.output.resolve())
