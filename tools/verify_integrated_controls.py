"""Check real integrated-control results and prepare a bounded image review batch."""
from pathlib import Path
import hashlib,json,itertools
import numpy as np
from PIL import Image,ImageDraw
from cubism_doc_api import ModelDocument
from audit_head_neck_attachment import canvas,locate
from package_head_motion_evidence import neutral

ROOT=Path(__file__).resolve().parents[1]
RIG=ROOT/'workspace/single_front_native_20261113/rigging'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def pts(d,f):return np.fromstring(d.field(f,'positions').text,sep=' ').reshape(-1,2)

def main():
    folder=RIG/'native_integrated_controls_v17';binding=read(folder/'binding.json');runtime=folder/'control_audit/runtime_result.json';data=read(runtime)
    if data['model_sha256']!=sha(binding['model']) or len(data['geometry'])!=399:raise ValueError('Incomplete or stale actual capture')
    if data['geometry'][-1]['name']!='expression_motion_089':raise ValueError('Last state missing')
    states=data['geometry'];rest=next(s for s in states if s['kind']=='preservation' and all(v==0 for v in s['values'].values()))
    d=ModelDocument(binding['model']);old=ModelDocument(binding['source']);diff=[];checked=0
    for s in old.sources:
        ident=old.source_id(s)
        if ident in ['NativeHeadXY','Rotation2']:continue
        target=d.source(ident);before=old.forms(s);after=d.forms(target);checked+=1
        if [p for p,f in before]!=[p for p,f in after]:diff.append([ident,'keys']);continue
        for (p,f),(q,g) in zip(before,after):
            if old.field(f,'positions') is not None:
                if not np.allclose(pts(old,f),pts(d,g),rtol=0,atol=2e-6,equal_nan=True):diff.append([ident,'positions'])
            elif f.attrib!=g.attrib:diff.append([ident,'properties'])
        def parent(doc,node):
            p=doc.resolve(doc.named(node,'targetDeformerGuid','CDeformerGuid'));return p.get('uuid') if p is not None else None
        if parent(old,s)!=parent(d,target):diff.append([ident,'parent'])
    closed=[];spiral=[];mouth=[]
    mouth_ids=['Generic_mouth_inner','Generic_tongue','Generic_teeth_upper','Generic_lip_lower','Generic_lip_upper']
    for state in states:
        if state['kind']=='spiral':
            q=state['values'];entry={'state':state['name'],'values':q,'checks':[]}
            for side in ['LEFT','RIGHT']:
                normal=state['opacities']['Native_iris_'+side];replacement=state['opacities']['Generic_spiral_'+side];white=state['opacities']['Native_eye_white_'+side]
                eye=q['ParamEyeLOpen'];switch=q['ParamEyeSpiral']
                entry['checks'].append({'side':side,'normal_iris':normal,'spiral':replacement,'white':white,'valid':(normal==replacement==white==0) if eye==0 else (normal==0 and replacement==1 if switch==1 else replacement==0 and normal==1)})
            spiral.append(entry)
        if state['kind']=='mouth' and state['values']['ParamMouthOpenY']==0:
            orders=state['render_orders'];mouth.append({'state':state['name'],'all_generic_opacity_one':all(state['opacities'][id]==1 for id in mouth_ids),'generic_below_face':all(orders[id]<orders['Native_face'] for id in mouth_ids),'native_closed_ink_opacity':state['opacities']['Native_mouth']})
    # Actual pupil-region area and untouched iris-boundary displacement.
    pupil_measure=read(RIG/'native_expressions_v12/expression_spec.json')['pupil_measurement'];pupil=[]
    small0=next(s for s in states if s['kind']=='pupil' and s['values']['ParamPupilSmall']==0);small1=next(s for s in states if s['kind']=='pupil' and s['values']['ParamPupilSmall']==1)
    for side,radii in [('LEFT',[18,17]),('RIGHT',[21,25])]:
        id='Native_iris_'+side;source=d.source(id);native=pts(d,source);ix=np.fromstring(d.field(source,'indices').text,sep=' ',dtype=int).reshape(-1,3)
        a=canvas(small0['meshes'][id]);b=canvas(small1['meshes'][id])
        if len(native)!=len(a):raise ValueError('Pupil topology changed at export')
        center=np.array(pupil_measure[side]['center']);outside=np.linalg.norm((native-center)/radii,axis=1)>=1
        bounds=pupil_measure[side]['measured_dark_bbox'];x0,y0,x1,y1=bounds;query=np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
        tri,w,hit=locate(native,ix,query)
        if not hit.all():raise ValueError('Registered pupil outside source')
        qa=(a[ix[tri]]*w[:,:,None]).sum(1);qb=(b[ix[tri]]*w[:,:,None]).sum(1)
        def area(q):return abs(np.dot(q[:,0],np.roll(q[:,1],-1))-np.dot(q[:,1],np.roll(q[:,0],-1)))/2
        pupil.append({'side':side,'registered_pupil_region_area_ratio':area(qb)/area(qa),'outside_ring_max_delta_px':float(np.max(np.linalg.norm((b-a)[outside],axis=1))),'area_is_geometry_footprint_not_a_claim_of_pixel_segmentation':True})
    hair=[]
    for s in states:
        if s['kind']!='hair_control':continue
        deltas={id:float(np.max(np.linalg.norm(canvas(s['meshes'][id])-canvas(rest['meshes'][id]),axis=1))) for id in ['Native_face','Native_neck','Native_hair_front','Native_hair_back']}
        roots={}
        for id,y in [('Native_hair_front',135),('Native_hair_back',175)]:
            native=pts(d,d.source(id));mask=native[:,1]<=y
            if not mask.any():raise ValueError('No registered hair roots')
            roots[id]=float(np.max(np.linalg.norm((canvas(s['meshes'][id])-canvas(rest['meshes'][id]))[mask],axis=1)))
        hair.append({'state':s['name'],'parameter':s['values'],'max_delta_px':deltas,'root_max_delta_px':roots})
    physics=[s for s in states if s['kind']=='physics'];physics_ranges={pid:[min(s['physical_values'][pid] for s in physics),max(s['physical_values'][pid] for s in physics)] for pid in ['ParamHairFront','ParamHairSide','ParamHairBack']}
    capabilities=read(folder/'capabilities.json');report={'schema':'integrated-controls-verification/1','model_sha256':data['model_sha256'],'states':len(states),'nonfinite':data['nonfinite'],'flipped_triangles':data['flipped_triangles'],'unaffected_sources_checked':checked,'unexpected_changes':diff,
        'parameters':len(capabilities['parameters']),'structurally_bound':sum(p['bound_in_live_model'] for p in capabilities['parameters']),
        'closed_mouth':mouth,'eye_replacement':spiral,'all_eye_replacement_checks':all(c['valid'] for s in spiral for c in s['checks']),
        'pupil':pupil,'manual_hair':hair,'physics_range':physics_ranges,'physics_last_frame':physics[-1]['physical_values'],
        'runner_transport':'CDP timed out serializing the already completed 453 MB window.result. Complete server-side result has 399 states and final frame 089. No generation was restarted. Future runs use --compact-result.',
        'user_acceptance':False,'visual_review':'pending'}
    save(folder/'controls_verification.json',report)
    neck_ids=['Native_face','Native_neck','Native_topwear','Native_hair_front','Native_hair_back','Native_footwear_LEFT','Native_footwear_RIGHT']
    neck_data={k:v for k,v in data.items() if k not in ['geometry','mesh_info']};neck_data.update(mesh_info={k:data['mesh_info'][k] for k in neck_ids},geometry=[{**{k:v for k,v in s.items() if k not in ['meshes','opacities','render_orders']},'meshes':{k:s['meshes'][k] for k in neck_ids}} for s in states],projection_from=str(runtime),projection_sha256=sha(runtime))
    metrics=folder/'neck_metrics';metrics.mkdir(exist_ok=False);save(metrics/'runtime_result.json',neck_data)
    evidence=folder/'evidence';evidence.mkdir(exist_ok=False);selected=[]
    prior=RIG/'native_neck_depth_v15/body_relative/joint_audit'
    # Identical full parameter states for the neck before/after comparisons.
    def find(kind,values):return next(s for s in states if s['kind']==kind and s['values']==values)
    worst={'ParamAngleX':-30,'ParamAngleY':30,'ParamAngleZ':-30,'ParamBodyAngleX':-10,'ParamBodyAngleY':-10,'ParamBodyAngleZ':-10,'ParamBreath':1}
    for label,path in [('N1',prior/'neck_027.png'),('N2',folder/'control_audit'/(find('neck_body',worst)['name']+'_neck.png')),('N3',prior/'neck_022.png'),('N4',folder/'control_audit'/(find('preservation',{'ParamAngleX':0,'ParamAngleY':30})['name']+'_neck.png'))]:selected.append((label,path))
    chosen=[('E1',rest),('E2',find('mouth',{'ParamMouthOpenY':.0495,'ParamMouthForm':0})),('E3',find('mouth',{'ParamMouthOpenY':.35,'ParamMouthForm':0})),('E4',find('mouth',{'ParamMouthOpenY':1,'ParamMouthForm':0})),('E5',small1),('E6',find('spiral',{'ParamEyeSpiral':1,'ParamEyeLOpen':1,'ParamEyeROpen':1,'ParamAngleX':0})),('E7',find('spiral',{'ParamEyeSpiral':0,'ParamEyeLOpen':0,'ParamEyeROpen':0,'ParamAngleX':0})),('E8',next(s for s in states if s['kind']=='brow_combined' and s['values']['ParamBrowLY']==1)),('E9',find('cheek',{'ParamCheek':1}))]
    selected += [(label,folder/'control_audit'/(s['name']+'_face.png')) for label,s in chosen]
    images=[]
    for label,path in selected:
        dest=evidence/(label+'.png');neutral(path).save(dest);images.append({'label':label,'path':str(dest),'sha256':sha(dest)})
    save(evidence/'review_spec.json',{'model':'deepseek-flash','effort':'high','max_tokens':22000,'images':images,
        'prompt':'请审核所附实际Cubism渲染，标签不代表通过。N1/N2为同姿势一对，N3/N4为另一姿势一对，请比较头颈是否斜扯、过长、压缩、断裂或像接在下巴尖，给偏好或无法判断。E1为中性参照，其余E图逐图检查眼睛/嘴/眉毛/腮红的可见状态与缺陷：闭嘴到张嘴是否残留双线或黑缝、通用嘴画风是否协调、闭眼是否残留虹膜或褶线生硬、圈圈眼是否仍有普通虹膜、缩瞳是否连整个虹膜/高光都拉坏。只判断像素，不推测后台操作。不把柔和源画风当新增运动模糊，不以连通代替自然。单帧不能确认真实枕骨或连续运动就明确unknown。输出JSON包含neck_pairs:[{pair,preferred,reason,remaining_defects,confidence}],expression_images:[{id,observed_state,visible_defects,confidence}],required_corrections,anatomical_pivot_confirmed。'})
    save(evidence/'state_identity.json',{'neck_pairs':{'N1':'v15 depth40 worst','N2':'v17 same worst','N3':'v15 up','N4':'v17 up'},'expression_states':{label:{'name':s['name'],'values':s['values']} for label,s in chosen}})
    print(json.dumps({k:report[k] for k in ['states','nonfinite','flipped_triangles','unaffected_sources_checked','unexpected_changes','parameters','structurally_bound','all_eye_replacement_checks','pupil','physics_range']}),flush=True)

if __name__=='__main__':main()
