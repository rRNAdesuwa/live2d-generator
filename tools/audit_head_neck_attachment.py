"""Check actual Core neck-cap coverage using mesh triangles and native atlas alpha.

Does not infer natural appearance or anatomical correctness from numeric checks.
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from cubism_attachment import locate
from cubism_doc_api import ModelDocument

def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def positions(d,f):return np.fromstring(d.field(f,'positions').text,sep=' ').reshape(-1,2)
def canvas(v):return (np.array(v).reshape(-1,2)*[1,-1]+.5)*1280


def texture_alpha(alpha,uv,flip):
    h,w=alpha.shape
    return map_coordinates(alpha,[(1-uv[:,1] if flip else uv[:,1])*h-.5,uv[:,0]*w-.5],order=1,mode='constant',cval=0)

def mesh_alpha(vertices,indices,uv,alpha,queries,flip):
    ids,weights,hit=locate(vertices,indices,queries)
    tuv=(uv[indices[ids]]*weights[:,:,None]).sum(1)
    value=texture_alpha(alpha,tuv,flip);value[~hit]=0
    return value

def main(folder,capture_dir='joint_audit'):
    payload_path=folder/capture_dir/'runtime_result.json';data=json.loads(payload_path.read_text())
    # Eye-expression captures store the complete controls in values instead of
    # duplicating every body field. Normalize those documented controls locally.
    for state in data['geometry']:
        for short,pid in [('x','ParamAngleX'),('y','ParamAngleY'),('z','ParamAngleZ'),('bx','ParamBodyAngleX'),('by','ParamBodyAngleY'),('bz','ParamBodyAngleZ')]:
            if short not in state:state[short]=state.get('values',{}).get(pid,0)
    mats=json.loads((folder/'materials_motion.json').read_text())
    if data['model_sha256']!=hashlib.sha256(Path(mats['model']).read_bytes()).hexdigest():raise ValueError('Stale actual geometry')
    layers={i['artmesh_id']:i for i in mats['layers']}
    info={k:{'indices':np.array(v['indices']).reshape(-1,3),'uvs':np.array(v['uvs']).reshape(-1,2),'texture_index':v['texture_index']} for k,v in data['mesh_info'].items()}
    alphas=[np.asarray(Image.open(folder/'sdk'/t['file']).convert('RGBA'))[:,:,3]/255. for t in data['textures']]
    rest=next(s for s in data['geometry'] if s['x']==s['y']==s['bx']==s['by']==s['bz']==0)
    rv={k:canvas(v) for k,v in rest['meshes'].items()}
    neck=info['Native_neck'];face=info['Native_face'];cloth=info['Native_topwear']
    xmin,ymin=rv['Native_neck'].min(0);xmax,ymax=rv['Native_neck'].max(0)
    yy,xx=np.mgrid[np.ceil(ymin):np.floor(ymax):1.,np.ceil(xmin):np.floor(xmax):1.]
    # Source pixels occupy canvas unit squares; sample their centers consistently
    # with OpenGL's normalized UV sampling (texel center = index + 0.5).
    queries=np.c_[xx.ravel()+.5,yy.ravel()+.5]
    source=np.asarray(Image.open(layers['Native_neck']['image']).convert('RGBA'))[:,:,3]/255.
    expected=map_coordinates(source,[queries[:,1]-.5,queries[:,0]-.5],order=1,mode='constant',cval=0)
    orientation_errors={str(flip):float(np.mean(abs(mesh_alpha(rv['Native_neck'],neck['indices'],neck['uvs'],alphas[neck['texture_index']],queries,flip)-expected))) for flip in [False,True]}
    flip=min([False,True],key=lambda f:orientation_errors[str(f)])
    if orientation_errors[str(flip)]>.025:raise ValueError('Native UV/source-alpha agreement failed: '+str(orientation_errors))
    opaque=expected>=.8
    cap=opaque&(queries[:,1]<=queries[opaque,1].min()+8)
    top_queries=queries[cap];tri,weights,hit=locate(rv['Native_neck'],neck['indices'],top_queries)
    if not hit.all():raise ValueError('Neck cap points lie outside native mesh')
    joint=np.array(mats['head_neck_joint_canvas'])[None,:]
    joint_tri,joint_weights,joint_hit=locate(rv['Native_neck'],neck['indices'],joint)
    if not joint_hit.all():raise ValueError('Joint outside native neck mesh')
    collar=opaque&(mesh_alpha(rv['Native_topwear'],cloth['indices'],cloth['uvs'],alphas[cloth['texture_index']],queries,flip)>=.8)
    collar_queries=queries[collar];ctri,cweights,chit=locate(rv['Native_neck'],neck['indices'],collar_queries)
    if not chit.all() or not len(collar_queries):raise ValueError('Collar overlap unavailable')
    rows=[];design=np.c_[rv['Native_neck'],np.ones(len(rv['Native_neck']))]
    top_index=np.where(abs(rv['Native_neck'][:,1]-ymin)<.001)[0];bottom_index=np.where(abs(rv['Native_neck'][:,1]-ymax)<.001)[0]
    for state in data['geometry']:
        nv=canvas(state['meshes']['Native_neck']);fv=canvas(state['meshes']['Native_face']);cv=canvas(state['meshes']['Native_topwear'])
        cap_points=(nv[neck['indices'][tri]]*weights[:,:,None]).sum(1)
        covered=mesh_alpha(fv,face['indices'],face['uvs'],alphas[face['texture_index']],cap_points,flip)
        joint_point=(nv[neck['indices'][joint_tri]]*joint_weights[:,:,None]).sum(1)
        joint_coverage=mesh_alpha(fv,face['indices'],face['uvs'],alphas[face['texture_index']],joint_point,flip)[0]
        collar_points=(nv[neck['indices'][ctri]]*cweights[:,:,None]).sum(1)
        collar_coverage=mesh_alpha(cv,cloth['indices'],cloth['uvs'],alphas[cloth['texture_index']],collar_points,flip)
        fitted=np.linalg.lstsq(design,nv,rcond=None)[0]
        edge=nv[top_index[-1]]-nv[top_index[0]];axis=nv[bottom_index].mean(0)-nv[top_index].mean(0)
        angle=float(np.rad2deg(np.arccos(np.clip(np.dot(edge,axis)/(np.linalg.norm(edge)*np.linalg.norm(axis)),-1,1))))
        rows.append({k:state[k] for k in ['name','kind','x','y','bx','by','bz']}|{'z':state.get('z',0),'neck_cap_opaque_covered_fraction':float(np.mean(covered>=.8)),'neck_cap_mean_face_alpha':float(covered.mean()),'joint_face_alpha':float(joint_coverage),'collar_overlap_retained_fraction':float(np.mean(collar_coverage>=.75)),'neck_edge_axis_angle_deg':angle,'neck_affine_residual_px':float(np.max(abs(design@fitted-nv))),'joint_canvas':joint_point[0].tolist()})
    result={'schema':'actual-core-head-neck-coverage/1','actual_geometry':str(payload_path),'model_sha256':data['model_sha256'],'states':len(rows),
        'method':'Actual Core vertex positions, triangle barycentric mapping, native 4096 atlas alpha; no language-model judgement',
        'uv_flip_y':flip,'uv_source_alpha_mean_errors':orientation_errors,
        'neck_cap_samples':len(top_queries),'neck_cap_height_px':8,'collar_samples':len(collar_queries),
        'min_neck_cap_opaque_covered_fraction':min(r['neck_cap_opaque_covered_fraction'] for r in rows),
        'min_joint_face_alpha':min(r['joint_face_alpha'] for r in rows),
        'min_collar_overlap_retained_fraction':min(r['collar_overlap_retained_fraction'] for r in rows),
        'max_neck_axis_deviation_from_right_angle_deg':max(abs(r['neck_edge_axis_angle_deg']-90) for r in rows),
        'max_neck_affine_residual_px':max(r['neck_affine_residual_px'] for r in rows),
        'anatomical_correctness_verified':False,'natural_motion_verified':False,'user_acceptance':False,'states_detail':rows}
    save(folder/'attachment_coverage.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='states_detail'},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('--capture-dir',default='joint_audit');a=p.parse_args();main(a.folder.resolve(),a.capture_dir)
