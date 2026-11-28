"""Measure neck exposure from real Core triangles and atlas opacity.

This uses the registered neck centerline, face and collar occlusion. Hair is
excluded deliberately: hiding the neck with hair must not mask a geometry issue.
It measures exposure, not anatomical correctness.
"""
from pathlib import Path
import argparse,json
import numpy as np
from PIL import Image
from audit_head_neck_attachment import canvas,locate,mesh_alpha,save

def main(folder,capture_dir):
    data=json.loads((folder/capture_dir/'runtime_result.json').read_text(encoding='utf-8'))
    info={k:{'indices':np.array(v['indices']).reshape(-1,3),'uvs':np.array(v['uvs']).reshape(-1,2),'texture_index':v['texture_index']} for k,v in data['mesh_info'].items()}
    pose_ids=['ParamAngleX','ParamAngleY','ParamAngleZ','ParamBodyAngleX','ParamBodyAngleY','ParamBodyAngleZ','ParamBreath']
    rest=next(s for s in data['geometry'] if s['kind'] in ['xy_grid','preservation','neck_key','xyz_calibration'] and all(s['values'].get(k,0)==0 for k in pose_ids))
    nv=canvas(rest['meshes']['Native_neck']);center=(nv[:,0].min()+nv[:,0].max())/2
    queries=np.c_[np.full(600,center),np.linspace(nv[:,1].min()+.1,nv[:,1].max()-.1,600)]
    neck=info['Native_neck'];tri,w,hit=locate(nv,neck['indices'],queries)
    if not hit.all():raise ValueError('Centerline outside neck mesh')
    alphas=[np.asarray(Image.open(folder/'sdk'/t['file']).convert('RGBA'))[:,:,3]/255 for t in data['textures']]
    rows=[]
    for state in data['geometry']:
        neckv=canvas(state['meshes']['Native_neck']);q=(neckv[neck['indices'][tri]]*w[:,:,None]).sum(1);visible=np.ones(len(q))
        for name in ['Native_face','Native_topwear']:
            item=info[name];alpha=mesh_alpha(canvas(state['meshes'][name]),item['indices'],item['uvs'],alphas[item['texture_index']],q,True);visible*=1-alpha
        na=mesh_alpha(neckv,neck['indices'],neck['uvs'],alphas[neck['texture_index']],q,True);visible*=na
        mask=visible>=.5;step=float(np.linalg.norm(q[-1]-q[0])/(len(q)-1))
        indices=np.where(mask)[0];length=len(indices)*step
        rows.append({'name':state['name'],'kind':state['kind'],'values':state['values'],'visible_neck_centerline_length_px':length,
                     'visible_upper_canvas':q[indices[0]].tolist() if len(indices) else None,'visible_lower_canvas':q[indices[-1]].tolist() if len(indices) else None})
    neutral=next(row['visible_neck_centerline_length_px'] for row in rows if row['name']==rest['name'])
    save(folder/'visible_neck_centerline.json',{'model_sha256':data['model_sha256'],'method':'registered actual neck centerline after face/collar alpha occlusion; hair excluded','states':len(rows),'neutral_length_px':neutral,'min_length_px':min(r['visible_neck_centerline_length_px'] for r in rows),'max_length_px':max(r['visible_neck_centerline_length_px'] for r in rows),'anatomical_acceptance':False,'results':rows})
    print(json.dumps({'folder':str(folder),'neutral':neutral,'min':min(r['visible_neck_centerline_length_px'] for r in rows),'max':max(r['visible_neck_centerline_length_px'] for r in rows)}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('--capture-dir',default='joint_audit');a=p.parse_args();main(a.folder.resolve(),a.capture_dir)
