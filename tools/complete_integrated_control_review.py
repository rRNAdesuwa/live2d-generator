"""Finish pending verification from saved actual renders; never rerun rendering."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from PIL import Image
import imageio.v2 as imageio
from audit_head_neck_attachment import canvas,mesh_alpha
from package_head_motion_evidence import neutral

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,j):p.write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def main(folder):
    binding=read(folder/'binding.json');model_sha=sha(Path(binding['model']))
    sliders=read(folder/'slider_audit/runtime_result.json')
    if sliders['model_sha256']!=model_sha or sliders['states']!=90:raise ValueError('Incomplete slider render')
    rows=[]
    for p in sliders['parameters']:
        variants=[]
        for variant in p['variants']:
            counts={}
            for view in ['face','full']:
                base=folder/'slider_audit'/(p['prefix']+'_base_'+view+'.png')
                end=folder/'slider_audit'/(p['prefix']+'_'+variant['label']+'_'+view+'.png')
                a=np.asarray(neutral(base)).astype(np.int16);b=np.asarray(neutral(end)).astype(np.int16)
                delta=np.max(abs(a-b),axis=2);mask=delta>3;ys,xs=np.where(mask)
                counts[view]={'changed_pixels_gt_3':int(mask.sum()),'maximum_channel_delta':int(delta.max()),
                              'bbox':None if not len(xs) else [int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)],
                              'baseline_sha256':sha(base),'endpoint_sha256':sha(end)}
            variants.append({'label':variant['label'],'value':variant['value'],'actual_pixels':counts})
        rows.append({'parameter':p['parameter'],'active_context':p['context'],'variants':variants,
                     'visible_change':any(c['changed_pixels_gt_3']>0 for v in variants for c in v['actual_pixels'].values())})
    save(folder/'slider_visibility.json',{'model_sha256':model_sha,'actual_states':90,'parameters':len(rows),
         'visibly_changed':sum(r['visible_change'] for r in rows),'method':'Neutral alpha composite; RGB difference >3/255 in actual saved Core frames. Visibility does not imply artistic quality.',
         'runner_limitation':'Monitoring runner reported No page target appeared; independent server-side actual result and all frames completed. No successful browser-console audit is claimed.',
         'rows':rows})
    print('Slider visible changes:',sum(r['visible_change'] for r in rows), '/',len(rows),flush=True)
    print('No visible change:',[r['parameter'] for r in rows if not r['visible_change']],flush=True)
    data=read(folder/'control_audit/runtime_result.json')
    if data['model_sha256']!=model_sha or len(data['geometry'])!=399:raise ValueError('Incomplete control render')
    face=data['mesh_info']['Native_face'];ix=np.array(face['indices']).reshape(-1,3);uv=np.array(face['uvs']).reshape(-1,2)
    alpha=np.asarray(Image.open(folder/'sdk'/data['textures'][face['texture_index']]['file']).convert('RGBA'))[:,:,3]/255.
    mouth_ids=['Generic_mouth_inner','Generic_tongue','Generic_teeth_upper','Generic_lip_lower','Generic_lip_upper'];coverage=[]
    for state in data['geometry']:
        if state['kind']!='mouth' or state['values']['ParamMouthOpenY']!=0:continue
        values=[]
        for mid in mouth_ids:
            vertices=canvas(state['meshes'][mid]);indices=np.array(data['mesh_info'][mid]['indices']).reshape(-1,3)
            queries=np.concatenate([vertices,vertices[indices].mean(1)])
            a=mesh_alpha(canvas(state['meshes']['Native_face']),ix,uv,alpha,queries,True)
            values.append({'mesh':mid,'vertices_and_triangle_centers':len(queries),'minimum_face_alpha':float(a.min()),
                           'covered_fraction_alpha_095':float(np.mean(a>=.95)),'below_face':state['render_orders'][mid]<state['render_orders']['Native_face']})
        coverage.append({'state':state['name'],'values':state['values'],'meshes':values})
    physics=[s for s in data['geometry'] if s['kind']=='physics']
    save(folder/'closed_mouth_coverage.json',{'model_sha256':model_sha,'method':'Actual generic mesh vertices and triangle centers sampled against actual face atlas alpha; requires actual render order below face.',
         'all_sampled_points_covered':all(v['minimum_face_alpha']>=.95 and v['below_face'] for s in coverage for v in s['meshes']),'states':coverage})
    save(folder/'physics_timeline.json',{'model_sha256':model_sha,'frames':[{'frame':s['frame'],'time':s['time'],'input':s['values'],'output':s['physical_values']} for s in physics]})
    out=folder/'motion_evidence';out.mkdir(exist_ok=False)
    for prefix,count,stem in [('expression_motion_',90,'expressions'),('hair_motion_',120,'hair_physics')]:
        frames=[folder/'control_audit'/(prefix+f'{k:03d}_head.png') for k in range(count)]
        with imageio.get_writer(out/(stem+'.mp4'),fps=30,codec='libx264',quality=9,macro_block_size=16) as writer:
            for path in frames:writer.append_data(np.asarray(neutral(path)))
    save(out/'receipt.json',{'model_sha256':model_sha,'source':'Existing actual Core frames, no model rerender or material edits','fps':30,
         'files':{p.name:sha(p) for p in out.iterdir() if p.suffix=='.mp4'}})
    print('Closed mouth covered:',all(v['minimum_face_alpha']>=.95 and v['below_face'] for s in coverage for v in s['meshes']),flush=True)
    print('Physics stop samples:',[{k:s[k] for k in ['frame','physical_values']} for s in physics if s['frame'] in [85,89,90,91,95,100,119]],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);a=p.parse_args();main(a.folder.resolve())
