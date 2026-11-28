"""Prepare a reviewed DS material candidate for a static native Cubism import.

Records measured alpha-contour anchors and an unused interior check point in
each source's own coordinates. These are geometric, not anatomical, landmarks.
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from PIL import Image

from frozen_docs import verify_frozen_docs, generation_policy
from prepare_single_front_native import measured_pair_axis, main as import_static
from deepseek_workflow_driver import ROOT, read, save, sha


def geometric_points(alpha):
    yy,xx=np.nonzero(alpha>=16)
    if len(xx)<4:raise ValueError('Four distinct visible source points are required')
    points=np.column_stack([xx,yy]);chosen=[]
    for axis,extreme,label in [(0,xx.min(),'visible_left_contour'),(0,xx.max(),'visible_right_contour'),(1,yy.min(),'visible_top_contour')]:
        candidates=points[points[:,axis]==extreme]
        candidates=candidates[np.argsort(candidates[:,1-axis])]
        ordered=sorted(candidates.tolist(),key=lambda p:abs(p[1-axis]-np.median(candidates[:,1-axis])))
        point=next((p for p in ordered if p not in [v['xy'] for v in chosen]),None)
        if point is None:
            point=next(p.tolist() for p in points if p.tolist() not in [v['xy'] for v in chosen])
            label='distinct_visible_contour_sample'
        chosen.append({'label':label,'xy':point,'kind':'measured_geometry_not_anatomy'})
    center=points.mean(axis=0);order=np.argsort(((points-center)**2).sum(axis=1))
    check=next(points[i].tolist() for i in order if points[i].tolist() not in [v['xy'] for v in chosen])
    return chosen,{'label':'independent_visible_interior_check','xy':check,'kind':'not_used_to_fit_or_change_transform'}


def main(project,approval,*,output=None,config_dir=None):
    freeze=verify_frozen_docs();gate=read(approval)
    if gate['frozen_snapshot']!=freeze or gate.get('pass_for_static_import') is not True:
        raise ValueError('Actual secondary approval for this static import is required')
    candidate_path=Path(gate['candidate'])
    if not candidate_path.is_relative_to(project) or sha(candidate_path)!=gate['candidate_sha256']:
        raise ValueError('Wrong or changed material candidate')
    candidate=read(candidate_path)
    if candidate['frozen_snapshot']!=freeze or candidate['missing']:
        raise ValueError('Candidate rules changed or actual materials are missing')
    config=project/'rigging/config' if config_dir is None else Path(config_dir).resolve()
    out=project/'rigging/native_autoface_fresh_v1' if output is None else Path(output).resolve()
    if output is not None or config_dir is not None:
        if (out != project/'rigging/native_autoface_fresh_complete_v1'
                or config != project/'rigging/config/ds_fresh_complete_static_v1/import_config'):
            raise ValueError('Only the bounded new DS static-import branch is supported')
    config.mkdir(parents=True,exist_ok=True)
    if out.exists():raise ValueError('Static attempt already exists; preserve it')
    rows=[];geometry=[];focus=None
    pairs={'iris','brow','eye_white','lash','ears','ear_accessory','handwear','legwear','footwear'}
    for row in candidate['layers']:
        source=Path(row['source'])
        if not source.is_relative_to(project) or sha(source)!=row['source_sha256']:
            raise ValueError('Changed or unregistered source')
        im=Image.open(source).convert('RGBA');alpha=np.asarray(im)[:,:,3]
        anchors,check=geometric_points(alpha);tr=row['group_to_body']
        for point in anchors+[check]:
            point['body_xy']=[point['xy'][i]*tr['scale']+tr['translation'][i] for i in [0,1]]
            point['source_alpha']=int(alpha[point['xy'][1],point['xy'][0]])
        measurement={'slot':row['slot'],'source':str(source),'source_sha256':sha(source),
                     'anchors':anchors,'check_point':check,'native_to_body':tr,'transform_origin':'native conditioning crop inverse, not estimated by fitting these anchors'}
        if row['slot'] in pairs:measurement['pair_axis']=measured_pair_axis(alpha)
        if row['slot']=='face':
            yy,xx=np.nonzero(alpha>=16);focus=[float(xx.mean()*tr['scale']+tr['translation'][0]),float(yy.mean()*tr['scale']+tr['translation'][1])]
        geometry.append(measurement)
        rows.append({'slot':row['slot'],'source':str(source),'sha256':sha(source),'source_kind':row['source_kind'],
                     'draw_order':row['draw_order'],'native_to_body':tr,'source_id':row['id']})
    if focus is None:raise ValueError('No actual face layer')
    geometry_path=config/'native_source_geometry.json'
    if geometry_path.exists():raise ValueError('Geometry evidence already exists')
    save(geometry_path,{'schema':'measured-native-material-geometry/1','frozen_snapshot':freeze,'layers':geometry,
                        'anatomical_occiput_inferred':False,'source_pixels_modified':False})
    save(config/'motion_policy.json',{'schema':'motion-policy-execution-snapshot/1','frozen_snapshot':freeze,
         'motion_policy':generation_policy()['motion'],'notice':'Requirement snapshot only; static model has no movement implemented yet.'})
    spec={'schema':'ds-reviewed-static-native-import/1','frozen_snapshot':freeze,'layers':rows,'output':str(out),
          'measure_pair_axes':True,'head_focus':focus,'head_focus_notice':'Actual face alpha centroid for QA camera focus; not a skull joint',
          'source_candidate':str(candidate_path),'source_candidate_sha256':sha(candidate_path),
          'source_approval':str(approval),'source_approval_sha256':sha(approval),
          'geometry_evidence':str(geometry_path),'geometry_evidence_sha256':sha(geometry_path),
          'tools':[{'path':str(ROOT/'tools'/name),'sha256':sha(ROOT/'tools'/name)} for name in
                   ['prepare_ds_native_static.py','prepare_single_front_native.py','cubism_bootstrap.py','cubism_compact_mesh.py','cubism_native_hierarchy.py']],
          'user_acceptance':False,'movement_implemented':False}
    spec_path=config/'01_prepare_ds_static.json'
    if spec_path.exists():raise ValueError('Static preparation specification already exists')
    save(spec_path,spec)
    import_static(spec_path,False)
    verify_frozen_docs()
    return {'model':str(out/'NativeFullPrepared.cmo3'),'model_sha256':sha(out/'NativeFullPrepared.cmo3'),
            'materials':str(out/'materials.json'),'spec':str(spec_path),'spec_sha256':sha(spec_path)}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--approval',type=Path,required=True)
    args=parser.parse_args()
    main(args.project.resolve(),args.approval.resolve())
