"""Register and natively import reviewed pose arms using current character measurements."""
from pathlib import Path
import argparse
import hashlib
import subprocess
import sys
import numpy as np
from PIL import Image
from deepseek_workflow_driver import ROOT,read,save,sha
from frozen_docs import verify_frozen_docs
from measure_fresh_pose_arms import pair_axis,register_torso
from fresh_arm_correspondence import measure as correspondence


def prepare(spec_path):
    spec=read(spec_path);freeze=verify_frozen_docs()
    if spec['frozen_snapshot']!=freeze or spec['scope']!='fresh_native_measured_pose_arms/1':
        raise ValueError('Wrong current-character plan')
    for tool in spec['tools']:
        if sha(tool['path'])!=tool['sha256']:raise ValueError('Measured implementation changed')
    measurement=read(spec['measurement'])
    if sha(spec['measurement'])!=spec['measurement_sha256'] or measurement['frozen_snapshot']!=freeze:
        raise ValueError('Measured source changed')
    source=Path(measurement['source_model'])
    if sha(source)!=measurement['source_model_sha256']:raise ValueError('Current source model changed')
    base=Path(measurement['baseline_topwear'])
    if sha(base)!=measurement['baseline_topwear_sha256']:raise ValueError('Current garment source changed')
    out=Path(spec['output'])
    if not out.resolve().is_relative_to(ROOT/'workspace') or out.exists():raise ValueError('New workspace output required')
    layers=[];entries=[];registrations=[]
    for pose in spec['poses']:
        review=read(pose['review'])
        if sha(pose['review'])!=pose['review_sha256'] or not review['pass_for_binding_trial']:
            raise ValueError('Actual Codex arm secondary review required')
        receipt_path=Path(pose['split_receipt']);receipt=read(receipt_path)
        if receipt['status']!='completed' or sha(receipt_path)!=pose['split_receipt_sha256'] or receipt['frozen_snapshot']!=freeze:
            raise ValueError('Incomplete/changed native split')
        group=next(g for g in receipt['groups'] if g['group']==0)
        if group['group_to_body']!={'scale':1.0,'translation':[0.0,0.0]}:raise ValueError('Unexpected body source coordinates')
        parts={p['tag']:p for p in group['parts']};arm,torso=parts['handwear'],parts['topwear']
        for part in [arm,torso]:
            if sha(part['native_path'])!=part['native_sha256']:raise ValueError('Native source changed')
        reg=register_torso(base,Path(torso['native_path']));reg['pose']=pose['id'];registrations.append(reg)
        picture=Image.open(arm['native_path']).convert('RGBA')
        if picture.size!=(1280,1280):raise ValueError('Unexpected native body canvas')
        alpha=np.array(picture)[:,:,3];axis,gap=pair_axis(alpha)
        for side in ['LEFT','RIGHT']:
            mask=alpha>=16
            if side=='LEFT':mask[:,:axis]=False
            else:mask[:,axis:]=False
            yy,xx=np.where(mask)
            x0=max(axis if side=='LEFT' else 0,int(xx.min())-3);x1=min(1280 if side=='LEFT' else axis,int(xx.max())+4)
            y0=max(0,int(yy.min())-3);y1=min(1280,int(yy.max())+4)
            ident='Pose_'+pose['id']+'_'+side
            measured=correspondence(Path(arm['native_path']),Path(arm['native_path']).with_name('conditioning_only.png'),side,axis)
            layers.append({'name':ident,'image':picture,'visible':True})
            entries.append({'id':ident,'pose':pose['id'],'pose_value':pose['value'],'side':side,
                            'source':arm['native_path'],'source_sha256':arm['native_sha256'],'source_kind':'native_generated',
                            'native_split_receipt':str(receipt_path),'native_split_receipt_sha256':sha(receipt_path),
                            'mesh_rect':[x0,y0,x1-x0,y1-y0],'source_to_base_body_affine':reg['source_to_base_body_affine'],
                            'measured_landmarks':measured,'pair_axis':axis,'pair_gap':gap,'source_pixels_modified':False})
    out.mkdir(parents=True,exist_ok=False)
    save(out/'asset_import.json',{'spec':str(spec_path),'spec_sha256':sha(spec_path),'frozen_snapshot':freeze,
                                 'source_model':str(source),'source_model_sha256':sha(source),'measurement':spec['measurement'],
                                 'measurement_sha256':spec['measurement_sha256'],'entries':entries,'registration':registrations,
                                 'source_pixels_modified':False,'import_psd_is_delivery':False})
    sys.path.insert(0,str(ROOT/'.local/psdkit'))
    from psd_builder import build_psd
    psd=out/'pose_arms_import_layout.psd'
    build_psd(canvas_size=(1280,1280),layers=layers,out_path=psd,crop_to_content=True,keep_channels=True,overwrite=False)
    from psd_tools import PSDImage
    reopened=PSDImage.open(psd);actual=[r for r in reopened.descendants() if not r.is_group()]
    if [r.name for r in actual]!=[r['name'] for r in layers]:raise ValueError('Actual PSD layer order/names differ')
    checks=[]
    for layer,expected in zip(actual,layers,strict=True):
        if not layer.visible or layer.has_mask():raise ValueError('Unexpected hidden/masked imported layer')
        canvas=Image.new('RGBA',(1280,1280));canvas.paste(layer.topil().convert('RGBA'),(layer.left,layer.top))
        a,b=np.array(canvas),np.array(expected['image']);visible=(a[:,:,3]>0)|(b[:,:,3]>0)
        if not np.array_equal(a[:,:,3],b[:,:,3]) or not np.array_equal(a[:,:,:3][visible],b[:,:,:3][visible]):
            raise ValueError('PSD changes native visible RGBA/alpha/placement')
        checks.append({'id':layer.name,'bbox':list(layer.bbox),'rgba_pixel_sha256':hashlib.sha256(a.tobytes()).hexdigest()})
    save(out/'import_psd_roundtrip.json',{'psd':str(psd),'sha256':sha(psd),'native_visible_rgba_and_alpha_unchanged':True,
                                       'layers':checks,'is_registered_delivery_psd':False})
    args=[sys.executable,'-B',str(ROOT/'tools/cubism_bootstrap.py'),str(psd),'--template',str(source),'--output-dir',str(out/'import'),
          '--name','FreshPoseArmsImported','--root-prefix','FreshPoseArmsImport','--atlas-size','4096','--no-auto-mesh','--heap-gb','8','--timeout-seconds','900']
    with (out/'import_driver.log').open('x',encoding='utf-8') as stream:
        result=subprocess.run(args,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('Native import failed; retain outputs and inspect log; no regeneration')
    verify_frozen_docs()
    return {'imported':str(out/'import/FreshPoseArmsImported.cmo3'),'arm_meshes':len(entries),
            'registration':registrations,'actual_psd_roundtrip':str(out/'import_psd_roundtrip.json')}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',required=True,type=Path)
    import json
    print(json.dumps(prepare(p.parse_args().spec.resolve())))
