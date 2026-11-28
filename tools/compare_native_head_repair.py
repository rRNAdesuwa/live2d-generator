"""Compare native head repairs in a common frame and measure unchanged RGBA.

All composites/crops are external QA images. No asset is edited or admitted here.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from PIL import Image, ImageDraw

from deepseek_workflow_driver import read, save, sha
from frozen_docs import verify_frozen_docs
from review_native_pose_layers import composite


def main(spec_path):
    cfg=read(spec_path); freeze=verify_frozen_docs()
    if cfg['frozen_snapshot']!=freeze:raise ValueError('Frozen requirements changed')
    parent=read(cfg['original_receipt']); repair=read(cfg['repair_receipt'])
    if parent['status']!='completed' or repair['status']!='completed' or parent['input_sha256']!=repair['input_sha256']:
        raise ValueError('Incompatible or unfinished native outputs')
    source=Path(parent['input'])
    if sha(source)!=parent['input_sha256']:raise ValueError('Original image changed')
    out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=False)
    groups=[next(g for g in rec['groups'] if g['group']==1) for rec in [parent,repair]]
    records=[]; views=[]
    crop=cfg['reference_crop_xyxy'];x0,y0,x1,y1=crop
    ref=Image.open(source).convert('RGBA').crop(tuple(crop))
    ref.save(out/'reference_actual.png');views.append(('Actual reference',ref))
    for label,group in zip(['original','repair'],groups):
        part=next(p for p in group['parts'] if p['tag']=='headwear')
        native_path=Path(part['native_path']);im=Image.open(native_path).convert('RGBA')
        if sha(native_path)!=part['native_sha256']:raise ValueError('Native headwear changed')
        tr=group['source_to_group'];s=tr['scale'];tx,ty=tr['translation']
        samples=[]
        for point in cfg['headwear_source_points']:
            sx,sy=point['xy']; nx,ny=round(s*sx+tx),round(s*sy+ty)
            samples.append({'source_xy':[sx,sy],'native_xy':[nx,ny],'label':point['label'],
                            'rgba':list(im.getpixel((nx,ny)))})
        registered=im.transform(ref.size,Image.Transform.AFFINE,(s,0,s*x0+tx,0,s,s*y0+ty),resample=Image.Resampling.BICUBIC)
        dest=out/(label+'_headwear_black.png');composite(registered,'black').save(dest)
        views.append((label+' headwear / black',composite(registered,'black')))
        records.append({'version':label,'source':str(native_path),'sha256':sha(native_path),
                        'source_to_group':tr,'point_samples':samples,'qa_image':str(dest)})
    width=ref.width; height=ref.height
    sheet=Image.new('RGB',(3*width,height+30),'#dde0e6');draw=ImageDraw.Draw(sheet)
    for i,(label,im) in enumerate(views):
        draw.text((i*width+6,8),label,fill='black');sheet.paste(im.convert('RGB'),(i*width,30))
    sheet.save(out/'headwear_common_frame.png')
    catalog={}
    for group in parent['groups']:
        if group['group']!=0:continue
        for part in group['parts']:catalog['g0/'+part['tag']]=(part,group)
    for part in groups[1]['parts']:catalog['g1/'+part['tag']]=(part,groups[1])
    canvas=Image.new('RGBA',(1280,1280));sources=[]
    for ident in cfg['diagnostic_order']:
        part,group=catalog[ident];path=Path(part['native_path']);im=Image.open(path).convert('RGBA')
        if sha(path)!=part['native_sha256']:raise ValueError('Native layer changed')
        tr=group['group_to_body'];s=tr['scale'];tx,ty=tr['translation']
        registered=im.transform(canvas.size,Image.Transform.AFFINE,(1/s,0,-tx/s,0,1/s,-ty/s),resample=Image.Resampling.BICUBIC)
        canvas.alpha_composite(registered)
        sources.append({'id':ident,'source':str(path),'sha256':sha(path),'native_to_body':tr})
    composite(canvas,'checker').save(out/'diagnostic_full.png')
    body=next(g for g in parent['groups'] if g['group']==0)['source_to_group'];s=body['scale'];tx,ty=body['translation']
    a,b,c,d=cfg['head_source_crop_xyxy'];box=(round(a*s+tx),round(b*s+ty),round(c*s+tx),round(d*s+ty))
    composite(canvas.crop(box),'checker').save(out/'diagnostic_head_actual.png')
    report={'schema':'native-head-repair-comparison/1','frozen_snapshot':freeze,'source':str(source),
            'source_sha256':sha(source),'versions':records,'diagnostic_sources':sources,
            'warning':'Point samples measure actual RGBA, not anatomy or overall acceptance. Diagnostic assembly is not a registered PSD or model.',
            'source_pixels_modified':False,'user_acceptance':False}
    save(out/'comparison.json',report)
    print(json.dumps({'report':str(out/'comparison.json'),'samples':[r['point_samples'] for r in records]}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    main(parser.parse_args().spec.resolve())
