"""Produce bounded review views from every actual native layer; assets stay unchanged."""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image,ImageDraw
from deepseek_workflow_driver import read,save,sha
from frozen_docs import verify_frozen_docs
from review_native_pose_layers import composite


def main(project,pose,attempt):
    freeze=verify_frozen_docs();receipt_path=project/f'raw/splited/{pose}/a{attempt:02d}/execution-receipt.json';receipt=read(receipt_path)
    if receipt['status']!='completed' or receipt['frozen_snapshot']!=freeze:raise ValueError('Actual complete native split required')
    ds_path=project/f'processed/config/ds_native_layer_review_pose_{pose}_a{attempt:02d}.json';ds=read(ds_path)
    if sha(ds['layer_manifest'])!=ds['layer_manifest_sha256']:raise ValueError('Actual DS review evidence changed')
    out=project/f'processed/config/pose_codex_review_{pose}_a{attempt:02d}';out.mkdir(exist_ok=False)
    rows=[];details=[]
    for group in receipt['groups']:
        for part in group['parts']:
            source=Path(part['native_path'])
            if sha(source)!=part['native_sha256']:raise ValueError('Native source changed')
            im=Image.open(source).convert('RGBA');alpha=np.array(im)[:,:,3];yy,xx=np.where(alpha>=16)
            box=[max(0,int(xx.min())-8),max(0,int(yy.min())-8),min(im.width,int(xx.max())+9),min(im.height,int(yy.max())+9)] if len(xx) else [0,0,im.width,im.height]
            ident=f"g{group['group']}/{part['tag']}";qa=composite(im.crop(box),'checker')
            rows.append({'id':ident,'source':str(source),'source_sha256':sha(source),'qa_crop_xyxy':box,'alpha_support_pixels_at16':int(len(xx)),
                         'alpha_max':int(alpha.max()),'source_pixels_modified':False,'image':qa})
            if ident in ['g0/handwear','g0/topwear']:
                for background in ['white','black']:
                    path=out/(ident.replace('/','_')+'_'+background+'.png');composite(im.crop(box),background).save(path);details.append(str(path))
    pages=[]
    for start in range(0,len(rows),8):
        sheet=Image.new('RGB',(1280,704),'#d9dce4');draw=ImageDraw.Draw(sheet)
        for i,row in enumerate(rows[start:start+8]):
            image=row['image'].copy();image.thumbnail((312,312),Image.Resampling.LANCZOS);x=i%4*320;y=i//4*352
            sheet.paste(image,(x+(320-image.width)//2,y+(320-image.height)//2));draw.text((x+4,y+324),row['id'],fill='black')
        path=out/f'layers_{start//8}.png';sheet.save(path);pages.append(str(path))
    save(out/'evidence_manifest.json',{'frozen_snapshot':freeze,'receipt':str(receipt_path),'receipt_sha256':sha(receipt_path),'ds_review':str(ds_path),
           'ds_review_sha256':sha(ds_path),'pages':pages,'arm_and_torso_details':details,'layers':[{k:v for k,v in row.items() if k!='image'} for row in rows],
           'purpose':'Actual-layer secondary review only; alpha threshold chooses framing, never removes asset pixels','user_acceptance':False})
    return {'pages':pages,'details':details,'ds_arm_opinion':ds['arm_readiness']}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);p.add_argument('--pose',required=True);p.add_argument('--attempt',type=int,required=True)
    a=p.parse_args();import json
    print(json.dumps(main(a.project.resolve(),a.pose,a.attempt),ensure_ascii=False))
