"""Measure native eye alpha boundaries without changing any source image."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d, label

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def measure(materials, out):
    out.mkdir(parents=True, exist_ok=False)
    mats=json.loads(materials.read_text(encoding='utf-8'))
    rows={r['artmesh_id']:r for r in mats['layers']}
    result={'schema':'native-eye-alpha-measurements/1','materials':str(materials),'materials_sha256':sha(materials),'source_pixels_modified':False,'eyes':{}}
    sheet=Image.new('RGB',(960,560),(220,222,229));draw=ImageDraw.Draw(sheet)
    for side_index,side in enumerate(['RIGHT','LEFT']):
        wr=rows['Native_eye_white_'+side]; x,y,w,h=wr['mesh_rect']
        white=Image.open(wr['source']).convert('RGBA');alpha=np.asarray(white.getchannel('A'))
        columns=[];top=[];bottom=[]
        for xx in range(x,x+w):
            yy=np.where(alpha[y:y+h,xx]>=128)[0]+y
            if len(yy)>2: columns.append(xx+.5);top.append(float(yy.min())+.5);bottom.append(float(yy.max())+.5)
        if len(columns)<20: raise ValueError('Insufficient native eye coverage')
        top=gaussian_filter1d(top,1.2);bottom=gaussian_filter1d(bottom,1.2)
        record={'white_source':wr['source'],'white_sha256':sha(wr['source']),'columns':columns,'top':top.tolist(),'bottom':bottom.tolist(),'opacity_threshold':128,'boundary_smoothing_sigma_px':1.2}
        box=[x-35,y-45,x+w+35,y+h+20]
        layers=[]
        for name in ['eye_white','iris','lash']:
            row=rows['Native_'+name+'_'+side];im=Image.open(row['source']).convert('RGBA')
            crop=im.crop(box);background=Image.new('RGBA',crop.size,(235,210,200,255));background.alpha_composite(crop);layers.append(background)
            if name=='lash':
                a=np.asarray(im.getchannel('A'));sel=np.zeros_like(a,dtype=bool);lx,ly,lw,lh=row['mesh_rect'];sel[ly:ly+lh,lx:lx+lw]=a[ly:ly+lh,lx:lx+lw]>=128
                labs,count=label(sel);components=[]
                for k in range(1,count+1):
                    yy,xx=np.where(labs==k)
                    if len(xx)>=10:components.append({'pixels':len(xx),'bbox':[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]})
                record['lash_alpha_components']=sorted(components,key=lambda q:-q['pixels'])
        for j,im in enumerate(layers):
            im.thumbnail((300,210));sheet.paste(im,(20+j*320,side_index*280+45))
            draw.text((20+j*320,side_index*280+15),side+' '+['white','iris','lash'][j],fill=(0,0,0))
        result['eyes'][side]=record
    sheet.save(out/'native_eye_components.png')
    (out/'measurement.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'output':str(out),'eyes':{s:{'columns':len(r['columns']),'max_gap':float(max(np.array(r['bottom'])-r['top'])),'lash_components':r['lash_alpha_components']} for s,r in result['eyes'].items()}}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();measure(a.materials.resolve(),a.output.resolve())
