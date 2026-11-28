"""Package actual Core captures for visual review; never alter model materials."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from PIL import Image,ImageDraw
import imageio.v2 as imageio

def neutral(path):
    picture=Image.open(path).convert('RGBA')
    background=Image.new('RGBA',picture.size,(218,221,229,255))
    background.alpha_composite(picture)
    return background.convert('RGB')

def keyname(x,y):
    return 'x_'+('m' if x<0 else 'p')+str(abs(x))+'_y_'+('m' if y<0 else 'p')+str(abs(y))+'.png'

def main(folder):
    out=folder/'evidence';out.mkdir(exist_ok=True)
    for values,name in [([-30,0,30],'nine_keys'),([-30,-15,0,15,30],'keys_and_midpoints')]:
        size=384;columns=len(values);sheet=Image.new('RGB',(size*columns,(size+24)*columns),(218,221,229));draw=ImageDraw.Draw(sheet)
        for row,y in enumerate(reversed(values)):
            for col,x in enumerate(values):
                picture=neutral(folder/'frames'/keyname(x,y));picture.thumbnail((size,size),Image.Resampling.LANCZOS)
                sheet.paste(picture,(col*size,row*(size+24)))
                draw.text((col*size+8,row*(size+24)+size+3),f'X {x:+d}   Y {y:+d}',fill=(20,20,30))
        sheet.save(out/(name+'.png'))
    motion=folder/'motion_frames';frames=sorted(motion.glob('motion_*.png'))
    if frames:
        with imageio.get_writer(out/'head_hair_motion.mp4',fps=20,codec='libx264',quality=9,macro_block_size=16) as writer:
            for path in frames:writer.append_data(np.asarray(neutral(path)))
        images=[neutral(p).resize((512,512),Image.Resampling.LANCZOS) for p in frames[::2]]
        images[0].save(out/'head_hair_motion.gif',save_all=True,append_images=images[1:],duration=100,loop=0,optimize=False)
        sheet=Image.new('RGB',(4*384,3*408),(218,221,229));draw=ImageDraw.Draw(sheet)
        for i,n in enumerate(range(0,len(frames),10)):
            row,col=divmod(i,4);picture=neutral(frames[n]).resize((384,384),Image.Resampling.LANCZOS)
            sheet.paste(picture,(col*384,row*408));draw.text((col*384+8,row*408+386),frames[n].stem,fill=(20,20,30))
        sheet.save(out/'continuous_samples.png')
    receipt={'source':'actual official Cubism Core frame captures','presentation':'neutral background, thumbnails and video only; no model assets changed','model_sha256':json.loads((folder/'binding.json').read_text(encoding='utf-8'))['model_sha256'],'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.suffix in ['.png','.mp4','.gif']}}
    (out/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'evidence':str(out),'motion_frames':len(frames)}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);a=p.parse_args();main(a.folder.resolve())
