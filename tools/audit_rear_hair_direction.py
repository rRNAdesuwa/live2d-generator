"""Measure registered rear hair against the shoulders and replay the real yaw sweep."""
import argparse
import math
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from audit_head_neck_attachment import locate
from audit_native_face_phase import render
from frozen_docs import verify_frozen_docs
from psd_workflow import read, sha, write


REAR='Native_hair_back'
GARMENT='Native_topwear'
LEVELS={'ear':222,'jaw':264,'collar':302,'shoulder':373,'mid_length':533,'ends':624}


def world(values):
    return (np.asarray(values).reshape(-1,2)*[1,-1]+.5)*1280


def read_core(path):
    data=read(path)
    states={(f['values'].get('ParamAngleX',0),f['values'].get('ParamAngleY',0)):
            {k:world(v) for k,v in f['meshes'].items()} for f in data['frames']}
    return states,np.asarray(data['meshInfo'][REAR]['indices']).reshape(-1,3),data['model_sha256']


def register(home,indices,alpha):
    loc={}
    for band,y in LEVELS.items():
        rows=[]
        for yy in range(y-4,y+5,2):
            xs=np.where(alpha[yy]>=180)[0][::2]
            rows.extend((x+.5,yy+.5,f) for x,f in zip(xs,np.linspace(0,1,len(xs))))
        points=np.asarray(rows)
        tri,w,hit=locate(home,indices,points[:,:2])
        if not hit.all():
            raise ValueError('Unregistered opaque material in '+band)
        loc[band]=indices[tri],w,points[:,2]
    return loc


def measure(states,samples):
    reference=states[0,0][GARMENT]
    chest=(reference[:,1]>328)&(reference[:,1]<379)
    if chest.sum()<3:
        raise ValueError('Missing upper torso support')
    rows=[]
    min_edge=float('inf')
    min_center=float('inf')
    failures=[]
    for (x,y),state in sorted(states.items()):
        mids=states[0,y]
        dshoulder=np.mean((state[GARMENT]-mids[GARMENT])[chest,0])
        face=np.mean([(state[id]-mids[id])[:,0].mean() for id in ('Native_iris_LEFT','Native_iris_RIGHT')])-dshoulder
        labels={}
        for band,(tri,w,rank) in samples.items():
            dx=np.einsum('ni,ni->n',w,(state[REAR]-mids[REAR])[tri,0])
            labels[band]={}
            for label,mask in [('left_edge',rank<=.10),('middle',np.ones(len(rank),bool)),('right_edge',rank>=.90)]:
                actual=float(np.median(dx[mask]))
                relative=actual-float(dshoulder)
                labels[band][label]={'screen_px':actual,'relative_to_shoulder_px':relative}
                if x:
                    margin=min(-np.sign(x)*relative,-np.sign(x)*actual)
                    if label=='middle':
                        min_center=min(min_center,margin)
                    else:
                        min_edge=min(min_edge,margin)
                    if margin<=0:
                        failures.append({'angle':[x,y],'band':band,'landmark':label,'screen':actual,'shoulder_relative':relative})
        if x and x*face<=0:
            failures.append({'angle':[x,y],'part':'actual eye midpoint did not follow requested face heading'})
        rows.append({'x':x,'y':y,'upper_garment_translation_x_px':float(dshoulder),'eyes_relative_to_shoulder_x_px':float(face),'rear':labels})
    return {'samples_per_region':{n:len(v[1]) for n,v in samples.items()},'records':rows,'direction_failures':failures,
            'minimum_middle_margin_px':float(min_center),'minimum_edge_margin_px':float(min_edge)}


def protected(previous,current):
    raw=[read(p) for p in (previous,current)]
    maximum={}
    neutral={}
    for label,old in raw[0]['states'].items():
        newer={row['id']:np.asarray(row['positions']).reshape(-1,2) for row in raw[1]['states'][label]['geometry']}
        for row in old['geometry']:
            ident=row['id']
            delta=np.max(np.linalg.norm(np.asarray(row['positions']).reshape(-1,2)-newer[ident],axis=1))
            if label=='neutral':
                neutral[ident]=float(delta)
            if ident!=REAR:
                maximum[ident]=max(float(delta),maximum.get(ident,0))
    return {'states':len(raw[0]['states']),'max_per_protected_mesh':maximum,'max_neutral_error_all_meshes_px':max(neutral.values()),
            'worst_protected_px':max(maximum.values())}


def on_background(im,color):
    bg=Image.new('RGBA',im.size,color)
    bg.alpha_composite(im.convert('RGBA'))
    return bg.convert('RGB')


def film(out,states,direction):
    side=416
    size=(side*2,side+82)
    font_path='C:/Windows/Fonts/msyh.ttc'
    font=ImageFont.truetype(font_path,23)
    small=ImageFont.truetype(font_path,16)
    real={}
    raw={}
    for i,angle in states.items():
        a=angle['ParamAngleX']
        real[a]=Image.open(out/'sweep_full/frames'/(i+'.png')).convert('RGBA').resize((side,side),Image.Resampling.LANCZOS)
        raw[a]=Image.open(out/'sweep_rear/frames'/(i+'.png')).convert('RGBA').resize((side,side),Image.Resampling.LANCZOS)
    middle=raw[0].getchannel('A').point(lambda p:255 if p>128 else 0)
    edge=np.asarray(middle.filter(ImageFilter.MaxFilter(3)),dtype=int)-np.asarray(middle,dtype=int)
    yy,xx=np.indices(edge.shape)
    guide=np.array(edge*((xx+yy)%12<6),dtype='uint8')
    guide_color=Image.new('RGB',(side,side),'#315064')
    metrics={row['x']:row for row in direction['records']}
    card={}
    for angle in real:
        page=Image.new('RGB',size,'#eef1f4')
        ink=ImageDraw.Draw(page)
        ink.text((13,5),'实际模型',font=font,fill='#172733')
        ink.text((side+13,5),'只显示后发 · 虚线为正面轮廓',font=font,fill='#172733')
        page.paste(on_background(real[angle],'#e6eaed'),(0,39))
        isolated=on_background(raw[angle],'#aab6c1')
        isolated.paste(guide_color,mask=Image.fromarray(guide))
        page.paste(isolated,(side,39))
        label='正面' if not angle else ('脸向左' if angle<0 else '脸向右')
        travel=metrics[angle]['rear']['shoulder']['middle']['relative_to_shoulder_px']
        direction_label='回到中线' if abs(travel)<.05 else ('向右' if travel>0 else '向左')+f' {abs(travel):.1f} 像素'
        ink.text((13,side+47),label+'   |   头部 X '+f'{angle:+g}',font=small,fill='#17334a')
        ink.text((side+13,side+47),'肩线处后发相对身体'+direction_label,font=small,fill='#17334a')
        card[angle]=page
    page=Image.new('RGB',(side*3,side*2+96),'#e9edf1')
    ink=ImageDraw.Draw(page)
    for n,angle in enumerate((-30,0,30)):
        x=n*side
        page.paste(card[angle].crop((0,39,side,39+side)),(x,43))
        page.paste(card[angle].crop((side,39,side*2,39+side)),(x,side+48))
        cap=['脸向画面左','正面','脸向画面右'][n]
        val=metrics[angle]['rear']['shoulder']['middle']['relative_to_shoulder_px']
        rearcap=('后发向右' if val>0 else '后发向左')+f' {abs(val):.1f} px' if angle else '后发中立轮廓'
        ink.text((x+16,5),cap,font=font,fill='#17334a')
        ink.text((x+16,side*2+54),rearcap,font=font,fill='#17334a')
    page.save(out/'rear_turn_comparison.png')
    # Use actual rendered poses. The short endpoint holds expose drift at rest.
    path=[(0,0),(.27,0),(1.32,-30),(1.72,-30),(3.85,30),(4.25,30),(5.30,0),(5.57,0)]
    angles=np.asarray(sorted(card))
    frames=[]
    for t in np.arange(round(path[-1][0]*30))/30:
        j=next(i for i in range(len(path)-1) if t<path[i+1][0])
        ta,aa=path[j];tb,bb=path[j+1]
        phase=(t-ta)/(tb-ta)
        value=aa+(bb-aa)*(.5-.5*math.cos(math.pi*phase))
        frames.append(card[angles[np.argmin(abs(angles-value))]])
    mp4=out/'rear_turn_playback.mp4'
    encoder=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-v','error','-f','rawvideo','-pixel_format','rgb24',
        '-video_size',f'{size[0]}x{size[1]}','-framerate','30','-i','-','-an','-c:v','libx264','-crf','17','-pix_fmt','yuv420p',
        '-movflags','+faststart',str(mp4)],stdin=subprocess.PIPE)
    with encoder.stdin as stream:
        for frame in frames:
            stream.write(frame.tobytes())
    if encoder.wait()!=0:
        raise RuntimeError('Failed to create the playback')
    gif=frames[::2]
    gif[0].save(out/'rear_turn_playback.gif',save_all=True,append_images=gif[1:],duration=67,loop=0,disposal=1,optimize=True)


def run(spec):
    cfg=read(spec)
    model=Path(cfg['model'])
    if sha(model)!=cfg['model_sha256'] or cfg['frozen_snapshot']!=verify_frozen_docs():
        raise ValueError('Model or frozen docs changed')
    out=Path(cfg['out'])
    mats=read(model.parent/'materials.json')
    layers={r['artmesh_id']:r for r in mats['layers']}
    row=layers[REAR]
    if row['native_to_body']!={'scale':1,'translation':[0,0]} or sha(row['image'])!=row['sha256']:
        raise ValueError('Rear source is not the registered native plane')
    alpha=np.asarray(Image.open(row['image']).convert('RGBA'))[:,:,3]
    result={}
    for name,location in cfg['comparisons'].items():
        states,ix,digest=read_core(Path(location)/'head/frames/runtime_result.json')
        result[name]={'model_sha256':digest,**measure(states,register(states[0,0][REAR],ix,alpha))}
    poses={f'yaw_{i:02d}':{'ParamAngleX':(i-30),'ParamAngleY':0} for i in range(61)}
    for i,suffix in enumerate(('full','rear')):
        folder=out/('sweep_'+suffix)
        folder.mkdir(exist_ok=True)
        if not (folder/'frames/runtime_result.json').exists():
            render(model,list(layers),poses,folder,cfg['port']+i*2,[640,358],3.55,1280,sdk=out/'head/sdk',
                   hide=tuple(id for id in layers if id!=REAR) if suffix=='rear' else (),
                   geometry=(REAR,GARMENT,'Native_iris_LEFT','Native_iris_RIGHT') if suffix=='full' else ())
    states,ix,digest=read_core(out/'sweep_full/frames/runtime_result.json')
    if digest!=sha(model):
        raise ValueError('Dense sweep is from a different model')
    sweep=measure(states,register(states[0,0][REAR],ix,alpha))
    locks=protected(Path(cfg['comparisons']['original'])/'editor_geometry.json',out/'editor_geometry.json')
    film(out,poses,sweep)
    evidence={'frozen_snapshot':cfg['frozen_snapshot'],'model':str(model),'model_sha256':digest,
              'units':'1280-pixel original canvas; positive horizontal values point to screen right. Same-pitch neutral and upper torso used as reference.',
              'physics':'off; no hair sway or momentum is used for the static direction','comparisons':result,'sweep':sweep,'protected':locks,
              'bands_y':LEVELS,'preview_files':{n:sha(out/n) for n in ('rear_turn_playback.mp4','rear_turn_playback.gif','rear_turn_comparison.png')}}
    write(out/'rear_direction.json',evidence)
    for k,v in result.items():
        print(k,'failures',len(v['direction_failures']),'min edge',round(v['minimum_edge_margin_px'],3))
    print('sweep',len(sweep['records']),len(sweep['direction_failures']),'protected',locks['worst_protected_px'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    run(parser.parse_args().spec.resolve())
