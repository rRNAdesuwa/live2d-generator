"""Observe an independently authored CMO/SDK in the official runtime without modifying it."""
import argparse
import json
import math
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from cubism_doc_api import ModelDocument
from freeze_character_release import runtime_files
from frozen_docs import verify_frozen_docs
from preview_head_grid import HTML
from preview_project_nine_view_rig import serve
from psd_workflow import ROOT, read, sha, write


SCENE = r"""
 const dims=core.canvasinfo,unit=dims.PixelsPerUnit, cw=dims.CanvasWidth,ch=dims.CanvasHeight;
 const ox=dims.CanvasOriginX??cw/2,oy=dims.CanvasOriginY??ch/2;
 const ma=matrix.getArray(),sc=1.88*unit/Math.max(cw,ch);
 ma[0]=ma[5]=sc;ma[12]=(ox-cw/2)*sc/unit;ma[13]=(ch/2-oy)*sc/unit;renderer.setMvpMatrix(matrix);
 const ids=Array.from(p.ids), layerIds=Array.from(d.ids),initial={},poses=[],metrics={},events=[];
 function apply(map){p.values.set(p.defaultValues);for(const [id,value] of Object.entries(map)){
  const i=ids.indexOf(id);if(i>=0)p.values[i]=Math.max(p.minimumValues[i],Math.min(p.maximumValues[i],value));
 }model.update();}
 const area=(v,a,b,c)=>(v[b*2]-v[a*2])*(v[c*2+1]-v[a*2+1])-(v[b*2+1]-v[a*2+1])*(v[c*2]-v[a*2]);
 apply({});for(let i=0;i<d.count;i++)initial[layerIds[i]]=Array.from(d.vertexPositions[i]);
 async function snap(name){draw();const data=canvas.toDataURL('image/png').split(',')[1];
  const r=await fetch('/capture/'+name+'.png',{method:'POST',body:data});if(!r.ok)throw Error('Capture '+r.status);}
 function inspect(){
  const info={},order=model.getRenderOrders();let flipped=0,nonfinite=0;
  for(let i=0;i<d.count;i++){const id=layerIds[i],v=d.vertexPositions[i],b=initial[id],tri=d.indices[i],a=[];
   let dx=0,dy=0,max=0;
   for(let k=0;k<v.length;k+=2){let x=(v[k]-b[k])*unit,y=(b[k+1]-v[k+1])*unit;
    if(!Number.isFinite(x+y))nonfinite++;else {dx+=x;dy+=y;max=Math.max(max,Math.hypot(x,y));a.push([b[k]*unit+ox,oy-b[k+1]*unit,x,y]);}}
   for(let k=0;k<tri.length;k+=3){const ar=area(b,tri[k],tri[k+1],tri[k+2]),ar2=area(v,tri[k],tri[k+1],tri[k+2]);
    if(Math.abs(ar*unit*unit)>0.1&&ar*ar2<0&&Math.abs(ar2*unit*unit)>0.1)flipped++;}
   const n=Math.max(1,a.length),ys=a.map(t=>t[1]).sort((x,y)=>x-y);
   const bottom=a.filter(t=>t[1]>=ys[Math.floor(.93*(n-1))]);
   const shoulderY=materials.shoulder_y,near=a.slice().sort((x,y)=>Math.abs(x[1]-shoulderY)-Math.abs(y[1]-shoulderY)).slice(0,Math.max(2,Math.ceil(n*.10)));
   info[id]={mean_dx:dx/n,mean_dy:dy/n,max_px:max,near_shoulder_dx:near.reduce((sum,t)=>sum+t[2],0)/Math.max(near.length,1),
    bottom_px:Math.max(0,...bottom.map(t=>Math.hypot(t[2],t[3]))),opacity:d.opacities[i],order:order[i],verts:n};
  }return {parts:info,nonfinite,flipped};}
 for(const [name,params] of Object.entries(materials.poses)){
  apply(params);metrics[name]=inspect();poses.push(name);await snap(name);
 }
 const definitions=ids.map((id,i)=>({id,min:p.minimumValues[i],default:p.defaultValues[i],max:p.maximumValues[i]}));
 const baseline=metrics.neutral.parts,sliders={};
 for(const [i,id] of ids.entries()){
  let geometry=0,opacity=0;for(const v of [p.minimumValues[i],p.maximumValues[i]]){
   apply({[id]:v});const s=inspect().parts;
   for(const nm of layerIds){geometry=Math.max(geometry,s[nm].max_px);opacity=Math.max(opacity,Math.abs(s[nm].opacity-baseline[nm].opacity));}}
  sliders[id]={geometry,opacity};
 }
 const refs=metadata.FileReferences,expFiles=refs.Expressions||[],motionGroups=refs.Motions||{};
 const fetchBuffer=async n=>{const r=await fetch('/sdk/'+n);if(!r.ok)throw Error(n+' '+r.status);return await r.arrayBuffer();};
 const queue=req('motion/cubismmotionqueuemanager').CubismMotionQueueManager;
 const expClass=req('motion/cubismexpressionmotion').CubismExpressionMotion;
 for(let i=0;i<expFiles.length;i++){const f=expFiles[i];try{const buf=await fetchBuffer(f.File);
  const e=expClass.create(buf,buf.byteLength),q=new queue();apply({});q.startMotion(e,false,0);q.doUpdateMotion(model,0);q.doUpdateMotion(model,1);
  model.update();await snap('exp_'+i);events.push({type:'expression',name:f.Name,changed:ids.filter((id,i)=>Math.abs(p.values[i]-p.defaultValues[i])>.001)});}
  catch(e){events.push({type:'expression',name:f.Name,error:String(e)});}}
 let phy=null;
 if(refs.Physics){try{const buf=await fetchBuffer(refs.Physics);phy=req('physics/cubismphysics').CubismPhysics.create(buf,buf.byteLength);
  apply({});phy.stabilization(model);events.push({type:'physics',loaded:!!phy});}catch(e){events.push({type:'physics',error:String(e)});}}
 const mf=(motionGroups.Idle||motionGroups.idle||Object.values(motionGroups)[0]||[])[0];let q=null;
 if(mf){try{const buf=await fetchBuffer(mf.File),m=req('motion/cubismmotion').CubismMotion.create(buf,buf.byteLength);
  if(m.setIsLoop)m.setIsLoop(true);q=new queue();q.startMotion(m,false,0);events.push({type:'motion',file:mf.File,loaded:true});}
  catch(e){events.push({type:'motion',error:String(e)});}}
 const samples=[];
 for(let n=0;n<=360;n++){let t=n/60;const move=t<.6?0:t<1.6?-(t-.6):t<2.1?-1:t<4?(t-2.1)/1.9*2-1:t<4.5?1:t<5.4?1-(t-4.5)/.9:0;
  const blink=Math.max(0,1-Math.max(0,1-Math.abs(t-2.55)/.20)),jaw=Math.max(0,Math.sin(t*6))*((t>3&&t<5)?1:0);
  apply({ParamAngleX:30*move,ParamEyeLOpen:blink,ParamEyeROpen:blink,ParamMouthOpenY:jaw});
  if(q)q.doUpdateMotion(model,t);if(phy)phy.evaluate(model,1/60);model.update();
  if(n%6===0){samples.push({n,head:move,params:Object.fromEntries(ids.filter(v=>/hair|breath|cloth/i.test(v)).map(id=>[id,p.values[ids.indexOf(id)]]))});await snap('live_'+String(n).padStart(3,'0'));}
 }
 const result={kind:'independent_ds_rig',status:'rendered_actual_official_Core_and_Framework',model_sha256:materials.model_sha256,
  states:poses.length,definitions,sliders,poses,metrics,events,samples,textures,frame_count:361};
 const posted=await fetch('/result',{method:'POST',body:JSON.stringify(result)});if(!posted.ok)throw Error('Unable to save runtime evidence');
 window.result=result;
}main().catch(async e=>{window.result={status:'failed',error:String(e),stack:e.stack};await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});});</script>
"""


def pictures(actual, reference, out):
    poses=[('素材正面',reference),('模型正面',actual/'neutral.png'),('脸向画面左',actual/'left.png'),
           ('脸向画面右',actual/'right.png'),('完全闭眼',actual/'closed.png'),('嘴部张开',actual/'mouth.png'),
           ('圈圈眼',actual/'spiral.png'),('圈圈眼闭合',actual/'spiral_closed.png'),('头身反向',actual/'opposite.png')]
    neutral=Image.open(actual/'neutral.png').convert('RGBA')
    box=neutral.getchannel('A').getbbox() or (0,0,*neutral.size)
    width,height=box[2]-box[0],box[3]-box[1]
    face_box=(max(0,int(box[0]-.13*width)),max(0,int(box[1]-.02*height)),
              min(neutral.width,int(box[2]+.13*width)),min(neutral.height,int(box[1]+.57*height)))
    sheet=Image.new('RGB',(3*360,3*344),'#e5eaf0');draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    for i,(label,file) in enumerate(poses):
        im=Image.open(file).convert('RGBA')
        if i==0:
            bb=im.getchannel('A').getbbox() or (0,0,*im.size)
            im=im.crop((bb[0],bb[1],bb[2],int(bb[1]+.57*(bb[3]-bb[1]))))
        else: im=im.crop(face_box)
        im.thumbnail((350,303),Image.Resampling.LANCZOS)
        x,y=i%3*360,i//3*344
        sheet.paste(im,(x+(360-im.width)//2,y+3+(303-im.height)//2),im)
        draw.text((x+10,y+310),label,font=font,fill='#27354a')
    sheet.save(out/'observed_poses.png')
    import imageio_ffmpeg
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','768x768',
         '-r','10','-i','-','-an','-vcodec','libx264','-pix_fmt','yuv420p','-crf','18','-movflags','+faststart','-n',str(out/'observed_playback.mp4')]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for f in sorted(actual.glob('live_*.png')):
            im=Image.open(f).convert('RGBA')
            im.thumbnail((768,768),Image.Resampling.LANCZOS)
            bg=Image.new('RGB',(768,768),'#e5eaf0');bg.paste(im,(0,0),im);proc.stdin.write(bg.tobytes())
        proc.stdin.close()
        if proc.wait():raise RuntimeError('Could not encode the observed playback')


def audit(model, sdk, art, out, port):
    model,sdk,out=model.resolve(),sdk.resolve(),out.resolve()
    spec=read(sdk); refs=runtime_files(sdk)
    if any(not f.is_file() for f in refs):
        raise ValueError('Missing SDK references: '+str([f.name for f in refs if not f.is_file()]))
    out.mkdir(parents=True,exist_ok=False)
    doc=ModelDocument(model)
    ids={doc.source_id(s):doc.label(s) for s in doc.sources if s.tag=='CArtMeshSource'}
    layers=read(art/'layers.json')['layers']
    top=next(l['bbox'] for l in layers if l['name']=='Native_topwear')
    # Shoulder band is derived from the unrigged layer's actual extent.
    poses={'neutral':{},'left':{'ParamAngleX':-30},'right':{'ParamAngleX':30},'up':{'ParamAngleY':30},'down':{'ParamAngleY':-30},
           'left_up':{'ParamAngleX':-30,'ParamAngleY':30},'right_down':{'ParamAngleX':30,'ParamAngleY':-30},
           'tilt':{'ParamAngleZ':30},'body':{'ParamBodyAngleX':10,'ParamBodyAngleZ':10},
           'opposite':{'ParamBodyAngleZ':-10,'ParamAngleZ':30,'ParamAngleX':-30},'closed':{'ParamEyeLOpen':0,'ParamEyeROpen':0},
           'wink':{'ParamEyeLOpen':0},'mouth':{'ParamMouthOpenY':1},'spiral':{'ParamEyeSpiral':1},
           'spiral_closed':{'ParamEyeSpiral':1,'ParamEyeLOpen':0,'ParamEyeROpen':0},
           'limbs':{'ParamArmL':1,'ParamArmR':-1,'ParamLegL':1,'ParamLegR':-1,'ParamClothSway':1}}
    materials=out/'dimensions.json'
    write(materials,{'layers':[],'model_sha256':sha(model),'poses':poses,'shoulder_y':top[1]+.18*(top[3]-top[1])})
    actual=out/'captures';html=HTML.split(' const axis=v=>')[0]+SCENE
    threading.Thread(target=serve,args=(sdk.parent,materials,actual,port),kwargs={'html':html,'texture_notice':'Exported native textures at original size.'},daemon=True).start()
    for _ in range(100):
        try:
            with urllib.request.urlopen('http://127.0.0.1:'+str(port)+'/',timeout=.5):break
        except OSError:time.sleep(.1)
    with (out/'play.log').open('w',encoding='utf8') as log:
        subprocess.run([sys.executable,'-B',str(ROOT/'tools/run_web_preview_check.py'),'--url','http://127.0.0.1:'+str(port),
                        '--output',str(actual/'browser'),'--debug-port',str(port+1),'--compact-result','--expected-kind','independent_ds_rig'],stdout=log,stderr=log,timeout=360,check=True)
    result=read(actual/'runtime_result.json')
    if result['status']!='rendered_actual_official_Core_and_Framework':raise ValueError(result.get('error'))
    pictures(actual,art/'composite.png',out)
    write(out/'measurement.json',{'frozen_snapshot':verify_frozen_docs(),'model':str(model),'model_sha256':sha(model),
        'sdk_model':str(sdk),'sdk_file_hashes':{f.relative_to(sdk.parent).as_posix():sha(f) for f in refs},
        'drawables':ids,'params':len(result['definitions']),'responsive_in_default_state':[k for k,v in result['sliders'].items() if v['geometry']>.01 or v['opacity']>.005],
        'states':result['states'],'runtime_frames':result['frame_count'],'max_nonfinite':max(v['nonfinite'] for v in result['metrics'].values()),
        'max_flipped_triangles':max(v['flipped'] for v in result['metrics'].values()),'events':result['events'],
        'motion_groups':list(spec['FileReferences'].get('Motions',{})),'user_acceptance':False})
    print('Verified runtime frames',result['frame_count'],'parameters',len(result['definitions']),'drawables',len(ids))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','sdk','art','output'):p.add_argument(name,type=Path)
    p.add_argument('--port',default=48420,type=int)
    a=p.parse_args();audit(a.model,a.sdk,a.art,a.output,a.port)
