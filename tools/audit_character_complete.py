"""Exercise the published SDK through the official motion, expression and physics players."""
import itertools
import json
import math
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from audit_fresh_hair_motion import render
from audit_head_neck_attachment import locate
from audit_native_face_phase import capture_editor
from bind_fresh_native_head_body import points
from cubism_doc_api import ModelDocument
from cubism_model_capabilities import inspect as inspect_controls
from freeze_character_release import runtime_files
from front_native_rig_stage import sheet
from frozen_docs import verify_frozen_docs
from psd_workflow import ROOT, read, sha, write
from run_character_binding import artifact, visual_gate


def registered(doc, ident, pos):
    obj=doc.source(ident)
    ix=np.fromstring(doc.field(obj,'indices').text,sep=' ',dtype=int).reshape(-1,3)
    tri,w,hit=locate(points(doc,obj),ix,np.asarray([pos]))
    if not hit[0]:
        raise ValueError('Missing material point on '+ident)
    return [ix[tri[0]].tolist(),w[0].tolist()]


def body_probes(model,materials):
    doc=ModelDocument(model)
    rows={r['artmesh_id']:r for r in materials['layers']}
    probes={}
    for side in ['LEFT','RIGHT']:
        for part,heights in [('handwear',(337,641)),('legwear',(638,811,1033))]:
            ident='Native_'+part+'_'+side
            alpha=np.asarray(Image.open(rows[ident]['image']).convert('RGBA'))[:,:,3]
            samples=[]
            for y in heights:
                xs=np.flatnonzero(alpha[y]>150)
                if not len(xs):
                    raise ValueError('No opaque material at '+str((ident,y)))
                samples.append(registered(doc,ident,[xs[len(xs)//2]+.5,y+.5]))
            probes[ident]=samples
    return probes


PLAY=r"""
 const tests=TESTS, probes=PROBES, enhanced=ENHANCED;
 function landmarks(){
  return Object.fromEntries(Object.entries(probes).map(([id,pts])=>{const vv=world(id);
   return [id,pts.map(([tri,w])=>[0,1].map(k=>tri.reduce((s,i,j)=>s+w[j]*vv[2*i+k],0)))];}));
 }
 async function picture(name){
  view(false);draw();const body=canvas.toDataURL('image/png').split(',')[1];
  for(let n=0;;n++){try{const r=await fetch('/capture/'+name+'.png',{method:'POST',body});
   if(!r.ok)throw Error('Frame '+r.status);break;}catch(e){if(n===3)throw e;await new Promise(r=>setTimeout(r,100));}}
 }
 const neutral=Object.fromEntries(d.ids.map(id=>[id,world(id)])), poses=[];
 for(const [name,input] of Object.entries(tests)){
  values(input);const row=inspect(name,'posed');row.points=landmarks();
  const order=model.getRenderOrders();row.order=Object.fromEntries(d.ids.map((id,i)=>[id,order[i]]));
  row.geometry=Object.fromEntries(d.ids.map(id=>[id,world(id)]));poses.push(row);
  await picture(name);
 }
 let playback=[],effects=[];
 if(enhanced){
  async function asset(name){const rr=await fetch('/sdk/'+name);
   if(!rr.ok)throw Error('SDK asset '+name+' '+rr.status);return await rr.arrayBuffer();}
  const Motion=req('motion/cubismmotion').CubismMotion,Queue=req('motion/cubismmotionqueuemanager').CubismMotionQueueManager;
  const Exp=req('motion/cubismexpressionmotion').CubismExpressionMotion;
  for(const e of metadata.FileReferences.Expressions){const buf=await asset(e.File);values({});
   const exp=Exp.create(buf,buf.byteLength),q=new Queue();q.startMotion(exp,false,0);q.doUpdateMotion(model,0);q.doUpdateMotion(model,1);
   model.update();effects.push({name:e.Name,spiral:p.values[p.ids.indexOf('ParamEyeSpiral')],pupil:p.values[p.ids.indexOf('ParamPupilSmall')]});}
  const bytes=await asset(metadata.FileReferences.Motions.Idle[0].File);
  const motion=Motion.create(bytes,bytes.byteLength,null,null,true);motion.setEffectIds([],[]);
  motion.setLoop(true);motion.setLoopFadeIn(false);
  const queue=new Queue();queue.startMotion(motion,false,0);
  const buffer=await asset(metadata.FileReferences.Physics),phy=req('physics/cubismphysics').CubismPhysics.create(buffer,buffer.byteLength);
  values({});phy.stabilization(model);
  for(let n=0;n<=780;n++){
   const t=n/60, mix=(t>6.45&&t<11.6)?Math.sin(Math.PI*(t-6.45)/5.15)**2:0, a=2*Math.PI*(t-6.45)/2.55;
   values({ParamAngleX:26*mix*Math.sin(a),ParamAngleY:14*mix*Math.sin(a*.6),ParamAngleZ:13*mix*Math.sin(a),
    ParamArmL:mix*Math.sin(a),ParamArmR:-mix*Math.sin(a),ParamLegL:mix*Math.sin(a),ParamLegR:-mix*Math.sin(a),
    ParamMouthOpenY:.5*mix*(1-Math.cos(2*a)),ParamEyeSpiral:t>9.3&&t<10.7?1:0,
    ParamEyeLOpen:1-mix*(.5-.5*Math.cos(3*a)),ParamEyeROpen:1-mix*(.5-.5*Math.cos(3*a))});
   queue.doUpdateMotion(model,t);phy.evaluate(model,1/60);model.update();
   const screen=world('Native_skirt_back'),boot=world('Native_footwear_LEFT');
   const ms=p.ids.indexOf('ParamClothSway'),b=p.ids.indexOf('ParamBreath');
   playback.push({frame:n,time:t,cloth:p.values[ms],breath:p.values[b],body:p.values[p.ids.indexOf('ParamBodyAngleZ')],
    hem:screen[screen.length-2],sole:boot[boot.length-1],rear:p.values[p.ids.indexOf('ParamHairBack')]});
   if(n%12===0)inspect('tick','idle');
   if(n%4===0)await picture('live_'+String(n).padStart(3,'0'));
  }
 }
 const finished={status:'rendered_actual_official_Core_and_Framework',kind:'character_complete',model_sha256:materials.model_sha256,
  states:poses.length+playback.length,poses,playback,effects,parameters:p.ids,nonfinite,flipped,textures};
 const saved=await fetch('/result',{method:'POST',body:JSON.stringify(finished)});
 if(!saved.ok)throw Error('Runtime result '+saved.status);window.result=finished;
} main().catch(async e=>{window.result={status:'failed',error:String(e),stack:e.stack};
await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});});</script>
"""


def radians_between(a,b):
    cross=a[0]*b[1]-a[1]*b[0]
    return abs(math.degrees(math.atan2(cross,float(a@b))))


def geometry_checks(base,complete,old_states):
    rows={r['name']:r for r in complete['poses']}
    before={r['name']:r for r in base['poses']}
    max_reference=0.
    for name in old_states:
        for ident,coords in before[name]['geometry'].items():
            d=np.asarray(coords).reshape(-1,2)-np.asarray(rows[name]['geometry'][ident]).reshape(-1,2)
            max_reference=max(max_reference,float(np.linalg.norm(d,axis=1).max()))
    peaks={'arm_degrees':0.,'leg_degrees':0.,'shoe_motion_px':0.}
    home=rows['neutral']
    for name,row in rows.items():
        peaks['shoe_motion_px']=max(peaks['shoe_motion_px'],row['max_footwear_delta_px'])
        orders=row['order']
        for side in ('LEFT','RIGHT'):
            if not orders['Native_skirt_back']<orders['Native_legwear_'+side]<orders['Native_skirt_front']:
                raise ValueError('Leg/skirt draw order changed')
            if not orders['Native_skirt_back']<orders['Native_footwear_'+side]<orders['Native_skirt_front']:
                raise ValueError('Boot/skirt draw order changed')
            for part,result in [('handwear','arm_degrees'),('legwear','leg_degrees')]:
                ident='Native_'+part+'_'+side
                a,b=(np.diff(np.asarray(r['points'][ident]),axis=0) for r in (home,row))
                peaks[result]=max(peaks[result],*(radians_between(x,y) for x,y in zip(a,b)))
    axes={'arm_L':'Native_handwear_LEFT','arm_R':'Native_handwear_RIGHT','leg_L':'Native_legwear_LEFT',
          'leg_R':'Native_legwear_RIGHT','cloth':'Native_skirt_back'}
    responses={}
    for label,mesh in axes.items():
        row=rows[label+'_plus']
        vals=row['mesh_delta_px']
        responses[label]=vals[mesh]
        allowed={mesh,'Native_skirt_front'} if label=='cloth' else {mesh}
        if vals[mesh]<1 or any(v>.025 for k,v in vals.items() if k not in allowed):
            raise ValueError('Independent control does not isolate '+label)
    if max_reference>.10 or peaks['arm_degrees']>5.02 or peaks['leg_degrees']>3.02 or peaks['shoe_motion_px']>.20:
        raise ValueError('Composite movement budget failed '+str((max_reference,peaks)))
    return {'protected_full_model_poses':len(old_states),'max_protected_geometry_px':max_reference,
            'maximum_combined':peaks,'independent_responses_px':responses}


def movie(frames,out):
    encoder=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-v','error','-f','rawvideo','-pix_fmt','rgb24',
                 '-s','640x640','-r','15','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','17',
                 '-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
    with encoder.stdin as stream:
        for f in frames:
            with Image.open(f) as image:
                fg=image.convert('RGBA').resize((640,640),Image.Resampling.LANCZOS)
                bg=Image.new('RGBA',fg.size,'#e7ebf1');bg.alpha_composite(fg)
                stream.write(bg.convert('RGB').tobytes())
    if encoder.wait()!=0:raise RuntimeError('Could not encode actual playback')


def local_motion_sheet(folder,out):
    # Crop the same unscaled camera at each extreme and at rest.
    groups=[('左袖与手','arm_L',(665,485,892,682)),('左膝','leg_L',(633,737,737,880)),
            ('裙摆','cloth',(466,593,819,855))]
    page=Image.new('RGB',(900,3*236),'#e7ebf1')
    ink=ImageDraw.Draw(page);font=ImageFont.truetype('msyh.ttc',17)
    for row,(title,prefix,world_box) in enumerate(groups):
        box=tuple(round(512+(x-640)*1.88*512/1280) for x in world_box)
        for col,(state,label) in enumerate([(prefix+'_minus','负端'),('neutral','中立'),(prefix+'_plus','正端')]):
            with Image.open(folder/(state+'.png')) as img:
                crop=img.convert('RGBA').crop(box)
                factor=min(296/crop.width,200/crop.height)
                crop=crop.resize((round(crop.width*factor),round(crop.height*factor)),Image.Resampling.LANCZOS)
                page.paste(crop,(col*300+(300-crop.width)//2,row*236+30+(200-crop.height)//2),crop)
            ink.text((col*300+10,row*236+3),title+' · '+label,font=font,fill='#20354a')
    page.save(out)


def check_and_publish(job,base,final,model3,previous,comparison):
    folder=final.parent
    materials=read(folder/'materials_motion.json')
    probes=body_probes(final,materials)
    old={'neutral':{}}
    for y,x in itertools.product((-30,0,30),repeat=2):
        old[f'xy_{x+30}_{y+30}']={'ParamAngleX':x,'ParamAngleY':y}
    old.update(shut={'ParamEyeSpiral':1,'ParamEyeLOpen':0,'ParamEyeROpen':0},
           smile={'ParamCheek':1,'ParamMouthOpenY':.7,'ParamMouthForm':1,'ParamAngleX':-30},
           wink={'ParamEyeLOpen':0,'ParamEyeBallX':.6,'ParamPupilSmall':1},roll={'ParamAngleZ':30,'ParamBodyAngleZ':-10},
           breath={'ParamBreath':1},rotation={'ParamAngleX':-30,'ParamBodyAngleX':10,'ParamBodyAngleY':10})
    states=dict(old)
    axes={'arm_L':'ParamArmL','arm_R':'ParamArmR','leg_L':'ParamLegL','leg_R':'ParamLegR','cloth':'ParamClothSway'}
    for label,axis in axes.items():
        for suffix,sign in [('minus',-1),('plus',1)]:
            states[label+'_'+suffix]={axis:sign}
    for q,(x,z) in enumerate(itertools.product([-1,1],repeat=2)):
        states['combined_'+str(q)]={'ParamAngleX':30*x,'ParamAngleZ':30*z,'ParamBodyAngleX':10*x,'ParamBodyAngleY':10*z,
            'ParamBodyAngleZ':10*z,'ParamBreath':1,'ParamArmL':x,'ParamArmR':-x,'ParamLegL':x,'ParamLegR':-x,
            'ParamClothSway':z,'ParamMouthOpenY':.6,'ParamEyeSpiral':1,'ParamEyeLOpen':.35,'ParamEyeROpen':.35}
    binding=read(base.parent/'binding.json')
    result=[]
    for model,poses,name,extra,port in [(base,old,'before',False,48274),(final,states,'after',True,48276)]:
        code=PLAY.replace('PROBES',json.dumps(probes)).replace('TESTS',json.dumps(poses)).replace('ENHANCED',json.dumps(extra))
        result.append(render(model.parent,folder/name,code,port,'character_complete',
                             {'measurement':binding['measurement'],'model_sha256':sha(model)}))
    before,after=result
    if after['nonfinite'] or after['flipped'] or len(after['parameters'])!=34 or len(after['effects'])!=4:
        raise ValueError('Final output has an invalid control, expression or mesh')
    checks=geometry_checks(before,after,old)
    plays=after['playback']
    bre=np.array([row['breath'] for row in plays]); cloth=np.array([row['cloth'] for row in plays])
    if (len(plays)!=781 or np.ptp(bre)<.95 or np.ptp(cloth)<1.25 or np.max(abs(np.diff(bre)))>.03
            or np.max(abs(np.diff(cloth)))>.04 or max(abs(row['rear']) for row in plays)<.1):
        raise ValueError('Idle did not loop with breathing, delayed cloth and active hair physics')
    audit=folder/'review';audit.mkdir()
    capture_editor(final,[r['artmesh_id'] for r in materials['layers']],{k:states[k] for k in
                   ['neutral','arm_L_plus','arm_R_minus','leg_L_plus','cloth_minus','combined_0','combined_3','shut']},
                   audit/'editor.json',('neutral','combined_3'))
    actual=folder/'after'
    sheet([(k,actual/(k+'.png')) for k in ('neutral','arm_L_plus','arm_R_minus','leg_L_plus','cloth_minus','combined_3')],
           audit/'body_controls.png',size=340)
    sheet([(f'{n/60:.1f} s',actual/f'live_{n:03d}.png') for n in (0,96,192,288,384,492,552,624,768)],
           audit/'idle.png',size=260)
    local_motion_sheet(actual,audit/'motion_details.png')
    movie(sorted(actual.glob('live_*.png')),audit/'binding_playback.mp4')
    checks.update(model_sha256=sha(final),working_parameters=34,drawables=len(materials['layers']),
               idle_fps=60,idle_frames=len(plays),loop_seconds=6.4,cloth_delay_seconds=.32,
               final_expressions=after['effects'],nonfinite=after['nonfinite'],flipped_triangles=after['flipped'],
               freeze_equivalence=comparison['maxima'],raw_model3=artifact(model3))
    write(audit/'audit.json',{'model':str(final),'model_sha256':sha(final),'frozen_snapshot':job.docs,
          'checks':checks,'raw_core':artifact(actual/'runtime_result.json'),'editor':artifact(audit/'editor.json'),
          'frames':[artifact(audit/n) for n in ('body_controls.png','motion_details.png','idle.png','binding_playback.mp4')]})
    decision=visual_gate('complete_binding',final,audit,['body_controls.png','motion_details.png','idle.png'])
    job.record('Completed runtime, independent axes, combined limits and idle playback',final)
    if getattr(job,'integration_rehearsal',False):
        write(job.config/'integration_check.json',{'editable':artifact(final),'review':artifact(decision),
              'reason':'Verification resumed after the expanded threshold-probe list was reconciled.'})
        return
    inspect_controls(final,audit/'parameters.json')
    tool_names=['run_character_binding.py','import_front_rig.py','front_native_rig_stage.py','cubism_native_body_ops.py',
                'cubism_native_autoface_ops.py','cubism_bootstrap.py','run_native_face_phase.py','cubism_native_hierarchy.py',
                'bind_front_hair_follow.py','redo_front_back_hair.py','cubism_physics_import.py','bind_front_hair_sway.py',
                'bind_front_eye_controls.py','bind_front_expressions.py','bind_fresh_native_expressions.py','cubism_native_export.py',
                'character_binding_motion.py','character_binding_verification.py','character_binding_secondary.py',
                'audit_character_complete.py','record_binding_visual_review.py']
    write(audit/'software.json',{'runtime':read(job.inputs['runtime']),
               'implementations':{n:sha(ROOT/'tools'/n) for n in tool_names},'recipe':read(job.config/'start.json')['recipe']})
    release_dir=ROOT/'output/rigging'/job.rig.parent.name/('one_pass_'+job.run_id)
    files={final.name:final,**{'sdk/'+p.relative_to(model3.parent).as_posix():p for p in runtime_files(model3)},
           'review/complete.json':audit/'audit.json','review/decision.json':decision,'review/idle.png':audit/'idle.png',
           'review/body_controls.png':audit/'body_controls.png','review/binding_playback.mp4':audit/'binding_playback.mp4',
           'review/motion_details.png':audit/'motion_details.png',
           'review/parameters.json':audit/'parameters.json','review/software.json':audit/'software.json',
           'review/freeze_vs_rebuild.png':previous.parent/'freeze_vs_rebuild.png','review/comparison.json':previous.parent/'comparison.json'}
    if verify_frozen_docs()!=job.docs:raise ValueError('Frozen requirements changed at release')
    with tempfile.TemporaryDirectory(dir=release_dir.parent) as tmp:
        dest=Path(tmp)/'release';dest.mkdir()
        for name,src in files.items():
            to=dest/name;to.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,to)
            if sha(to)!=sha(src):raise ValueError('File copy failed '+name)
        report={'character':job.rig.parent.name,'source_psd':artifact(job.inputs['psd']),'run':job.run_id,
                'frozen_snapshot':job.docs,'elapsed_seconds':round(time.time()-job.started,1),'stages':job.records,
                'model':final.name,'sdk':'sdk/'+model3.name,'checks':checks,'files':{n:sha(p) for n,p in files.items()},
                'visual_review_mode':'Codex built-in image annotation + same-run raw-frame review',
                'implementation_hashes_fixed_at_start':read(job.config/'start.json')['implementations'],
                'modeling_interventions':0,'user_acceptance':False}
        write(dest/'ONE_PASS.json',report)
        dest.rename(release_dir)
    write(job.config/'result.json',{'release':str(release_dir),'record':artifact(release_dir/'ONE_PASS.json')})
    print(release_dir,flush=True)
