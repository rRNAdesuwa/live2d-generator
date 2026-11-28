"""Actual Core geometry, expression captures and packaged idle-motion playback."""
from pathlib import Path
import argparse,json,subprocess,sys,threading,time,urllib.request
from PIL import Image,ImageDraw
from deepseek_workflow_driver import ROOT,read,save,sha
from preview_head_grid import HTML
from preview_project_nine_view_rig import serve
from frozen_docs import verify_frozen_docs

SCRIPT=r'''
 const binding=REPLACE_BINDING,anchors=binding.measurement.anchors;
 const rows=[],sweeps=[];let flipped=0;const deltaMax={};
 function values(v){p.values.set(p.defaultValues);for(const[id,n]of Object.entries(v)){const k=p.ids.indexOf(id);if(k<0)throw Error('Unknown '+id);p.values[k]=n;}model.update();}
 function world(id){return Array.from(d.vertexPositions[di[id]],(v,k)=>(v*(k%2?-1:1)+.5)*1280);}
 values({});const baseline=Object.fromEntries(d.ids.map(id=>[id,world(id)]));
 const area=(v,a,b,c)=>(v[2*b]-v[2*a])*(v[2*c+1]-v[2*a+1])-(v[2*b+1]-v[2*a+1])*(v[2*c]-v[2*a]);
 function tracked(id){const a=anchors[id],v=world(id);return [0,1].map(k=>a.vertices.reduce((s,n,i)=>s+a.weights[i]*v[2*n+k],0));}
 function inspect(name,kind){const fp=tracked('Native_face'),np=tracked('Native_neck');let feet=0;const deltas={};
  for(const id of d.ids){const v=world(id),b=baseline[id],ix=d.indices[di[id]];let max=0;
   for(let k=0;k<v.length;k+=2){if(!Number.isFinite(v[k])||!Number.isFinite(v[k+1]))nonfinite++;max=Math.max(max,Math.hypot(v[k]-b[k],v[k+1]-b[k+1]));}
   deltas[id]=max;deltaMax[id]=Math.max(deltaMax[id]||0,max);if(id.startsWith('Native_footwear'))feet=Math.max(feet,max);
   if(d.opacities[di[id]]>1e-6)for(let k=0;k<ix.length;k+=3)if(area(b,ix[k],ix[k+1],ix[k+2])*area(v,ix[k],ix[k+1],ix[k+2])< -1e-8)flipped++;
  }
  return {name,kind,values:Object.fromEntries(p.ids.map((id,k)=>[id,p.values[k]])),joint_gap_px:Math.hypot(fp[0]-np[0],fp[1]-np[1]),face_anchor:fp,neck_anchor:np,
   max_footwear_delta_px:feet,mesh_delta_px:deltas,eye_opacity:Object.fromEntries(['Native_iris_LEFT','Native_iris_RIGHT','Native_eye_white_LEFT','Native_eye_white_RIGHT'].map(id=>[id,d.opacities[di[id]]]))};
 }
 function view(head){const a=matrix.getArray(),focus=binding.measurement.joint_canvas;a[0]=a[5]=head?6:1.88;a[12]=head?-6*(focus[0]/1280-.5):0;a[13]=head?-6*(.5-focus[1]/1280):0;renderer.setMvpMatrix(matrix);}
 async function capture(name,head){view(head);draw();await fetch('/capture/'+name+'.png',{method:'POST',body:canvas.toDataURL('image/png').split(',')[1]});}
 async function sample(name,kind,v,head=true){values(v);rows.push(inspect(name,kind));await capture(name,head);}
 await sample('neutral','neutral',{});
 for(const smile of [0,1])for(const open of [1,2/3,1/3,.06,0])await sample('eye_'+smile+'_'+Math.round(open*100),'eyes',{ParamEyeLOpen:open,ParamEyeROpen:open,ParamEyeLSmile:smile,ParamEyeRSmile:smile});
 for(const side of ['L','R'])await sample('wink_'+side,'gaze',{['ParamEye'+side+'Open']:0});
 for(const x of [-1,1])for(const y of [-1,1])await sample('gaze_'+(x+1)+'_'+(y+1),'gaze',{ParamEyeBallX:x,ParamEyeBallY:y,ParamAngleX:15,ParamAngleY:-15});
 for(const mode of ['X','Y','Angle','Form'])for(const sign of [-1,1])await sample('brow_'+mode+'_'+(sign+1),'brows',{['ParamBrowL'+mode]:sign,['ParamBrowR'+mode]:sign});
 for(const sign of [-1,1])for(const other of [-1,1])await sample('roll_'+(sign+1)+'_'+(other+1),'roll',{ParamAngleX:30*sign,ParamAngleY:15*other,ParamAngleZ:30*other,ParamBodyAngleZ:10*sign});
 for(const b of [0,.5,1])await sample('breath_'+Math.round(b*100),'breath',{ParamBreath:b,ParamClothSway:2*b-1},false);
 for(const sign of [-1,1])for(const other of [-1,1]){const v={ParamAngleX:30*sign,ParamAngleY:30*other,ParamAngleZ:30*other,ParamBodyAngleX:10*sign,ParamBodyAngleY:10*other,ParamBodyAngleZ:10*sign,ParamBreath:1,ParamClothSway:sign,ParamEyeLOpen:1/3,ParamEyeROpen:1/3,ParamEyeBallX:sign};const name='combined_'+(sign+1)+'_'+(other+1);await sample(name,'combined',v);await capture(name+'_full',false);}
 for(const y of [-30,-15,0,15,30])for(const x of [-30,-15,0,15,30]){values({ParamAngleX:x,ParamAngleY:y});const r=inspect('preserve_'+x+'_'+y,'xy_preservation');r.meshes=Object.fromEntries(['Native_face','Native_neck','Native_hair_front','Native_hair_back','Native_topwear','Native_headwear','Native_footwear_LEFT','Native_footwear_RIGHT'].map(id=>[id,Array.from(d.vertexPositions[di[id]])]));rows.push(r);}
 for(let k=0;k<p.count;k++){
  values({[p.ids[k]]:p.minimumValues[k]});const lo=d.vertexPositions.map(v=>Array.from(v)),op=Array.from(d.opacities);
  values({[p.ids[k]]:p.maximumValues[k]});let delta=0,opacity=0;
  for(let i=0;i<d.count;i++){const v=d.vertexPositions[i];opacity=Math.max(opacity,Math.abs(d.opacities[i]-op[i]));for(let j=0;j<v.length;j+=2)delta=Math.max(delta,1280*Math.hypot(v[j]-lo[i][j],v[j+1]-lo[i][j+1]));}
  sweeps.push({parameter:p.ids[k],min:p.minimumValues[k],max:p.maximumValues[k],max_delta_px:delta,max_opacity_delta:opacity});
 }
 const idleFile=metadata.FileReferences.Motions.Idle[0].File,idleData=await(await fetch('/sdk/'+idleFile)).arrayBuffer();
 const Motion=req('motion/cubismmotion').CubismMotion,Queue=req('motion/cubismmotionqueuemanager').CubismMotionQueueManager;
 const motion=Motion.create(idleData,idleData.byteLength,null,null,true);motion.setEffectIds([],[]);motion.setLoop(true);motion.setLoopFadeIn(false);const queue=new Queue();queue.startMotion(motion,false,0);
 for(let n=0;n<126;n++){values({ParamAngleX:15,ParamAngleY:-15,ParamAngleZ:10});queue.doUpdateMotion(model,n/15);model.update();const name='idle_'+String(n).padStart(3,'0');const r=inspect(name,'idle');r.time=n/15;rows.push(r);await capture(name,false);if(n%10===0||n===18||n===81)await capture(name+'_head',true);}
 values({});draw();
 window.result={status:'rendered_actual_official_Core_and_Framework',kind:'fresh_native_controls',model_sha256:materials.model_sha256,geometry:rows,states:rows.length,
  parameter_sweeps:sweeps,working_controls:sweeps.filter(r=>r.max_delta_px>.01||r.max_opacity_delta>.01).map(r=>r.parameter),
  max_joint_gap_px:Math.max(...rows.map(r=>r.joint_gap_px)),max_footwear_delta_px:Math.max(...rows.map(r=>r.max_footwear_delta_px)),
  flipped_triangles:flipped,nonfinite,max_vertex_delta_canvas:deltaMax,idle_motion_file:idleFile,idle_playback_engine:'Official CubismMotion and CubismMotionQueueManager',
  textures,texture_downsampled:false,visual_acceptance:false};
 await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});
}
main().catch(async e=>{window.result={status:'failed',error:String(e),stack:e.stack};await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});});
</script>'''


def main(folder,port=48916,reference_capture=None):
    freeze=verify_frozen_docs();binding=read(folder/'binding.json');mats=read(folder/'materials_motion.json')
    if binding['frozen_snapshot']!=freeze or sha(mats['model'])!=mats['model_sha256']:raise ValueError('Stale motion candidate')
    reference_capture=Path(reference_capture).resolve() if reference_capture is not None else folder.parent/'native_autoface_fresh_v4/dynamic_audit/runtime_result.json'
    if not reference_capture.is_relative_to(folder.parent.resolve()):raise ValueError('Reference capture outside this character rigging stage')
    previous=read(reference_capture)
    if previous['model_sha256']!=binding['control_measurement']['model_sha256']:raise ValueError('XY preservation capture must match the actual binding source')
    out=folder/'controls_audit';html=HTML.split(' const axis=v=>')[0]+SCRIPT.replace('REPLACE_BINDING',json.dumps({'measurement':binding['measurement']}))
    threading.Thread(target=serve,args=(folder/'sdk',folder/'materials_motion.json',out,port),kwargs={'html':html,'texture_notice':'Actual packaged model and native textures.'},daemon=True).start()
    for _ in range(75):
        try:
            with urllib.request.urlopen('http://127.0.0.1:'+str(port),timeout=1) as r:
                if r.status==200:break
        except Exception:time.sleep(.2)
    else:raise RuntimeError('Preview did not start')
    save(out/'execution_plan.json',{'frozen_snapshot':freeze,'model_sha256':mats['model_sha256'],'script_sha256':sha(__file__),'idle_sampling':'126 actual motion-playback frames at 15 fps; 8.4 seconds',
        'reference_capture':str(reference_capture),'reference_capture_sha256':sha(reference_capture),'reference_model_sha256':previous['model_sha256']})
    with (out/'browser.log').open('x',encoding='utf-8') as log:
        r=subprocess.run([sys.executable,'-B',str(ROOT/'tools/run_web_preview_check.py'),'--url','http://127.0.0.1:'+str(port),
            '--output',str(out/'browser'),'--debug-port',str(port+1),'--compact-result','--expected-kind','fresh_native_controls','--timeout-seconds','300'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError('Actual controls audit failed: '+str(out/'browser.log'))
    data=read(out/'runtime_result.json')
    for kind in ['eyes','gaze','brows','roll','breath','combined','idle']:
        rows=[r for r in data['geometry'] if r['kind']==kind]
        if kind=='idle':rows=[rows[i] for i in [0,10,18,30,40,50,60,70,81,90,100,120]]
        cols=3 if kind!='eyes' else 5;cell=320;sheet=Image.new('RGB',(cols*cell,((len(rows)+cols-1)//cols)*(cell+25)),(217,220,228));draw=ImageDraw.Draw(sheet)
        for i,r in enumerate(rows):
            name=r['name']+('_head' if kind=='idle' else '');im=Image.open(out/(name+'.png')).convert('RGBA');im.thumbnail((cell,cell),Image.Resampling.LANCZOS)
            x=i%cols*cell;y=i//cols*(cell+25);sheet.paste(im,(x,y),im);draw.text((x+5,y+cell+3),r['name'],fill='black')
        sheet.save(out/(kind+'_contact.png'))
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-framerate','15','-i',str(out/'idle_%03d.png'),'-frames:v','126','-c:v','libx264','-pix_fmt','yuv420p',str(out/'fresh_idle.mp4')],check=True)
    # New expression topology changes only eye meshes. Preserve all admitted XY body/head surfaces.
    deltas={}
    import numpy as np
    for r in data['geometry']:
        if r['kind']!='xy_preservation':continue
        v=r['values'];old=next(q for q in previous['geometry'] if q['kind'] in ['key','intermediate'] and q['values']['ParamAngleX']==v['ParamAngleX'] and q['values']['ParamAngleY']==v['ParamAngleY'])
        for k,points in r['meshes'].items():deltas[k]=max(deltas.get(k,0),float(np.max(abs(np.array(points)-old['meshes'][k]))*1280))
    summary={k:data[k] for k in ['model_sha256','states','working_controls','max_joint_gap_px','max_footwear_delta_px','flipped_triangles','nonfinite','idle_playback_engine']}
    summary.update(previous_xy_preservation_max_px=deltas,visual_acceptance=False,anatomical_occiput_recovered=False)
    save(out/'summary.json',summary);print(json.dumps(summary),flush=True);return out,summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('--port',type=int,default=48916);p.add_argument('--reference-capture',type=Path)
    a=p.parse_args();main(a.folder.resolve(),a.port,a.reference_capture)
