"""Calibrate native physics and render only new hair controls with protected roots."""
from pathlib import Path
import json,subprocess,sys,threading,time,urllib.request
import numpy as np
from PIL import Image,ImageDraw
from deepseek_workflow_driver import ROOT,read,save,sha
from audit_fresh_native_controls import SCRIPT as BASE
from preview_head_grid import HTML
from preview_project_nine_view_rig import serve
from frozen_docs import verify_frozen_docs
from bind_fresh_hair_motion import physics
from cubism_doc_api import ModelDocument
from cubism_verify_source_layers import image_mapping
from bind_fresh_native_head_body import points

CALIBRATION=r'''
 const spec=REPLACE_PHYSICS,bytes=new TextEncoder().encode(JSON.stringify(spec));const Physics=req('physics/cubismphysics').CubismPhysics,phy=Physics.create(bytes.buffer,bytes.length);values({});phy.stabilization(model);const ids=['ParamHairFront','ParamHairSide','ParamHairBack'];
 for(let n=0;n<1800;n++){const t=n/60;let x=t<3?25*Math.sin(t*2*Math.PI/3):0,z=t<3?15*Math.sin(t*2*Math.PI/3):0;
  if(t>=8&&t<13){x=t<9?30:t<10?-30:0;z=t<9?-30:t<10?30:0;}
  if(t>=16&&t<24){x=30*Math.sin((t-16)*2*Math.PI/1.5);z=30*Math.sin((t-16)*2*Math.PI/2);}
  values({ParamAngleX:x,ParamAngleZ:z});phy.evaluate(model,1/60);rows.push({frame:n,time:t,x,z,output:ids.map(id=>p.values[p.ids.indexOf(id)])});
 }
 window.result={status:'rendered_actual_official_Core_and_Framework',kind:'fresh_physics_calibration',model_sha256:materials.model_sha256,states:rows.length,rows,spec,visual_acceptance:false};await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});
}
main().catch(async e=>{window.result={status:'failed',error:String(e),stack:e.stack};await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});});</script>'''

AUDIT=r'''
 const hairIds=['Native_hair_front','Native_hair_back'],hairParams=['ParamHairFront','ParamHairSide','ParamHairBack'],roots=REPLACE_ROOTS;
 const protectedIds=d.ids.filter(id=>!hairIds.includes(id));const physicsSource=REPLACE_PHYSICS,bytes=new TextEncoder().encode(JSON.stringify(physicsSource));const Physics=req('physics/cubismphysics').CubismPhysics;
 function hairView(full=false){const a=matrix.getArray(),c=REPLACE_FOCUS;a[0]=a[5]=full?1.88:3.8;a[12]=full?0:-3.8*(c[0]/1280-.5);a[13]=full?0:-3.8*(.5-c[1]/1280);renderer.setMvpMatrix(matrix);}
 async function take(name,kind,v,phy=null){values(v);const before=Object.fromEntries(d.ids.map(id=>[id,world(id)]));if(phy){phy.evaluate(model,1/30);model.update();}
  const row=inspect(name,kind);row.hair_output=Object.fromEntries(hairParams.map(id=>[id,p.values[p.ids.indexOf(id)]]));row.protected_max_delta_px=0;row.hair_delta_px={};row.root_delta_px={};
  for(const id of d.ids){const a=world(id),z=before[id];let delta=0;for(let n=0;n<a.length;n+=2)delta=Math.max(delta,Math.hypot(a[n]-z[n],a[n+1]-z[n+1]));if(protectedIds.includes(id))row.protected_max_delta_px=Math.max(row.protected_max_delta_px,delta);else{row.hair_delta_px[id]=delta;row.root_delta_px[id]=Math.max(...roots[id].map(n=>Math.hypot(a[n*2]-z[n*2],a[n*2+1]-z[n*2+1])));}}
  if(!phy){const v0={...v};for(const id of hairParams)v0[id]=0;const actual=Object.fromEntries(d.ids.map(id=>[id,world(id)]));values(v0);for(const id of hairIds){const a=actual[id],z=world(id);row.hair_delta_px[id]=Math.max(...a.filter((_,n)=>n%2===0).map((_,n)=>Math.hypot(a[n*2]-z[n*2],a[n*2+1]-z[n*2+1])));row.root_delta_px[id]=Math.max(...roots[id].map(n=>Math.hypot(a[n*2]-z[n*2],a[n*2+1]-z[n*2+1])));}for(const id of protectedIds){const a=actual[id],z=world(id);for(let n=0;n<a.length;n+=2)row.protected_max_delta_px=Math.max(row.protected_max_delta_px,Math.hypot(a[n]-z[n],a[n+1]-z[n+1]));}values(v);}
  rows.push(row);hairView();draw();await fetch('/capture/'+name+'.png',{method:'POST',body:canvas.toDataURL('image/png').split(',')[1]});
  if(kind==='extreme'||kind==='physics'&&Number(name.slice(-3))%30===0){hairView(true);draw();await fetch('/capture/'+name+'_full.png',{method:'POST',body:canvas.toDataURL('image/png').split(',')[1]});}
 }
 values({});const restHair=Object.fromEntries(hairIds.map(id=>[id,world(id)]));
 await take('neutral','neutral',{});
 for(const id of hairParams)for(const v of [-1,1])await take(id+'_'+(v+1),'manual',{[id]:v});
 for(const f of [-1,1])for(const s of [-1,1])for(const b of [-1,1])await take('extreme_'+(f+1)+(s+1)+(b+1),'extreme',{ParamHairFront:f,ParamHairSide:s,ParamHairBack:b,ParamAngleX:30*f,ParamAngleY:30*s,ParamAngleZ:30*b,ParamBodyAngleZ:10*f,ParamBreath:1,ParamMouthOpenY:.4});
 const phy=Physics.create(bytes.buffer,bytes.length);values({});phy.stabilization(model);
 for(let n=0;n<240;n++){const t=n/30;await take('physics_'+String(n).padStart(3,'0'),'physics',{ParamAngleX:t<3?25*Math.sin(t*2*Math.PI/3):0,ParamAngleY:t<3?12*Math.sin(t*2*Math.PI/3):0,ParamAngleZ:t<3?15*Math.sin(t*2*Math.PI/3):0,ParamBreath:.5-.5*Math.cos(t*2*Math.PI/4)},phy);}
 window.result={status:'rendered_actual_official_Core_and_Framework',kind:'fresh_hair_motion',model_sha256:materials.model_sha256,states:rows.length,rows,rest_hair:restHair,physics:physicsSource,flipped_triangles:flipped,nonfinite,visual_acceptance:false};await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});
}
main().catch(async e=>{window.result={status:'failed',error:String(e),stack:e.stack};await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});});</script>'''

def render(folder,out,script,port,kind,binding,*,sdk=None,materials=None):
    if out.exists():raise FileExistsError(out)
    html=HTML.split(' const axis=v=>')[0]+(BASE.split(" await sample('neutral'")[0]+script).replace('REPLACE_BINDING',json.dumps({'measurement':binding['measurement']}))
    threading.Thread(target=serve,args=(sdk or folder/'sdk',materials or folder/'materials_motion.json',out,port),kwargs={'html':html},daemon=True).start()
    for _ in range(75):
        try:
            with urllib.request.urlopen('http://127.0.0.1:'+str(port),timeout=1) as r:
                if r.status==200:break
        except Exception:time.sleep(.2)
    else:raise RuntimeError('Preview unavailable')
    save(out/'execution_plan.json',{'frozen_snapshot':verify_frozen_docs(),'source_sha256':binding['model_sha256'],'script_sha256':sha(__file__),'kind':kind})
    with (out/'browser.log').open('x',encoding='utf-8') as log:r=subprocess.run([sys.executable,'-B',str(ROOT/'tools/run_web_preview_check.py'),'--url','http://127.0.0.1:'+str(port),'--output',str(out/'browser'),'--debug-port',str(port+1),'--compact-result','--expected-kind',kind,'--timeout-seconds','300'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError('Inspect '+str(out/'browser.log'))
    return read(out/'runtime_result.json')

def calibrate(project,measurement):
    folder=Path(measurement['source']).parent;out=project/'rigging/hair_measurement_v1/physics_calibration';spec=physics({'physics_scales':[1,1,1]});b=read(folder/'binding.json')
    data=render(folder,out,CALIBRATION.replace('REPLACE_PHYSICS',json.dumps(spec)),48932,'fresh_physics_calibration',b);values=np.array([r['output'] for r in data['rows']]);peaks=np.max(abs(np.r_[values[:480],values[960:1440]]),axis=0)
    if not np.isfinite(values).all() or min(peaks)<.01:raise ValueError('Physics response invalid or stuck')
    scales=.85/peaks;summary={'source_model_sha256':b['model_sha256'],'normal_motion_peaks_at_scale1':peaks.tolist(),'recommended_scales':scales.tolist(),'target_normalized_amplitude':.85,'actual_official_physics_samples':1800,'hard_jumps_included_in_evidence_but_excluded_from_scale_selection':True,'engine':'Official CubismPhysics.evaluate60Hz','source_geometry_modified':False}
    save(out/'summary.json',summary);return summary

def audit(folder,port=48934):
    freeze=verify_frozen_docs();b=read(folder/'binding.json');out=folder/'hair_audit';m=b['hair_plan']['measurement'];roots={r['id']:r['root_indices'] for r in b['hair_records']};meta=read(next((folder/'sdk').glob('*.model3.json')));ph=read(folder/'sdk'/meta['FileReferences']['Physics']);bounds=m['hair']['Native_hair_back']['alpha_bbox'];focus=[m['eye_midpoint_canvas'][0],(bounds[1]+bounds[3])/2]
    script=AUDIT.replace('REPLACE_PHYSICS',json.dumps(ph)).replace('REPLACE_ROOTS',json.dumps(roots)).replace('REPLACE_FOCUS',json.dumps(focus));data=render(folder,out,script,port,'fresh_hair_motion',b);doc=ModelDocument(b['model'])
    for id in roots:
        expected=points(doc,doc.source(id));actual=np.array(data['rest_hair'][id]).reshape(-1,2)
        if expected.shape!=actual.shape or np.max(abs(actual-expected))>.01:raise ValueError('Core/source vertex indices do not match at neutral '+id)
    rows=data['rows'];dynamic=[r for r in rows if r['kind']=='physics'];summary={'model_sha256':b['model_sha256'],'states':data['states'],'physics_frames':len(dynamic),'input_stops_at_seconds':3,'tail_review_until_seconds':8,'physics_file':meta['FileReferences']['Physics'],'physics_sha256':sha(folder/'sdk'/meta['FileReferences']['Physics']),'flipped_triangles':data['flipped_triangles'],'nonfinite':data['nonfinite'],
       'protected_geometry_max_delta_px':max(r['protected_max_delta_px'] for r in rows),'root_max_delta_px':{id:max(r['root_delta_px'][id] for r in rows) for id in roots},'hair_dynamic_peak_delta_px':{id:max(r['hair_delta_px'][id] for r in dynamic) for id in roots},
       'parameter_ranges':{id:[min(r['hair_output'][id] for r in dynamic),max(r['hair_output'][id] for r in dynamic)] for id in dynamic[0]['hair_output']},'settle_tail_outputs':[r['hair_output'] for r in dynamic[-3:]],'visual_acceptance':False}
    if summary['protected_geometry_max_delta_px']>.001 or max(summary['root_max_delta_px'].values())>.001 or data['flipped_triangles'] or data['nonfinite']:raise ValueError('Hair damaged protected geometry or roots')
    a=image_mapping(ModelDocument(b['source']));z=image_mapping(doc)
    if set(a)!=set(z):raise ValueError('Asset set changed')
    for id,old in a.items():
        new=z[id]
        if any(old[k]!=new[k] for k in ['model_image_guid','placement','optional_placement']) or old['image'].size!=new['image'].size or old['image'].tobytes()!=new['image'].tobytes():raise ValueError('Source pixels changed '+id)
    summary['unchanged_source_images']=len(a);save(out/'summary.json',summary)
    for kind in ['manual','extreme','physics']:
        selected=[r for r in rows if r['kind']==kind]
        if kind=='physics':selected=[selected[i] for i in [0,15,30,45,60,75,89,95,105,120,150,180,210,239]]
        cell=320;cols=4;sheet=Image.new('RGB',(cols*cell,((len(selected)+cols-1)//cols)*(cell+24)),(217,220,228));draw=ImageDraw.Draw(sheet)
        for i,r in enumerate(selected):
            im=Image.open(out/(r['name']+'.png')).convert('RGBA');im.thumbnail((cell,cell),Image.Resampling.LANCZOS);x=i%cols*cell;y=i//cols*(cell+24);sheet.paste(im,(x,y),im);draw.text((x+4,y+cell+2),r['name'],fill='black')
        sheet.save(out/(kind+'_contact.png'))
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-framerate','30','-i',str(out/'physics_%03d.png'),'-frames:v','240','-c:v','libx264','-pix_fmt','yuv420p',str(out/'fresh_hair_inertia.mp4')],check=True)
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen docs changed')
    return out,summary
