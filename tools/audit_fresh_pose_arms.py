"""Actual pose branch playback and preservation checks for the fresh character."""
from pathlib import Path
import json
import subprocess
import sys
import threading
import time
import urllib.request
import numpy as np
from PIL import Image,ImageDraw
from preview_native_pose_arms import BASE_HTML,EXTRA
from preview_project_nine_view_rig import serve
from deepseek_workflow_driver import ROOT,read,save,sha
from frozen_docs import verify_frozen_docs
from cubism_doc_api import ModelDocument
from cubism_verify_source_layers import image_mapping


EXPRESSION_AUDIT=r'''
  const expressionResults=[],Expr=req('motion/cubismexpressionmotion').CubismExpressionMotion;
  const wanted=['NeutralArms','LowHandSway','WaveHand','PalmsUp'];
  for(const [expected,name]of wanted.entries()){
   const entry=metadata.FileReferences.Expressions.find(e=>e.Name===name);if(!entry)throw Error('Missing pose expression '+name);
   const buf=await(await fetch('/sdk/'+entry.File)).arrayBuffer(),motion=Expr.create(buf,buf.byteLength),queue=new Q();
   window.setRollPose({ParamArmPose:(expected+2)%4});queue.startMotion(motion,false,0);queue.doUpdateMotion(model,0);model.update();
   const value=p.values[p.ids.indexOf('ParamArmPose')];if(Math.abs(value-expected)>1e-6)throw Error('Expression did not switch instantly '+name+' '+value);
   const metrics=measure({ParamArmPose:value});upperView();await eyeCapture('expression_'+name);expressionResults.push({name,file:entry.File,expected,actual:value,...metrics});
  }
'''


def preservation(source,target):
    old,new=ModelDocument(source),ModelDocument(target);a,b=image_mapping(old),image_mapping(new)
    for ident,item in a.items():
        current=b[ident]
        if any(item[k]!=current[k] for k in ['model_image_guid','placement','optional_placement']) or item['image'].size!=current['image'].size or item['image'].tobytes()!=current['image'].tobytes():
            raise ValueError('Existing embedded image changed: '+ident)
    changed={'Native_handwear_LEFT','Native_handwear_RIGHT'};records=[]
    for s in old.sources:
        ident=old.source_id(s)
        if ident in changed:continue
        t=new.source(ident);before=old.forms(s);after=new.forms(t)
        if [p for p,f in before]!=[p for p,f in after]:raise ValueError('Existing control keys changed: '+ident)
        maxdelta=0
        for (_,f),(_,g) in zip(before,after,strict=True):
            x,y=old.field(f,'positions'),new.field(g,'positions')
            if (x is None)!=(y is None):raise ValueError('Existing form type changed')
            if x is not None:
                aa=np.fromstring(x.text,sep=' ');bb=np.fromstring(y.text,sep=' ')
                if not np.allclose(aa,bb,atol=5e-6,rtol=0,equal_nan=True):raise ValueError('Existing geometry changed: '+ident)
                finite=np.isfinite(aa)&np.isfinite(bb)
                if finite.any():maxdelta=max(maxdelta,float(np.max(abs(aa[finite]-bb[finite]))))
            elif f.attrib!=g.attrib:raise ValueError('Existing rotation properties changed: '+ident)
            for name in ['opacity','drawOrder']:
                x=next((n.text for n in f.iter() if n.get('xs.n')==name),None)
                y=next((n.text for n in g.iter() if n.get('xs.n')==name),None)
                if x!=y:raise ValueError('Existing visibility/order changed: '+ident)
        def parent(d,node):
            ref=d.named(node,'targetDeformerGuid','CDeformerGuid')
            return d.resolve(ref).get('uuid') if ref is not None else None
        if parent(old,s)!=parent(new,t):raise ValueError('Existing parent changed: '+ident)
        records.append({'id':ident,'max_local_delta':maxdelta})
    return {'source_model_sha256':sha(source),'target_model_sha256':sha(target),'unchanged_source_images':len(a),
            'new_artmeshes':sorted(set(b)-set(a)),'changed_existing_sources':sorted(changed),'preserved_sources':records,
            'existing_unused_static_NaNs_must_match':True,'user_acceptance':False}


def audit(folder,port=48936):
    freeze=verify_frozen_docs();binding=read(folder/'binding.json');out=folder/'pose_audit'
    if out.exists():raise FileExistsError(out)
    if sha(binding['model'])!=binding['model_sha256']:raise ValueError('Candidate changed')
    spec=read(folder/'pose_binding_spec.json')
    extra=EXTRA.replace('m[0]=m[5]=3.5;m[12]=0;m[13]=-3.5*(.5-370/1280);',
                        'm[0]=m[5]=2.45;m[12]=0;m[13]=-2.45*(.5-390/1280);')
    extra=extra.replace('  // Demonstrate the bounded limitation',EXPRESSION_AUDIT+'\n  // Demonstrate the bounded limitation')
    extra=extra.replace('pose_snap_before_Core:true,raw_fractional_transition:', 'expression_file_results:expressionResults,pose_snap_before_Core:true,raw_fractional_transition:')
    html=BASE_HTML.replace(' let animationId=0,animationStart=0;',
                           'const poseBindings='+json.dumps(spec)+';\n'+extra+'\n let animationId=0,animationStart=0;')
    controls='<label>Arm pose<input id="arm_pose" type="range" min="0" max="3" step="1" value="0"></label>'
    controls+=''.join('<label>'+name+'<input id="'+id+'" type="range" min="-1" max="1" step="0.01" value="0"></label>' for name,id in [('Left arm','arm_l'),('Right arm','arm_r')])
    html=html.replace('<pre id="status">',controls+'<pre id="status">')
    threading.Thread(target=serve,args=(folder/'sdk',folder/'materials_motion.json',out,port),kwargs={'html':html,'texture_notice':'Current native pose branches, integer pose presets and continuous small shoulder sway; original texture resolution.'},daemon=True).start()
    for _ in range(75):
        try:
            with urllib.request.urlopen('http://127.0.0.1:'+str(port),timeout=1) as r:
                if r.status==200:break
        except Exception:time.sleep(.2)
    else:raise RuntimeError('Pose preview did not start')
    save(out/'execution_plan.json',{'frozen_snapshot':freeze,'model_sha256':binding['model_sha256'],'implementation_sha256':sha(__file__),'pose_preview_sha256':sha(ROOT/'tools/preview_native_pose_arms.py')})
    with (out/'browser.log').open('x',encoding='utf-8') as log:
        r=subprocess.run([sys.executable,'-B',str(ROOT/'tools/run_web_preview_check.py'),'--url','http://127.0.0.1:'+str(port)+'/?poseaudit=1','--output',str(out/'browser'),'--debug-port',str(port+1),'--compact-result','--expected-kind','actual_native_pose_arms','--timeout-seconds','300'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError('Inspect actual pose audit log; no repeated binding')
    data=read(out/'runtime_result.json');states=data['geometry'];dynamic=[r for run in data['motion_runs'] for r in run['rows']]
    if data['model_sha256']!=binding['model_sha256'] or len(states)!=52 or len(data['motion_runs'])!=3 or len(data['expression_file_results'])!=4:raise ValueError('Actual pose audit incomplete')
    protected=max(v for r in states+dynamic for v in r['protected_delta_px'].values());shoulder=max(v for r in states+dynamic for v in r['shoulder_delta_px'].values())
    if data['nonfinite'] or data['flipped_triangles'] or protected>.001 or shoulder>.001:raise ValueError('New arm motion damages geometry or protected shoulder roots')
    pres=preservation(Path(binding['source_model']),Path(binding['model']));save(out/'source_preservation.json',pres)
    caps=read(folder/'capabilities.json');params=caps['parameters'];bound=[r['id'] for r in params if r['bound_in_live_model']]
    if len(params)!=33 or len(bound)!=33:raise ValueError('Final controls are not all bound')
    for key in ['ParamArmL','ParamArmR']:
        rows=[r for r in states if r['kind']=='arm_swing' and key in r['values']]
        if not rows or max(v for r in rows for v in r['arm_delta_px'].values())<.5:raise ValueError('Arm control has no actual visible displacement')
    summary={'model_sha256':binding['model_sha256'],'states':len(states),'motion_frames':len(dynamic),'gestures':[{k:r[k] for k in ['file','frames','duration','expected_pose','engine']} for r in data['motion_runs']],
             'flipped_triangles':data['flipped_triangles'],'nonfinite':data['nonfinite'],'protected_max_extra_delta_px':protected,'shoulder_pin_max_delta_px':shoulder,
             'existing_source_images_unchanged':pres['unchanged_source_images'],'existing_other_sources_preserved':len(pres['preserved_sources']),
             'working_controls':bound,'total_controls':len(params),'pose_expression_results':data['expression_file_results'],
             'raw_fractional_transition':data['raw_fractional_transition'],'continuous_pose_morph_supported':False,'visual_acceptance':False}
    save(out/'summary.json',summary)
    groups={'poses':[(r['name']+'_upper',str(r['values'])) for r in states if r['kind']=='pose_neutral'],
            'combined':[(r['name']+'_full',str(r['values'])) for r in states if r['kind']=='combined'],
            'sway':[(r['name']+'_upper',str(r['values'])) for r in states if r['kind']=='arm_swing' and any(v==1 for k,v in r['values'].items() if k in ['ParamArmL','ParamArmR'])],
            'expressions':[('expression_'+r['name'],r['name']) for r in data['expression_file_results']],
            'motion_samples':[]}
    for i,run in enumerate(data['motion_runs']):
        for n in sorted({0,len(run['rows'])//4,len(run['rows'])//2,3*len(run['rows'])//4,len(run['rows'])-1}):
            row=run['rows'][n];groups['motion_samples'].append((f'gesture_{i}_{n:03d}',f'{i} t={row["time"]:.3f}'))
    for name,items in groups.items():
        cell=320;cols=4;sheet=Image.new('RGB',(cols*cell,((len(items)+cols-1)//cols)*(cell+30)),'#d9dce4');draw=ImageDraw.Draw(sheet)
        for i,(stem,label) in enumerate(items):
            im=Image.open(out/(stem+'.png')).convert('RGBA');im.thumbnail((cell,cell),Image.Resampling.LANCZOS);x=i%cols*cell;y=i//cols*(cell+30);sheet.paste(im,(x,y),im);draw.text((x+3,y+cell+3),label[:58],fill='black')
        sheet.save(out/(name+'_contact.png'))
    import imageio_ffmpeg
    for i,run in enumerate(data['motion_runs']):
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-framerate','30','-i',str(out/f'gesture_{i}_%03d.png'),'-frames:v',str(run['frames']),'-c:v','libx264','-pix_fmt','yuv420p',str(out/f'gesture_{i}.mp4')],check=True)
    verify_frozen_docs()
    return out,summary
