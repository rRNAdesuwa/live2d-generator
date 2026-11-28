"""Observe an unchanged DSH SDK using official Core/Framework after its first exit.

This auditor runs outside the worker sandbox. It does not count as successful
unattended playback by the worker and never edits the submitted SDK.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request

from assess_ds_trial import SCENE
from preview_head_grid import HTML
from preview_project_nine_view_rig import serve
from psd_workflow import ROOT, read, sha, write


MOTION_AUDIT = r'''
 const independent_motion_checks=[];
 for(const [group,files] of Object.entries(motionGroups))for(const file of files){
  try{
   const buf=await fetchBuffer(file.File),raw=JSON.parse(new TextDecoder().decode(buf));
   const m=req('motion/cubismmotion').CubismMotion.create(buf,buf.byteLength);
   if(!m)throw Error('Framework returned no motion');
   const duration=raw.Meta.Duration,loop=!!raw.Meta.Loop;
   if(m.setIsLoop)m.setIsLoop(loop);
   const mq=new queue();mq.startMotion(m,false,0);
   const end=loop?duration*2+.1:duration+.1,steps=Math.ceil(end*60),snaps=[],changes=new Set();
   const marks=[0,Math.round(duration*15),Math.round(duration*30),Math.round(duration*45),Math.round(duration*60),Math.round(end*60)];
   for(let n=0;n<=steps;n++){
    apply({});mq.doUpdateMotion(model,n/60);model.update();
    for(let i=0;i<ids.length;i++)if(Math.abs(p.values[i]-p.defaultValues[i])>.001)changes.add(ids[i]);
    if(marks.includes(n)){
     const name='official_'+group+'_'+n;await snap(name);
     snaps.push({frame:name,time:n/60,params:Object.fromEntries(ids.map((id,i)=>[id,p.values[i]]))});
    }
   }
   independent_motion_checks.push({group,file:file.File,loaded_by_official_framework:true,duration,loop,steps,
                                  changed_parameters:Array.from(changes),samples:snaps});
  }catch(e){independent_motion_checks.push({group,file:file.File,error:String(e)});}
 }
'''


def audit(model, metadata, evidence, port):
    if not (evidence/'first_end.json').is_file():
        raise ValueError('Wait for the unattended run to finish')
    base=evidence/'postrun_audit'
    version=1
    out=base/'official_runtime'
    while out.exists():
        version+=1
        out=base/('official_runtime_'+str(version).zfill(3))
    out.mkdir(exist_ok=False)
    poses={'neutral':{},'left':{'ParamAngleX':-30},'right':{'ParamAngleX':30},
           'up':{'ParamAngleY':30},'down':{'ParamAngleY':-30},
           'left_up':{'ParamAngleX':-30,'ParamAngleY':30},'right_down':{'ParamAngleX':30,'ParamAngleY':-30},
           'closed':{'ParamEyeLOpen':0,'ParamEyeROpen':0},'wink':{'ParamEyeLOpen':0},
           'mouth':{'ParamMouthOpenY':1},'spiral':{'ParamEyeSpiral':1},
           'spiral_closed':{'ParamEyeSpiral':1,'ParamEyeLOpen':0,'ParamEyeROpen':0},
           'opposite':{'ParamAngleX':-30,'ParamBodyAngleX':3},'body':{'ParamBodyAngleX':3},
           'breath':{'ParamBreath':1}}
    materials=out/'dimensions.json'
    write(materials,{'layers':[],'model_sha256':sha(model),'poses':poses,'shoulder_y':260,
                     'shoulder_y_kind':'auxiliary audit sampling band; no modeling use'})
    html=HTML.split(' const axis=v=>')[0]+SCENE
    # Current official Framework initializes these arrays to null; the host must
    # register its effect IDs before evaluating any actual CubismMotion.
    effects=""" function wireEffects(m){const group=name=>(metadata.Groups||[]).find(x=>x.Name===name)?.Ids||[];
 const idsFor=name=>group(name).map(id=>FW.getIdManager().getId(id));
 m.setEffectIds(idsFor('EyeBlink'),idsFor('LipSync'));}
"""
    html=html.replace(" const refs=metadata.FileReferences",effects+" const refs=metadata.FileReferences",1)
    html=html.replace(" const result={kind:'independent_ds_rig'",MOTION_AUDIT+" const result={independent_motion_checks,kind:'independent_ds_rig'",1)
    html=html.replace('if(m.setIsLoop)', 'wireEffects(m);if(m.setIsLoop)')
    (out/'actual_audit_page.html').write_text(html,encoding='utf-8')
    actual=out/'captures'
    thread=threading.Thread(target=serve,args=(metadata.parent,materials,actual,port),kwargs={'html':html},daemon=True)
    thread.start()
    for _ in range(100):
        try:
            with urllib.request.urlopen('http://127.0.0.1:'+str(port)+'/',timeout=.5):break
        except OSError:time.sleep(.1)
    before=sha(metadata)
    argv=[sys.executable,'-X','utf8','-B',str(ROOT/'tools/run_web_preview_check.py'),
          '--url','http://127.0.0.1:'+str(port),'--output',str(actual/'browser'),
          '--debug-port',str(port+1),'--compact-result','--expected-kind','independent_ds_rig','--timeout-seconds','120']
    with (out/'browser.log').open('w',encoding='utf-8') as log:
        result=subprocess.run(argv,stdout=log,stderr=log,timeout=150)
    runtime=read(actual/'runtime_result.json') if (actual/'runtime_result.json').is_file() else None
    record={'phase':'post-first-exit-independent-audit','outside_worker_sandbox':True,
            'counts_as_worker_unattended_success':False,'model_sha256':sha(model),
            'metadata_sha256':sha(metadata),'submitted_metadata_unchanged':sha(metadata)==before,
            'browser_returncode':result.returncode,'runtime_status':runtime.get('status') if runtime else None,
            'motion_checks':runtime.get('independent_motion_checks') if runtime else None,
            'events':runtime.get('events') if runtime else None,
            'runtime_result':str(actual/'runtime_result.json'),'user_acceptance':False}
    write(out/'independent_runtime_audit.json',record)
    print(json.dumps(record,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path);p.add_argument('metadata',type=Path);p.add_argument('evidence',type=Path)
    p.add_argument('--port',type=int,default=48560)
    args=p.parse_args()
    audit(args.model.resolve(),args.metadata.resolve(),args.evidence.resolve(),args.port)
