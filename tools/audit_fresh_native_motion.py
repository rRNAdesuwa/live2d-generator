"""Render native motion keys, intermediate positions and a continuous loop in Core."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.request
from PIL import Image,ImageDraw

from deepseek_workflow_driver import ROOT,read,save,sha
from preview_head_grid import HTML
from preview_project_nine_view_rig import serve
from frozen_docs import verify_frozen_docs

SCRIPT=r'''
 const binding=REPLACE_BINDING,anchors=binding.measurement.anchors;
 const stateRows=[],motionRows=[];let flipped=0;const deltaMax={},feet=['Native_footwear_LEFT','Native_footwear_RIGHT'];
 const selected=['Native_face','Native_neck','Native_hair_front','Native_hair_back','Native_headwear','Native_topwear',...feet];
 function values(v){p.values.set(p.defaultValues);for(const[id,n]of Object.entries(v)){const k=p.ids.indexOf(id);if(k<0)throw Error('Unknown '+id);p.values[k]=n;}model.update();}
 function world(id){return Array.from(d.vertexPositions[di[id]],(v,k)=>(v*(k%2?-1:1)+.5)*1280);}
 values({});const baseline=Object.fromEntries(d.ids.map(id=>[id,world(id)]));
 const area=(v,a,b,c)=>(v[2*b]-v[2*a])*(v[2*c+1]-v[2*a+1])-(v[2*b+1]-v[2*a+1])*(v[2*c]-v[2*a]);
 function tracked(id){const a=anchors[id],v=world(id);return [0,1].map(k=>a.vertices.reduce((s,n,i)=>s+a.weights[i]*v[2*n+k],0));}
 function inspect(name,v,kind){values(v);const fp=tracked('Native_face'),np=tracked('Native_neck'),gap=Math.hypot(fp[0]-np[0],fp[1]-np[1]);
  let feetDelta=0;for(const id of d.ids){const current=world(id),base=baseline[id],idx=d.indices[di[id]];let max=0;
   for(let k=0;k<current.length;k+=2){if(!Number.isFinite(current[k])||!Number.isFinite(current[k+1]))nonfinite++;max=Math.max(max,Math.hypot(current[k]-base[k],current[k+1]-base[k+1]));}
   deltaMax[id]=Math.max(deltaMax[id]||0,max);if(feet.includes(id))feetDelta=Math.max(feetDelta,max);
   for(let k=0;k<idx.length;k+=3)if(area(base,idx[k],idx[k+1],idx[k+2])*area(current,idx[k],idx[k+1],idx[k+2])< -1e-8)flipped++;
  }
  return {name,values:v,kind,joint_gap_px:gap,face_anchor:fp,neck_anchor:np,max_footwear_delta_px:feetDelta};
 }
 function view(head){const a=matrix.getArray(),focus=[binding.measurement.joint_canvas[0],binding.measurement.joint_canvas[1]];
  a[0]=a[5]=head?5.5:1.88;a[12]=head?-5.5*(focus[0]/1280-.5):0;a[13]=head?-5.5*(.5-focus[1]/1280):0;renderer.setMvpMatrix(matrix);}
 async function capture(name){draw();await fetch('/capture/'+name+'.png',{method:'POST',body:canvas.toDataURL('image/png').split(',')[1]});}
 view(true);
 for(const y of [30,15,0,-15,-30])for(const x of [-30,-15,0,15,30]){
  const name='grid_'+(x+30)+'_'+(y+30),v={ParamAngleX:x,ParamAngleY:y};
  const row=inspect(name,v,([ -30,0,30].includes(x)&&[-30,0,30].includes(y))?'key':'intermediate');
  row.meshes=Object.fromEntries(selected.map(id=>[id,Array.from(d.vertexPositions[di[id]])]));stateRows.push(row);await capture(name);
 }
 view(false);
 for(const y of [-10,0,10])for(const x of [-10,0,10]){
  const v={ParamBodyAngleX:x,ParamBodyAngleY:y},name='body_'+(x+10)+'_'+(y+10);stateRows.push(inspect(name,v,'body'));if(x&&y)await capture(name);
 }
 for(const sign of [-1,1])for(const other of [-1,1]){
  const v={ParamAngleX:30*sign,ParamAngleY:30*other,ParamBodyAngleX:10*sign,ParamBodyAngleY:10*other},name='combined_'+(sign+1)+'_'+(other+1);
  stateRows.push(inspect(name,v,'combined'));await capture(name);
 }
 view(true);
 for(let n=0;n<90;n++){const t=n/90*2*Math.PI,v={ParamAngleX:30*Math.sin(t),ParamAngleY:30*Math.sin(2*t)};
  const name='motion_'+String(n).padStart(3,'0');motionRows.push(inspect(name,v,'continuous'));await capture(name);
 }
 values({});draw();
 const meshInfo=Object.fromEntries(selected.map(id=>[id,{indices:Array.from(d.indices[di[id]]),uvs:Array.from(d.vertexUvs[di[id]]),texture_index:d.textureIndices[di[id]]}]));
 window.result={status:'rendered_actual_official_Core_and_Framework',kind:'fresh_native_head_body',model_sha256:materials.model_sha256,
  states:stateRows.length+motionRows.length,geometry:stateRows,motion:motionRows,mesh_info:meshInfo,textures,
  max_joint_gap_px:Math.max(...stateRows.concat(motionRows).map(v=>v.joint_gap_px)),
  max_footwear_delta_px:Math.max(...stateRows.concat(motionRows).map(v=>v.max_footwear_delta_px)),
  max_vertex_delta_canvas:deltaMax,flipped_triangles:flipped,nonfinite,texture_downsampled:false,visual_acceptance:false};
 await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});
 document.querySelector('#status').textContent='Actual native motion captured; visual review pending.';
}
main().catch(async e=>{window.result={status:'failed',error:String(e),stack:e.stack};await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});});
</script>'''


def main(folder,port=48908):
    freeze=verify_frozen_docs();binding=read(folder/'binding.json');materials=read(folder/'materials_motion.json')
    if binding['frozen_snapshot']!=freeze or sha(materials['model'])!=materials['model_sha256']:raise ValueError('Motion model changed')
    out=folder/'dynamic_audit';plan={'frozen_snapshot':freeze,'model':materials['model'],'model_sha256':materials['model_sha256'],
        'tools':[{'path':str(ROOT/'tools'/n),'sha256':sha(ROOT/'tools'/n)} for n in ['audit_fresh_native_motion.py','run_web_preview_check.py']]}
    prefix=HTML.split(' const axis=v=>')[0]
    html=prefix+SCRIPT.replace('REPLACE_BINDING',json.dumps({'measurement':binding['measurement']}))
    thread=threading.Thread(target=serve,args=(folder/'sdk',folder/'materials_motion.json',out,port),kwargs={'html':html,'texture_notice':'Original native textures; actual SDK frames and coordinates.'},daemon=True)
    thread.start();deadline=time.monotonic()+15
    while time.monotonic()<deadline:
        try:
            with urllib.request.urlopen('http://127.0.0.1:'+str(port),timeout=1) as response:
                if response.status==200:break
        except Exception:time.sleep(.2)
    else:raise RuntimeError('Local preview did not start')
    save(out/'execution_plan.json',plan)
    with (out/'browser.log').open('x',encoding='utf-8') as log:
        r=subprocess.run([sys.executable,'-B',str(ROOT/'tools/run_web_preview_check.py'),'--url','http://127.0.0.1:'+str(port),
            '--output',str(out/'browser'),'--debug-port',str(port+1),'--compact-result','--expected-kind','fresh_native_head_body','--timeout-seconds','300'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError('Actual Core preview failed; read '+str(out/'browser.log'))
    data=read(out/'runtime_result.json')
    for name,rows,columns in [('nine_keys',[r for r in data['geometry'] if r['kind']=='key'],3),
                              ('sixteen_intermediates',[r for r in data['geometry'] if r['kind']=='intermediate'],4),
                              ('body_combined',[r for r in data['geometry'] if r['kind']=='combined'],2)]:
        cell=384;sheet=Image.new('RGB',(columns*cell,((len(rows)+columns-1)//columns)*(cell+28)),(217,220,228));draw=ImageDraw.Draw(sheet)
        for i,row in enumerate(rows):
            im=Image.open(out/(row['name']+'.png')).convert('RGBA');im.thumbnail((cell,cell),Image.Resampling.LANCZOS)
            x=(i%columns)*cell;y=(i//columns)*(cell+28);sheet.paste(im,(x,y),im)
            label=' '.join(k.replace('Param','')+'='+str(v) for k,v in row['values'].items());draw.text((x+6,y+cell+3),label,fill='black')
        sheet.save(out/(name+'.png'))
    import imageio_ffmpeg
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    cmd=[ffmpeg,'-v','error','-framerate','30','-i',str(out/'motion_%03d.png'),'-frames:v','90','-c:v','libx264','-pix_fmt','yuv420p',str(out/'head_body_motion.mp4')]
    subprocess.run(cmd,check=True,cwd=ROOT)
    summary={k:data[k] for k in ['model_sha256','states','max_joint_gap_px','max_footwear_delta_px','max_vertex_delta_canvas','flipped_triangles','nonfinite','texture_downsampled']}
    summary.update(visual_acceptance=False,anatomical_occiput_recovered=False);save(out/'summary.json',summary)
    print(json.dumps(summary),flush=True)
    return out,summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path);parser.add_argument('--port',type=int,default=48908)
    args=parser.parse_args();main(args.folder.resolve(),args.port)
