"""Original-texture preview with a real, continuously sampled head/hair turn."""
from pathlib import Path
import argparse
from preview_native_autoface import NATIVE_HTML
from preview_project_nine_view_rig import serve

EXTRA=r'''
 let animationId=0,animationStart=0;
 window.stopHeadAnimation=()=>{cancelAnimationFrame(animationId);animationId=0;};
 window.startHeadAnimation=(mode='turn')=>{window.stopHeadAnimation();animationStart=performance.now();
  const tick=now=>{const t=(now-animationStart)/8000*Math.PI*2;
   const x=mode==='nod'?0:30*Math.sin(t),y=mode==='turn'?0:20*Math.sin(mode==='nod'?t:2*t);
   window.setHeadValues(x,y);animationId=requestAnimationFrame(tick);};animationId=requestAnimationFrame(tick);
 };
 for(const [id,mode] of [['play_turn','turn'],['play_nod','nod'],['play_circle','circle']])document.querySelector('#'+id).onclick=()=>window.startHeadAnimation(mode);
 document.querySelector('#stop').onclick=window.stopHeadAnimation;
 window.recordHeadMotion=async()=>{
  if(window.motionRecording)return window.motionRecording;
  window.motionRecording=(async()=>{
   window.stopHeadAnimation();window.setHeadValues(0,0);
   const base=d.vertexPositions.map(v=>Array.from(v)),samples=[];let flipped=0,invalid=0;
   const area=(v,a,b,c)=>(v[2*b]-v[2*a])*(v[2*c+1]-v[2*a+1])-(v[2*b+1]-v[2*a+1])*(v[2*c]-v[2*a]);
   for(let n=0;n<120;n++){
    const t=n/120*2*Math.PI,x=30*Math.sin(t),y=20*Math.sin(2*t);window.setHeadValues(x,y);
    for(let m=0;m<d.count;m++){
     const v=d.vertexPositions[m],idx=d.indices[m];
     for(const value of v)if(!Number.isFinite(value))invalid++;
     for(let k=0;k<idx.length;k+=3){const before=area(base[m],idx[k],idx[k+1],idx[k+2]),after=area(v,idx[k],idx[k+1],idx[k+2]);if(Math.abs(before)>1e-10&&before*after<-1e-12)flipped++;}
    }
    const name='motion_'+String(n).padStart(3,'0');
    await fetch('/capture/'+name+'.png',{method:'POST',body:canvas.toDataURL('image/png').split(',')[1]});
    samples.push({name,x,y});
   }
   window.setHeadValues(0,0);
   const report={status:'rendered_actual_official_Core_and_Framework',kind:'continuous_head_hair_motion',states:samples.length,samples,flipped_triangles:flipped,nonfinite:invalid,texture_downsampled:false,source_pixels_modified:false};
   await fetch('/result',{method:'POST',body:JSON.stringify(report)});window.motionResult=report;return report;
  })();return window.motionRecording;
 };
 if(new URLSearchParams(location.search).has('motion')){window.result={status:'loading'};window.recordHeadMotion().then(v=>window.result=v);}
'''
HTML=NATIVE_HTML.replace('Cubism 自动面部动作','头部与头发转动').replace('<pre id="status">','<p><button id="play_turn">左右转头</button> <button id="play_nod">上下点头</button></p><p><button id="play_circle">连续转动</button> <button id="stop">暂停</button></p><pre id="status">')
HTML=HTML.replace("if(audit)await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});", "if(audit)await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});\n"+EXTRA)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sdk',required=True,type=Path);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--port',type=int,default=47864)
    a=p.parse_args();serve(a.sdk.resolve(),a.materials.resolve(),a.output.resolve(),a.port,html=HTML,texture_notice='Original native textures; separate front/back/headwear XY deformation, actual continuous Core rendering.')
