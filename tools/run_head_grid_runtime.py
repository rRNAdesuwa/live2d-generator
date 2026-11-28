"""After binding finishes, capture exactly the requested 9-key/16-midpoint grid."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time,urllib.request
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def run(binding,out,port):
    binding=Path(binding).resolve();out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=False);status=out/'stage.json'
    save(status,{'status':'waiting_for_nine_view_binding','binding':str(binding)})
    deadline=time.monotonic()+4*3600
    print('Final midpoint captures queued after native binding/export',flush=True)
    while True:
        if binding.is_file():
            b=read(binding)
            if b.get('status')=='bound_exported_ready_for_midpoint_inspection':break
            if b.get('status')=='failed':raise ValueError('Binding failed')
        if time.monotonic()>deadline:raise TimeoutError('Native binding incomplete')
        time.sleep(10)
    if sha(b['model'])!=b['model_sha256'] or sha(b['materials'])!=b['materials_sha256']:raise ValueError('Final model identity changed')
    frames=out/'frames';server_log=(out/'server.log').open('x',encoding='utf-8')
    server=subprocess.Popen([sys.executable,'-B',str(ROOT/'tools/preview_head_grid.py'),'--sdk',b['sdk'],'--materials',b['materials'],'--output',str(frames),'--port',str(port)],cwd=ROOT,stdout=server_log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    save(out/'server.json',{'pid':server.pid,'url':f'http://127.0.0.1:{port}/','scope':'native 9-head SDK preview, no downsampling'})
    save(status,{'status':'rendering_requested_midpoints','binding':str(binding),'model_sha256':b['model_sha256']})
    for _ in range(60):
        if server.poll() is not None:raise RuntimeError('Preview server stopped; see server.log')
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/',timeout=2):break
        except Exception:time.sleep(1)
    with (out/'browser_driver.log').open('x',encoding='utf-8') as log:
        done=subprocess.run([sys.executable,'-B',str(ROOT/'tools/run_web_preview_check.py'),'--url',f'http://127.0.0.1:{port}/?audit=1','--output',str(out/'browser'),'--debug-port',str(port+1),'--timeout-seconds','900'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if done.returncode:raise RuntimeError('Runtime capture failed; see browser_driver.log')
    result=read(frames/'runtime_result.json')
    if result['authored_keys']!=9 or result['non_key_positions']!=16 or result['texture_downsampled']:raise ValueError('Requested intermediate capture set is incomplete')
    sheet=Image.new('RGB',(1400,1540),'#cfd2da');draw=ImageDraw.Draw(sheet)
    for idx,frame in enumerate(result['frames']):
        im=Image.open(frames/(frame['name']+'.png')).convert('RGBA');im.thumbnail((280,280),Image.Resampling.LANCZOS)
        x=idx%5*280;y=idx//5*308
        sheet.paste(im,(x+(280-im.width)//2,y+28),im)
        draw.text((x+8,y+7),f"X {frame['x']:+} / Y {frame['y']:+}   "+('KEY' if frame['is_authored_key'] else 'MID'),fill='black')
    sheet.save(out/'nine_keys_sixteen_midpoints.png')
    save(status,{'status':'captured_ready_for_final_visual_decision','model':b['model'],'model_sha256':b['model_sha256'],'runtime_result':str(frames/'runtime_result.json'),'contact_sheet':str(out/'nine_keys_sixteen_midpoints.png'),'key_count':9,'midpoint_count':16,'visual_acceptance':False,'decision_25_views':'pending_actual_picture_review','preview_url':f'http://127.0.0.1:{port}/'})
    print('Captured nine keys and all 16 non-key positions with native textures',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--binding',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--port',type=int,default=47858)
    a=p.parse_args();run(a.binding,a.output,a.port)
