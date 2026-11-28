"""Focused real Core review of mouth crossover and spiral/eyeball combinations."""
from pathlib import Path
import argparse,json,subprocess,sys,threading,time,urllib.request
import numpy as np
from PIL import Image,ImageDraw
from deepseek_workflow_driver import ROOT,read,save,sha
from audit_fresh_native_controls import SCRIPT as BASE
from preview_head_grid import HTML
from preview_project_nine_view_rig import serve
from frozen_docs import verify_frozen_docs
from cubism_doc_api import ModelDocument
from cubism_verify_source_layers import image_mapping

SCRIPT=r'''
 const selected=['Generic_spiral_LEFT','Generic_spiral_RIGHT','Native_iris_LEFT','Native_iris_RIGHT'];
 function focus(){const a=matrix.getArray(),c=REPLACE_CENTER;a[0]=a[5]=12;a[12]=-12*(c[0]/1280-.5);a[13]=-12*(.5-c[1]/1280);renderer.setMvpMatrix(matrix);}
 async function take(name,kind,v){values(v);const r=inspect(name,kind);r.meshes=Object.fromEntries(selected.map(id=>[id,world(id)]));r.opacities=Object.fromEntries([...selected,'Native_mouth','Generic_mouth_inner'].map(id=>[id,d.opacities[di[id]]]));rows.push(r);focus();draw();await fetch('/capture/'+name+'.png',{method:'POST',body:canvas.toDataURL('image/png').split(',')[1]});}
 for(const open of [0,.049,.05,.065,.08,.10,.12,.15,.18,.2,.3,1])await take('mouth_'+Math.round(open*10000),'mouth',{ParamMouthOpenY:open});
 for(const open of [1,1/3,0])for(const [x,y]of [[0,0],[-1,-1],[1,-1],[-1,1],[1,1]])await take('gaze_'+Math.round(open*100)+'_'+(x+1)+'_'+(y+1),'gaze',{ParamEyeSpiral:1,ParamEyeBallX:x,ParamEyeBallY:y,ParamEyeLOpen:open,ParamEyeROpen:open});
 if(REPLACE_MOTION)for(let frame=0;frame<60;frame++){const open=.15-.15*Math.cos(frame/59*2*Math.PI);await take('crossover_'+String(frame).padStart(3,'0'),'crossover',{ParamMouthOpenY:open,ParamMouthForm:0});}
 window.result={status:'rendered_actual_official_Core_and_Framework',kind:'fresh_expression_details',model_sha256:materials.model_sha256,geometry:rows,states:rows.length,flipped_triangles:flipped,nonfinite,textures,visual_acceptance:false};await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});
}
main().catch(async e=>{window.result={status:'failed',error:String(e),stack:e.stack};await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});});</script>'''

def main(folder,port=48928,crossover_motion=False):
    freeze=verify_frozen_docs();b=read(folder/'binding.json');out=folder/'focused_details'
    if out.exists():raise FileExistsError(out)
    if sha(b['model'])!=b['model_sha256'] or b['frozen_snapshot']!=freeze:raise ValueError('Stale model')
    reference_model=Path(b['expression_measurement']['model'])
    if reference_model.parent.parent!=folder.parent or sha(reference_model)!=b['expression_measurement']['model_sha256']:raise ValueError('Expression measurement source changed')
    m=b['expression_measurement']['mouth'];t=m['native_to_body'];center=np.array(m['center'])*t['scale']+t['translation'];center[1]-=18
    script=BASE.split(" await sample('neutral'")[0]+SCRIPT
    html=HTML.split(' const axis=v=>')[0]+script.replace('REPLACE_BINDING',json.dumps({'measurement':b['measurement']})).replace('REPLACE_CENTER',json.dumps(center.tolist())).replace('REPLACE_MOTION',json.dumps(crossover_motion))
    threading.Thread(target=serve,args=(folder/'sdk',folder/'materials_motion.json',out,port),kwargs={'html':html},daemon=True).start()
    for _ in range(75):
        try:
            with urllib.request.urlopen('http://127.0.0.1:'+str(port),timeout=1) as r:
                if r.status==200:break
        except Exception:time.sleep(.2)
    else:raise RuntimeError('Preview unavailable')
    save(out/'execution_plan.json',{'frozen_snapshot':freeze,'model':b['model'],'model_sha256':b['model_sha256'],'script_sha256':sha(__file__),'purpose':'Only missing mouth crossover and actual spiral plus EyeBall gaze combinations; prior full audit retained'})
    with (out/'browser.log').open('x',encoding='utf-8') as log:r=subprocess.run([sys.executable,'-B',str(ROOT/'tools/run_web_preview_check.py'),'--url','http://127.0.0.1:'+str(port),'--output',str(out/'browser'),'--debug-port',str(port+1),'--compact-result','--expected-kind','fresh_expression_details','--timeout-seconds','150'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError('See '+str(out/'browser.log'))
    data=read(out/'runtime_result.json')
    for kind in ['mouth','gaze']+(['crossover'] if crossover_motion else []):
        rows=[r for r in data['geometry'] if r['kind']==kind];cols=4 if kind=='mouth' else 5;cell=280;h=170 if kind=='mouth' else 305
        if kind=='crossover':rows=[rows[i] for i in [0,4,6,8,10,12,16,20,25,30,40,50,59]]
        sheet=Image.new('RGB',(cols*cell,((len(rows)+cols-1)//cols)*h),(217,220,228));draw=ImageDraw.Draw(sheet)
        for i,row in enumerate(rows):
            im=Image.open(out/(row['name']+'.png')).convert('RGB')
            if kind=='mouth':
                w,ih=im.size;cx=w*.5;cy=ih*(.5+18*12/(2*1280));im=im.crop((round(cx-w*.10),round(cy-ih*.05),round(cx+w*.10),round(cy+ih*.05)))
                im.thumbnail((cell,h-28),Image.Resampling.NEAREST)
            else:im.thumbnail((cell,cell),Image.Resampling.LANCZOS)
            x=i%cols*cell;y=i//cols*h;sheet.paste(im,(x,y))
            values=row['values']
            if kind=='mouth':label=f"MouthOpen={values['ParamMouthOpenY']:.4f}"
            elif kind=='gaze':label=f"Open={values['ParamEyeLOpen']:.3f} GazeX={values['ParamEyeBallX']:.0f} Y={values['ParamEyeBallY']:.0f}"
            else:label=f"Frame={int(row['name'].split('_')[-1])} Open={values['ParamMouthOpenY']:.4f}"
            draw.text((x+4,y+h-22),label,fill='black')
        sheet.save(out/(kind+'_detail.png'))
    gaze=[]
    for row in data['geometry']:
        if row['kind']!='gaze':continue
        base=next(r for r in data['geometry'] if r['name']=='gaze_'+str(round(row['values']['ParamEyeLOpen']*100))+'_1_1')
        shifts={}
        for side in ['LEFT','RIGHT']:
            sid='Generic_spiral_'+side;iid='Native_iris_'+side
            sd=np.array(row['meshes'][sid]).reshape(-1,2)-np.array(base['meshes'][sid]).reshape(-1,2);nd=np.array(row['meshes'][iid]).reshape(-1,2)-np.array(base['meshes'][iid]).reshape(-1,2)
            shifts[side]={'spiral_mean_delta_canvas_px':sd.mean(0).tolist(),'native_iris_mean_delta_canvas_px':nd.mean(0).tolist(),'mean_delta_difference_px':float(np.linalg.norm(sd.mean(0)-nd.mean(0))),'normal_iris_opacity':row['opacities'][iid],'spiral_opacity':row['opacities'][sid]}
        gaze.append({'state':row['name'],'parameters':row['values'],'sides':shifts})
    a=image_mapping(ModelDocument(reference_model));z=image_mapping(ModelDocument(b['model']));preserved=[]
    for id,old in a.items():
        new=z[id];checks={k:old[k]==new[k] for k in ['model_image_guid','placement','optional_placement']};checks['rgba']=old['image'].size==new['image'].size and old['image'].tobytes()==new['image'].tobytes()
        preserved.append({'id':id,**checks})
    if not all(all(v for k,v in r.items() if k!='id') for r in preserved):raise ValueError('Native source changed')
    save(out/'source_preservation.json',{'comparison_source':str(reference_model),'comparison_source_sha256':sha(reference_model),'target_sha256':b['model_sha256'],'native_sources_unchanged':len(preserved),'sources':preserved})
    summary={'model_sha256':b['model_sha256'],'states':data['states'],'flipped_triangles':data['flipped_triangles'],'nonfinite':data['nonfinite'],'gaze':gaze,'native_sources_unchanged':len(preserved),'mouth_opacities':[{'name':r['name'],'values':r['opacities']} for r in data['geometry'] if r['kind']=='mouth'],'visual_acceptance':False}
    save(out/'summary.json',summary);print(json.dumps({'out':str(out),'states':data['states'],'native_sources_unchanged':len(preserved),'flipped_triangles':data['flipped_triangles']}),flush=True)
    if crossover_motion:
        import imageio_ffmpeg
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-framerate','30','-i',str(out/'crossover_%03d.png'),'-frames:v','60','-c:v','libx264','-pix_fmt','yuv420p',str(out/'mouth_crossover.mp4')],check=True)
    return out,summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);a=p.parse_args();main(a.folder.resolve())
