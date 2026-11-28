"""Actual expression rendering, mouth occlusion, fixed iris boundary and toggle playback."""
from pathlib import Path
import argparse,base64,json,subprocess,sys,threading,time,urllib.request
import numpy as np
from PIL import Image,ImageDraw
from deepseek_workflow_driver import ROOT,read,save,sha
from audit_fresh_native_controls import SCRIPT as BASE_SCRIPT
from preview_head_grid import HTML
from preview_project_nine_view_rig import serve
from frozen_docs import verify_frozen_docs
from cubism_doc_api import ModelDocument
from bind_fresh_native_head_body import points
from audit_head_neck_attachment import canvas,mesh_alpha,locate

EXTRA=r'''
 const mouthIds=['Generic_mouth_inner','Generic_tongue','Generic_teeth_upper','Generic_lip_lower','Generic_lip_upper'];
 const irisIds=['Native_iris_LEFT','Native_iris_RIGHT'];
 const oldIds=['Native_face','Native_neck','Native_hair_front','Native_hair_back','Native_topwear','Native_headwear','Native_footwear_LEFT','Native_footwear_RIGHT'];
 function faceView(){const a=matrix.getArray(),center=REPLACE_CENTER;a[0]=a[5]=12;a[12]=-12*(center[0]/1280-.5);a[13]=-12*(.5-center[1]/1280);renderer.setMvpMatrix(matrix);}
 async function take(name,kind,v,extra={}){
  values(v);const row={...inspect(name,kind),...extra};const orders=model.getRenderOrders();row.opacities=Object.fromEntries(d.ids.map(id=>[id,d.opacities[di[id]]]));row.render_orders=Object.fromEntries(d.ids.map(id=>[id,orders[di[id]]]));
  let selected=[];
  if(kind==='preservation')selected=[...oldIds,...mouthIds];
  else if(kind==='mouth'&&v.ParamMouthOpenY===0)selected=['Native_face',...mouthIds];
  else if(kind==='pupil')selected=irisIds;
  row.meshes=Object.fromEntries(selected.map(id=>[id,Array.from(d.vertexPositions[di[id]])]));rows.push(row);faceView();draw();
  const bytes=canvas.toDataURL('image/png').split(',')[1];for(let trial=0;;trial++){try{
   const response=await fetch('/capture/'+name+'.png',{method:'POST',body:bytes});if(!response.ok)throw Error('Capture '+name);break;
  }catch(err){if(trial===3)throw err;await new Promise(ok=>setTimeout(ok,120*(trial+1)));}}
 }
 for(const y of [-30,0,30])for(const x of [-30,0,30])await take('preserve_'+(x+30)+'_'+(y+30),'preservation',{ParamAngleX:x,ParamAngleY:y});
 for(const form of [-1,0,1])for(const open of [0,.03,.049,.0495,.05,.065,.08,.2,.5,.75,1])await take('mouth_'+(form+1)+'_'+Math.round(open*10000),'mouth',{ParamMouthOpenY:open,ParamMouthForm:form});
 for(const small of [0,.25,.5,.75,1])await take('pupil_'+Math.round(small*100),'pupil',{ParamPupilSmall:small});
 for(const x of [-1,1])for(const y of [-1,1])await take('pupil_gaze_'+(x+1)+'_'+(y+1),'pupil_gaze',{ParamPupilSmall:1,ParamEyeBallX:x,ParamEyeBallY:y});
 for(const spiral of [0,1])for(const opened of [0,1/3,1])for(const angle of [-30,0,30])await take('spiral_'+spiral+'_'+Math.round(opened*100)+'_'+(angle+30),'spiral',{ParamEyeSpiral:spiral,ParamEyeLOpen:opened,ParamEyeROpen:opened,ParamAngleX:angle});
 for(const spiral of [.498,.499,.4995,.5,.501])await take('threshold_'+Math.round(spiral*10000),'spiral_threshold',{ParamEyeSpiral:spiral});
 for(const cheek of [0,.5,1])await take('cheek_'+Math.round(cheek*100),'cheek',{ParamCheek:cheek});
 for(const sign of [-1,1])for(const spiral of [0,1])await take('combined_'+(sign+1)+'_'+spiral,'combined',{ParamAngleX:30*sign,ParamAngleY:-30*sign,ParamAngleZ:30*sign,ParamBodyAngleZ:10*sign,ParamBreath:1,ParamMouthOpenY:.65,ParamMouthForm:1,ParamEyeSpiral:spiral,ParamPupilSmall:1,ParamEyeLOpen:.67,ParamEyeROpen:.67,ParamCheek:1});
 const expressionResults=[];const Expr=req('motion/cubismexpressionmotion').CubismExpressionMotion,Queue=req('motion/cubismmotionqueuemanager').CubismMotionQueueManager;
 const expressionFiles=REPLACE_EXPRESSION_FILES;
 for(const entry of metadata.FileReferences.Expressions){values({});const encoded=expressionFiles[entry.File],buf=Uint8Array.from(atob(encoded.base64),c=>c.charCodeAt(0)).buffer;const expression=Expr.create(buf,buf.byteLength);const queue=new Queue();queue.startMotion(expression,false,0);queue.doUpdateMotion(model,0);queue.doUpdateMotion(model,1);model.update();const v={ParamPupilSmall:p.values[p.ids.indexOf('ParamPupilSmall')],ParamEyeSpiral:p.values[p.ids.indexOf('ParamEyeSpiral')]};expressionResults.push({name:entry.Name,source_sha256:encoded.sha256,values:v});await take('expression_'+entry.Name,'expression_file',v);}
 for(let frame=0;frame<90;frame++){const t=frame/30,open=.5-.5*Math.cos(t*2*Math.PI),phase=t%1,eye=phase<.12?1-phase/.12:phase<.17?0:phase<.37?(phase-.17)/.20:1;
  await take('motion_'+String(frame).padStart(3,'0'),'continuous',{ParamAngleX:20*Math.sin(t*2*Math.PI/3),ParamAngleY:10*Math.sin(t*2*Math.PI/1.5),ParamAngleZ:15*Math.sin(t*2*Math.PI/3),ParamMouthOpenY:open,ParamMouthForm:.5,ParamEyeLOpen:eye,ParamEyeROpen:eye,ParamPupilSmall:frame>30?1:0,ParamEyeSpiral:frame>=60?1:0,ParamCheek:.5,ParamBreath:open},{frame,time:t});}
 for(let k=0;k<p.count;k++){const context=p.ids[k]==='ParamMouthForm'?{ParamMouthOpenY:.5}:{};values({...context,[p.ids[k]]:p.minimumValues[k]});const lo=d.vertexPositions.map(v=>Array.from(v)),op=Array.from(d.opacities);values({...context,[p.ids[k]]:p.maximumValues[k]});let delta=0,opacity=0;
  for(let i=0;i<d.count;i++){opacity=Math.max(opacity,Math.abs(d.opacities[i]-op[i]));const v=d.vertexPositions[i];for(let j=0;j<v.length;j+=2)delta=Math.max(delta,1280*Math.hypot(v[j]-lo[i][j],v[j+1]-lo[i][j+1]));}
  sweeps.push({parameter:p.ids[k],context,max_delta_px:delta,max_opacity_delta:opacity});}
 const needed=['Native_face',...mouthIds,...irisIds];const meshInfo=Object.fromEntries(needed.map(id=>[id,{indices:Array.from(d.indices[di[id]]),uvs:Array.from(d.vertexUvs[di[id]]),texture_index:d.textureIndices[di[id]]}]));
 window.result={status:'rendered_actual_official_Core_and_Framework',kind:'fresh_native_expressions',model_sha256:materials.model_sha256,states:rows.length,geometry:rows,mesh_info:meshInfo,textures,
  parameter_sweeps:sweeps,working_controls:sweeps.filter(r=>r.max_delta_px>.01||r.max_opacity_delta>.01).map(r=>r.parameter),expression_file_results:expressionResults,
  max_joint_gap_px:Math.max(...rows.map(r=>r.joint_gap_px)),max_footwear_delta_px:Math.max(...rows.map(r=>r.max_footwear_delta_px)),flipped_triangles:flipped,nonfinite,texture_downsampled:false,visual_acceptance:false};
 await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});
}
main().catch(async e=>{window.result={status:'failed',error:String(e),stack:e.stack};await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});});</script>'''


def main(folder,port=48924,output_name='expression_audit',angle_reference=None):
    b=read(folder/'binding.json');mats=read(folder/'materials_motion.json');freeze=verify_frozen_docs()
    if b['frozen_snapshot']!=freeze or sha(b['model'])!=b['model_sha256']:raise ValueError('Stale expression model')
    reference_model=Path(b['expression_measurement']['model'])
    if reference_model.parent.parent!=folder.parent or sha(reference_model)!=b['expression_measurement']['model_sha256']:raise ValueError('Expression measurement source changed')
    reference_capture=angle_reference or reference_model.parent/'controls_audit/runtime_result.json';previous=read(reference_capture)
    if previous['model_sha256']!=sha(reference_model):raise ValueError('Expression baseline capture is stale')
    center=b['expression_measurement']['mouth']['center'];t=b['expression_measurement']['mouth']['native_to_body'];focus=np.array(center)*t['scale']+t['translation'];focus[1]-=18
    script=BASE_SCRIPT.split(" await sample('neutral'")[0]+EXTRA
    if b.get('handoff_probe_values'):
        script=script.replace('[0,.03,.049,.0495,.05,.065,.08,.2,.5,.75,1]',json.dumps(b['handoff_probe_values']))
    metadata=read(next((folder/'sdk').glob('*.model3.json')));encoded={r['File']:{'sha256':sha(folder/'sdk'/r['File']),'base64':base64.b64encode((folder/'sdk'/r['File']).read_bytes()).decode('ascii')} for r in metadata['FileReferences']['Expressions']}
    html=HTML.split(' const axis=v=>')[0]+script.replace('REPLACE_BINDING',json.dumps({'measurement':b['measurement']})).replace('REPLACE_CENTER',json.dumps(focus.tolist())).replace('REPLACE_EXPRESSION_FILES',json.dumps(encoded))
    out=folder/output_name
    if out.exists():raise FileExistsError('Audit output already exists; no automatic restart: '+str(out))
    threading.Thread(target=serve,args=(folder/'sdk',folder/'materials_motion.json',out,port),kwargs={'html':html},daemon=True).start()
    for _ in range(75):
        try:
            with urllib.request.urlopen('http://127.0.0.1:'+str(port),timeout=1) as r:
                if r.status==200:break
        except Exception:time.sleep(.2)
    else:raise RuntimeError('Expression preview unavailable')
    save(out/'execution_plan.json',{'frozen_snapshot':freeze,'model_sha256':b['model_sha256'],'script_sha256':sha(__file__),'focus_canvas':focus.tolist(),'fps':30,'expression_loading':'Exact exported expression file bytes embedded for official parser; avoids failed browser fetch. Not a claim that HTTP expression download succeeded.','expression_sha256':{k:v['sha256'] for k,v in encoded.items()}})
    with (out/'browser.log').open('x',encoding='utf-8') as log:r=subprocess.run([sys.executable,'-B',str(ROOT/'tools/run_web_preview_check.py'),'--url','http://127.0.0.1:'+str(port),'--output',str(out/'browser'),'--debug-port',str(port+1),'--compact-result','--expected-kind','fresh_native_expressions','--timeout-seconds','300'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError('Expression preview failed; inspect '+str(out/'browser.log'))
    data=read(out/'runtime_result.json');face=data['mesh_info']['Native_face'];ix=np.array(face['indices']).reshape(-1,3);uv=np.array(face['uvs']).reshape(-1,2);alpha=np.asarray(Image.open(folder/'sdk'/data['textures'][face['texture_index']]['file']).convert('RGBA'))[:,:,3]/255.;coverage=[]
    mouthids=['Generic_'+k for k in ['mouth_inner','tongue','teeth_upper','lip_lower','lip_upper']]
    for state in data['geometry']:
        if not state['meshes'] or state['kind'] not in ['preservation','mouth']:continue
        if state['values']['ParamMouthOpenY']!=0:continue
        checks=[]
        for id in mouthids:
            verts=canvas(state['meshes'][id]);indices=np.array(data['mesh_info'][id]['indices']).reshape(-1,3);query=np.concatenate([verts,verts[indices].mean(1)])
            a=mesh_alpha(canvas(state['meshes']['Native_face']),ix,uv,alpha,query,True);checks.append({'mesh':id,'minimum_face_alpha':float(a.min()),'below_face':state['render_orders'][id]<state['render_orders']['Native_face'],'generic_opacity':state['opacities'][id]})
        coverage.append({'state':state['name'],'checks':checks})
    save(out/'closed_mouth_coverage.json',{'actual_pose_count':len(coverage),'all_sampled_points_covered':all(c['minimum_face_alpha']>=.95 and c['below_face'] and c['generic_opacity']==1 for r in coverage for c in r['checks']),'states':coverage})
    doc=ModelDocument(b['model']);pupil=[];a0=next(r for r in data['geometry'] if r['name']=='pupil_0');a1=next(r for r in data['geometry'] if r['name']=='pupil_100')
    for side in ['LEFT','RIGHT']:
        id='Native_iris_'+side;native=points(doc,doc.source(id));rec=b['expression_measurement']['pupils'][side];center=np.array(rec['dark_component']['center']);radii=np.array(rec['fixed_ring_radius']);outside=np.linalg.norm((native-center)/radii,axis=1)>=1;a=canvas(a0['meshes'][id]);z=canvas(a1['meshes'][id]);indices=np.array(data['mesh_info'][id]['indices']).reshape(-1,3);x0,y0,x1,y1=rec['dark_component']['bbox'];query=np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]]);tri,w,hit=locate(native,indices,query)
        if not hit.all():raise ValueError('Measured pupil outside source')
        qa=(a[indices[tri]]*w[:,:,None]).sum(1);qz=(z[indices[tri]]*w[:,:,None]).sum(1)
        def area(q):return abs(np.dot(q[:,0],np.roll(q[:,1],-1))-np.dot(q[:,1],np.roll(q[:,0],-1)))/2
        pupil.append({'side':side,'registered_region_area_ratio':float(area(qz)/area(qa)),'outside_fixed_ring_max_displacement_px':float(np.linalg.norm(z-a,axis=1)[outside].max()),'area_is_geometry_not_pixel_segmentation':True})
    save(out/'pupil_metrics.json',pupil)
    preservation={}
    for r in data['geometry']:
        if r['kind']!='preservation':continue
        v=r['values']
        if angle_reference:
            old=next(q for q in previous['frames'] if q['values']['ParamAngleX']==v['ParamAngleX'] and q['values']['ParamAngleY']==v['ParamAngleY'])
        else:
            old=next(q for q in previous['geometry'] if q['kind']=='xy_preservation' and q['values']['ParamAngleX']==v['ParamAngleX'] and q['values']['ParamAngleY']==v['ParamAngleY'])
        for id in old['meshes']:preservation[id]=max(preservation.get(id,0),float(np.max(abs(np.array(r['meshes'][id])-old['meshes'][id]))*1280))
    for kind in ['mouth','pupil','spiral','cheek','combined','continuous']:
        rows=[r for r in data['geometry'] if r['kind']==kind]
        if kind=='mouth':rows=[r for r in rows if abs(r['values']['ParamMouthForm'])<1e-6 and any(abs(r['values']['ParamMouthOpenY']-v)<1e-6 for v in [0,.049,.0495,.05,.08,.2,.5,1])]
        if kind=='spiral':rows=[r for r in rows if r['values']['ParamEyeSpiral']==1]
        if kind=='continuous':rows=[rows[i] for i in [0,6,12,18,24,30,36,45,54,60,72,84]]
        cols=4 if len(rows)>6 else 3;cell=320;sheet=Image.new('RGB',(cols*cell,((len(rows)+cols-1)//cols)*(cell+25)),(217,220,228));draw=ImageDraw.Draw(sheet)
        for i,r in enumerate(rows):
            im=Image.open(out/(r['name']+'.png')).convert('RGBA');im.thumbnail((cell,cell),Image.Resampling.LANCZOS);x=i%cols*cell;y=i//cols*(cell+25);sheet.paste(im,(x,y),im);draw.text((x+5,y+cell+3),r['name'],fill='black')
        sheet.save(out/(kind+'_contact.png'))
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-framerate','30','-i',str(out/'motion_%03d.png'),'-frames:v','90','-c:v','libx264','-pix_fmt','yuv420p',str(out/'fresh_expressions.mp4')],check=True)
    summary={k:data[k] for k in ['model_sha256','states','working_controls','expression_file_results','max_joint_gap_px','max_footwear_delta_px','flipped_triangles','nonfinite']};summary.update(pupil=pupil,head_body_geometry_preservation_max_px=preservation,closed_mouth_coverage=read(out/'closed_mouth_coverage.json')['all_sampled_points_covered'],visual_acceptance=False);save(out/'summary.json',summary);print(json.dumps(summary),flush=True);return out,summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);a=p.parse_args();main(a.folder.resolve())
