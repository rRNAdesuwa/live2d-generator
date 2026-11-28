"""Play the packaged Cubism motions and exercise the model's runtime sliders."""
import argparse
import base64
import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from audit_native_face_phase import capture_editor, record
from cubism_doc_api import ModelDocument
from cubism_native_export import ROOT, sha
from frozen_docs import verify_frozen_docs
from integrate_native_face_keys import read
from preview_head_grid import HTML
from preview_project_nine_view_rig import serve


SCRIPT = r"""
 const spec=REPLACE_SPEC;
 const Motion=req('motion/cubismmotion').CubismMotion;
 const Queue=req('motion/cubismmotionqueuemanager').CubismMotionQueueManager;
 const Physics=req('physics/cubismphysics').CubismPhysics;
 const Expr=req('motion/cubismexpressionmotion').CubismExpressionMotion;
 const idIndex=Object.fromEntries(p.ids.map((id,i)=>[id,i]));
 const monitored=['Native_face','Native_neck','Native_topwear','Native_skirt_front','Native_skirt_back',
                  'Native_footwear_LEFT','Native_footwear_RIGHT','Native_hair_front','Native_hair_back'];
 const arms=d.ids.filter(id=>id.startsWith('Pose_')||id.startsWith('Native_handwear_'));
 const eyeIds=['Native_iris_LEFT','Native_iris_RIGHT','Native_eye_white_LEFT','Native_eye_white_RIGHT','Generic_spiral_LEFT','Generic_spiral_RIGHT'];
 const lipIds=['Native_mouth','Generic_lip_upper','Generic_mouth_inner','Generic_tongue','Generic_teeth_upper'];
 const bytes=file=>Uint8Array.from(atob(spec.files[file]),c=>c.charCodeAt(0)).buffer;
 function set(values){
   p.values.set(p.defaultValues);
   for(const [id,v] of Object.entries(values)){
     const i=idIndex[id];
     if(i===undefined||v<p.minimumValues[i]||v>p.maximumValues[i])throw Error('Out of range '+id);
     p.values[i]=v;
   }
 }
 function snapshot(){
   return Object.fromEntries(d.ids.map(id=>[id,{pos:Array.from(d.vertexPositions[di[id]]),alpha:d.opacities[di[id]]}]));
 }
 function maxShift(a,b){
   let maximum=0;
   for(let i=0;i<a.length;i+=2)maximum=Math.max(maximum,1280*Math.hypot(a[i]-b[i],a[i+1]-b[i+1]));
   return maximum;
 }
 function actual(ids){return Object.fromEntries(ids.map(id=>[id,p.values[idIndex[id]]]));}
 function opacity(ids){return Object.fromEntries(ids.map(id=>[id,d.opacities[di[id]]]));}
 function geom(ids){return Object.fromEntries(ids.map(id=>[id,Array.from(d.vertexPositions[di[id]])]));}
 function loadMotion(file,loop=false){
   const data=bytes(file), motion=Motion.create(data,data.byteLength,null,null,true), queue=new Queue();
   motion.setEffectIds([],[]); motion.setLoop(loop); motion.setLoopFadeIn(false);
   queue.startMotion(motion,false,0);
   return queue;
 }
 function loadExpression(file){
   const data=bytes(file), exp=Expr.create(data,data.byteLength), queue=new Queue();
   queue.startMotion(exp,false,0);
   return queue;
 }
 async function shot(name,center,scale){
   const m=matrix.getArray();m[0]=m[5]=scale;
   m[12]=-scale*(center[0]/1280-.5);m[13]=-scale*(.5-center[1]/1280);
   renderer.setMvpMatrix(matrix);draw();
   const payload=canvas.toDataURL('image/png').split(',')[1];
   for(let attempt=0; ;attempt++){
     try {
       const response=await fetch('/capture/'+name+'.png',{method:'POST',body:payload});
       if(!response.ok)throw Error('Capture '+name+' '+response.status);
       break;
     } catch(error) {
       if(attempt===2)throw error;
       await new Promise(resolve=>setTimeout(resolve,150));
     }
   }
 }
 set({});model.update();
 const neutral=snapshot(), sweeps=[], expressions=[], idle=[], gestures=[], combos=[], transitions=[];
 let flipped=0;
 const area=(q,a,b,c)=>(q[2*b]-q[2*a])*(q[2*c+1]-q[2*a+1])-(q[2*b+1]-q[2*a+1])*(q[2*c]-q[2*a]);
 function checkTopology(){
   for(const id of d.ids){
     const k=di[id], now=d.vertexPositions[k], old=neutral[id].pos, idx=d.indices[k];
     if(now.some(v=>!Number.isFinite(v)))nonfinite++;
     if(d.opacities[k]>1e-6)
       for(let i=0;i<idx.length;i+=3)
         if(area(now,idx[i],idx[i+1],idx[i+2])*area(old,idx[i],idx[i+1],idx[i+2]) < -1e-9)flipped++;
   }
 }
 for(const [i,id] of p.ids.entries()){
   const context=id==='ParamMouthForm'?{ParamMouthOpenY:.35}:id==='ParamArmR'?{ParamArmPose:2}:id==='ParamArmL'?{ParamArmPose:3}:{};
   set({...context,[id]:p.minimumValues[i]});model.update();checkTopology();
   const low=snapshot();
   const pose=id.startsWith('ParamArm')||id.startsWith('ParamBody')||id==='ParamBreath'||id==='ParamClothSway'||id.startsWith('ParamHair');
   const center=pose?[640,486]:[640,185],scale=pose?2.05:8.6;
   await shot('slider_'+id+'_min',center,scale);
   set({...context,[id]:p.maximumValues[i]});model.update();checkTopology();
   const high=snapshot();
   await shot('slider_'+id+'_max',center,scale);
   let geometry=0,alpha=0;
   for(const drawable of d.ids){
     alpha=Math.max(alpha,Math.abs(high[drawable].alpha-low[drawable].alpha));
     if(Math.max(high[drawable].alpha,low[drawable].alpha)>.01)
       geometry=Math.max(geometry,maxShift(low[drawable].pos,high[drawable].pos));
   }
   const samples=[];
   const minimum=p.minimumValues[i], rest=p.defaultValues[i], maximum=p.maximumValues[i];
   const around=t=>[t-.002,t-.001,t-.00075,t-.0005,t-.00025,t,t+.001];
   const keys=id==='ParamArmPose'?[0,...around(.5),1,...around(1.5),2,...around(2.5),3]:
              id==='ParamEyeSpiral'?[0,...around(.5),1]:[minimum,(minimum+rest)/2,rest,(rest+maximum)/2,maximum];
   for(const value of [...new Set(keys)]){
     set({...context,[id]:value});model.update();checkTopology();
     const after=snapshot();
     let shift=0,opacityChange=0;
     for(const drawable of d.ids){
       opacityChange=Math.max(opacityChange,Math.abs(after[drawable].alpha-low[drawable].alpha));
       if(Math.max(after[drawable].alpha,low[drawable].alpha)>.01)
         shift=Math.max(shift,maxShift(after[drawable].pos,low[drawable].pos));
     }
     const evidence=id==='ParamArmPose'?opacity(arms):id==='ParamEyeSpiral'?opacity(eyeIds):undefined;
     samples.push({input:value,actual:p.values[i],geometry_px:shift,opacity_change:opacityChange,evidence});
   }
   sweeps.push({id,context,min:minimum,default:rest,max:maximum,geometry_px:geometry,opacity:alpha,samples});
 }
 for(const item of metadata.FileReferences.Expressions){
   const base=item.Name==='NormalEyes'?{ParamEyeSpiral:1}:item.Name==='NormalPupils'?{ParamPupilSmall:1}:item.Name==='NeutralArms'?{ParamArmPose:2}:{};
   set(base); const queue=loadExpression(item.File);
   queue.doUpdateMotion(model,0);queue.doUpdateMotion(model,.25);model.update();checkTopology();
   expressions.push({name:item.Name,parameters:actual(['ParamArmPose','ParamEyeSpiral','ParamPupilSmall']),opacities:opacity([...arms,...eyeIds])});
   const isArm=item.Name.includes('Arms')||['LowHandSway','WaveHand','PalmsUp'].includes(item.Name);
   await shot('expression_'+item.Name,isArm?[640,350]:[640,185],isArm?3.3:8.6);
 }
 const idlePath=metadata.FileReferences.Motions.Idle[0].File, idleQueue=loadMotion(idlePath);
 const phyBytes=bytes(metadata.FileReferences.Physics), physics=Physics.create(phyBytes,phyBytes.byteLength);
 set({});model.update();physics.stabilization(model);
 for(let n=0;n<=126;n++){
   const t=n/15;
   set({ParamAngleX:6*Math.sin(t*2*Math.PI/8.4),ParamAngleZ:4*Math.sin(t*2*Math.PI/8.4)});
   idleQueue.doUpdateMotion(model,t);physics.evaluate(model,1/15);model.update();checkTopology();
   const name='idle_'+String(n).padStart(3,'0');
   idle.push({name,time:t,values:actual(['ParamBreath','ParamClothSway','ParamBodyAngleZ','ParamEyeLOpen','ParamEyeROpen','ParamHairFront','ParamHairSide','ParamHairBack']),
              delta:Object.fromEntries(monitored.map(id=>[id,maxShift(neutral[id].pos,d.vertexPositions[di[id]])]))});
   await shot(name,[640,486],2.05);
   if(n%14===0)await shot(name+'_cloth',[640,482],4.9);
 }
 const loopQueue=loadMotion(idlePath,true);
 set({});model.update();physics.stabilization(model);
 const seam=[];
 for(let n=0;n<=130;n++){
   const t=n/15;
   set({});loopQueue.doUpdateMotion(model,t);physics.evaluate(model,1/15);model.update();checkTopology();
   if(n>=124){
     const name='idle_loop_'+String(n);
     const values=actual(['ParamBreath','ParamClothSway','ParamBodyAngleZ','ParamEyeLOpen','ParamEyeROpen']);
     seam.push({name,time:t,values,meshes:geom(['Native_topwear','Native_footwear_LEFT','Native_footwear_RIGHT'])});
     await shot(name,[640,486],2.05);
   }
 }
 for(const [index,entry] of metadata.FileReferences.Motions.Gestures.entries()){
   const pose=index+1,data=JSON.parse(new TextDecoder().decode(bytes(entry.File))),queue=loadMotion(entry.File);
   const samples=[], len=Math.round(data.Meta.Duration*30);
   for(let n=0;n<=len;n++){
     const t=n/30,phase=2*Math.PI*n/len;
     set({ParamAngleX:8*Math.sin(phase),ParamBodyAngleZ:1.2*Math.sin(phase),ParamBreath:.5-.5*Math.cos(phase)});
     queue.doUpdateMotion(model,t);model.update();checkTopology();
     const name='pose_'+pose+'_'+String(n).padStart(3,'0');
     samples.push({name,time:t,values:actual(['ParamArmPose','ParamArmL','ParamArmR']),opacities:opacity(arms),
                   arm_geometry:geom(arms.filter(id=>d.opacities[di[id]]>.5))});
     await shot(name,[640,330],3.55);
   }
   gestures.push({pose,samples});
 }
 for(const [name,values] of Object.entries(spec.combinations)){
   set(values);model.update();checkTopology();
   combos.push({name,values,opacities:opacity([...eyeIds,...arms,...lipIds]),meshes:geom(monitored)});
   await shot('combo_'+name,[640,348],3.55);
 }
 for(let n=0;n<=60;n++){
   const t=n/30, opening=.5-.5*Math.cos(t*Math.PI), eye=Math.min(1,Math.max(0,(Math.abs(t-.77)-.04)/.13));
   const inputs={ParamMouthOpenY:opening,ParamEyeLOpen:eye,ParamEyeROpen:eye,ParamAngleX:17*Math.sin(t*Math.PI),
                 ParamEyeSpiral:n>=28&&n<=41?1:0,ParamPupilSmall:n>41?1:0};
   set(inputs);model.update();checkTopology();
   const name='face_motion_'+String(n).padStart(3,'0');
   transitions.push({name,time:t,values:inputs,opacities:opacity([...eyeIds,...lipIds])});
   await shot(name,[640,190],9);
 }
 window.result={status:'rendered_actual_official_Core_and_Framework',kind:'native_idle_gestures',
                model_sha256:materials.model_sha256,states:sweeps.length*2+expressions.length+idle.length+gestures.reduce((n,g)=>n+g.samples.length,0)+combos.length,
                slider_count:sweeps.length,flipped_triangles:flipped,nonfinite,
                rows:{sweeps,expressions,idle,gestures,combos,transitions,seam},textures};
 window.result.states+=transitions.length+seam.length;
 await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});
}
main().catch(async e=>{window.result={status:'failed',error:String(e),stack:e.stack};
 await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});});
</script>
"""


COMBINATIONS = {
    'neutral': {},
    'left_wave': {'ParamAngleX':-30,'ParamAngleY':15,'ParamAngleZ':-30,'ParamArmPose':2,'ParamArmR':.7,
                  'ParamBodyAngleX':10,'ParamBodyAngleZ':-8,'ParamBreath':1,'ParamClothSway':.6,
                  'ParamMouthOpenY':.4,'ParamEyeLOpen':.3,'ParamEyeROpen':.3},
    'right_palms': {'ParamAngleX':30,'ParamAngleY':30,'ParamAngleZ':30,'ParamArmPose':3,'ParamArmL':.7,'ParamArmR':-.6,
                    'ParamBodyAngleY':-10,'ParamBodyAngleZ':8,'ParamBreath':1,'ParamClothSway':-.45,
                    'ParamMouthOpenY':.55,'ParamEyeSpiral':1},
    'look_and_wink': {'ParamAngleX':-30,'ParamAngleY':-30,'ParamArmPose':1,'ParamArmR':-.6,'ParamBreath':.65,
                      'ParamEyeLOpen':0,'ParamPupilSmall':1,'ParamEyeBallX':1,'ParamEyeBallY':-1,'ParamMouthForm':.8},
    'combined_closed': {'ParamAngleX':30,'ParamAngleY':-30,'ParamAngleZ':-30,'ParamArmPose':3,
                        'ParamEyeLOpen':0,'ParamEyeROpen':0,'ParamEyeSpiral':1,'ParamBreath':.8,'ParamMouthOpenY':0},
}


def sheet(frames, keys, output, columns=3):
    tile = 330
    board = Image.new('RGB',(columns*tile,((len(keys)+columns-1)//columns)*(tile+27)),'#e8eaf0')
    draw = ImageDraw.Draw(board)
    font = ImageFont.truetype('arial.ttf',17)
    for i,key in enumerate(keys):
        x,y = (i%columns)*tile,(i//columns)*(tile+27)
        with Image.open(frames/(key+'.png')) as image:
            pic = image.convert('RGBA').resize((tile,tile),Image.Resampling.LANCZOS)
        board.paste(pic,(x,y),pic)
        draw.text((x+7,y+tile+4),key.replace('_',' '),fill='#252936',font=font)
    board.save(output)


def validate_poses(data, cap):
    rows = data['rows']
    ids = {row['id'] for row in cap['parameters']}
    if ids != {row['id'] for row in rows['sweeps']}:
        raise ValueError('The runtime did not sweep every model parameter')
    absent = [row['id'] for row in rows['sweeps'] if row['geometry_px']<=.01 and row['opacity']<=.01]
    if absent:
        raise ValueError('Controls have no visible geometry or opacity response: '+str(absent))
    for gesture in rows['gestures']:
        for frame in gesture['samples']:
            if abs(frame['values']['ParamArmPose']-gesture['pose'])>1e-5:
                raise ValueError('Playback failed to keep the intended discrete pose')
            if sum(v>.99 for v in frame['opacities'].values())!=2 or sum(v>1e-5 for v in frame['opacities'].values())!=2:
                raise ValueError('Duplicate or missing arm during gesture playback')
    discrete = {row['id']:row['samples'] for row in rows['sweeps'] if row['id'] in ('ParamArmPose','ParamEyeSpiral')}
    for row in discrete['ParamArmPose']:
        expected = ('Native_handwear_', 'Pose_sway_hand_', 'Pose_wave_', 'Pose_palms_up_')[int(row['input']+.5)]
        visible = {name for name,alpha in row['evidence'].items() if alpha>1e-6}
        if visible != {expected+side for side in ('LEFT','RIGHT')}:
            raise ValueError('Arm preset exposed an unexpected arm at '+str(row['input']))
    for row in discrete['ParamEyeSpiral']:
        expected = 'Generic_spiral_' if row['input']>=.5 else 'Native_iris_'
        visible = {name for name,alpha in row['evidence'].items() if alpha>1e-6 and 'eye_white' not in name}
        if visible != {expected+side for side in ('LEFT','RIGHT')}:
            raise ValueError('Eye switch exposed an unexpected eye mode at '+str(row['input']))
    for row in rows['transitions']:
        white = [value for ident,value in row['opacities'].items() if ident.startswith(('Native_iris','Native_eye_white','Generic_spiral'))]
        if row['values']['ParamEyeLOpen']==0 and any(value>1e-6 for value in white):
            raise ValueError('An eye component leaked at exact closure during playback')
        if row['values']['ParamMouthOpenY']>=.12 and row['opacities']['Native_mouth']>1e-6:
            raise ValueError('Closed mouth art leaked through during playback')
    if data['nonfinite'] or data['flipped_triangles']:
        raise ValueError('Runtime geometry is invalid in a sampled state')


def main(folder, out, port, editor_spec=None):
    freeze = verify_frozen_docs()
    receipt = read(folder/'motion_receipt.json')
    model = Path(receipt['model']['path']).resolve()
    if receipt['frozen_snapshot']!=freeze or sha(model)!=receipt['model']['sha256']:
        raise ValueError('Expected an unchanged saved motion candidate')
    sdk = folder/'sdk'
    metadata = next(sdk.glob('*.model3.json'))
    if sha(metadata)!=receipt['metadata_sha256']:
        raise ValueError('Packaged model metadata changed')
    if any(sha(sdk/name)!=expected for name,expected in receipt.get('sdk_files_sha256',{}).items()):
        raise ValueError('Packaged SDK asset changed')
    cap = read(folder/'capabilities.json')
    if cap['model_sha256']!=sha(model):
        raise ValueError('Control inventory belongs to another model')
    spec = read(metadata)['FileReferences']
    relative = [r['File'] for r in spec['Expressions']] + [r['File'] for group in spec['Motions'].values() for r in group] + [spec['Physics']]
    files = {}
    for name in relative:
        path = (sdk/name).resolve()
        if not path.is_relative_to(sdk):
            raise ValueError('Unexpected path outside the exported SDK')
        files[name] = base64.b64encode(path.read_bytes()).decode('ascii')
    out.mkdir()
    materials = out/'materials.json'
    doc = ModelDocument(model)
    drawables = [{'artmesh_id':doc.source_id(s)} for s in doc.sources if s.tag=='CArtMeshSource']
    record(materials,{'model_sha256':sha(model),'layers':drawables})
    html = HTML.split(' const axis=v=>')[0]+SCRIPT.replace('REPLACE_SPEC',json.dumps({'files':files,'combinations':COMBINATIONS}))
    frames = out/'frames'
    threading.Thread(target=serve,args=(sdk,materials,frames,port),kwargs={'html':html,'texture_notice':'Native Cubism SDK atlas.'},daemon=True).start()
    url = f'http://127.0.0.1:{port}/'
    for _ in range(75):
        try:
            with urllib.request.urlopen(url,timeout=1):
                break
        except OSError:
            time.sleep(.2)
    else:
        raise RuntimeError('Cubism preview did not start')
    with (out/'browser.log').open('x',encoding='utf-8') as log:
        subprocess.run([sys.executable,'-B',str(ROOT/'tools/run_web_preview_check.py'),'--url',url,
                        '--output',str(out/'browser'),'--debug-port',str(port+1),'--compact-result',
                        '--expected-kind','native_idle_gestures','--timeout-seconds','350'],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    raw = frames/'runtime_result.json'
    data = read(raw)
    if data['model_sha256']!=sha(model):
        raise ValueError('Unexpected Cubism playback model')
    if editor_spec:
        if not editor_spec.is_relative_to(model.parent.parent/'config'):
            raise ValueError('Expected final Editor capture states in the same project')
        editor = read(editor_spec)
        capture_editor(model, editor['drawables'], editor['states'], out/'editor_geometry.json', editor.get('framebuffers', ()))
    idle = data['rows']['idle']
    sheet(frames,[r['name']+'_cloth' for r in idle[::14]],out/'breath_sheet.png')
    names = ['expression_NeutralArms','expression_LowHandSway','expression_WaveHand','expression_PalmsUp']
    for gesture in data['rows']['gestures']:
        n = len(gesture['samples'])
        names.extend(gesture['samples'][int((n-1)*fraction)]['name'] for fraction in (.3,.53,.73))
    sheet(frames,names,out/'pose_sheet.png',4)
    sheet(frames,['combo_'+n for n in COMBINATIONS],out/'combined_sheet.png')
    for prefix,fps,n in [('idle',15,len(idle)),('face_motion',30,len(data['rows']['transitions'])),
                         *[(f"pose_{g['pose']}",30,len(g['samples'])) for g in data['rows']['gestures']]]:
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-framerate',str(fps),'-i',
                        str(frames/(prefix+'_%03d.png')),'-frames:v',str(n),'-c:v','libx264','-pix_fmt','yuv420p',
                        str(out/(prefix+'.mp4'))],check=True)
    validate_poses(data,cap)
    for key in ('ParamBreath','ParamClothSway','ParamBodyAngleZ'):
        if np.ptp([row['values'][key] for row in idle])<=.05:
            raise ValueError('Idle motion failed to drive '+key)
        seam = data['rows']['seam']
        sample = [row['values'][key] for row in seam]
        if np.max(np.abs(np.diff(sample)))>.18 or abs(sample[-1]-sample[len(sample)//2])<.001:
            raise ValueError('Idle driver did not wrap continuously for '+key)
    eye = next(r for r in data['rows']['combos'] if r['name']=='combined_closed')['opacities']
    if any(eye[k]>1e-6 for k in eye if k.startswith(('Native_iris','Native_eye_white','Generic_spiral'))):
        raise ValueError('An eye mode leaked in a closed eye')
    if verify_frozen_docs()!=freeze or sha(model)!=data['model_sha256']:
        raise ValueError('Frozen requirements or source changed while auditing')
    report = {
        'stage':'idle_gestures_sliders','status':'awaiting_visual_review','model':receipt['model'],'frozen_snapshot':freeze,
        'runtime_receipt_sha256':sha(raw),'slider_count':data['slider_count'],'idle_frames':len(idle),
        'gesture_frames':{str(r['pose']):len(r['samples']) for r in data['rows']['gestures']},
        'eye_and_mouth_playback_frames':len(data['rows']['transitions']),
        'loop_boundary_frames':len(data['rows']['seam']),
        'slider_state_count':sum(len(row['samples']) for row in data['rows']['sweeps']),
        'motion_and_expression_sha256':{name:sha(sdk/name) for name in files},
    }
    if editor_spec:
        report['editor_geometry_sha256'] = sha(out/'editor_geometry.json')
    record(out/'runtime_audit.json',report)
    print(out/'runtime_audit.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--port',type=int,required=True)
    parser.add_argument('--editor-spec',type=Path)
    args=parser.parse_args()
    main(args.folder.resolve(),args.out.resolve(),args.port,args.editor_spec.resolve() if args.editor_spec else None)
