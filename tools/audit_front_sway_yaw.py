"""Replay lateral head turns with the shipped physics active and measure rear hair."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from audit_fresh_hair_motion import render
from audit_native_face_phase import capture_editor
from audit_rear_hair_direction import GARMENT, REAR, register, world
from front_native_rig_stage import sheet
from frozen_docs import verify_frozen_docs
from psd_workflow import read, sha, write


PLAY=r"""
 const points=PROBES, bodyIndices=CHEST;
 const rawPhysics=await(await fetch('/sdk/'+metadata.FileReferences.Physics)).arrayBuffer();
 const phy=req('physics/cubismphysics').CubismPhysics.create(rawPhysics,rawPhysics.byteLength);
 values({});phy.stabilization(model);
 const restRear=world('Native_hair_back'),restShoulder=world('Native_topwear');
 const focus=matrix.getArray();focus[0]=focus[5]=3.55;focus[12]=0;focus[13]=-3.55*(.5-358/1280);renderer.setMvpMatrix(matrix);
 const keys=[[0,0],[.4,0],[1.45,-30],[2.35,-30],[4.45,30],[5.35,30],[6.4,0],[9.0,0]];
 function input(t){for(let k=1;k<keys.length;k++){const [a,u]=keys[k-1],[b,v]=keys[k];if(t<=b){return u+(v-u)*(.5-.5*Math.cos(Math.PI*(t-a)/(b-a)));}}return 0;}
 function quantile(v){v.sort((a,b)=>a-b);let n=v.length;return (v[Math.floor((n-1)/2)]+v[Math.floor(n/2)])/2;}
 const names=['ParamHairFront','ParamHairSide','ParamHairBack'];
 for(let frame=0;frame<540;frame++){
  const time=frame/60,x=input(time);values({ParamAngleX:x});
  phy.evaluate(model,1/60);model.update();
  const arm=world('Native_topwear'),rear=world('Native_hair_back');
  const torso=bodyIndices.reduce((s,i)=>s+arm[2*i]-restShoulder[2*i],0)/bodyIndices.length;
  const travel={};
  for(const [band,samples] of Object.entries(points)) travel[band]=quantile(samples.map(([tri,w])=>
    tri.reduce((s,i,j)=>s+w[j]*(rear[2*i]-restRear[2*i]),0)-torso));
  rows.push({frame,time,x,travel,physics:Object.fromEntries(names.map(id=>[id,p.values[p.ids.indexOf(id)]]))});
  if(frame%6===0||frame===63){draw();const encoded=canvas.toDataURL('image/png').split(',')[1];
   for(let attempt=0;;attempt++){try{const response=await fetch('/capture/yaw_'+String(frame).padStart(3,'0')+'.png',
    {method:'POST',body:encoded});if(!response.ok)throw Error('Frame write failed');break;}
    catch(err){if(attempt===3)throw err;await new Promise(r=>setTimeout(r,120*(attempt+1)));}}}
 }
 window.result={status:'rendered_actual_official_Core_and_Framework',kind:'rear_sway_yaw',model_sha256:materials.model_sha256,
 states:rows.length,rows,physics_file:metadata.FileReferences.Physics};await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});
}
main().catch(async e=>{window.result={status:'failed',error:String(e),stack:e.stack};await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});});</script>"""


def run(spec):
    cfg=read(spec)
    folder=Path(cfg['out'])
    binding=read(folder/'binding.json')
    if binding['frozen_snapshot']!=verify_frozen_docs() or sha(binding['model'])!=binding['model_sha256']:
        raise ValueError('Stale physics model')
    approved=read(cfg['review'])
    state=read(Path(approved['audit']['path']).parent/'head/frames/runtime_result.json')
    home=next(f for f in state['frames'] if f['name']=='neutral')['meshes']
    materials=read(folder/'materials_motion.json')
    entry=next(r for r in materials['layers'] if r['artmesh_id']==REAR)
    alpha=np.asarray(Image.open(entry['image']).convert('RGBA'))[:,:,3]
    ix=np.asarray(state['meshInfo'][REAR]['indices']).reshape(-1,3)
    loc=register(world(home[REAR]),ix,alpha)
    probes={band:[[a.tolist(),b.tolist()] for a,b in zip(tri[::4],w[::4])] for band,(tri,w,_) in loc.items()}
    chest=world(home[GARMENT])[:,1]
    script=PLAY.replace('PROBES',json.dumps(probes)).replace('CHEST',json.dumps(np.where((chest>328)&(chest<379))[0].tolist()))
    dest=folder/'yaw_physics'
    receipt=dest/'runtime_result.json'
    if receipt.is_file() and read(receipt).get('status')=='failed':
        target=next(folder/f'yaw_physics_incomplete_{n:02d}' for n in range(1,1000)
                    if not (folder/f'yaw_physics_incomplete_{n:02d}').exists())
        if dest.resolve().parent!=folder.resolve() or target.resolve().parent!=folder.resolve():
            raise ValueError('Unexpected capture directory')
        dest.rename(target)
    if not (dest/'runtime_result.json').exists():
        render(folder,dest,script,48090,'rear_sway_yaw',binding)
    data=read(dest/'runtime_result.json')
    if data['model_sha256']!=binding['model_sha256']:
        raise ValueError('Wrong runtime source')
    records=data['rows']
    errors=[{'frame':r['frame'],'x':r['x'],'band':b,'dx':v} for r in records if abs(r['x'])>=3
            for b,v in r['travel'].items() if r['x']*v>=0]
    holds={str(t):min(records,key=lambda r:abs(r['time']-t)) for t in [2.3,5.3,8.95]}
    summary={'frozen_snapshot':binding['frozen_snapshot'],'model':binding['model'],'model_sha256':binding['model_sha256'],
             'actual_framework_frames':len(records),'yaw_reversal_errors_for_abs_x_at_least_3':errors,'end_of_holds':holds,
             'file':data['physics_file'],'runtime_sha256':sha(dest/'runtime_result.json')}
    write(dest/'yaw_summary.json',summary)
    if errors:
        raise ValueError('Physical sway reverses the requested direction at '+str(errors[:2]))
    frames=[('Neutral',0),('Turning left',63),('Left held',138),('Crossing center',204),('Turning right',246),('Right held',318),
            ('Returning',354),('Stopped',390),('Settled',534)]
    sheet([(label,dest/f'yaw_{n:03d}.png') for label,n in frames],dest/'yaw_with_physics.png',size=305)
    editor=dest/'editor.json'
    if not editor.exists():
        capture_editor(Path(binding['model']),[r['artmesh_id'] for r in materials['layers']],
            {'neutral':{},'turn_left':{'ParamAngleX':-30},'turn_right':{'ParamAngleX':30},
             'sway_front':{'ParamHairFront':1},'sway_back':{'ParamHairBack':-1},
             'combined':{'ParamAngleX':-30,'ParamAngleY':30,'ParamAngleZ':10,'ParamHairBack':1,
                         'ParamHairSide':-1,'ParamBreath':1}},editor,('neutral','turn_left','combined'))
    print({t:{k:round(v,3) for k,v in r['travel'].items()} for t,r in holds.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    run(parser.parse_args().spec.resolve())
