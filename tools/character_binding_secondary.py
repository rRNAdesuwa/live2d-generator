"""Add small supported limb and garment controls to the independent rebuild."""
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from bind_fresh_native_head_body import affine, points, transform, zero
from cubism_doc_api import ModelDocument
from cubism_verify_source_layers import image_mapping
from front_native_rig_stage import parents, plan
from psd_workflow import ROOT, read, sha, write
from redo_front_back_hair import saved_hierarchy
from run_character_binding import artifact


def smooth(t):
    t=np.clip(t,0,1)
    return t*t*(3-2*t)


def key_axis(doc, ident, parameter, base, displacements):
    values=[-1,0,1]
    forms=[{'parameters':{parameter:v},'template_parameters':{},'positions':(base+delta).tolist()}
           for v,delta in zip(values,displacements)]
    doc.apply({'op':'set_keyform_grid','target':ident,'space':'parent_local','keys':{parameter:values},'forms':forms})


def bind_secondary(source, folder, materials, settings):
    original=ModelDocument(source)
    graph=parents(original)
    skirts=['Native_skirt_back','Native_skirt_front']
    parent=graph[skirts[0]]
    if graph[skirts[1]]!=parent:
        raise ValueError('Skirt planes must have a common lower body')
    doc=ModelDocument(source)
    labels={'ParamArmL':'Left sleeve and arm','ParamArmR':'Right sleeve and arm','ParamLegL':'Left knee',
            'ParamLegR':'Right knee','ParamClothSway':'Skirt sway'}
    for pid,label in labels.items():
        doc.apply({'op':'create_parameter','parameter':pid,'name':label,'description':label,'minValue':-1,
                   'defaultValue':0,'maxValue':1,'template':'ParamBodyAngleZ'})
    rows={r['artmesh_id']:r for r in materials['layers']}
    torso=np.asarray(Image.open(rows['Native_topwear']['image']).convert('RGBA'))[:,:,3]
    measurements={}
    for side,short in [('LEFT','L'),('RIGHT','R')]:
        arm='Native_handwear_'+side
        mask=np.asarray(Image.open(rows[arm]['image']).convert('RGBA'))[:,:,3]
        yy,xx=np.where((mask>=160)&(torso>=160))
        if len(yy)<30:
            raise ValueError('Insufficient overlap at '+arm)
        shoulder=yy<yy.min()+22
        pivot=np.array([np.median(xx[shoulder])+.5,np.median(yy[shoulder])+.5])
        for mesh,pid in [(arm,'ParamArm'+short),('Native_legwear_'+side,'ParamLeg'+short)]:
            obj=doc.source(mesh)
            if len(doc.forms(obj))!=1:
                raise ValueError('Expected a single rest shape on '+mesh)
            rest=points(doc,zero(doc,obj))
            world=points(doc,obj)
            chart,_=affine(rest,world,.12)
            zero_shift=np.zeros_like(rest)
            deltas=[]
            for sign in (-1,0,1):
                if mesh==arm:
                    angle=math.radians(sign*settings['arm_deg_each'])
                    rot=np.array([[math.cos(angle),math.sin(angle)],[-math.sin(angle),math.cos(angle)]])
                    delta=((world-pivot)@rot+pivot-world)*smooth((world[:,1]-352)/90)[:,None]
                else:
                    t=np.clip((world[:,1]-625)/(1014-625),0,1)
                    delta=np.c_[sign*settings['leg_knee_side_shift_px']*np.sin(np.pi*t)**2,np.zeros(len(t))]
                deltas.append(delta@np.linalg.inv(chart[:2]) if sign else zero_shift)
            key_axis(doc,mesh,pid,rest,deltas)
            measurements[mesh]={'parameter':pid,'registered_shoulder':pivot.tolist() if mesh==arm else None,
                    'max_added_canvas_displacement_px':float(np.linalg.norm(deltas[2]@chart[:2],axis=1).max())}
    # Evaluate the same cloth field on each mesh in their existing common lower-body
    # frame. Adding a nested warp changes Cubism's interpolation of the old roll.
    for ident in skirts:
        control=doc.source(ident)
        rest=points(doc,zero(doc,control))
        world=points(doc,control)
        to_canvas,_=affine(rest,world,.12)
        weight=smooth((world[:,1]-520)/296)
        dx=settings['skirt_end_travel_px']*weight
        dy=-.34*weight*np.clip((world[:,0]-640)/150,-1,1)
        delta=np.c_[dx,dy]@np.linalg.inv(to_canvas[:2])
        key_axis(doc,ident,'ParamClothSway',rest,[-delta,np.zeros_like(rest),delta])
    raw=folder/'SecondaryAuthored.cmo3'
    doc.write_new(raw)
    final=folder/'WitchComplete.cmo3'
    saved_hierarchy(raw,plan(folder/'save.json',{'operations':[]}),final)
    final_doc=ModelDocument(final)
    a,b=image_mapping(original),image_mapping(final_doc)
    if a.keys()!=b.keys() or any(a[k]['placement']!=b[k]['placement'] or a[k]['image'].size!=b[k]['image'].size
                                 or a[k]['image'].tobytes()!=b[k]['image'].tobytes() for k in a):
        raise ValueError('Original pixel resources or placements changed')
    final_graph=parents(final_doc)
    if final_graph!=graph:
        raise ValueError('Unexpected change to the frozen hierarchy')
    plan(folder/'secondary_binding.json',{'source':artifact(source),'model':artifact(final),'parameters':labels,
          'measurements':measurements,'skirt_shared_parent':parent,'cloth_targets':skirts,'skirt_waist_locked_to_y':520,
          'leg_locked_above_and_below':[625,1014],'arm_seam_locked_through_y':352,'artwork_preserved':len(a)})
    return final


def idle_motion(settings):
    duration=settings['idle_period_s']
    count=96
    times=np.linspace(0,duration,count+1)
    phase=times*2*math.pi/duration
    curves=[]
    for pid,values in {'ParamBreath':.5-.5*np.cos(phase),'ParamClothSway':-.66*np.cos(phase-2*math.pi*settings['cloth_delay_s']/duration),
                       'ParamBodyAngleZ':.82*np.sin(phase)}.items():
        segments=[0,round(float(values[0]),7)]
        for t,v in zip(times[1:],values[1:]):
            segments.extend([0,round(float(t),7),round(float(v),7)])
        curves.append({'Target':'Parameter','Id':pid,'Segments':segments})
    return {'Version':3,'Meta':{'Duration':duration,'Fps':30,'Loop':True,'AreBeziersRestricted':True,'FadeInTime':0,
                'FadeOutTime':0,'CurveCount':len(curves),'TotalSegmentCount':len(curves)*count,
                'TotalPointCount':len(curves)*(count+1),'UserDataCount':0,'TotalUserDataSize':0},'Curves':curves}


def export_complete(source, final, settings):
    out=final.parent
    sdk=out/'sdk'
    subprocess.run([sys.executable,'-B',str(ROOT/'tools/cubism_native_export.py'),str(final),'--output-dir',str(sdk),
                    '--pixels-per-unit','1280','--heap-gb','8'],check=True)
    original=read(next((source.parent/'sdk').glob('*.model3.json')))
    model3=next(sdk.glob('*.model3.json'))
    native=read(model3)
    write(out/'native_model3_before_motion.json',native)
    native['Groups']=original['Groups']
    native['FileReferences']['Expressions']=original['FileReferences']['Expressions']
    for x in native['FileReferences']['Expressions']:
        name=x['File']
        (sdk/name).parent.mkdir(exist_ok=True)
        shutil.copyfile(source.parent/'sdk'/name,sdk/name)
    idle='motions/Idle.motion3.json'
    write(sdk/idle,idle_motion(settings))
    native['FileReferences']['Motions']={'Idle':[{'File':idle,'FadeInTime':0,'FadeOutTime':0}]}
    write(model3,native)
    return model3


def complete_binding(job,source,previous,comparison):
    folder=job.rig/('native_complete_'+job.run_id)
    folder.mkdir()
    materials=read(source.parent/'materials_motion.json')
    settings=job.profile['secondary_motion']
    final=bind_secondary(source,folder,materials,settings)
    model3=export_complete(source,final,settings)
    materials.update(model=str(final),model_sha256=sha(final))
    write(folder/'materials_motion.json',materials)
    job.record('Supported limb controls, layered skirt and idle motion',final)
    from audit_character_complete import check_and_publish
    return check_and_publish(job,source,final,model3,previous,comparison)
