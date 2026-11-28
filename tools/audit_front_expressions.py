"""Check delivered expression assets in the Editor and the official runtime."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from audit_fresh_native_expressions import main as render_showcase
from audit_native_face_phase import capture_editor
from front_native_rig_stage import plan
from frozen_docs import verify_frozen_docs
from psd_workflow import read, sha


def detail_page(output, name, controls, box, columns, width):
    x0,y0,x1,y1=box
    height=round(width*(y1-y0)/(x1-x0))
    page=Image.new('RGB',(width*columns,(height+32)*((len(controls)+columns-1)//columns)),'#e8edf2')
    draw=ImageDraw.Draw(page);font=ImageFont.truetype('msyh.ttc',17)
    for i,(label,source) in enumerate(controls):
        img=Image.open(output/(source+'.png')).convert('RGBA').crop(box).resize((width,height),Image.Resampling.LANCZOS)
        x=i%columns*width;y=i//columns*(height+32)
        page.paste(img,(x,y),img);draw.text((x+6,y+height+2),label,font=font,fill='#162b3a')
    page.save(output/name)


def run(spec):
    cfg=read(spec)
    frozen=verify_frozen_docs()
    dest=Path(cfg['output']);b=read(dest/'binding.json');final=Path(b['model'])
    if frozen!=cfg['frozen_snapshot'] or sha(final)!=b['model_sha256']:
        raise ValueError('Stale expression candidate')
    ids=[a['artmesh_id'] for a in read(dest/'materials_motion.json')['layers']]
    ed=dest/'editor_expressions';ed.mkdir(exist_ok=True)
    states={'neutral':{},'before':{'ParamMouthOpenY':.024},'first_mix':{'ParamMouthOpenY':.05},
        'lip_overlap':{'ParamMouthOpenY':.08},'speech':{'ParamMouthOpenY':1,'ParamMouthForm':-.65,'ParamAngleX':-20},
        'smile_open':{'ParamMouthOpenY':.5,'ParamMouthForm':1,'ParamCheek':1},
        'spiral_half':{'ParamEyeSpiral':1,'ParamEyeLOpen':1/3,'ParamEyeROpen':1/3},
        'spiral_shut':{'ParamEyeSpiral':1,'ParamEyeLOpen':0,'ParamEyeROpen':0}}
    if not (ed/'editor.json').exists():
        capture_editor(final,ids,states,ed/'editor.json',('neutral','speech','spiral_half'))
    ref=Path(b['expression_measurement']['model']).parent/'expression_reference/frames/runtime_result.json'
    out=dest/'expression_audit'
    if not (out/'summary.json').is_file():
        render_showcase(dest,48122,angle_reference=ref)
    s=read(out/'summary.json')
    mouth=[('原画闭口',0),('0.024',240),('0.035',350),('0.049',490),('0.050',500),('0.065',650),
           ('0.08',800),('0.12',1200),('0.18',1800),('小口 0.2',2000),('中口 0.5',5000),('大口 1',10000)]
    detail_page(out,'mouth_handoff_close.png',[(lab,'mouth_1_'+str(k)) for lab,k in mouth],(422,553,603,647),4,262)
    detail_page(out,'spiral_close.png',[(label,'spiral_'+key+'_30') for label,key in [
        ('普通全睁','0_100'),('圈圈全睁','1_100'),('普通三分之一','0_33'),('圈圈三分之一','1_33'),
        ('普通闭眼','0_0'),('圈圈闭眼','1_0')]],(243,346,770,511),2,450)
    plan(out/'audit.json',{'frozen_snapshot':frozen,'model':str(final),'model_sha256':sha(final),'editor':str(ed/'editor.json'),
         'actual_core':str(out/'runtime_result.json'),'closed_mouth_coverage':s['closed_mouth_coverage'],'pupil':s['pupil'],
         'flipped_triangles':s['flipped_triangles'],'frames':[{'file':str(out/f),'sha256':sha(out/f)} for f in
            ('mouth_handoff_close.png','spiral_close.png','combined_contact.png','pupil_contact.png','cheek_contact.png','fresh_expressions.mp4')]})
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('spec',type=Path)
    run(p.parse_args().spec.resolve())
