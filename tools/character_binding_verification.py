"""Compare an independently regenerated character against frozen runtime captures."""
import itertools
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from audit_fresh_native_expressions import main as render_expressions
from audit_front_expressions import detail_page
from audit_native_face_phase import capture_editor
from freeze_character_release import verify as verify_release
from frozen_docs import verify_frozen_docs
from psd_workflow import ROOT, read, sha, write
from run_character_binding import artifact, visual_gate


def verified(item):
    path = ROOT/item['path']
    if sha(path)!=item['sha256']:
        raise ValueError('Frozen comparison evidence changed: '+str(path))
    return path


def pixels(path):
    with Image.open(path) as im:
        a = im.convert('RGBA')
        bg = Image.new('RGBA',a.size,'#e7eaf0')
        fg = np.asarray(a.getchannel('A'))>10
        bg.alpha_composite(a)
        return np.asarray(bg.convert('RGB')).astype(np.int16),fg


def comparison_sheet(before, after, out):
    labels = [('preserve_0_30','向左转'),('preserve_60_30','向右转'),('spiral_1_33_30','圈圈眼半遮'),
              ('spiral_1_0_30','圈圈眼闭眼'),('mouth_1_5000','中开口'),('combined_2_1','组合动作')]
    w=207
    page = Image.new('RGB',(len(labels)*w,2*(w+35)),'#ebeff3')
    ink=ImageDraw.Draw(page)
    font=ImageFont.truetype('msyh.ttc',17)
    for col,(name,caption) in enumerate(labels):
        for row,path in enumerate([before[name],after/(name+'.png')]):
            px,_=pixels(path)
            face=Image.fromarray(px.astype(np.uint8)).resize((w,w),Image.Resampling.LANCZOS)
            x=col*w; y=row*(w+35)
            page.paste(face,(x,y+31))
            ink.text((x+7,y+4),('冻结 · ' if row==0 else '重建 · ')+caption,font=font,fill='#183245')
    page.save(out)


def compare(job, final, audit):
    baseline = read(job.rig/'config/front_baseline_comparison_v1.json')
    release = verify_release(verified(baseline['release']).parent)
    original = read(verified(baseline['runtime']))
    new = read(audit/'runtime_result.json')
    digest = sha(final)
    if (baseline['frozen_snapshot']!=job.docs or digest==baseline['model_sha256']
            or release['files'][release['editable']]['sha256']!=original['model_sha256'] or new['model_sha256']!=digest):
        raise ValueError('Expected a separately rebuilt model and a verified release')
    ref = {r['name']:r for r in original['geometry']}
    frames={k:verified(v) for k,v in baseline['raw_frames'].items()}
    present={r['name'] for r in new['geometry']}
    if ref.keys()!=frames.keys() or not ref.keys()<=present or len(present)!=len(new['geometry']):
        raise ValueError('Missing or duplicated comparison states')
    rows={}
    for pose in new['geometry']:
        key=pose['name']
        if key not in ref:
            continue
        old=ref[key]
        if pose['values']!=old['values'] or pose['opacities'].keys()!=old['opacities'].keys():
            raise ValueError('Different inputs or drawables at '+key)
        a,ma=pixels(frames[key]); b,mb=pixels(audit/(key+'.png'))
        visible=ma|mb
        diff=abs(a-b).max(axis=2)[visible]
        geometry=[np.max(abs(np.asarray(value)-old['meshes'][mid]))*1280 for mid,value in pose['meshes'].items()]
        rows[key]={'max_vertex_coord_px':max(geometry,default=0),
              'max_opacity_diff':max(abs(v-old['opacities'][k]) for k,v in pose['opacities'].items()),
              'p99_channel_diff_255':float(np.percentile(diff,99)), 'fraction_over_12':float((diff>12).mean()),
              'identical_visible_pixels':bool(not diff.any())}
    old_geometry=read(verified(baseline['full_body_editor_geometry']))['states']
    body=read(job.config/'hair_body_review/editor_geometry.json')['states']
    full_body={}
    for key,pose in body.items():
        reference={r['id']:np.asarray(r['positions']).reshape(-1,2) for r in old_geometry[key]['geometry']}
        full_body[key]=max(float(np.linalg.norm(np.asarray(r['positions']).reshape(-1,2)-reference[r['id']],axis=1).max())
                           for r in pose['geometry'])
    maximum={k:max(row[k] for row in rows.values()) for k in ['max_vertex_coord_px','max_opacity_diff','p99_channel_diff_255','fraction_over_12']}
    summary={'frozen_model_sha256':baseline['model_sha256'],'rebuild_sha256':digest,'states':len(rows),
             'additional_current_diagnostics':sorted(present-ref.keys()),
             'pixel_identical_states':sum(r['identical_visible_pixels'] for r in rows.values()),
             'maxima':maximum,'body_editor_states':len(body),'body_all_vertices_max_canvas_px':max(full_body.values()),
             'per_state':rows,'full_body_per_state':full_body}
    comparison_sheet(frames,audit,audit/'freeze_vs_rebuild.png')
    write(audit/'comparison.json',summary)
    if (maximum['max_vertex_coord_px']>.20 or maximum['max_opacity_diff']>.002 or
        maximum['p99_channel_diff_255']>6 or maximum['fraction_over_12']>.002 or max(full_body.values())>.25):
        raise ValueError('Frozen comparison exceeded tolerance; inspect '+str(audit/'comparison.json'))
    return summary


def finish_expressions(job,final,spec):
    folder=final.parent
    materials=read(folder/'materials_motion.json')
    ids=[r['artmesh_id'] for r in materials['layers']]
    ed=folder/'editor_expressions'
    ed.mkdir(exist_ok=True)
    if not (ed/'editor.json').is_file():
        capture_editor(final,ids,{'neutral':{},'speaking':{'ParamMouthOpenY':.8,'ParamAngleX':-30},
               'half_spiral':{'ParamEyeSpiral':1,'ParamEyeLOpen':1/3,'ParamEyeROpen':1/3},
               'shut_spiral':{'ParamEyeSpiral':1,'ParamEyeLOpen':0,'ParamEyeROpen':0}},
               ed/'editor.json',('neutral','speaking','shut_spiral'))
    source=Path(read(spec)['source'])
    audit=folder/'expression_audit'
    if not (audit/'summary.json').is_file():
        render_expressions(folder,48270,angle_reference=source.parent/'expression_reference/frames/runtime_result.json')
    summary=read(audit/'summary.json')
    if (read(ed/'editor.json')['model_sha256']!=sha(final) or summary['model_sha256']!=sha(final)
            or summary['nonfinite'] or summary['flipped_triangles'] or len(summary['working_controls'])!=29
            or not read(audit/'closed_mouth_coverage.json')['all_sampled_points_covered']):
        raise ValueError('Facial runtime checks failed')
    detail_page(audit,'mouth_handoff_close.png',[(lab,'mouth_1_'+str(v)) for lab,v in [
                ('闭口',0),('接管前 0.049',490),('接管前 0.0495',495),('接管 0.05',500),('微开 0.065',650),
                ('微开 0.08',800),('小口 0.2',2000),('中口 0.5',5000),('大口 1',10000)]],(422,553,603,647),3,262)
    detail_page(audit,'spiral_close.png',[(lab,'spiral_'+n+'_30') for lab,n in [
                ('普通全开','0_100'),('圈圈全开','1_100'),('普通三分之一','0_33'),('圈圈三分之一','1_33'),
                ('普通闭眼','0_0'),('圈圈闭眼','1_0')]],(243,346,770,511),2,450)
    result=compare(job,final,audit)
    names=['freeze_vs_rebuild.png','mouth_handoff_close.png','spiral_close.png','combined_contact.png']
    write(audit/'audit.json',{'model':str(final),'model_sha256':sha(final),'frozen_snapshot':verify_frozen_docs(),
          'editor':artifact(ed/'editor.json'),'core':artifact(audit/'runtime_result.json'),
          'comparison':artifact(audit/'comparison.json'),'frames':[artifact(audit/n) for n in names]})
    review=visual_gate('frozen_reproduction',final,audit,names)
    job.record('Frozen character verified in official Core and Editor',final)
    from character_binding_secondary import complete_binding
    return complete_binding(job,final,review,result)
