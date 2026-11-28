"""Capture a saved head-motion candidate and check the visible head attachments."""
import argparse
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from audit_head_neck_attachment import locate, mesh_alpha
from audit_native_face_phase import capture_editor, record, render
from capture_neck_roll_editor import open_model
from cubism_doc_api import ModelDocument
from cubism_native_export import sha
from frozen_docs import verify_frozen_docs
from integrate_native_face_keys import read, verified
from prepare_head_neck_depth_candidate import api


def artifact(path):
    return {'path':str(path), 'sha256':sha(path)}


def grid(low, high, step):
    x, y = np.meshgrid(np.arange(low[0],high[0],step),np.arange(low[1],high[1],step))
    return np.c_[x.ravel(),y.ravel()]


def head_measurements(data, sdk, spec):
    meta = read(sdk/'native_settings.json')
    atlas = []
    for item in data['textures']:
        with Image.open(sdk/item['file']) as image:
            atlas.append(np.array(image.convert('RGBA').getchannel('A')))
    info = {k:(np.array(v['indices']).reshape(-1,3),np.array(v['uvs']).reshape(-1,2),v['texture_index'])
            for k,v in data['meshInfo'].items()}
    center = np.asarray(meta['origin_pixels'])
    scale = np.array([1,-1])*meta['pixels_per_unit']

    def vertices(state, drawable):
        return np.asarray(state['meshes'][drawable]).reshape(-1,2)*scale+center

    def alpha(state, drawable, queries):
        triangles, uv, texture = info[drawable]
        return mesh_alpha(vertices(state,drawable),triangles,uv,atlas[texture],queries,spec['uv_flip_y'])/255

    def triangle_areas(state, drawable):
        triangles = vertices(state,drawable)[info[drawable][0]]
        a,b = triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]
        return a[:,0]*b[:,1]-a[:,1]*b[:,0]

    neutral = next(row for row in data['frames'] if row['name']==spec['neutral'])
    if any(neutral['values'].values()):
        raise ValueError('Expected a neutral frame for the measurements')
    face, neck, collar, mouth = (spec['parts'][k] for k in ('face','neck','collar','mouth'))
    rest = {k:vertices(neutral,k) for k in info}
    area = {k:triangle_areas(neutral,k) for k in info}
    neck_grid = grid(rest[neck].min(0),rest[neck].max(0),.5)
    neck_grid = neck_grid[alpha(neutral,neck,neck_grid)>=.8]
    if not len(neck_grid):
        raise ValueError('Neutral neck texture is empty at the measured coordinates')
    cap = neck_grid[neck_grid[:,1]<=neck_grid[:,1].min()+spec['neck_cap_height_px']]
    under_collar = neck_grid[alpha(neutral,collar,neck_grid)>=.85]
    triangles = info[neck][0]
    cap_ids, cap_weights, cap_hits = locate(rest[neck],triangles,cap)
    collar_ids, collar_weights, collar_hits = locate(rest[neck],triangles,under_collar)
    if not len(cap) or not len(under_collar) or not cap_hits.all() or not collar_hits.all():
        raise ValueError('Neutral neck is missing measurable upper or collar overlap')

    low_x, low_y, high_x, high_y = spec['chin_roi']
    chin_grid = grid((low_x,low_y),(high_x,high_y),.25)
    ys = np.arange(low_y,high_y,.25)
    rows = {}
    for state in data['frames']:
        current = {k:vertices(state,k) for k in info}
        neck_cap = (current[neck][triangles[cap_ids]]*cap_weights[:,:,None]).sum(axis=1)
        collar_points = (current[neck][triangles[collar_ids]]*collar_weights[:,:,None]).sum(axis=1)
        chin = chin_grid[alpha(state,face,chin_grid)>=.55]
        if not len(chin):
            raise ValueError('Face is outside the chin crop at '+state['name'])
        chin_y = chin[:,1].max()
        chin_x = chin[chin[:,1]>=chin_y-.6,0].mean()
        shirt_samples = alpha(state,collar,np.c_[np.full(len(ys),chin_x),ys])>=.55
        if not shirt_samples.any():
            raise ValueError('Collar is outside the chin crop at '+state['name'])
        delta = {k:current[k]-rest[k] for k in info}
        checks = {
            'values':state['values'],
            'neck_cap_total':len(cap), 'neck_cap_uncovered':int((alpha(state,face,neck_cap)<.75).sum()),
            'collar_overlap_total':len(under_collar), 'collar_overlap_lost':int((alpha(state,collar,collar_points)<.75).sum()),
            'chin_collar_gap_px':float(ys[shirt_samples][0]-chin_y),
            'mouth_chin_span_px':float(chin_y-current[mouth][:,1].mean()),
            'mean_displacement_px':{k:v.mean(0).tolist() for k,v in delta.items()},
            'max_displacement_px':{k:float(np.linalg.norm(v,axis=1).max()) for k,v in delta.items()},
            'triangle_flips':sum(int((area[k]*triangle_areas(state,k)<-1e-9).sum()) for k in info),
            'eyes':{},
        }
        for eye in spec['eyes']:
            lash = eye['lash']
            queries = grid(current[lash].min(0),current[lash].max(0),.25)
            ink = queries[alpha(state,lash,queries)>=.55]
            ear = alpha(state,eye['ear'],ink)>=.6
            hair = alpha(state,spec['parts']['fringe'],ink)>=.45
            skin = alpha(state,face,ink)>=.35
            checks['eyes'][lash] = {'visible_lash_outside_face_px2':float((~skin&~hair).sum()/16),
                                    'visible_ear_lash_contact_px2':float((ear&~hair).sum()/16)}
        checks['ear_order_and_opacity'] = {eye['ear']:state['drawables'][eye['ear']] for eye in spec['eyes']}
        checks['face_render_order'] = state['drawables'][face]['order']
        rows[state['name']] = checks
    return rows


def make_sheet(frames, names, states, target, columns):
    size = 296
    stride = size+25
    rows = (len(names)+columns-1)//columns
    board = Image.new('RGB',(size*columns,stride*rows),'#e9ebef')
    draw = ImageDraw.Draw(board)
    font = ImageFont.truetype('arial.ttf',17)
    for index, name in enumerate(names):
        x,y = index%columns*size,index//columns*stride
        with Image.open(frames/(name+'.png')) as original:
            pic = original.convert('RGBA').resize((size,size),Image.Resampling.LANCZOS)
            board.paste(pic,(x,y),pic)
        values = states[name]
        label = ' / '.join(f'{axis} {round(values.get("ParamAngle"+axis,0),1):+g}' for axis in 'XYZ')
        draw.text((x+6,y+size+2),name.replace('_',' ')+'  '+label,fill='#252932',font=font)
    board.save(target)


def main(spec_path, out, port, playback_port=None, playback_geometry=False):
    spec = read(spec_path)
    freeze = verify_frozen_docs()
    receipt = read(verified(spec['binding_receipt']))
    model = verified(receipt['model'])
    if (spec['schema']!='cubism-head-motion-audit/1' or spec['frozen_snapshot']!=freeze
            or receipt['frozen_snapshot']!=freeze or not out.is_relative_to(model.parent.parent/'config')
            or not spec_path.is_relative_to(model.parent.parent/'config')):
        raise ValueError('Expected the saved head candidate and current project capture spec')
    doc = ModelDocument(model)
    ids = [doc.source_id(s) for s in doc.sources if s.tag=='CArtMeshSource']
    states = spec['states']
    parts = list(dict.fromkeys([*spec['parts'].values(),*(k for row in spec['eyes'] for k in row.values()),*spec['additional_geometry']]))
    out.mkdir()
    camera = spec['camera']
    frames = render(model,ids,states,out,port,camera['center'],camera['scale'],camera['pixels_per_unit'],geometry=parts)
    runtime = frames/'runtime_result.json'
    measured = head_measurements(read(runtime),out/'sdk',spec)
    record(out/'geometry.json',{'model':receipt['model'],'runtime':artifact(runtime),'states':measured})
    make_sheet(frames,spec['sheet_states'],states,out/'imagegen_input.png',4)

    playback = out/'playback'
    playback.mkdir()
    fps = spec['playback_fps']
    frames_in_segment = spec['playback_samples_per_segment']
    path = [states[name] for name in spec['playback_route']]
    sequence = {}
    for i,(a,b) in enumerate(zip(path,path[1:])):
        for step in range(frames_in_segment):
            fraction = (1-np.cos(np.pi*step/frames_in_segment))/2
            values = {k:float(a.get(k,0)+(b.get(k,0)-a.get(k,0))*fraction) for k in a.keys()|b.keys()}
            sequence[f'turn_{i*frames_in_segment+step:03d}'] = values
    sequence[f'turn_{len(sequence):03d}'] = path[-1]
    clip_port = playback_port if playback_port is not None else port+2
    clip = render(model,ids,sequence,playback,clip_port,camera['center'],camera['scale'],camera['pixels_per_unit'],
                  sdk=out/'sdk',geometry=parts if playback_geometry else ())
    with Image.open(clip/'turn_000.png') as first, Image.open(clip/(next(reversed(sequence))+'.png')) as last:
        end_delta = int(np.abs(np.asarray(first,dtype=np.int16)-np.asarray(last,dtype=np.int16)).max())
    if end_delta>1:
        raise ValueError('Head playback did not return to the initial image')
    video = out/'head_turn.mp4'
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-framerate',str(fps),'-i',str(clip/'turn_%03d.png'),
                    '-filter_complex',f'color=c=0xe9ebef:s=1024x1024:r={fps}[plate];[plate][0:v]overlay=shortest=1:format=auto',
                    '-c:v','libx264','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],check=True)
    make_sheet(clip,spec['playback_sheet'],sequence,out/'playback_imagegen_input.png',4)

    previous = Path(api({'op':'status'})['current']['file'])
    open_model(model)
    camera_state = api({'op':'extension','action':'review_camera','file':str(model),'center':camera['center'],'height':camera['editor_height']})
    try:
        capture_editor(model,parts,{name:states[name] for name in spec['editor_states']},out/'editor_geometry.json',spec['editor_framebuffers'])
    finally:
        api({'op':'extension','action':'review_camera','file':str(model),'restore':camera_state['previous']})
        open_model(previous)
    if verify_frozen_docs()!=freeze or sha(model)!=receipt['model']['sha256']:
        raise ValueError('Model or frozen requirements changed during audit')
    frame_index = out/'frame_index.json'
    record(frame_index, {
        'poses': {name: {'values': values, 'image': artifact(frames/(name+'.png'))} for name, values in states.items()},
        'playback': {name: {'values': values, 'image': artifact(clip/(name+'.png'))} for name, values in sequence.items()},
    })
    playback_evidence = {'frames':len(sequence),'fps':fps,'neutral_return_max_channel_delta':end_delta,
                         'video':artifact(video),'raw_runtime':artifact(clip/'runtime_result.json'),
                         'imagegen_input':artifact(out/'playback_imagegen_input.png')}
    if playback_geometry:
        clip_geometry = playback/'geometry.json'
        measures = head_measurements(read(clip/'runtime_result.json'),out/'sdk',{**spec,'neutral':'turn_000'})
        record(clip_geometry,{'model':receipt['model'],'runtime':artifact(clip/'runtime_result.json'),'states':measures})
        playback_evidence['geometry'] = artifact(clip_geometry)
    record(out/'audit.json',{'stage':'head_motion','status':'awaiting_visual_review','model':receipt['model'],
        'frozen_snapshot':freeze,'spec':artifact(spec_path),'geometry':artifact(out/'geometry.json'),
        'editor':artifact(out/'editor_geometry.json'),'raw_runtime':artifact(runtime),'imagegen_input':artifact(out/'imagegen_input.png'),
        'playback':playback_evidence,'frame_index':artifact(frame_index),
        'downstream_release':False})
    print(out/'audit.json')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--port',type=int,required=True)
    parser.add_argument('--playback-port',type=int)
    parser.add_argument('--playback-geometry',action='store_true')
    args = parser.parse_args()
    main(args.spec.resolve(),args.output.resolve(),args.port,args.playback_port,args.playback_geometry)
