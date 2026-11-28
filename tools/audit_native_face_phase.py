"""Export and capture actual Cubism cardinal or corner frames for visual review."""
import argparse
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from capture_neck_roll_editor import open_model
from cubism_doc_api import ModelDocument
from cubism_native_export import ROOT, sha
from cubism_verify_source_layers import image_mapping
from frozen_docs import verify_frozen_docs
from prepare_head_neck_depth_candidate import api
from preview_head_grid import HTML
from preview_project_nine_view_rig import serve


CARDINALS = {
    'neutral': (0, 0),
    'x_minus_30': (-30, 0), 'x_minus_15': (-15, 0),
    'x_plus_15': (15, 0), 'x_plus_30': (30, 0),
    'y_minus_30': (0, -30), 'y_minus_15': (0, -15),
    'y_plus_15': (0, 15), 'y_plus_30': (0, 30),
}
DIAGONALS = {
    f'x_{a}_{x}_y_{b}_{y}': (sx*x, sy*y)
    for a, sx in (('minus', -1), ('plus', 1))
    for b, sy in (('minus', -1), ('plus', 1))
    for x, y in ((30, 30), (15, 15), (30, 15), (15, 30))
}
CAPTURE = """
 const captures=[];
 for(const [name,[x,y]] of Object.entries(REPLACE_STATES)){
   evaluate(x,y); draw();
   const data=canvas.toDataURL('image/png').split(',')[1];
   for(let attempt=0; ; attempt++){
     try {
       const response=await fetch('/capture/'+name+'.png',{method:'POST',body:data});
       if(!response.ok)throw Error('Capture failed '+name+' '+response.status);
       break;
     } catch(error) {
       if(attempt===2)throw error;
       await new Promise(resolve=>setTimeout(resolve,120));
     }
   }
   captures.push({name,x,y});
 }
 const result={status:'rendered_actual_official_Core_and_Framework',kind:'native_face_phase',
               model_sha256:materials.model_sha256,states,nonfinite,frames:captures,textures};
 const saved=await fetch('/result',{method:'POST',body:JSON.stringify(result)});
 if(!saved.ok)throw Error('Capture receipt failed '+saved.status);
 window.result=result;
}
main().catch(async e=>{window.result={status:'failed',error:String(e),stack:e.stack};
 await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});});
</script>
"""


def record(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def provenance(source, model, targets, phase):
    before, after = ModelDocument(source), ModelDocument(model)
    original = image_mapping(before)
    output = image_mapping(after)
    if original.keys() != output.keys():
        raise ValueError('The native operation changed the ArtMesh inventory')
    for identifier, item in original.items():
        current = output[identifier]
        if any(item[name] != current[name] for name in ('model_image_guid', 'placement', 'optional_placement')) or (
            item['image'].size != current['image'].size or item['image'].tobytes() != current['image'].tobytes()
        ):
            raise ValueError('Image or placement changed for '+identifier)

    axes = ('ParamAngleX', 'ParamAngleY')
    authored = set()
    checks = {}
    for label, identifier in targets.items():
        old = before.forms(before.source(identifier))
        new = after.forms(after.source(identifier))
        keyforms = {tuple(key[axis] for axis in axes): after.field(form, 'positions').text for key, form in new}
        grid = {(x, y) for x in (-30, 0, 30) for y in (-30, 0, 30)}
        if keyforms.keys() != grid:
            raise ValueError('Unexpected grid on '+identifier)
        if phase == 'cardinals':
            neutral = before.field(old[0][1], 'positions').text
            if len(old) != 1 or not np.array_equal(np.fromstring(neutral, sep=' '), np.fromstring(keyforms[0, 0], sep=' ')):
                raise ValueError('The native operation changed neutral on '+identifier)
            authored.update(key for key, value in keyforms.items() if 0 in key and key != (0, 0) and value != keyforms[0, 0])
        else:
            for key, form in old:
                xy = tuple(key[axis] for axis in axes)
                previous = before.field(form, 'positions').text
                current = keyforms[xy]
                if 0 in xy and not np.array_equal(np.fromstring(previous, sep=' '), np.fromstring(current, sep=' ')):
                    raise ValueError('Corner generation changed a cardinal on '+identifier)
                if 0 not in xy and previous != current:
                    authored.add(xy)
        checks[label] = {'deformer': identifier, 'saved_keys': len(keyforms)}
    if len(authored) != 4:
        raise ValueError('Expected all four points of the selected phase to change')
    return list(original), {'rgba_and_image_placement_exact': len(original), 'authored_points': sorted(authored), 'targets': checks}


def capture_editor(model, drawables, states, dest, capture_states=()):
    previous = Path(api({'op': 'status'})['current']['file'])
    values = api({'op': 'extension', 'action': 'parameters', 'reset': False, 'values': {}})['values']
    rows = {}
    frames = dest.parent / 'editor_frames'
    if capture_states:
        if not set(capture_states) <= states.keys():
            raise ValueError('Unknown Editor frame state')
        frames.mkdir()
    try:
        open_model(model)
        for label, state in states.items():
            controls = state if isinstance(state, dict) else dict(zip(('ParamAngleX', 'ParamAngleY'), state))
            active = api({'op': 'extension', 'action': 'parameters', 'values': controls, 'render_now': True})
            if any(abs(active['values'][identifier]-value)>1e-5 for identifier, value in controls.items()):
                raise RuntimeError('Wrong Editor parameter state')
            geometry = []
            for start in range(0, len(drawables), 32):
                for _ in range(30):
                    observed = api({'op':'extension','action':'native_body','phase':'inspect',
                                    'mesh_ids':drawables[start:start+32],'evaluated_values':True})
                    if Path(observed['file']).resolve()!=model:
                        raise RuntimeError('Wrong Editor model')
                    evaluated = observed['evaluated_values']
                    if all(abs(evaluated.get(pid,float('inf'))-value)<=1e-5 for pid,value in active['values'].items()):
                        break
                    time.sleep(.1)
                else:
                    raise RuntimeError('Editor did not evaluate the requested parameters for '+label)
                geometry.extend(observed['mesh_geometry'])
            if not all(np.isfinite(row['positions']).all() for row in geometry):
                raise RuntimeError('Nonfinite Editor mesh geometry')
            rows[label] = {'x': controls.get('ParamAngleX', 0), 'y': controls.get('ParamAngleY', 0), 'controls': controls, 'geometry': geometry}
            if label in capture_states:
                capture = api({'op':'extension', 'action':'capture', 'name':f'native_{time.time_ns()}_{label}'})
                if Path(capture['file']).resolve() != model:
                    raise RuntimeError('Captured the wrong Editor model')
                files = []
                for index, item in enumerate(capture['captures']):
                    target = frames / f'{label}_{index}.png'
                    shutil.copy2(item['path'], target)
                    if sha(target) != item['sha256']:
                        raise RuntimeError('Editor framebuffer copy differs from its receipt')
                    files.append({'path':str(target), 'sha256':item['sha256']})
                rows[label]['framebuffers'] = files
    finally:
        open_model(previous)
        api({'op': 'extension', 'action': 'parameters', 'reset': False, 'values': values})
    record(dest, {'model': str(model), 'model_sha256': sha(model), 'states': rows})


def render(model, drawables, states, out, port, center, scale, ppu, sdk=None, hide=(), geometry=()):
    model_hash = sha(model)
    if not states or any(not re.fullmatch(r'[A-Za-z0-9_]+', name) for name in states):
        raise ValueError('Frame labels must contain only ASCII letters, digits and underscores')
    if (set(hide)|set(geometry))-set(drawables):
        raise ValueError('Unknown diagnostic drawables')
    if sdk is None:
        sdk = out/'sdk'
        with (out/'export.log').open('x', encoding='utf-8') as log:
            subprocess.run(
                [sys.executable, '-B', str(ROOT/'tools/cubism_native_export.py'), str(model),
                 '--output-dir', str(sdk), '--pixels-per-unit', str(ppu), '--heap-gb', '8'],
                stdout=log, stderr=subprocess.STDOUT, check=True,
            )
    receipt = json.loads((sdk/'export_receipt.json').read_bytes())
    if receipt['source_sha256'] != model_hash or any(sha(sdk/row['path']) != row['sha256'] for row in receipt['outputs']):
        raise ValueError('SDK export files do not match this model and receipt')
    materials = out/'materials.json'
    record(materials, {'model_sha256': model_hash, 'layers': [{'artmesh_id': identifier} for identifier in drawables]})
    export = json.loads((sdk/'native_settings.json').read_bytes())
    origin = export['origin_pixels']
    ppu = export['pixels_per_unit']
    ox = (center[0] - origin[0])/ppu
    oy = (origin[1] - center[1])/ppu
    camera = f'matrix.scale({scale},{scale});matrix.getArray()[12]={-scale*ox};matrix.getArray()[13]={-scale*oy};renderer.setMvpMatrix(matrix);'
    html = HTML.split(' const axis=v=>')[0].replace(
        'matrix.scale(1.88,1.88);renderer.setMvpMatrix(matrix);', camera,
    )
    if hide:
        html = html.replace('renderer.drawModel();', f'for (const id of {json.dumps(hide)}) d.opacities[di[id]]=0; renderer.drawModel();')
    capture = CAPTURE
    if isinstance(next(iter(states.values())), dict):
        capture = capture.replace('for(const [name,[x,y]] of', 'for(const [name,values] of').replace(
            'evaluate(x,y); draw();',
            '''evaluate(values.ParamAngleX||0,values.ParamAngleY||0);
            for (const [id,value] of Object.entries(values)) {
              const index=p.ids.indexOf(id);
              if(index<0||value<p.minimumValues[index]||value>p.maximumValues[index])throw Error('Invalid review input '+id);
              p.values[index]=value;
            }
            model.update(); draw();''',
        ).replace('captures.push({name,x,y});', 'captures.push({name,values});')
    if geometry:
        capture = capture.replace(
            ' const captures=[];',
            f''' const geometry={json.dumps(geometry)};
 const meshInfo=Object.fromEntries(geometry.map(id=>{{const k=di[id];return [id,{{indices:Array.from(d.indices[k]),uvs:Array.from(d.vertexUvs[k]),texture_index:d.textureIndices[k]}}];}}));
 const captures=[];''',
        ).replace(
            '   const data=',
            '''   const meshes=Object.fromEntries(geometry.map(id=>[id,Array.from(d.vertexPositions[di[id]])]));
   const orders=model.getRenderOrders();
   const drawables=Object.fromEntries(geometry.map(id=>[id,{opacity:d.opacities[di[id]],order:orders[di[id]]}]));
   const data=''',
        ).replace('});\n }\n const result=', ',meshes,drawables});\n }\n const result=').replace('frames:captures,textures', 'frames:captures,textures,meshInfo')
    html += capture.replace('REPLACE_STATES', json.dumps(states))
    frames = out/'frames'
    threading.Thread(
        target=serve, args=(sdk, materials, frames, port),
        kwargs={'html': html, 'texture_notice': 'Official native atlas at exported resolution.'}, daemon=True,
    ).start()
    url = f'http://127.0.0.1:{port}/'
    for _ in range(75):
        try:
            with urllib.request.urlopen(url, timeout=1):
                break
        except OSError:
            time.sleep(.2)
    else:
        raise RuntimeError('Local Cubism preview did not start')
    with (out/'browser.log').open('x', encoding='utf-8') as log:
        subprocess.run(
            [sys.executable, '-B', str(ROOT/'tools/run_web_preview_check.py'), '--url', url,
             '--output', str(out/'browser'), '--debug-port', str(port+1), '--compact-result',
             '--expected-kind', 'native_face_phase', '--timeout-seconds', '110'],
            stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    result = json.loads((frames/'runtime_result.json').read_bytes())
    if result['model_sha256'] != model_hash or result['states'] != len(states) or result['nonfinite']:
        raise RuntimeError('Invalid runtime frame receipt')
    return frames


def review_sheet(frames, states, dest):
    tile = 300
    sheet = Image.new('RGB', (tile*3, (tile+30)*((len(states)+2)//3)), '#e8eaf0')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('arial.ttf', 20)
    for index, (label, state) in enumerate(states.items()):
        col, row = index % 3, index // 3
        with Image.open(frames/(label+'.png')) as original:
            frame = original.convert('RGBA').resize((tile, tile), Image.Resampling.LANCZOS)
        sheet.paste(frame, (tile*col, (tile+30)*row), frame)
        text = label.replace('_', ' ') if isinstance(state, dict) else f'{index+1:02d}   X {state[0]:+d}   Y {state[1]:+d}'
        draw.text((tile*col+11, (tile+30)*row+tile+3), text, fill='#252936', font=font)
    sheet.save(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase_spec', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--center', nargs=2, type=float, metavar=('X', 'Y'), required=True)
    parser.add_argument('--scale', type=float, default=5.5)
    parser.add_argument('--pixels-per-unit', type=float, default=1280)
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    spec = json.loads(args.phase_spec.read_bytes())
    freeze = verify_frozen_docs()
    phase = spec['phase']
    if phase not in ('cardinals', 'corners') or spec['frozen_snapshot'] != freeze:
        raise ValueError('Expected a current cardinal or corner phase plan')
    source = Path(spec['source']).resolve()
    receipt_path = source.with_name('native_cardinal_receipt.json' if phase == 'cardinals' else 'native_corner_receipt.json')
    receipt = json.loads(receipt_path.read_bytes())
    model = Path(receipt['model']['path']).resolve()
    if sha(source) != spec['source_sha256'] or sha(model) != receipt['model']['sha256'] or receipt['phase_spec_sha256'] != sha(args.phase_spec):
        raise ValueError('Face model or phase plan no longer matches the native receipt')
    states = CARDINALS if phase == 'cardinals' else {'neutral': (0, 0), **DIAGONALS}
    drawables, checks = provenance(source, model, receipt['targets'], phase)
    out = args.output.resolve()
    out.mkdir()
    capture_editor(model, drawables, states, out/'editor_geometry.json')
    frames = render(model, drawables, states, out, args.port, args.center, args.scale, args.pixels_per_unit)
    sheet = out/'imagegen_input.png'
    review_sheet(frames, states, sheet)
    if verify_frozen_docs() != freeze or sha(model) != receipt['model']['sha256']:
        raise ValueError('Frozen docs or candidate changed during audit')
    record(out/'audit.json', {
        'stage': phase, 'status': 'awaiting_visual_review',
        'model': str(model), 'model_sha256': sha(model), 'native_receipt_sha256': sha(receipt_path),
        'tool_sha256': sha(Path(__file__)), 'frozen_snapshot': freeze, 'source_integrity': checks,
        'editor_geometry_sha256': sha(out/'editor_geometry.json'),
        'sdk_runtime_receipt_sha256': sha(frames/'runtime_result.json'),
        'frames': [{'file': str(frames/(name+'.png')), 'xy': list(xy), 'sha256': sha(frames/(name+'.png'))} for name, xy in states.items()],
        'imagegen_input': {'path': str(sheet), 'sha256': sha(sheet)},
    })
    print(out/'audit.json')


if __name__ == '__main__':
    main()
