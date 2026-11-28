"""Bind independently reviewed direction PSDs without a frontal XY projection.

The registered native PNGs retain their original resolution in Cubism. This
tool prepares one joint axis for each actual source node and uses the existing
native offscreen blend and source geometry routines for between-node motion.
"""

import argparse
import math
import sys
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image
from psd_tools import PSDImage

from bind_head_grid import run_tool
from cubism_compact_mesh import apply as compact_mesh
from cubism_contour_keyforms import fit, profile
from cubism_direction_blend import apply as blend
from cubism_doc_api import ModelDocument
from cubism_verify_source_layers import image_mapping
from frozen_docs import generation_policy, verify_frozen_docs
from package_head_rig_materials import place, source_index
from psd_workflow import ROOT, load_run, read, sha, write
from stage_native_head_rig import artifact, verified


HEAD_AXES = ('ParamAngleX', 'ParamAngleY')
FINE_SLOTS = {'face', 'nose', 'mouth', 'ear', 'ears', 'ear_accessory', 'iris', 'eye_white', 'lash', 'brow'}


def same_visible_rgba(left, right):
    if left.size != right.size:
        return False
    a, b = np.asarray(left), np.asarray(right)
    visible = a[:, :, 3] != 0
    return np.array_equal(a[:, :, 3], b[:, :, 3]) and np.array_equal(a[visible], b[visible])


def approved_inputs(spec, project, plan, freeze):
    motions = generation_policy()['motion']
    permitted_x = motions['head_yaw_grid_25']
    permitted_y = motions['head_pitch_grid_25']
    rows, poses, absent, slot_order = [], [], [], {}
    output_psd = ROOT/'output/psd'/project.name
    xy = {(r['yaw'], r['pitch']): r for r in plan['jobs']}
    x_values = sorted({r['yaw'] for r in spec['poses']})
    y_values = sorted({r['pitch'] for r in spec['poses']})
    grid = set(product(x_values, y_values))
    if (not grid <= set(product(permitted_x, permitted_y)) or (0, 0) not in grid
            or len(grid) != len(spec['poses']) or max(len(x_values), len(y_values)) < 3):
        raise ValueError('Expected a complete set of actual reviewed grid nodes')
    if not spec.get('diagnostic_pilot') and (x_values != permitted_x or y_values != permitted_y):
        raise ValueError('Production uses all 25 nodes')
    seen = set()
    for pose in spec['poses']:
        coord = (pose['yaw'], pose['pitch'])
        job = xy[coord]
        if coord in seen or pose['id'] != job['id']:
            raise ValueError('Missing, duplicate or mismatched direction')
        seen.add(coord)
        split_path = verified(pose['split'], project/'raw/splited')
        split = read(split_path)
        qwen = project/'raw/generated'/job['id']/f'a{job["attempt"]:02d}'/'qwen.png'
        if sha(qwen) != split['input_sha256'] or read(qwen.with_name('qwen.json'))['output_sha256'] != sha(qwen):
            raise ValueError('Direction split does not match its independent Qwen original')
        manifest_path = verified(pose['psd_manifest'], output_psd)
        manifest = read(manifest_path)
        review_path = verified(pose['psd_review'], project/'processed/config')
        review = read(review_path)
        if (manifest['frozen_snapshot'] != freeze or review['frozen_snapshot'] != freeze
                or review['pass_for_import'] is not True or review['psd'] != manifest['psd']
                or review['manifest_sha256'] != sha(manifest_path)):
            raise ValueError('Review the actual reopened direction PSD before binding: ' + job['id'])
        for evidence in [*review['imagegen']['inputs'], review['imagegen']['output']]:
            if sha(evidence['path']) != evidence['sha256']:
                raise ValueError('Direction review evidence changed')
        registry = source_index(pose['native_receipts'], project, freeze)
        if pose['split'] not in pose['native_receipts']:
            raise ValueError('An independent split receipt is required for every pose')
        for native_record in pose['native_receipts']:
            path = Path(native_record['path'])
            if not path.is_relative_to(split_path.parent):
                raise ValueError('A direction cannot consume another direction’s PNG source')
        psd_path = verified(manifest['psd'], output_psd)
        psd = PSDImage.open(psd_path)
        if psd.size != (1280, 1280):
            raise ValueError('Expected common native 1280px canvas')
        actual = [layer for layer in psd.descendants() if not layer.is_group()]
        order = manifest['ordered_layers']
        if [layer.name for layer in actual] != order or len(order) != len(set(order)):
            raise ValueError('The PSD has a different semantic layer stack')
        if not order.index('skirt_back') < order.index('legwear') < order.index('skirt_front'):
            raise ValueError('The rear skirt must render behind the legs')
        pose_images = set()
        for layer in actual:
            source = manifest['layer_review'][layer.name]
            slot = layer.name
            path = verified({'path': source['source'], 'sha256': source['sha256']}, split_path.parent)
            native_sha, transform, _, _ = registry[str(path)]
            if native_sha != source['sha256'] or transform != source['native_to_body'] or path in pose_images:
                raise ValueError('Each direction needs a one-to-one mapping from its own source layers')
            pose_images.add(path)
            with Image.open(path) as opened:
                native = opened.convert('RGBA')
                restored = Image.new('RGBA', psd.size)
                restored.paste(layer.topil().convert('RGBA'), (layer.left, layer.top))
                if not same_visible_rgba(place(native, transform), restored):
                    raise ValueError('PSD layer differs from the registered original native texture: ' + slot)
                visible_rect = native.getchannel('A').getbbox()
            if visible_rect is None:
                raise ValueError('An empty source cannot stand in for a native layer')
            order_source = source['draw_order']
            if slot in slot_order and slot_order[slot] != order_source:
                raise ValueError('Draw order for a slot changes across directional images')
            slot_order[slot] = order_source
            row = {'pose': job['id'], 'slot': slot, 'artmesh_id': 'V_'+job['id']+'_'+slot,
                   'parameters': dict(zip(HEAD_AXES, coord)), 'image': str(path), 'image_sha256': native_sha,
                   'transform': transform, 'alpha_bbox': list(visible_rect), 'draw_order': order_source}
            rows.append(row)
        absent.extend({'pose': job['id'], **m} for m in pose.get('absent', []))
        poses.append({'id': job['id'], 'yaw': coord[0], 'pitch': coord[1], 'input': artifact(qwen),
                      'psd': artifact(psd_path), 'split': pose['split']})
    return rows, poses, absent, {HEAD_AXES[0]: x_values, HEAD_AXES[1]: y_values}


def import_textures(rows, out):
    sys.path.insert(0, str(ROOT/'.local/psdkit'))
    from psd_builder import build_psd

    ordered = []
    for row in sorted(rows, key=lambda item: (item['draw_order'], item['artmesh_id'])):
        with Image.open(row['image']) as file:
            ordered.append({'name': row['artmesh_id'], 'image': file.convert('RGBA')})
    layout = out/'NativeTextures.psd'
    build_psd(canvas_size=(1280,1280), layers=ordered, out_path=layout,
              crop_to_content=True, keep_channels=True, overwrite=False)
    imported = out/'import/DirectionalImported.cmo3'
    run_tool([ROOT/'tools/cubism_bootstrap.py', layout, '--output-dir', imported.parent,
              '--name', imported.stem, '--root-prefix', 'DirectionRoot', '--atlas-size', 4096,
              '--no-auto-mesh', '--heap-gb', 12, '--timeout-seconds', 900], out/'import.log')
    return imported


def prepare_geometry(doc, rows):
    positions = {}
    for row in rows:
        source_id = row['artmesh_id']
        x0,y0,x1,y1 = row['alpha_bbox']
        w,h = x1-x0,y1-y0
        spacing = 19 if row['slot'] in FINE_SLOTS else 27
        compact_mesh(doc, {'target': source_id, 'rect':[x0,y0,w,h],
                           'divisions':[max(2,min(32,math.ceil(n/spacing))) for n in (w,h)]})
        source = doc.source(source_id)
        form = doc.forms(source)[0][1]
        native = np.fromstring(doc.field(form,'positions').text, sep=' ').reshape(-1,2)
        transform = row['transform']
        registered = native*transform['scale']+np.array(transform['translation'])/1280
        doc.apply({'op':'set_form_positions','target':source_id,'parameters':{},'space':'parent_local',
                   'positions':registered.tolist()})
        positions[source_id] = registered.tolist()
    return positions


def direction_keys(doc, materials, positions):
    rows, axes = materials['layers'], materials['axes']
    coord_slot = {(tuple(row['parameters'][p] for p in HEAD_AXES),row['slot']):row for row in rows}
    profiles = {r['artmesh_id']:profile(r['image'], transform=r['transform']) for r in rows}
    for p, values in axes.items():
        doc.apply({'op':'set_parameter','parameter':p,'values':{'minValue':min(-1,min(values)),
                   'maxValue':max(1,max(values)),'defaultValue':0}})
    for slot in materials['slots']:
        doc.apply({'op':'create_part','id':'Group_'+slot,'name':slot,'parent':'__RootPart__'})
    for row in rows:
        slot, ident = row['slot'], row['artmesh_id']
        doc.apply({'op':'set_parent_part','target':ident,'parent':'Group_'+slot})
        source = doc.source(ident)
        sx, sy = (row['parameters'][p] for p in HEAD_AXES)
        keys = tuple(axes[p] for p in HEAD_AXES)
        xi, yi = keys[0].index(sx), keys[1].index(sy)
        forms = []
        for coords in product(*keys):
            active = coords == (sx, sy)
            vertices = positions[ident]
            neighbor = abs(keys[0].index(coords[0])-xi)<=1 and abs(keys[1].index(coords[1])-yi)<=1
            target = coord_slot.get((coords, slot))
            if not active and neighbor and target and slot != 'neck':
                vertices = fit(doc,source,profiles[ident],profiles[target['artmesh_id']],source_transform=row['transform'])
            forms.append({'parameters':dict(zip(HEAD_AXES, coords)), 'template_parameters':{},
                          'opacity':float(active), 'draw_order':row['draw_order'], 'positions':vertices})
        doc.apply({'op':'set_keyform_grid','target':ident,'space':'parent_local','keys':axes,'forms':forms})
        if slot == 'iris' or slot.startswith('iris_'):
            mask = coord_slot.get(((sx,sy),'eye_white'+slot[len('iris'):]))
            if mask:
                doc.apply({'op':'set_clipping','target':ident,'masks':[mask['artmesh_id']]})


def run(spec_path):
    spec = read(spec_path)
    project, plan = load_run(Path(spec['project']))
    freeze = verify_frozen_docs()
    if (spec['frozen_snapshot'] != freeze or not spec_path.is_relative_to(project/'rigging/config')
            or spec['plan'] != artifact(project/'raw/config/plan.json') or plan['scope'] != 'head_turn_grid_only'):
        raise ValueError('Expected the actual reviewed direction plan and current frozen documents')
    rows, poses, omitted, axes = approved_inputs(spec, project, plan, freeze)
    out = Path(spec['output']).resolve()
    if out.parent != project/'rigging':
        raise ValueError('Expected a fresh binding directory in the current project')
    out.mkdir()
    materials = {'schema':'reviewed-native-directional-materials/1','axes':axes,'poses':poses,
                 'layers':rows,'slots':sorted({r['slot'] for r in rows}),'omitted':omitted,
                 'frozen_snapshot':freeze,'user_acceptance':False}
    materials_path = out/'materials.json'
    write(materials_path, materials)
    imported = import_textures(rows, out)
    doc = ModelDocument(imported)
    positions = prepare_geometry(doc, rows)
    direction_keys(doc, materials, positions)
    authored = out/'DirectionalAuthored.cmo3'
    doc.write_new(authored)
    blended = out/'DirectionalBlend.cmo3'
    blend(authored, materials_path, blended)
    save_spec = out/'save.json'
    write(save_spec, {'operations':[]})
    final = out/'HeadDirection.cmo3'
    run_tool([ROOT/'tools/cubism_native_hierarchy.py', blended, '--spec', save_spec, '--output', final,
              '--heap-gb',12,'--timeout-seconds',900],out/'save.log')
    in_images = image_mapping(ModelDocument(imported))
    out_images = image_mapping(ModelDocument(final))
    if in_images.keys() != out_images.keys() or not all(same_visible_rgba(r['image'], out_images[k]['image'])
            for k,r in in_images.items()):
        raise ValueError('A saved model did not retain the imported native texture pixels')
    if verify_frozen_docs() != freeze:
        raise ValueError('Frozen binding requirements changed')
    write(out/'binding.json', {'stage':'directional_xy','status':'pending_visual_review','model':artifact(final),
          'spec':artifact(spec_path),'materials':artifact(materials_path),'frozen_snapshot':freeze,
          'authored_xy_keys':len(poses),'native_texture_branches':len(rows),
          'diagnostic_pilot':spec.get('diagnostic_pilot',False),'user_acceptance':False})
    print(final)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path)
    run(parser.parse_args().spec.resolve())
