"""Build inspectable material evidence for one native Cubism front branch.

All coordinates are in this front's SeeThrough canvas. Raw inventory, optional
native refinement, visual selection and PSD readback remain distinct records.
"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageDraw
from psd_tools import PSDImage
from psd_tools.constants import Resource, Tag
from psd_tools.psd.image_resources import ImageResource

from frozen_docs import verify_frozen_docs
from psd_workflow import ROOT, RAW_TAGS, approved, load_run, read, sha, split_dir, under, validate_st, write


def front(project):
    project, plan = load_run(project)
    job = next(row for row in plan['jobs'] if row['id'] == 'base_open')
    _, qwen = approved(project, job)
    split = split_dir(project, job)
    receipt = split / 'execution-receipt.json'
    execution = read(receipt)
    validate_st(plan, execution, qwen['output_sha256'])
    if execution['frozen_docs'] != verify_frozen_docs():
        raise ValueError('Split and current frozen documents differ')
    return project, job, split, receipt


def registered_raw(split, receipt, job):
    records = []
    for tag in sorted(RAW_TAGS):
        path = split / 'qwen' / (tag + '.png')
        if not path.exists():
            continue
        with Image.open(path) as img:
            if img.mode != 'RGBA':
                raise ValueError(f'Expected native RGBA for {tag}')
            records.append({'source': path.name, 'sha256': sha(path), 'canvas': list(img.size),
                            'nonempty': img.getchannel('A').getbbox() is not None})
    registry = {'variant': job['id'], 'qwen_sha256': read(receipt)['input_sha256'],
                'seethrough_receipt_sha256': sha(receipt), 'parts': records}
    target = split / 'raw-parts.json'
    if not records:
        raise ValueError('No native semantic records')
    if target.exists() and read(target) != registry:
        raise ValueError('Existing raw part registry differs from this version')
    if not target.exists():
        write(target, registry)
    return {row['source']: row for row in records}


def swatch(img, size=(236, 180)):
    alpha = img.getchannel('A')
    box = alpha.point(lambda a: 255 if a >= 12 else 0).getbbox()
    board = Image.new('RGBA', size, (210, 215, 224, 255))
    pen = ImageDraw.Draw(board)
    for y in range(0, size[1], 16):
        for x in range((y // 16 % 2) * 16, size[0], 32):
            pen.rectangle((x, y, x + 15, y + 15), fill=(163, 171, 183, 255))
    if box:
        part = img.crop(box)
        k = min((size[0]-8) / part.width, (size[1]-8) / part.height, 4)
        part = part.resize((max(1,round(k*part.width)), max(1,round(k*part.height))), Image.Resampling.LANCZOS)
        board.alpha_composite(part, ((size[0]-part.width)//2, (size[1]-part.height)//2))
    return board.convert('RGB'), box


def contact(rows, dest, columns=4, size=(236, 180)):
    w, h = size
    board = Image.new('RGB', ((w+5)*columns, (h+29)*math.ceil(len(rows)/columns)), 'white')
    draw = ImageDraw.Draw(board)
    index = []
    for n, (label, path) in enumerate(rows):
        with Image.open(path) as src:
            img, box = swatch(src.convert('RGBA'), size)
        x, y = (n % columns)*(w+5), (n // columns)*(h+29)
        board.paste(img, (x,y))
        draw.text((x+4,y+h+4), label, fill=(15,23,36))
        index.append({'cell':n+1, 'label':label, 'source':str(path),'sha256':sha(path), 'visible_bbox_alpha12':box})
    board.save(dest)
    write(dest.with_suffix('.json'), {'sheet_sha256':sha(dest),'cells':index})


def inventory(project):
    project, job, split, receipt = front(project)
    parts = registered_raw(split, receipt, job)
    out = project/'processed'/f"native_inventory_a{job['attempt']:02d}"
    out.mkdir(exist_ok=True)
    contact([(Path(tag).stem, split/'qwen'/tag) for tag in parts], out/'raw_parts.png')
    print(out/'raw_parts.png')


def points(alpha):
    from prepare_ds_native_static import geometric_points
    return geometric_points(alpha)


def layers_for(spec_path):
    spec = read(spec_path)
    project, job, split, receipt = front(spec['project'])
    if not spec_path.resolve().is_relative_to(project/'processed/config'):
        raise ValueError('Selection must be tracked in this project')
    if spec['frozen_snapshot'] != verify_frozen_docs() or spec['split_receipt_sha256'] != sha(receipt):
        raise ValueError('Selection references a different version')
    raw = registered_raw(split, receipt, job)
    derivative = {}
    registries = spec.get('derivatives', [])
    for registration in registries:
        path = under(split/registration['path'], split)
        if sha(path) != registration['sha256']:
            raise ValueError('Registered derivative specification changed')
        record = read(path)
        if record['split_receipt_sha256'] != sha(receipt) or record['frozen_snapshot'] != verify_frozen_docs():
            raise ValueError('Different parent split for derivative')
        for row in record['outputs']:
            parent_path = under(split/row['parent_source'], split)
            if sha(parent_path) != row['parent_sha256']:
                raise ValueError('Derivative parent source changed')
            if 'mask' in row and sha(under(split/row['mask'],split))!=row['mask_sha256']:
                raise ValueError('Derivative boundary changed')
            if 'native_receipt' in row and sha(under(split/row['native_receipt'],split))!=row['native_receipt_sha256']:
                raise ValueError('Native head repair receipt changed')
            derivative[row['source']] = row
    used = set()
    names = set()
    rows = []
    for layer in spec['layers']:
        src, slot = layer['source'], layer['slot']
        if src in used or slot in names or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',slot):
            raise ValueError('Duplicated or nonportable slot/source')
        if src.startswith('qwen/') and src[5:] in raw:
            evidence = dict(raw[src[5:]], source_kind='seethrough_raw')
        elif src in derivative:
            evidence = derivative[src]
        else:
            raise ValueError('Unregistered front layer '+src)
        path = under(split/src,split)
        if sha(path) != evidence['sha256'] or sha(path) != layer['sha256']:
            raise ValueError('Selected pixels have changed')
        im = Image.open(path).convert('RGBA')
        if im.size != tuple(raw[next(iter(raw))]['canvas']) or im.getchannel('A').getbbox() is None:
            raise ValueError('Empty or misregistered part '+src)
        if not layer.get('visual_notes'):
            raise ValueError('Expected a visual observation for '+slot)
        rows.append((layer, path, im, evidence))
        used.add(src)
        names.add(slot)
    names_order = [r[0]['slot'] for r in rows]
    rear, front_skirt = spec['skirt_slots']
    for slot in spec['leg_slots']:
        if not names_order.index(rear)<names_order.index(slot)<names_order.index(front_skirt):
            raise ValueError('Incorrect front/back skirt order around '+slot)
    return project, job, split, spec, rows


def composite(rows, skip=(), rotate=None):
    result = Image.new('RGBA', rows[0][2].size)
    for layer, _, image, _ in rows:
        slot = layer['slot']
        if slot in skip:
            continue
        if rotate and slot in rotate:
            angle, pivot = rotate[slot]
            image = image.rotate(angle, resample=Image.Resampling.BICUBIC, center=tuple(pivot))
        result.alpha_composite(image)
    return result


def preview(spec_path):
    project, job, split, spec, rows = layers_for(spec_path)
    out = under(project/spec['review_dir'], project/'processed')
    out.mkdir(parents=True,exist_ok=True)
    contact([(r[0]['slot'],r[1]) for r in rows], out/'isolated.png')
    states = {'neutral':{}, 'without_front_skirt':{'skip':spec['hide_front_skirt']},
              'face_base':{'skip':spec['hide_face_details']}, 'small_motion':{'rotate':spec['test_rotations']}}
    tiles = []
    for name, args in states.items():
        path = out/(name+'.png')
        composite(rows, **args).save(path)
        tiles.append((name,path))
    contact(tiles, out/'occlusion_and_motion.png',4,(268,426))
    write(out/'inputs.json', {'selection':str(spec_path),'selection_sha256':sha(spec_path),
                              'frozen_snapshot':verify_frozen_docs(),'states':states,
                              'layers':[{k: row[0][k] for k in ('slot','source','sha256')} for row in rows]})
    print(out)


def export(spec_path, *, body_study=False):
    project, job, split, spec, rows = layers_for(spec_path)
    review_dir = under(project/spec['review_dir'],project/'processed')
    gate_path = review_dir/'split_review.json'
    gate = read(gate_path)
    if gate['selection_sha256']!=sha(spec_path) or gate['pass_for_psd'] is not True:
        raise ValueError('Review this material selection before PSD export')
    for key in ('isolated.png','occlusion_and_motion.png'):
        if gate['evidence_sha256'][key] != sha(review_dir/key):
            raise ValueError('Reviewed frame changed')
    target = ROOT/'output/psd'/project.name
    published = project/'processed'
    if body_study:
        target = target/'body_study'
        published = published/'body_study'
        (published/'config').mkdir(parents=True,exist_ok=True)
    n = 1
    while (target/f'export_{n:03d}').exists():
        n+=1
    out = target/f'export_{n:03d}'
    out.mkdir(parents=True)
    path = out/'base_open.psd'
    sys.path.insert(0,str(ROOT/'.local/psdkit'))
    from psd_builder import build_psd
    src = [{'name':r[0]['slot'], 'image':r[2], 'visible':True} for r in rows]
    result = build_psd(rows[0][2].size, src, path, keep_channels=True, overwrite=False)
    if result['reordered']:
        raise ValueError('PSD builder reordered source layers')
    psd = PSDImage.open(path)
    psd.image_resources[Resource.ICC_PROFILE] = ImageResource(key=Resource.ICC_PROFILE,data=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes())
    psd.tagged_blocks.set_data(Tag.SAVING_MERGED_TRANSPARENCY)
    psd.save(path)
    psd = PSDImage.open(path)
    actual = [layer for layer in psd.descendants() if not layer.is_group()]
    if [l.name for l in actual] != [r[0]['slot'] for r in rows]:
        raise ValueError('Incorrect PSD readback layer order')
    details, material_rows = {},[]
    for layer,(selection, source, image, evidence) in zip(actual,rows):
        if not layer.is_visible() or layer.has_mask() or layer.opacity!=255:
            raise ValueError('Readback mask or visibility differs')
        reconstructed = Image.new('RGBA',psd.size)
        reconstructed.paste(layer.topil().convert('RGBA'),(layer.left,layer.top))
        a,b=np.asarray(reconstructed),np.asarray(image)
        visible=(a[:,:,3]>0)|(b[:,:,3]>0)
        if not np.array_equal(a[:,:,3],b[:,:,3]) or not np.array_equal(a[visible],b[visible]):
            raise ValueError('Readback differs for '+layer.name)
        anchors, check = points(a[:,:,3])
        details[layer.name]={'sha256':sha(source),'status':'pass','notes':selection['visual_notes'],
                             'transform':'identity','anchors':anchors,'check_point':check, 'bbox':list(layer.bbox)}
        material_rows.append({**selection,'image':str(source),'image_sha256':sha(source),'artmesh_id':layer.name,
                              'pose':'center_level','source_evidence':evidence})
    psd.composite(force=True).convert('RGBA').save(out/'psd_readback.png')
    manifest={'schema':'front-native-psd-materials/1','frozen_snapshot':verify_frozen_docs(),
              'variant':job['id'],'attempt':job['attempt'],'canvas':list(psd.size),'psd':str(path),'psd_sha256':sha(path),
              'readback':str(out/'psd_readback.png'),'readback_sha256':sha(out/'psd_readback.png'),
              'layers':material_rows,'parts_review':details,'neutral_selection':str(spec_path),'neutral_selection_sha256':sha(spec_path),
              'split_review':str(gate_path),'split_review_sha256':sha(gate_path),'user_acceptance':False,'motion_verified':False}
    if body_study:
        manifest['scope']='provisional binding of registered body and eyes; headwear pending'
    write(out/'manifest.json',manifest)
    write(published/'config/parts_review.json', {job['id']:details})
    write(published/'config/mapping.json', {'variants':{job['id']:{'layers':spec['layers'],'missing':spec['missing'],'visual_notes':gate['observations']}}})
    write(published/'export_manifest.json',{'output':str(out),'manifest_sha256':sha(out/'manifest.json'),'user_acceptance':False})
    print(path)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    sub.add_parser('inventory').add_argument('project',type=Path)
    for name in ('preview','export'):
        sub.add_parser(name).add_argument('spec',type=Path)
    args=parser.parse_args()
    if args.action=='inventory':
        inventory(args.project)
    elif args.action=='preview':
        preview(args.spec)
    else:
        export(args.spec)

