"""Package reviewed SeeThrough sources for PSD readback and native Cubism import."""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms
from psd_tools import PSDImage
from psd_tools.constants import Resource
from psd_tools.psd.image_resources import ImageResource

from frozen_docs import verify_frozen_docs
from prepare_ds_native_static import geometric_points
from psd_workflow import ROOT, read, sha, write
from stage_native_head_rig import artifact, verified


def source_index(receipts, project, freeze):
    registered = {}
    for rec in receipts:
        path = verified(rec,project/'raw/splited')
        result = read(path)
        if result.get('frozen_snapshot') != freeze:
            raise ValueError('SeeThrough source receipt has a different freeze')
        if result['status'] == 'completed':
            for group in result['groups']:
                for part in group['parts']:
                    if part['tag'] != 'head':
                        registered[part['native_path']] = (
                            part['native_sha256'],group['group_to_body'],'native_generated',rec)
        elif result['status'] == 'native_candidates_generated_needs_visual_review':
            for part in result['outputs']:
                source = (ROOT / part['full']).resolve()
                registered[str(source)] = (part['full_sha256'],{'scale':1,'translation':[0,0]},
                                           'native_depth_lama_subdivision',rec)
        elif result['status'] == 'native_candidate_needs_visual_review':
            registered[result['output']] = (result['output_sha256'],result['face_transform'],
                                            'native_face_lama',rec)
        else:
            raise ValueError('Unsupported or incomplete native receipt: '+str(path))
    return registered


def place(image, transform):
    scale = transform['scale']
    x,y = transform['translation']
    if scale<=0:
        raise ValueError('Invalid native conditioning transform')
    if (scale,x,y)==(1,0,0):
        return image
    return image.transform((1280,1280),Image.Transform.AFFINE,
                           (1/scale,0,-x/scale,0,1/scale,-y/scale),
                           resample=Image.Resampling.BICUBIC)


def build(spec_path):
    spec = read(spec_path)
    project = Path(spec['project']).resolve()
    freeze = verify_frozen_docs()
    if (not project.is_relative_to(ROOT/'workspace') or not spec_path.is_relative_to(project/'processed/config')
            or spec['frozen_snapshot']!=freeze):
        raise ValueError('Unexpected project material preparation specification')
    review_path = verified(spec['split_review'],project/'processed')
    review = read(review_path)
    if review['pass_for_psd'] is not True or review['materials']!=spec['layers']:
        raise ValueError('Review these exact isolated and composited materials before packaging')
    registry=source_index(spec['sources'], project, freeze)
    rows, layer_images, mapping = [], [], {}
    seen_slots,seen_sources = set(),set()
    focus = None
    ordered = sorted(spec['layers'], key=lambda row: row['draw_order'])
    for selected in ordered:
        slot = selected['slot']
        src = verified(selected['source'],project/'raw/splited')
        digest,tr,kind,receipt = registry[str(src)]
        if digest!=sha(src) or slot in seen_slots or src in seen_sources:
            raise ValueError('Expected one verified native source per slot')
        seen_slots.add(slot)
        seen_sources.add(src)
        with Image.open(src) as image:
            native = image.convert('RGBA')
        alpha = np.array(native.getchannel('A'))
        anchors, check = geometric_points(alpha)
        for point in (*anchors,check):
            point['body_xy']=[point['xy'][i]*tr['scale']+tr['translation'][i] for i in (0,1)]
        if slot=='face':
            yy,xx = np.where(alpha>=16)
            focus = [float(xx.mean()*tr['scale']+tr['translation'][0]),
                     float(yy.mean()*tr['scale']+tr['translation'][1])]
        row = {'slot':slot,'source':str(src),'sha256':digest,'draw_order':selected['draw_order'],
               'native_to_body':tr,'source_kind':kind}
        rows.append(row)
        mapping[slot] = {**row, 'source_receipt':receipt,'anchors':anchors,'check_point':check,
                         'visual_notes':selected['notes']}
        layer_images.append({'name':slot,'group':selected['group'],'image':place(native,tr)})
    order = [r['slot'] for r in rows]
    if focus is None or not all(slot in order for slot in ('skirt_front','skirt_back','legwear','neck','topwear')):
        raise ValueError('Face, neck, collar, rear skirt, legs and front skirt are all required')
    if not order.index('skirt_back') < order.index('legwear') < order.index('skirt_front'):
        raise ValueError('Rear skirt, legs, and front skirt must maintain the actual occlusion order')

    out = Path(spec['psd_output']).resolve()
    if not out.is_relative_to(ROOT/'output/psd'/project.name):
        raise ValueError('Expected a new project PSD output')
    out.mkdir(parents=True)
    sys.path.insert(0,str(ROOT/'.local/psdkit'))
    from psd_builder import build_psd
    variant = spec.get('variant')
    if variant is not None and (not variant or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in variant)):
        raise ValueError('Invalid direction PSD identifier')
    target = out/(variant+'.psd' if variant else 'Front.psd')
    result = build_psd(canvas_size=(1280,1280),layers=layer_images,
                       out_path=target,keep_channels=True,overwrite=False)
    if result['reordered']:
        raise ValueError('Group membership changes the reviewed layer order')
    psd = PSDImage.open(target)
    psd.image_resources[Resource.ICC_PROFILE]=ImageResource(
        key=Resource.ICC_PROFILE,data=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes())
    psd.save(target)
    psd = PSDImage.open(target)
    layers = [layer for layer in psd.descendants() if not layer.is_group()]
    if [layer.name for layer in layers]!=order:
        raise ValueError('PSD changed the reviewed order')
    for layer,source in zip(layers,layer_images,strict=True):
        restored = Image.new('RGBA',(1280,1280))
        restored.paste(layer.topil().convert('RGBA'),(layer.left,layer.top))
        baseline, actual = np.asarray(source['image']), np.asarray(restored)
        visible = baseline[:,:,3]!=0
        if not layer.visible or layer.has_mask() or not np.array_equal(actual[:,:,3],baseline[:,:,3]) or not np.array_equal(actual[visible],baseline[visible]):
            raise ValueError('PSD readback changed '+layer.name)
        mapping[layer.name]['actual_psd_layer'] = {
            'bounds':list(layer.bbox),'rgba_sha256':hashlib.sha256(actual.tobytes()).hexdigest()}
    psd.composite(ignore_preview=True).save(out/'readback.png')
    write(out/'manifest.json',{'frozen_snapshot':freeze,'psd':artifact(target),
          'readback':artifact(out/'readback.png'),'split_review':spec['split_review'],
          'ordered_layers':order,'layer_review':mapping,'user_acceptance':False,
          'visual_status':'pending_readback_review'})
    if variant is None:
        native_spec = project/'rigging/config/import_static.json'
        write(native_spec, {'frozen_snapshot':freeze,'layers':rows,'output':spec['static_output'],
              'measure_pair_axes':True,'head_focus':focus,'psd_manifest':artifact(out/'manifest.json'),
              'user_acceptance':False})
        write(project/'processed/export_manifest.json',{'manifest':artifact(out/'manifest.json'),
              'visual_status':'pending_readback_review','user_acceptance':False})
    print(target)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    build(parser.parse_args().spec.resolve())
