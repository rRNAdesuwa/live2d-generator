"""Refine existing blink line geometry and the opening mouth color handover."""
import argparse
from pathlib import Path

import numpy as np

from audit_native_face_phase import record
from bind_fresh_native_head_body import affine, points, run_native, transform
from cubism_doc_api import ModelDocument
from cubism_native_export import ROOT, sha
from cubism_verify_source_layers import image_mapping
from frozen_docs import verify_frozen_docs
from integrate_native_face_keys import default_form, read, verified


def refine_blink(doc, eyes, settings):
    changed = []
    for side, short in [('LEFT', 'L'), ('RIGHT', 'R')]:
        data = eyes[side]
        if sha(Path(data['white_source'])) != data['white_sha256']:
            raise ValueError('Measured aperture source changed for '+side)
        ident = 'Native_lash_'+side
        source = doc.source(ident)
        native = points(doc, source)
        rest = points(doc, default_form(doc, source))
        mapping, _ = affine(native, rest, 5e-6)
        x, y = native.T
        columns = np.asarray(data['columns'])
        normalized = (x-columns.mean())/(np.ptp(columns)/2)
        top = np.interp(x, columns, data['top'])
        bottom = np.interp(x, columns, data['bottom'])
        height = np.maximum(bottom-top, 2)
        central = np.abs((columns-columns.mean())/(np.ptp(columns)/2))<.7
        a, b, c = np.polyfit(((columns-columns.mean())/(np.ptp(columns)/2))[central], np.asarray(data['bottom'])[central], 2)
        neutral = c-.08*np.max(height)+.45*a*normalized**2+.5*b*normalized
        happy = c-.60*np.max(height)-.30*a*normalized**2+.5*b*normalized
        for key, form in doc.forms(source):
            opened, smile = key['ParamEye'+short+'Open'], key['ParamEye'+short+'Smile']
            if opened >= .99:
                continue
            crease = (1-smile)*neutral+smile*happy
            lower = opened*(bottom-smile*height*(
                settings['smile_lower_lift_fraction']+settings['smile_lower_curve_fraction']*np.maximum(0,1-normalized**2)
            ))+(1-opened)*crease
            ratio = max(opened,.009)*(1-(1-settings['smile_aperture_fraction'])*smile)
            upper = lower-ratio*height
            # Keep the upper lash and its nearby crease close together at the
            # closed key, tapering the offsets back to the open shape.
            thickness = np.interp(opened, [0,.06,1/3,2/3,1], [.10,.17,.52,.85,1])
            lower_thickness = np.interp(opened, [0,.06,1/3,2/3,1], [.085,.14,.50,.85,1])
            moved = np.c_[x, np.where(y<top, upper+(y-top)*thickness,
                                     np.where(y>bottom, lower+(y-bottom)*lower_thickness, upper+(y-top)*ratio))]
            if opened == 0:
                # Make the main lash thick enough to sample while compacting
                # the detached crease and lower ink into that same stroke.
                middle = (upper+lower)*.5
                offset = y-top
                center = np.clip(offset,-8,8)
                tail = offset-center
                moved[:,1] = middle+.235*center+.004*tail
            doc.apply({'op': 'set_form_positions', 'target': ident, 'parameters': key,
                       'space': 'parent_local', 'positions': transform(moved, mapping).tolist()})
        changed.append(ident)
    return changed


def rgb_percentile(image, percentile):
    rgba = np.asarray(image)
    opaque = rgba[rgba[:,:,3]>=160,:3]
    if not len(opaque):
        raise ValueError('Mouth source has no opaque sample')
    return np.percentile(opaque, percentile, axis=0)/255


def refine_mouth(doc, images):
    closed_color = rgb_percentile(images['Native_mouth']['image'], 32)
    native = doc.source('Native_mouth')
    rest = points(doc, default_form(doc,native))
    x = rest[:,0]
    position = (x-x.mean())/(np.ptp(x)/2)
    for key, form in doc.forms(native):
        opening, shape = key['ParamMouthOpenY'], key['ParamMouthForm']
        if opening <= .10:
            influence = max(0,1-opening/.05)
            geometry = points(doc, form)
            geometry[:,0] += influence*.08*shape*(x-x.mean())
            geometry[:,1] -= influence*.019*shape*(1-position**2)
            # Reduce the height of the old outline during the short overlap.
            collapse = np.interp(opening, [0,.02,.04,.05,.08,.10], [1,1,.90,.85,.48,.26])
            geometry[:,1] = geometry[:,1].mean() + (geometry[:,1]-geometry[:,1].mean())*collapse
            doc.apply({'op':'set_form_positions','target':'Native_mouth','parameters':key,
                       'space':'parent_local','positions':geometry.tolist()})
        if opening >= .05:
            blend = np.interp(opening,[.05,.08,.10,.12,1],[0,.5,.83,1,1])
            doc.apply({'op':'set_key_opacity','target':'Native_mouth','parameters':key,'value':float(1-blend)})
    generic = ('Generic_lip_upper','Generic_lip_lower','Generic_mouth_inner','Generic_tongue','Generic_teeth_upper')
    for identifier in generic:
        for key, form in doc.forms(doc.source(identifier)):
            opening = key['ParamMouthOpenY']
            if opening >= .05:
                if identifier == 'Generic_teeth_upper':
                    blend = np.interp(opening,[.05,.12,.18,.35,.5,1],[0,0,.16,.75,1,1])
                    # Set the lower edge of the upper teeth inside the aperture,
                    # below the keyed lip stroke, as the mouth opens.
                    drop = np.interp(opening,[.05,.12,.18,.35,.5,1],[0,0,.006,.013,.019,.026])
                    tooth_positions = points(doc, form)
                    tooth_positions[:,1] += drop
                    doc.apply({'op':'set_form_positions','target':identifier,'parameters':key,
                               'space':'parent_local','positions':tooth_positions.tolist()})
                elif identifier == 'Generic_tongue':
                    blend = np.interp(opening,[.05,.08,.12,.2,1],[0,.1,.28,1,1])
                else:
                    blend = np.interp(opening,[.05,.08,.10,.12,1],[0,.5,.83,1,1])
                    if identifier == 'Generic_lip_upper':
                        # The aperture texture carries the continuous upper
                        # edge once the teeth appear. Fade the separate ink
                        # so the two independently filtered edges do not split.
                        blend *= np.interp(opening,[.05,.12,.18,.35,.5,1],[1,1,.7,0,0,0])
                doc.apply({'op':'set_key_opacity','target':identifier,'parameters':key,'value':float(blend)})
    changed = []
    for identifier, target_offset in [
        ('Generic_lip_upper', np.array([0., 0., 0.])),
        ('Generic_lip_lower', np.array([.045,.035,.03])),
        ('Generic_mouth_inner', np.array([-.085,-.075,-.065])),
    ]:
        original = rgb_percentile(images[identifier]['image'], 50)
        target = np.clip(closed_color+target_offset, 0, 1)
        screen = np.clip((target-original)/(1-original), 0, 1)
        for key, form in doc.forms(doc.source(identifier)):
            opening = key['ParamMouthOpenY']
            strength = np.interp(opening, [0,.05,.12,.2,.35,.5,1], [0,1,1,.9,.7,.5,.26])
            ink = doc.field(next(form.iter('ACDrawableForm')), 'screenColor')
            if ink is None or ink.tag != 'CFloatColor':
                raise ValueError('Expected an editable native screen color on '+identifier)
            for name, value in zip(('red','green','blue'), strength*screen):
                ink.set(name, f'{value:.9g}')
        changed.append({'id':identifier, 'source_median_rgb':original.tolist(),
                        'handover_rgb':target.tolist(), 'maximum_screen_color':screen.tolist()})
    return changed


def main(spec_path):
    spec_path = spec_path.resolve()
    spec = read(spec_path)
    freeze = verify_frozen_docs()
    if spec['schema'] != 'cubism-native-eye-mouth-refinement/1' or spec['frozen_snapshot'] != freeze:
        raise ValueError('Expected a current eye and mouth refinement plan')
    source, review_path, aperture = (verified(spec[name]) for name in ('source','review','aperture_measurement'))
    out = Path(spec['output']).resolve()
    rig = source.parent.parent
    if out.parent != rig or not out.name.startswith('native_autoface_') or not spec_path.is_relative_to(rig/'config'):
        raise ValueError('Expected a separate version and a matching project spec')
    review = read(review_path)
    if (review['stage'], review['status'], review['model_sha256']) != ('integration','passed_for_control_rework',spec['source']['sha256']):
        raise ValueError('The integrated native face model must pass its previous stage')
    eye = read(aperture)
    doc = ModelDocument(source)
    images = image_mapping(doc)
    changed = refine_blink(doc, eye['control_measurement']['eyes'], eye['settings'])
    colors = refine_mouth(doc, images)
    out.mkdir()
    authored = out/'NativeEyeMouth_Authored.cmo3'
    doc.write_new(authored)
    save_spec = out/'save_spec.json'
    record(save_spec, {'operations': []})
    model = out/'NativeEyeMouth.cmo3'
    run_native([ROOT/'tools/cubism_native_hierarchy.py', authored, '--spec', save_spec, '--output', model, '--heap-gb', 8],
               out/'native_save.log')
    saved = ModelDocument(model)
    final_images = image_mapping(saved)
    if final_images.keys() != images.keys() or any(
        item['image'].size != final_images[ident]['image'].size
        or item['image'].tobytes() != final_images[ident]['image'].tobytes()
        or any(item[name] != final_images[ident][name] for name in ('model_image_guid','placement','optional_placement'))
        for ident, item in images.items()
    ):
        raise ValueError('Eye and mouth changes modified source textures or registration')
    for item in colors:
        upper = saved.select_forms(saved.source(item['id']), {'ParamMouthOpenY':.12,'ParamMouthForm':0})[0]
        tint = saved.field(next(upper.iter('ACDrawableForm')), 'screenColor')
        if not np.allclose([float(tint.get(k)) for k in ('red','green','blue')], item['maximum_screen_color'], atol=1e-6, rtol=0):
            raise ValueError('Native save lost keyform color for '+item['id'])
    if verify_frozen_docs() != freeze or sha(source) != spec['source']['sha256']:
        raise ValueError('Frozen docs or source changed during refinement')
    record(out/'eye_mouth_receipt.json', {
        'status':'pending_visual_review', 'model':{'path':str(model),'sha256':sha(model)},
        'source':spec['source'], 'plan_sha256':sha(spec_path), 'frozen_snapshot':freeze,
        'blink_geometry':changed, 'mouth_screen_color':colors, 'mouth_closed_form_and_handover_authored':True,
        'upper_teeth_registered_inside_aperture':True,
        'preserved_image_sources':len(images),
    })
    print(model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path)
    main(parser.parse_args().spec)
