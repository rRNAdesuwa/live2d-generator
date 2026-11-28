"""Apply measured endpoint corrections to Cubism's saved native facial XY forms."""
import argparse
from pathlib import Path

import numpy as np

from audit_native_face_phase import record
from bind_fresh_native_head_body import affine, points, run_native, transform
from cubism_doc_api import ModelDocument
from cubism_native_export import ROOT, sha
from frozen_docs import verify_frozen_docs
from integrate_native_face_keys import default_form, read, verified


def canvas_mesh(state, drawable, canvas):
    origin, ppu = canvas
    return np.asarray(state['meshes'][drawable]).reshape(-1, 2) * [ppu, -ppu] + origin


def main(spec_path):
    spec = read(spec_path)
    freeze = verify_frozen_docs()
    source, engine, runtime, settings = (verified(spec[k]) for k in ('source', 'native_receipt', 'runtime', 'export_settings'))
    out = Path(spec['output']).resolve()
    rig = source.parent.parent
    if (spec['schema'] != 'cubism-face-endpoint-refinement/1' or spec['frozen_snapshot'] != freeze
            or rig.name != 'rigging' or not rig.is_relative_to(ROOT/'workspace')
            or not spec_path.is_relative_to(rig/'config') or out.parent != rig or not out.name.startswith('native_autoface_')):
        raise ValueError('Expected a current head-only endpoint plan and a fresh output')
    receipt = read(engine)
    geometry = read(runtime)
    if (receipt['model'] != spec['source'] or receipt['phase'] != 'cardinals'
            or geometry['model_sha256'] != spec['source']['sha256'] or geometry['nonfinite']):
        raise ValueError('The native cardinal model or sampled geometry differs from the plan')
    view = read(settings)
    canvas = (np.array(view['origin_pixels']), view['pixels_per_unit'])
    states = {r['name']: r for r in geometry['frames']}
    rest = states[spec['neutral_state']]
    if (rest['x'], rest['y']) != (0, 0):
        raise ValueError('Expected actual neutral SDK coordinates')

    doc = ModelDocument(source)
    face = doc.source(spec['frame_artmesh'])
    parent_frame, residual = affine(points(doc, default_form(doc, face)),
                                    canvas_mesh(rest, spec['frame_artmesh'], canvas), .003)
    inverse = np.linalg.inv(parent_frame[:2])
    index = {row['id']:row for row in doc.inspect()['sources']}
    targets = receipt['targets']
    face_branch = index[targets['FACE']]['parent_guid']
    if any(index[ident]['parent_guid'] != face_branch for ident in targets.values()):
        raise ValueError('Endpoint corrections require the measured common face parent')
    # At neutral the contour warp must preserve its children's coordinates.
    face_warp = doc.source(targets['FACE'])
    neutral = points(doc, default_form(doc, face_warp))
    cols = int(doc.field(face_warp,'col').text)
    rows = int(doc.field(face_warp,'row').text)
    xx, yy = np.meshgrid(np.linspace(0,1,cols+1),np.linspace(0,1,rows+1))
    if np.max(np.abs(neutral-np.c_[xx.ravel(),yy.ravel()]))>.0001:
        raise ValueError('Neutral contour does not preserve the measured face coordinates')

    edits = []
    for name, state in spec['endpoints'].items():
        observed = states[name]
        x, y = observed['x'], observed['y']
        if (abs(x),abs(y)) not in ((30,0),(0,30)):
            raise ValueError('Only cardinal endpoint forms can be edited here')
        keys = {'ParamAngleX':x,'ParamAngleY':y}
        for label, adjustment in state.items():
            ident = targets[label]
            form = doc.select_forms(doc.source(ident), keys)[0]
            original = points(doc, form)
            current = transform(original, parent_frame)
            pivot = canvas_mesh(observed, adjustment['anchor_artmesh'], canvas).mean(0)
            scale = np.asarray(adjustment.get('scale',[1,1]),dtype=float)
            shift = np.asarray(adjustment.get('shift',[0,0]),dtype=float)
            if (scale.shape != (2,) or shift.shape != (2,) or not np.isfinite([scale,shift]).all()
                    or np.any((scale<.65)|(scale>1.18)) or np.max(abs(shift))>8):
                raise ValueError('Feature correction is outside the measured endpoint bounds')
            corrected = pivot + (current-pivot)*scale + shift
            if 'contour_y_profile' in adjustment:
                profile = np.array(adjustment['contour_y_profile'],dtype=float)
                if label != 'FACE' or profile.shape[1:] != (2,) or not np.isfinite(profile).all() or np.any(np.diff(profile[:,0])<=0) or np.max(abs(profile[:,1]))>8:
                    raise ValueError('Invalid contour correction')
                corrected[:,1] += np.interp(current[:,1],profile[:,0],profile[:,1])
            doc.apply({'op':'set_form_positions','target':ident,'parameters':keys,'space':'parent_local',
                       'positions':((corrected-parent_frame[2])@inverse).tolist()})
            edits.append({'state':name,'key':keys,'target':ident,'anchor_canvas':pivot.tolist(),
                          'maximum_correction_px':float(np.linalg.norm(corrected-current,axis=1).max())})
    out.mkdir()
    authored = out/'FaceAxisRefined_Authored.cmo3'
    model = out/'FaceAxisRefined.cmo3'
    doc.write_new(authored)
    save_spec = out/'save_spec.json'
    record(save_spec,{'operations':[]})
    run_native([ROOT/'tools/cubism_native_hierarchy.py',authored,'--spec',save_spec,'--output',model,'--heap-gb',8],out/'native_save.log')
    if verify_frozen_docs() != freeze or sha(source) != spec['source']['sha256']:
        raise ValueError('Source or frozen requirements changed while saving')
    record(out/'endpoint_refinement.json',{'stage':'cardinals','status':'awaiting_visual_review',
        'model':{'path':str(model),'sha256':sha(model)},'source':spec['source'],'native_receipt':spec['native_receipt'],
        'frozen_snapshot':freeze,'plan_sha256':sha(spec_path),'frame_fit_max_px':residual,'edits':edits})
    print(model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    main(parser.parse_args().spec.resolve())
