"""Record source research, the measured correction, and separate art uncertainty."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw
from bind_neck_roll_transition import ROOT, sha, save
from bind_neck_follow_head_shift import read
from package_head_motion_evidence import neutral
from frozen_docs import verify_frozen_docs


def main():
    freeze = verify_frozen_docs()
    rig = ROOT / 'workspace/single_front_native_20261113/rigging'
    folder = rig / 'native_neck_follow_v22'
    binding, coordinates, coverage, ds = [read(folder / p) for p in
        ['binding.json', 'coordinate_verification.json', 'attachment_coverage.json', 'visual_review/answer.json']]
    if binding['frozen_snapshot'] != freeze or sha(binding['model']) != coordinates['model_sha256']:
        raise ValueError('Stale candidate')
    report_path = folder / 'solution_report.json'
    if report_path.exists():
        raise FileExistsError('Retain earlier decisions')
    mats = read(folder / 'materials_motion.json')
    neck = next(v for v in mats['layers'] if v['artmesh_id'] == 'Native_neck')
    if sha(neck['image']) != neck['image_sha256']:
        raise ValueError('Native source changed')
    alpha = np.asarray(Image.open(neck['image']).convert('RGBA'))[:, :, 3].astype(float)
    y, x = np.where(alpha > 8); yy, xx = np.indices(alpha.shape)
    auto_pivot = [float((xx * alpha).sum() / alpha.sum()), float(y.min() + .85 * (y.max() - y.min()))]
    frames = [44, 51, 59, 66, 74, 81, 89, 96]
    sheet = Image.new('RGB', (1200, 640), (218, 221, 229)); draw = ImageDraw.Draw(sheet)
    provenance = []
    for n, i in enumerate(frames):
        source = folder / f'joint_audit/neck_{i:03d}.png'
        image = neutral(source).resize((300, 300), Image.Resampling.LANCZOS)
        x0, y0 = n % 4 * 300, n // 4 * 320
        sheet.paste(image, (x0, y0)); draw.text((x0 + 7, y0 + 304), f'T{(i-44)/15:.2f} s', fill=(20, 20, 30))
        provenance.append({'frame': i - 44, 'source': str(source), 'sha256': sha(source)})
    sheet.save(folder / 'evidence/sequence.png')
    save(folder / 'evidence/sequence_provenance.json', provenance)
    report = {
        'schema': 'neck-follow-coordinate-solution/1', 'frozen_snapshot': freeze,
        'status': 'extra_head_translation_constraint_repaired_anatomical_pivot_unverified',
        'model': binding['model'], 'model_sha256': sha(binding['model']),
        'research': [
            {'url': 'https://github.com/tsunehimatoi/psd2live/blob/067ded459b6ed1b7e0d1566ce7b1fd04223bee06/algorithms/binding/src/neckV4/kotlin/io/github/psd2live/algorithms/binding/NeckV4Inputs.kt',
             'finding': 'Requires identical head/neck canvas pivot and common body/breath frame. The anatomical pivot is an input, not discovered from the CMO.'},
            {'url': 'https://github.com/852wa/Anime2.5DRig/blob/7ddbd9943ea3152561b3dc8348fd752c850f3e95/lib/rigger.js#L643',
             'finding': 'Automatic neckPivot uses alpha-weighted X and 85% of the neck alpha bounding-box height. This is an image-derived lower-neck control, not a skull-base detector.'},
            {'url': 'https://github.com/852wa/Anime2.5DRig/blob/7ddbd9943ea3152561b3dc8348fd752c850f3e95/lib/app.js#L1144',
             'finding': 'Its neck head-motion weight peaks at 0.55. Borrowing it unchanged does not enforce exact top attachment to the full head displacement.'},
            {'url': 'https://github.com/lTwTlol/Auto-live2D-beta/blob/2d67dcabd6ae62c51ea049336b44b5edb8b5b1c6/lib/rigger.js#L469',
             'finding': 'Derivative contains the same 85%-height neck anchor heuristic.'},
            {'url': 'https://docs.live2d.com/en/cubism-editor-manual/apply-3d-rotation-expression-settings/',
             'finding': 'Native rotation accepts canvas XY center and pre-rotation Z offset. Offset is authored input, not anatomical measurement.'},
            {'url': 'https://docs.live2d.com/en/cubism-editor-manual/glue/',
             'finding': 'Glue binds overlapping ArtMesh vertices, but does not identify a skull-base landmark.'}
        ],
        'automatic_anchor_trial': {'source': neck['image'], 'sha256': neck['image_sha256'],
            'source_alpha_gt8_bounds_inclusive': [int(x.min()), int(y.min()), int(x.max()), int(y.max())],
            'source_to_canvas': neck['native_to_body'], 'upstream_85_percent_pivot': auto_pivot,
            'existing_upper_joint_canvas': binding['joint_canvas'],
            'vertical_separation_px': auto_pivot[1] - binding['joint_canvas'][1],
            'adopted_as_occiput': False},
        'identified_local_defect': {
            'source': binding['source'], 'source_sha256': binding['source_sha256'],
            'cause': 'The whole head received an extra exposure-limiting translation while the neck upper edge did not.',
            'actual_cmo3_keyform_correction_fit_error_px': binding['source_correction_fit_error_px'],
            'maximum_unpaired_extra_translation_px': coordinates['max_unpaired_shift_before_px'],
            'scope': 'This identifies an inconsistency relative to the existing chosen pivot, not the unique cause of every visual neck defect.'},
        'coordinate_workflow': [
            'Read the real CMO3 vertex/keyform coordinates, parent GUIDs and actual Core geometry, with source hashes.',
            'Use a common body/breath parent. Keep the upper head/neck attachment distinct from the lower neck/collar attachment.',
            'Read the existing whole-head extra translation, rotate it from head-local into the common frame, and give the neck top the same displacement.',
            'Locate neutral neck/collar overlap using actual triangles and native atlas alpha. Freeze every vertex supporting those contact triangles.',
            'Interpolate the upper-neck correction by height above the protected collar region. Preserve the complete head including hair, ears and ornaments.',
            'Verify intermediate runtime parameter values, body/breath combinations, protected collar vertices, mesh inversions and actual pictures.'
        ],
        'formula': {'common_delta': 'R_head_Z(q) * delta_existing_head_local(q)',
                    'neck': 'p_new = p_rest + clamp((fixed_collar_y-p_y)/(fixed_collar_y-top_y),0,1) * common_delta',
                    'spatial_limit': 'Do not subtract coordinates from unrelated local spaces. A non-affine parent requires pointwise mapping rather than a single affine inverse.',
                    'rectangle_limit': 'An upper-edge translation repairs a parallelogram only when its opposing edges are already parallel and equally wide. It cannot fix arbitrary trapezoids or identify anatomy.'},
        'actual_verification': {k: v for k, v in coordinates.items() if k not in ['states_detail', 'textures', 'schema']},
        'collar_protection': binding['collar_protection'],
        'coverage': {k: coverage[k] for k in ['neck_cap_samples', 'min_neck_cap_opaque_covered_fraction', 'collar_samples', 'min_collar_overlap_retained_fraction']},
        'source_pixels_unchanged': all(v['unchanged'] for v in coordinates['textures']),
        'unchanged_non_neck_sources': len(binding['unchanged_sources']),
        'interpolation': {'neck_mesh_key_count': 81, 'head_xy_keyforms_changed': False,
                          'note': 'These are additional neck compensation keys, not new direction images. This does not establish whether 25 direction images are needed.'},
        'deepseek_visual_review': {'images_sent': 8, 'answer': str(folder / 'visual_review/answer.json'),
            'opinions': [{'pose': p['pose'], 'preferred': p['preferred'], 'confidence': p['confidence']} for p in ds['pairs']],
            'anatomical_pivot_confirmed': ds['anatomical_pivot_confirmed'],
            'assessment': 'Three same and one uncertain. This is not visual proof of improved anatomy or sub-pixel measurement, despite precision wording in the model answer.'},
        'codex_second_review': {'paired_images': 'Visible differences are small; no obvious new collar split is apparent in the inspected comparison. A straight neck segment and hard jaw intersection remain in some poses. Do not certify naturalness.',
            'native_editor': 'Actual native Editor captured neutral, down-pitch and combined extrema, then restored v18. Full-body captures establish native opening/playback, not neck-detail acceptance.',
            'continuous_samples': 'Pending inspection of the newly packaged eight chronological actual frames.',
            'anatomical_pivot_confirmed': False},
        'earlier_failed_candidate': {'folder': str(rig / 'native_neck_follow_v21'),
            'issue': 'Full-height interpolation moved collar-supporting vertices; minimum collar overlap fell to 0.9293. v22 freezes those vertices and restores the original 0.9951 coverage.'},
        'remaining': 'True hidden skull-base depth is not identifiable from these frontal 2D deformers alone. The retained 40px front-plane offset is explicitly an engineering prior. A calibrated semantic character template or additional reliable spatial evidence is needed to call the pivot anatomical.',
        'source_depth_prior_px': binding['native_depth_prior_px'], 'anatomical_depth_measured': False,
        'user_acceptance': False, 'promoted_as_art_accepted': False, 'frozen_documents_modified': False
    }
    save(report_path, report)
    save(folder / 'quality_decision.json', {'status': report['status'], 'report': str(report_path),
          'report_sha256': sha(report_path), 'mechanical_correction_verified': True,
          'anatomical_pivot_verified': False, 'naturalness_accepted': False, 'user_acceptance': False})
    plan_path = rig / 'config/active_goal_plan.json'
    plan = read(plan_path)
    if plan['frozen_snapshot'] != freeze:
        raise ValueError('Do not restamp an old goal plan')
    plan['neck_extra_translation_experiment'] = {'candidate': binding['model'], 'model_sha256': sha(binding['model']),
        'report': str(report_path), 'status': report['status'], 'promoted_as_art_accepted': False}
    item = next(i for i in plan['requirements'] if i['id'] == 'head_neck_hair')
    item['status'] = 'extra_head_translation_repaired_in_v22_anatomical_art_acceptance_pending'
    item['evidence'].append(str(report_path))
    item['remaining'] = report['remaining']
    plan['last_goal_turn_classification'] = 'progress'
    save(plan_path, plan)
    save(rig / 'config/26_neck_follow_research_receipt.json', {'frozen_snapshot': freeze, 'report': str(report_path),
          'report_sha256': sha(report_path), 'tools': [{'path': str(ROOT / 'tools' / n), 'sha256': sha(ROOT / 'tools' / n)}
             for n in ['bind_neck_follow_head_shift.py', 'review_neck_follow_head_shift.py', 'capture_neck_follow_editor.py', 'record_neck_follow_solution.py']],
          'snapshot_timing': 'Post-run implementation snapshot; earlier plans and failed verification retained.'})
    print(json.dumps({'report': str(report_path), 'status': report['status']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
