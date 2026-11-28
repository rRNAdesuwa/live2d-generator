"""Create one new stage plan for an explicitly selected, reviewed project baseline."""
import argparse
import shutil
from pathlib import Path

from audit_native_face_phase import record
from cubism_native_export import ROOT, sha
from frozen_docs import verify_frozen_docs
from integrate_native_face_keys import read, verified


UPSTREAM = {
    'corners': ('cardinals', 'passed'),
    'integration': ('corners', 'passed'),
    'eye_mouth': ('integration', 'passed_for_control_rework'),
    'motion': ('eye_mouth', 'passed'),
}


def artifact(path):
    return {'path': str(path), 'sha256': sha(path)}


def stage_plan(profile, destination, stage, model, review_path):
    profile = profile.resolve()
    destination = destination.resolve()
    rig = profile.parent.parent.parent
    config = rig/'config'
    if (rig.name != 'rigging' or not rig.is_relative_to(ROOT/'workspace')
            or destination.parent != config or not destination.name.startswith('native_workflow_')):
        raise ValueError('Expected the project profile and a fresh directory under the same rigging/config')
    selection = read(profile)
    if selection['schema'] != 'cubism-native-replay-profile/1':
        raise ValueError('Expected an explicit project replay profile')
    freeze = verify_frozen_docs()
    template = verified(selection['templates'][stage])
    prior = read(template)
    key = destination.name.removeprefix('native_workflow_')
    if not key or not all(c.isascii() and (c.isalnum() or c in '_-') for c in key):
        raise ValueError('Use a portable workflow version name')
    model_dir = rig/f'native_autoface_{key}_{stage}'
    plan_path = destination/f'{stage}.json'
    if model_dir.exists() or plan_path.exists():
        raise FileExistsError('Select a new workflow or stage version')

    if stage == 'cardinals':
        if destination.exists() or model or review_path:
            raise ValueError('Start the replay in a fresh workflow directory')
        static = verified(selection['static_model'])
        creation = verified(selection['creation_receipt'])
        if static.parent.parent != rig or prior['source_sha256'] != sha(static):
            raise ValueError('The calibrated template and static source belong to different versions')
        destination.mkdir()
        record(destination/'run.json', {'profile': artifact(profile), 'frozen_snapshot': freeze})
        model_dir.mkdir()
        model = model_dir/static.name
        shutil.copyfile(static, model)
        shutil.copyfile(creation, model_dir/'native_create_receipt.json')
        if sha(model) != selection['static_model']['sha256']:
            raise ValueError('Copied static source failed its hash check')
        prior['source'] = str(model)
        prior['creation_receipt_sha256'] = sha(creation)
        prior['static_source'] = selection['static_model']
    else:
        if model is None or review_path is None:
            raise ValueError('The reviewed model and its review are required')
        started = read(destination/'run.json')
        if started['profile'] != artifact(profile) or started['frozen_snapshot'] != freeze:
            raise ValueError('The profile or frozen docs changed during this replay')
        model, review_path = model.resolve(), review_path.resolve()
        if model.parent.parent != rig or not review_path.is_relative_to(destination):
            raise ValueError('Use reviewed upstream evidence from this project run')
        review = read(review_path)
        expected = UPSTREAM[stage]
        if (review['stage'], review['status']) != expected or review['model_sha256'] != sha(model):
            raise ValueError('The upstream stage has not passed on this model')
        if stage == 'corners':
            # Both face phases use the same version folder and create receipt.
            prior['source'] = str(model)
            prior['source_sha256'] = sha(model)
            prior['creation_receipt_sha256'] = sha(model.with_name('native_create_receipt.json'))
            prior['cardinal_review'] = artifact(review_path)
        else:
            prior['face' if stage == 'integration' else 'source'] = artifact(model)
            prior['review'] = artifact(review_path)
            prior['output'] = str(model_dir)
            if stage == 'integration':
                prior['face_targets'] = read(verified(review['audit']))['source_integrity']['targets']

    for name in ('repeat_of', 'prior_attempt_review', 'change_from'):
        prior.pop(name, None)
    prior['plan_template'] = artifact(template)
    prior['frozen_snapshot'] = freeze
    if verify_frozen_docs() != freeze:
        raise ValueError('Frozen requirements changed while preparing this stage')
    record(plan_path, prior)
    return plan_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('stage', choices=('cardinals', *UPSTREAM))
    parser.add_argument('--model', type=Path)
    parser.add_argument('--review', type=Path)
    args = parser.parse_args()
    print(stage_plan(args.profile, args.destination, args.stage, args.model, args.review))
