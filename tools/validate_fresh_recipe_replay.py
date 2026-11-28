"""Allow exact recorded mouth recipes on a proven equivalent same-character source.

This separate replay path preserves the normal requirement for a current visual
rejection when authoring a new repair. It never fabricates a rejection or review.
"""
from pathlib import Path
from deepseek_workflow_driver import read, sha
from frozen_docs import verify_frozen_docs
from verify_fresh_replay_source import verify


RECIPES = {
    'mouth_transition': ('ds_fresh_mouth_repair_v9/mouth_repair_spec.json', 'native_expressions_fresh_v8', 'native_expressions_fresh_replay_v9'),
    'mouth_contour': ('ds_fresh_mouth_alignment_v10/spec.json', 'native_expressions_fresh_v9', 'native_expressions_fresh_replay_v10'),
}


def validate(cfg, operation):
    source = Path(cfg['source']).resolve(); output = Path(cfg['output']).resolve()
    rig = source.parent.parent; plan_relative, reference_folder, output_name = RECIPES[operation]
    complete=source.parent.name.startswith('native_expressions_fresh_complete_')
    if complete:output_name=output_name.replace('_replay_','_complete_')
    source_prefix='native_expressions_fresh_complete_' if complete else 'native_expressions_fresh_replay_'
    if rig.name != 'rigging' or output.parent != rig or output.name != output_name or not source.parent.name.startswith(source_prefix):
        raise ValueError('Replay outside this same character expression branch')
    expected = rig / 'config' / plan_relative
    reference = cfg['recorded_recipe_replay']
    if Path(reference['spec']).resolve() != expected or sha(expected) != reference['spec_sha256']:
        raise ValueError('Only the registered exact previous DS recipe can be replayed')
    old = read(expected); freeze = verify_frozen_docs()
    if old['frozen_snapshot'] != freeze or cfg['frozen_snapshot'] != freeze or old['settings'] != cfg['settings']:
        raise ValueError('Replay settings/frozen requirements differ from the recorded recipe')
    old_source = Path(old['source'])
    if old_source.parent != rig / reference_folder or sha(old_source) != old['source_sha256']:
        raise ValueError('Recorded recipe source changed')
    old_review_path = old_source.parent / 'codex_secondary_review.json'; old_review = read(old_review_path)
    if old_review['pass_for_model']:
        raise ValueError('The recorded repair must address an actually rejected historical source')
    if sha(source) != cfg['source_sha256']:
        raise ValueError('Current replay source changed')
    proof = verify(old_source, source)
    return {'operation': operation, 'original_spec': str(expected), 'original_spec_sha256': sha(expected),
            'historical_rejection': str(old_review_path), 'historical_rejection_sha256': sha(old_review_path),
            'equivalent_source': proof, 'new_visual_repair_attempt': False,
            'reason': 'Exact known recipe replay, not authoring another visual correction.',
            'current_visual_approval': False, 'user_acceptance': False}
