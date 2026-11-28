"""Rebuild one calibrated character in Cubism from its approved PSD in a fresh run."""
import argparse
import re
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

from audit_native_face_phase import capture_editor
from capture_neck_roll_editor import open_model
from cubism_doc_api import ModelDocument
from front_native_rig_stage import body, connect, plan, static_review
from frozen_docs import verify_frozen_docs
from import_front_rig import build
from prepare_head_neck_depth_candidate import api
from psd_workflow import ROOT, read, sha, under, write
from run_native_face_phase import run as generate_face


def artifact(path):
    return {'path': str(path), 'sha256': sha(path)}


def execution_code():
    names=('run_character_binding','import_front_rig','front_native_rig_stage','cubism_bootstrap','cubism_compact_mesh',
           'cubism_native_body_ops','cubism_native_autoface_ops','cubism_live_editor_ops','run_native_face_phase',
           'cubism_native_hierarchy','cubism_doc_api','cubism_authoring_ops','cubism_native_export','cubism_physics_import',
           'bind_front_hair_follow','redo_front_back_hair','bind_front_hair_sway','bind_fresh_hair_motion',
           'bind_front_eye_controls','bind_fresh_native_controls','bind_front_expressions','bind_fresh_native_expressions',
           'character_binding_motion','character_binding_verification','character_binding_secondary','audit_character_complete',
           'audit_native_face_phase','audit_front_hair_follow','audit_front_collar_attachment','audit_rear_hair_direction',
           'audit_front_sway_yaw','audit_fresh_hair_motion','audit_fresh_native_expressions','audit_front_expressions',
           'preview_project_nine_view_rig','record_binding_visual_review')
    return {name+'.py':sha(ROOT/'tools'/(name+'.py')) for name in names}


def visual_gate(stage, model, directory, images):
    """Codex's built-in image reviewer supplies a decision against this run's raw frames."""
    audit = directory/'audit.json'
    request = {'stage': stage, 'model': artifact(model), 'audit': artifact(audit),
               'inputs': [artifact(directory/i) for i in images], 'frozen_snapshot': verify_frozen_docs()}
    plan(directory/'review_request.json', request)
    print(f'Reviewing {stage}: {directory}', flush=True)
    decision = directory/'review.json'
    while not decision.exists():
        time.sleep(1)
    review = read(decision)
    if (review['stage'] != stage or review['status'] != 'passed' or review['model_sha256'] != sha(model)
            or review['request_sha256'] != sha(directory/'review_request.json') or not review['raw_frame_reviewed']
            or review['audit'] != artifact(audit) or review['imagegen']['tool'] != 'image_gen.imagegen'
            or review['imagegen']['inputs'] != request['inputs'] or review['frozen_snapshot'] != verify_frozen_docs()):
        raise ValueError('Visual review did not release this exact stage: '+stage)
    for item in [*request['inputs'], review['imagegen']['output']]:
        if artifact(under(item['path'], directory)) != item:
            raise ValueError('Visual evidence changed')
    return decision


class BindingRun:
    def __init__(self, recipe, run_id):
        self.profile = read(recipe)
        self.rig = under(recipe.parent.parent, ROOT/'workspace')
        if (self.rig.name != 'rigging' or recipe.parent != self.rig/'config'
                or not re.fullmatch(r'[a-zA-Z0-9_-]{1,30}', run_id)):
            raise ValueError('Expected a character recipe and a portable run ID')
        self.docs = verify_frozen_docs()
        if self.docs != self.profile['frozen_snapshot']:
            raise ValueError('Calibrated recipe has stale project requirements')
        self.run_id = run_id
        self.config = self.rig/'config'/('batch_'+run_id)
        self.front = self.rig/('native_autoface_'+run_id)
        self.config.mkdir(exist_ok=False)
        if self.front.exists():
            raise FileExistsError(self.front)
        self.inputs = {}
        for name, item in self.profile['inputs'].items():
            path = under(ROOT/item['path'], ROOT)
            if sha(path) != item['sha256']:
                raise ValueError('Changed recipe input '+name)
            self.inputs[name] = path
        self.started = time.time()
        self.records = []
        self.implementation = execution_code()
        plan(self.config/'start.json', {'recipe': artifact(recipe), 'run_id': run_id,
             'frozen_snapshot': self.docs, 'started_unix': self.started, 'source': artifact(self.inputs['psd']),
             'implementations':self.implementation,
             'comparison_reference':artifact(self.rig/'config/front_baseline_comparison_v1.json')})

    def record(self, name, model):
        if self.docs != verify_frozen_docs():
            raise ValueError('Frozen documents changed during binding')
        if self.implementation != execution_code():
            raise ValueError('Binding implementation changed after this run started')
        self.records.append({'step': name, 'model': artifact(model), 'elapsed_sec': round(time.time()-self.started, 2)})
        write(self.config/'progress.json', self.records)
        print(name, model.name, flush=True)

    def calibrated(self, name, **values):
        cfg = read(self.inputs[name])
        cfg.update(values)
        cfg['frozen_snapshot'] = self.docs
        return plan(self.config/(name+'.json'), cfg)

    def static(self):
        manifest, review = self.inputs['manifest'], self.inputs['psd_review']
        if Path(read(manifest)['psd']).resolve() != self.inputs['psd']:
            raise ValueError('The layer manifest must point to the selected PSD')
        cfg = self.calibrated('static', manifest=str(manifest), manifest_sha256=sha(manifest),
                  psd_review=str(review), psd_review_sha256=sha(review), out='rigging/'+self.front.name,
                  registered_meshes=self.profile['registered_meshes'])
        build(cfg)
        self.record('PSD import', self.front/'import/FrontImported.cmo3')
        generated = body(self.config, self.front/'FrontPrepared.cmo3', 'auto_deformers', 'native_body_deformer_receipt.json',
                         verified_categories=self.profile.get('verified_categories',{}))
        doc=ModelDocument(generated)
        for obj in doc.sources:
            if 'DeformerSource' in obj.tag:
                for _,form in doc.forms(obj):
                    coords=doc.field(form,'positions')
                    if coords is not None and not np.isfinite(np.fromstring(coords.text,sep=' ')).all():
                        raise ValueError('Nonfinite native deformer at creation: '+doc.source_id(obj))
        cfg = plan(self.config/'face_create.json', {'phase':'create','source':str(generated),
                   'source_sha256':sha(generated),'frozen_snapshot':self.docs})
        open_model(generated)
        api({'op':'extension','action':'native_autoface','phase':'create','spec':str(cfg)})
        model = connect(self.config, self.front)
        self.record('Native body and facial hierarchy', model)
        dest = self.config/'static_review'
        static_review(self.config, self.front, dest)
        decision = visual_gate('static', model, dest, ['imagegen_input.png'])
        return model, decision

    def face(self, phase, source, previous):
        cfg = self.calibrated(phase, source=str(source), source_sha256=sha(source),
                  creation_receipt_sha256=sha(self.front/'native_create_receipt.json'),
                  **{'static_review' if phase=='cardinals' else 'cardinal_review':artifact(previous)})
        native = generate_face(cfg)
        model = Path(native['model']['path'])
        self.record('Native face '+phase, model)
        dest = self.config/(phase+'_review')
        subprocess.run([sys.executable,'-B',str(ROOT/'tools/audit_native_face_phase.py'),str(cfg),str(dest),
                        '--center','640','243','--scale','11.3','--port','48214'], check=True)
        decision = visual_gate(phase, model, dest, ['imagegen_input.png'])
        return model, decision

    def run(self):
        model, decision = self.static()
        for phase in ('cardinals','corners'):
            model, decision = self.face(phase, model, decision)
        from character_binding_motion import bind_and_verify
        bind_and_verify(self, model, decision)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recipe',type=Path)
    parser.add_argument('run_id')
    args = parser.parse_args()
    BindingRun(args.recipe.resolve(),args.run_id).run()
