"""Bounded native cloth subdivision and image-based material selection by DeepSeek.

Produces a candidate mapping and actual composites. It cannot edit asset pixels,
export a delivery PSD, bind a model, or declare artistic/user acceptance.
"""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import psutil

from PIL import Image

from deepseek_workflow_driver import ROOT, STRING, function, image_part, read, save, sha
from deepseek_bounded_tool_loop import run
from frozen_docs import verify_frozen_docs
from psd_workflow import request
from review_native_pose_layers import composite

SELECTION = {'type': 'object', 'additionalProperties': False, 'properties': {
    'source_id': STRING, 'slot': STRING, 'draw_order': {'type': 'integer'},
    'observed_semantic': STRING, 'reason': STRING},
    'required': ['source_id', 'slot', 'draw_order', 'observed_semantic', 'reason']}
EXCLUSION = {'type': 'object', 'additionalProperties': False,
             'properties': {'source_id': STRING, 'reason': STRING},
             'required': ['source_id', 'reason']}
TOOLS = [
    function('subdivide_cloth', 'Run the registered native SeeThrough depth/LaMa split once for an actual cloth part; return BOTH unscaled candidate images. Depth order is not semantic proof.',
             {'source_id': STRING, 'reason': STRING}),
    function('inspect_material', 'Return actual RGBA cropped to alpha bounds on black and white, without scaling. Coordinates and provenance are returned.',
             {'source_ids': {'type': 'array', 'items': STRING}}),
    function('preview_selection', 'Select unique native sources for unique slots, bottom-to-top order. Return actual registered composite and head crop. This is QA only, not imported model artwork.',
             {'layers': {'type': 'array', 'items': SELECTION},
              'exclusions': {'type': 'array', 'items': EXCLUSION},
              'missing': {'type': 'array', 'items': STRING}, 'reason': STRING}),
    function('record_selection_review', 'Record visual assessment of the most recent composite. Mapping remains a candidate for Codex; no binding is performed.',
             {'decision': {'type': 'string', 'enum': ['candidate', 'incomplete']},
              'observed_composite': STRING, 'head_neck_hair_join': STRING,
              'skirt_legs_order': STRING, 'remaining_problems': {'type': 'array', 'items': STRING}}),
]


class Stage:
    def __init__(self, project, approval, prior_state=None, feedback=None):
        self.project = project
        self.freeze = verify_frozen_docs()
        self.approval = read(approval)
        if self.approval.get('pass_for_mapping') is not True or self.approval['frozen_snapshot'] != self.freeze:
            raise ValueError('Current actual native layers need Codex secondary review before this stage')
        manifest = Path(self.approval['layer_manifest'])
        if not manifest.is_relative_to(project) or sha(manifest) != self.approval['layer_manifest_sha256']:
            raise ValueError('Native layer evidence changed')
        self.manifest = read(manifest)
        receipt_path = Path(self.manifest['receipt'])
        if sha(receipt_path) != self.manifest['receipt_sha256']:
            raise ValueError('Native split receipt changed')
        self.receipt = read(receipt_path)
        if self.receipt['status'] != 'completed' or self.receipt['frozen_snapshot'] != self.freeze:
            raise ValueError('Native split is not current and complete')
        if sha(self.receipt['input'])!=self.receipt['input_sha256']:raise ValueError('Original reference changed')
        registered={}
        receipts=[self.receipt]
        for extra in self.manifest.get('additional_receipts',[]):
            rp=Path(extra['path'])
            if not rp.is_relative_to(project) or sha(rp)!=extra['sha256']:raise ValueError('Additional native receipt changed')
            rec=read(rp)
            if rec['status']!='completed' or rec['frozen_snapshot']!=self.freeze or rec['input_sha256']!=self.receipt['input_sha256']:raise ValueError('Additional native source is incompatible')
            receipts.append(rec)
        for rec in receipts:
            for group in rec['groups']:
                for part in group['parts']:
                    registered[part['native_path']]=(part['native_sha256'],group['group_to_body'])
        for row in self.manifest['layers']:
            if registered.get(row['source'])!=(row['source_sha256'],row['group_to_body']):raise ValueError('Layer source or frame is not registered in the native receipts')
        self.split = receipt_path.parent
        self.session = project / 'processed/config/ds_material_selection'
        previous=None
        self.feedback_path=feedback
        if prior_state is not None:
            if not prior_state.is_relative_to(project/'processed/config') or feedback is None or not feedback.is_relative_to(project/'processed/config'):
                raise ValueError('Revision needs a project-local previous state and actual secondary feedback')
            previous=read(prior_state);revision=previous.get('revision',1)+1;review=read(feedback)
            if previous['frozen_snapshot']!=self.freeze or review['frozen_snapshot']!=self.freeze or revision>3:
                raise ValueError('Changed requirements or three material review rounds exhausted')
            if not previous['previews'] or review['candidate_sha256']!=sha(previous['previews'][-1]):
                raise ValueError('Feedback does not address the last actual candidate')
            self.session=project/('processed/config/ds_material_selection_r'+str(revision).zfill(2))
        self.session.mkdir(parents=True, exist_ok=True)
        self.state_path = self.session / 'state.json'
        if previous is not None and not self.state_path.exists():
            previous.update(status='revision_pending',revision=revision,prior_state=str(prior_state),prior_state_sha256=sha(prior_state),feedback=str(feedback),feedback_sha256=sha(feedback),user_acceptance=False)
            previous.pop('review',None)
            save(self.state_path,previous)
        self.state = read(self.state_path) if self.state_path.exists() else {
            'status': 'selection_pending', 'frozen_snapshot': self.freeze,
            'receipt_sha256': sha(receipt_path), 'previews': [], 'subdivision_attempts': [],
            'sources': self.manifest['layers'], 'user_acceptance': False}
        if self.state['frozen_snapshot'] != self.freeze or self.state['receipt_sha256'] != sha(receipt_path):
            raise ValueError('Selection stage evidence changed')
        self.done = False

    def persist(self):
        save(self.state_path, self.state)

    def sources(self):
        rows = {r['id']: r for r in self.state['sources']}
        for row in rows.values():
            if sha(row['source']) != row['source_sha256']:
                raise ValueError('Actual asset changed')
        return rows

    def images_for(self, rows, backgrounds=('checker',)):
        images = []
        folder = self.session / 'actual_materials'
        folder.mkdir(exist_ok=True)
        for row in rows:
            picture = Image.open(row['source']).convert('RGBA')
            bbox = picture.getchannel('A').getbbox()
            if bbox:
                box = [max(0, bbox[0]-10), max(0, bbox[1]-10), min(picture.width, bbox[2]+10), min(picture.height, bbox[3]+10)]
            else:
                box = [0, 0, picture.width, picture.height]
            for bg in backgrounds:
                dest = folder / (row['id'].replace('/', '_').replace(' ', '_') + '_' + bg + '.png')
                if not dest.exists():
                    composite(picture.crop(tuple(box)), bg).save(dest)
                images.append({'label': row['id'] + '; actual unscaled crop ' + str(box) + '; background ' + bg,
                               'path': str(dest)})
        return images

    def execute(self, name, args):
        if verify_frozen_docs() != self.freeze:
            raise ValueError('Frozen rules changed')
        rows = self.sources()
        images = []
        if name == 'subdivide_cloth':
            ident = args['source_id']
            if ident not in ['g0/bottomwear', 'g0/topwear', 'g0/handwear'] or ident not in rows:
                raise ValueError('Only the listed current native cloth parts can be subdivided')
            if ident in self.state['subdivision_attempts']:
                raise ValueError('This native attempt already exists; inspect it rather than resubmit')
            queue = request('/queue')
            if queue.get('queue_running') or queue.get('queue_pending'):
                raise ValueError('GPU queue occupied')
            for process in psutil.process_iter(['pid','cmdline']):
                line=' '.join(process.info['cmdline'] or [])
                if any(script in line for script in ['split_single_front_native.py','inference_psd.py','run_seethrough.py','subdivide_native_part.py']):
                    raise ValueError('Another native inference process is alive: '+str(process.pid))
            part = ident.split('/', 1)[1]
            out = self.split / 'subdivision' / part
            if out.exists():
                raise ValueError('A native subdivision already exists; preserve and inspect it')
            self.state['subdivision_attempts'].append(ident)
            self.state.update(status='native_subdivision_running', subdivision_reason=args['reason'])
            self.persist()
            command = [sys.executable, '-B', str(ROOT / 'tools/subdivide_native_part.py'),
                       '--run', str(self.project), '--variant', 'base_open', '--part', part]
            log = self.session / ('subdivide_' + part + '.log')
            with log.open('x', encoding='utf-8') as stream:
                process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                self.state['process_id'] = process.pid
                self.persist()
                code = process.wait()
            if code:
                self.state['status'] = 'native_subdivision_failed'
                self.persist()
                raise RuntimeError('Native subdivision failed; no automatic resubmission: ' + str(log))
            rp = out / 'execution-receipt.json'
            rec = read(rp)
            if rec['status'] != 'native_candidates_generated_needs_visual_review':
                raise ValueError('Native subdivision has no complete candidates')
            candidates = []
            for entry in rec['outputs']:
                source = ROOT / entry['full']
                if sha(source) != entry['full_sha256']:
                    raise ValueError('Native candidate changed')
                row = {'id': ident + '/cluster_' + str(entry['cluster']), 'source': str(source),
                       'source_sha256': sha(source), 'source_kind': 'native_depth_lama_subdivision',
                       'group_to_body': rows[ident]['group_to_body'], 'parent_id': ident,
                       'parent_source_sha256': rows[ident]['source_sha256'],
                       'subdivision_receipt': str(rp), 'subdivision_receipt_sha256': sha(rp),
                       'depth_median': entry['depth_median'], 'semantic_role': 'pending_actual_image_review'}
                candidates.append(row)
            self.state['sources'] += candidates
            self.state['status'] = 'selection_pending'
            result = {'native_candidates': candidates, 'notice': 'Observe images. Near/far depth is not itself front/back cloth identification.'}
            images = self.images_for(candidates, ('checker', 'black'))
        elif name == 'inspect_material':
            if not 1 <= len(args['source_ids']) <= 6:
                raise ValueError('Inspect one to six known sources')
            selected = [rows[x] for x in args['source_ids']]
            result = {'actual_sources': selected}
            images = self.images_for(selected, ('white', 'black'))
        elif name == 'preview_selection':
            if len(self.state['previews']) >= 3:
                raise ValueError('Three candidate layouts retained; record unresolved issues')
            selected = args['layers']
            source_ids = [x['source_id'] for x in selected]
            slots = [x['slot'] for x in selected]
            excluded = [x['source_id'] for x in args['exclusions']]
            if not selected or len(set(source_ids)) != len(source_ids) or len(set(slots)) != len(slots):
                raise ValueError('Each slot and selected native source must be unique')
            if sorted(source_ids + excluded) != sorted(rows):
                raise ValueError('Cover every actual source exactly once, either selected or excluded with reason')
            if 'g0/head' in source_ids:
                raise ValueError('Intermediate whole head cannot be used as a model layer')
            if not args['missing'] and not {'face', 'neck', 'hair_front', 'hair_back', 'iris', 'eye_white', 'lash', 'mouth', 'skirt_front', 'skirt_back'} <= set(slots):
                raise ValueError('Required semantic slots absent; explicitly record missing material')
            items = []
            preview = Image.new('RGBA', (1280, 1280))
            for chosen in sorted(selected, key=lambda x: x['draw_order']):
                if not chosen['slot'] or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in chosen['slot']):
                    raise ValueError('Stable lowercase ASCII slot required')
                if not 0 <= chosen['draw_order'] <= 1000:
                    raise ValueError('Draw order outside supported range')
                row = rows[chosen['source_id']]
                picture = Image.open(row['source']).convert('RGBA')
                if not picture.getchannel('A').getbbox():
                    raise ValueError('Empty layer cannot fill a semantic slot')
                tr = row['group_to_body']; factor = tr['scale']; tx, ty = tr['translation']
                registered = picture.transform(preview.size, Image.Transform.AFFINE,
                    (1/factor, 0, -tx/factor, 0, 1/factor, -ty/factor), resample=Image.Resampling.BICUBIC)
                preview.alpha_composite(registered)
                items.append({**chosen, **row, 'sha256': row['source_sha256'], 'native_to_body': tr})
            byslot = {x['slot']: x for x in items}
            if 'skirt_front' in byslot and 'skirt_back' in byslot:
                back, front = byslot['skirt_back']['draw_order'], byslot['skirt_front']['draw_order']
                for slot in ['legwear', 'footwear']:
                    if slot in byslot and not back < byslot[slot]['draw_order'] < front:
                        raise ValueError('Required order: back skirt, legs/shoes, front skirt')
            folder = self.session / ('preview_' + str(len(self.state['previews'])+1).zfill(2))
            folder.mkdir(exist_ok=False)
            path = folder / 'composite_checker.png'
            composite(preview, 'checker').save(path)
            head_group = next(g for g in self.receipt['groups'] if g['group'] == 1)
            body_group = next(g for g in self.receipt['groups'] if g['group'] == 0)
            s = body_group['source_to_group']['scale']; tx, ty = body_group['source_to_group']['translation']
            x0, y0, x1, y1 = head_group['crop_xyxy']
            rect = [max(0, round(x0*s+tx)), max(0, round(y0*s+ty)), min(1280, round(x1*s+tx)), min(1280, round(y1*s+ty))]
            head = folder / 'head_and_neck_checker.png'
            composite(preview.crop(tuple(rect)), 'checker').save(head)
            candidate = {'schema': 'native-material-selection-candidate/1', 'frozen_snapshot': self.freeze,
                'layers': items, 'exclusions': args['exclusions'], 'missing': args['missing'],
                'reason': args['reason'], 'preview': str(path), 'preview_sha256': sha(path),
                'source_pixels_modified': False, 'preview_resampling_only': True,
                'registered_delivery_psd': False, 'art_accepted': False, 'user_acceptance': False}
            manifest_path = folder / 'selection.json'
            save(manifest_path, candidate)
            self.state['previews'].append(str(manifest_path))
            self.state['status'] = 'composite_review_pending'
            result = {'candidate': str(manifest_path), 'layers': len(items), 'missing': args['missing'],
                      'notice': 'Actual QA composite only. Coordinate alignment does not prove anatomical occiput location.'}
            images = [{'label': 'Actual material composite in common body coordinates', 'path': str(path)},
                      {'label': 'Actual head, neck and upper torso crop at common canvas resolution', 'path': str(head)}]
        elif name == 'record_selection_review':
            if self.state['status'] != 'composite_review_pending':
                raise ValueError('Preview actual material assembly first')
            candidate_path = Path(self.state['previews'][-1]); candidate = read(candidate_path)
            if candidate['missing'] and args['decision'] != 'incomplete':
                raise ValueError('Missing parts require an incomplete result')
            result = {'schema': 'ds-native-material-selection-review/1', 'frozen_snapshot': self.freeze,
                'candidate': str(candidate_path), 'candidate_sha256': sha(candidate_path), **args,
                'reviewer': 'DeepSeek actual tool workflow', 'codex_secondary_review': 'pending',
                'dynamic_motion_checked': False, 'anatomical_pivot_verified': False, 'user_acceptance': False}
            path = self.session / 'selection_review.json'
            if path.exists():
                raise ValueError('Review already exists; preserve it')
            save(path, result)
            self.state.update(status='pending_codex_material_review', review=str(path))
            self.done = True
        else:
            raise ValueError('Unknown bounded selection tool')
        self.persist()
        return result, images


def main(project, approval, prior_state=None, feedback=None):
    stage = Stage(project, approval, prior_state, feedback)
    rules = '\n\n'.join((ROOT / name).read_text(encoding='utf-8-sig') for name in ['AGENTS.md', 'TOOL.md', 'LAYER.md', 'RIGGING.md'])
    plan = {'schema': 'ds-material-selection-execution/1', 'frozen_snapshot': stage.freeze,
            'approval': str(approval), 'approval_sha256': sha(approval),
            'tools': [{'path': str(ROOT/'tools'/name), 'sha256': sha(ROOT/'tools'/name)} for name in
                      ['deepseek_material_selection_driver.py', 'deepseek_bounded_tool_loop.py',
                       'deepseek_workflow_driver.py', 'subdivide_native_part.py']], 'user_acceptance': False}
    if prior_state is not None:plan.update(prior_state=str(prior_state),prior_state_sha256=sha(prior_state),secondary_feedback=str(feedback),secondary_feedback_sha256=sha(feedback))
    text = ('继续你对新角色实际拆层的审核。选择真实素材并排好图层，必要时调用原生深度/LaMa细分。'
        '裙前后必须独立。不要按灰色删内容，也不要把深度远近自动当衣料语义。'
        '完整head是中间参考，不能进模型。全身与头部使用回执中的相似变换，不能手动造像素。'
        '每个源仅选一次；成对眼睛、眉、手臂和腿可先用整张原生PNG，之后用不相交网格。'
        '只输出候选映射，实际查看合成后再记录意见；缺件明确incomplete，不冒称动态或枕骨位置正确。'
        '这些slot沿用现有导入语义：face、neck、hair_front、hair_back、headwear、iris、brow、eye_white、lash、ears、ear_accessory、nose、mouth、neckwear、topwear、handwear、legwear、footwear、skirt_front、skirt_back。不存在的器官/附件可排除。'
        '\n原有DS逐层意见：' + json.dumps(read(project/'processed/config/ds_native_layer_review.json'), ensure_ascii=False)
        + '\nCodex二审：' + json.dumps(stage.approval, ensure_ascii=False)
        + '\n源清单：' + json.dumps(stage.state['sources'], ensure_ascii=False))
    content = [{'type': 'text', 'text': text}]
    content += [{'type':'text','text':'Actual original Qwen image for semantic and occlusion comparison; reference only, never a layer.'},image_part(stage.receipt['input'])]
    if feedback is not None:
        correction=read(feedback)
        content += [{'type':'text','text':'Revise only actual issues found in secondary review. Preserve every earlier native attempt.\n'+json.dumps(correction,ensure_ascii=False)}]
        for im in correction.get('images',[]):
            if sha(im['path'])!=im['sha256']:raise ValueError('Secondary evidence changed')
            content += [{'type':'text','text':im['label']},image_part(im['path'])]
        last=read(stage.state['previews'][-1])
        content += [{'type':'text','text':'Previous candidate and actual composite: '+json.dumps(last,ensure_ascii=False)},image_part(last['preview'])]
    for item in stage.images_for(stage.state['sources']):
        content += [{'type': 'text', 'text': item['label']}, image_part(item['path'])]
    messages = [{'role': 'system', 'content': '你是直接调用有界工具的DeepSeek，不执行shell或子代理。规范：\n' + rules},
                {'role': 'user', 'content': content}]
    run(stage.session, plan, messages, TOOLS, stage.execute, lambda: stage.done)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--approval', type=Path, required=True)
    parser.add_argument('--prior-state',type=Path)
    parser.add_argument('--feedback',type=Path)
    args = parser.parse_args()
    main(args.project.resolve(), args.approval.resolve(),args.prior_state.resolve() if args.prior_state else None,args.feedback.resolve() if args.feedback else None)
