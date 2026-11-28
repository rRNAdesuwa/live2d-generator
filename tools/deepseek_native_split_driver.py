"""Let DeepSeek choose this image's head crop, execute native splitting and audit every layer."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time

import psutil
from PIL import Image, ImageDraw

from deepseek_workflow_driver import ROOT, STRING, function, image_part, read, save, sha
from deepseek_bounded_tool_loop import run
from frozen_docs import verify_frozen_docs
from review_native_pose_layers import composite
from psd_workflow import request

INTEGER = {'type': 'integer'}
LAYER = {'type': 'object', 'additionalProperties': False, 'properties': {
    'id': STRING, 'observed_content': STRING,
    'semantic_match': {'type': 'string', 'enum': ['yes', 'no', 'uncertain', 'not_applicable']},
    'suggested_slot': STRING,
    'decision': {'type': 'string', 'enum': ['candidate', 'exclude', 'needs_native_subdivision', 'uncertain']},
    'visible_problem': STRING, 'uncertainty': STRING},
    'required': ['id', 'observed_content', 'semantic_match', 'suggested_slot', 'decision', 'visible_problem', 'uncertainty']}
TOOLS = [
    function('set_head_crop', 'Select a rectangular crop in original source pixels containing the complete hat, head, ears and ornaments, with modest margin. Returns actual crop for inspection before inference.',
             {'x0': INTEGER, 'y0': INTEGER, 'x1': INTEGER, 'y1': INTEGER, 'rationale': STRING}),
    function('run_native_split', 'Execute native SeeThrough body, selected head crop and depth serially; return every actual native layer for visual review.',
             {'crop_review': STRING}),
    function('inspect_layer_details', 'Get unscaled black and white-background views of selected actual layers. No pixels in the source asset are changed.',
             {'layer_ids': {'type': 'array', 'items': STRING}}),
    function('record_layer_audit', 'Record an observation for every native layer ID exactly once. This does not authorize binding or count as user acceptance.',
             {'layers': {'type': 'array', 'items': LAYER}, 'head_and_hair_join_risks': STRING,
              'skirt_front_back_assessment': STRING, 'recommended_next_native_actions': STRING,
              'summary': STRING}),
]


class Stage:
    def __init__(self, project, approval, repair_of=None, repair_id=None, stage_label=None):
        self.project, self.approval_path = project, approval
        self.freeze = verify_frozen_docs()
        self.approval = read(approval)
        if not self.approval['pass_for_split'] or self.approval['frozen_snapshot'] != self.freeze:
            raise ValueError('Codex has not cleared this actual source image for splitting')
        self.source = Path(self.approval['image'])
        if not self.source.is_relative_to(project) or sha(self.source) != self.approval['image_sha256']:
            raise ValueError('Wrong or changed approved input')
        self.out = project / 'raw/splited' / self.source.parent.parent.name / self.source.parent.name
        self.session = project / 'raw/splited/config/ds_split_stage'
        self.repair_of = repair_of
        self.evidence_name = 'ds_native_layers'
        self.review_name = 'ds_native_layer_review.json'
        if stage_label is not None:
            import re
            if repair_of is not None or not re.fullmatch(r'pose_(wave|sway_hand|palms_up)_a0[123]', stage_label):
                raise ValueError('Only isolated, bounded pose stages support this label')
            expected = 'pose_' + self.source.parent.parent.name + '_' + self.source.parent.name
            if stage_label != expected:
                raise ValueError('Pose label must identify the actual approved source')
            self.session = project / ('raw/splited/config/ds_' + stage_label)
            self.evidence_name += '_' + stage_label
            self.review_name = 'ds_native_layer_review_' + stage_label + '.json'
        self.stage_label = stage_label
        if repair_of is not None:
            if repair_id not in ['r01','r02'] or not repair_of.is_relative_to(project/'raw/splited'):
                raise ValueError('Only two preserved head repair attempts in this project are allowed')
            parent=read(repair_of)
            if parent['status']!='completed' or parent['input_sha256']!=sha(self.source) or parent['frozen_snapshot']!=self.freeze:
                raise ValueError('Head repair needs the completed split of this actual input')
            if repair_id=='r02' and not (repair_of.parent/'head_refine/r01/execution-receipt.json').exists():
                raise ValueError('First head repair evidence is missing')
            self.out=repair_of.parent/'head_refine'/repair_id
            self.session=project/('raw/splited/config/ds_head_refine_'+repair_id)
            self.evidence_name+='_'+repair_id
            self.review_name='ds_native_layer_review_'+repair_id+'.json'
        self.session.mkdir(parents=True, exist_ok=True)
        self.state_path = self.session / 'state.json'
        self.state = read(self.state_path) if self.state_path.exists() else {
            'status': 'head_crop_pending', 'input_sha256': sha(self.source),
            'frozen_snapshot': self.freeze, 'crop_revision': 0, 'user_acceptance': False}
        if self.state['frozen_snapshot'] != self.freeze or self.state['input_sha256'] != sha(self.source):
            raise ValueError('Stage source or rules changed')
        self.done = False

    def persist(self):
        save(self.state_path, self.state)

    def layer_evidence(self):
        receipt = read(self.out / 'execution-receipt.json')
        if receipt['status'] != 'completed' or receipt['input_sha256'] != sha(self.source):
            raise ValueError('Native split incomplete or stale')
        evidence = self.project / ('processed/config/'+self.evidence_name)
        evidence.mkdir(parents=True, exist_ok=True)
        records, images = [], []
        for group in receipt['groups']:
            for part in group['parts']:
                source = Path(part['native_path'])
                if sha(source) != part['native_sha256']:
                    raise ValueError('Native layer changed')
                label = f"g{group['group']}/{part['tag']}"
                im = Image.open(source).convert('RGBA')
                bbox = im.getchannel('A').getbbox()
                rect = [max(0, bbox[0]-12), max(0, bbox[1]-12), min(im.width, bbox[2]+12), min(im.height, bbox[3]+12)] if bbox else [0, 0, im.width, im.height]
                target = evidence / (label.replace('/', '_').replace(' ', '_') + '_checker.png')
                if not target.exists():
                    composite(im.crop(tuple(rect)), 'checker').save(target)
                row = {'id': label, 'source': str(source), 'source_sha256': sha(source),
                       'group_to_body': group['group_to_body'], 'source_kind': part['source_kind'],
                       'alpha_bbox': bbox, 'qa_crop': rect, 'qa_path': str(target), 'qa_sha256': sha(target),
                       'source_pixels_modified': False}
                records.append(row)
                images.append({'label': label + '; unscaled actual RGBA crop; checkerboard means transparent. Canvas and head-group scale differ.', 'path': str(target)})
        save(evidence / 'manifest.json', {'receipt': str(self.out / 'execution-receipt.json'), 'receipt_sha256': sha(self.out / 'execution-receipt.json'), 'layers': records})
        self.state['layer_manifest'] = str(evidence / 'manifest.json')
        self.state['status'] = 'native_layer_review_pending'
        self.persist()
        return records, images

    def execute(self, name, args):
        if verify_frozen_docs() != self.freeze:
            raise ValueError('Frozen requirements changed')
        images = []
        if name == 'set_head_crop':
            if self.out.exists() or self.state['crop_revision'] >= 3:
                raise ValueError('Cannot change crop after inference starts or beyond three proposed crops')
            im = Image.open(self.source).convert('RGB')
            box = [args[k] for k in ['x0', 'y0', 'x1', 'y1']]
            if not (0 <= box[0] < box[2] <= im.width and 0 <= box[1] < box[3] <= im.height):
                raise ValueError('Crop outside actual source canvas')
            self.state['crop_revision'] += 1
            directory = self.session / f"crop_{self.state['crop_revision']:02d}"
            directory.mkdir(exist_ok=False)
            im.crop(tuple(box)).save(directory / 'crop.png')
            overlay = im.copy()
            ImageDraw.Draw(overlay).rectangle(box, outline='red', width=3)
            overlay.save(directory / 'source_box.png')
            self.state.update(status='head_crop_ready', head_crop_xyxy=box, crop_rationale=args['rationale'])
            result = {'crop': box, 'source_size': list(im.size), 'next': 'Inspect actual crop and confirm complete hat/head before run_native_split.'}
            images = [{'label': 'Selected actual head crop', 'path': str(directory / 'crop.png')},
                      {'label': 'Source with selected crop rectangle; QA overlay only', 'path': str(directory / 'source_box.png')}]
        elif name == 'run_native_split':
            if self.state['status'] == 'native_layer_review_pending':
                records, images = self.layer_evidence()
                return {'reused_completed_split': True, 'layers': records}, images
            if self.state['status'] != 'head_crop_ready' or self.out.exists():
                raise ValueError('No ready crop, or attempt already exists; inspect that attempt instead of resubmitting')
            if not args['crop_review'].strip():
                raise ValueError('Actual crop assessment required')
            queue = request('/queue')
            if queue.get('queue_running') or queue.get('queue_pending'):
                raise ValueError('Comfy GPU queue is occupied')
            for process in psutil.process_iter(['pid', 'cmdline']):
                line = ' '.join(process.info['cmdline'] or [])
                if process.pid != os.getpid() and any(name in line for name in ['split_single_front_native.py', 'inference_psd.py', 'run_seethrough.py']):
                    raise ValueError('Another native inference process is alive: ' + str(process.pid))
            splitter = ROOT / 'tools/split_single_front_native.py'
            spec = {'schema': 'single-front-native-split/1', 'frozen_snapshot': self.freeze,
                    'input': str(self.source), 'input_sha256': sha(self.source), 'output': str(self.out),
                    'review': str(self.approval_path), 'review_sha256': sha(self.approval_path),
                    'resolution': 1280, 'steps': 30, 'seed': 42,
                    'head_crop_xyxy': self.state['head_crop_xyxy'], 'tool_sha256': sha(splitter),
                    'crop_author': 'DeepSeek actual tool call', 'crop_review': args['crop_review'],
                    'use_scope': 'Fresh character complete native body/head layers. No original-image pixels used as model layers.'}
            if self.stage_label is not None:
                spec['use_scope'] = 'Independent complete-character pose split; only native sleeves/arms/elbows/hands are prospective assets. All layers are reviewed. Existing head/body pixels and binding stay in their current model.'
            if self.repair_of is not None:
                spec.update(only_groups=[1],parent_split_receipt=str(self.repair_of),parent_split_receipt_sha256=sha(self.repair_of),
                            use_scope='Bounded head-only native repair; original body/hair/neck/clothes preserved.')
            spec_path = self.session / 'native_split_spec.json'
            if spec_path.exists():
                raise ValueError('A split specification already exists; resolve prior attempt before another launch')
            save(spec_path, spec)
            log = self.session / 'native_split.log'
            self.state.update(status='native_split_starting', spec=str(spec_path))
            self.persist()
            with log.open('x', encoding='utf-8') as stream:
                process = subprocess.Popen([sys.executable, '-B', str(splitter), '--spec', str(spec_path)],
                                           cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                self.state.update(status='native_split_running', process_id=process.pid,
                                  process_create_time=psutil.Process(process.pid).create_time(), log=str(log))
                self.persist()
                code = process.wait()
            if code:
                self.state.update(status='native_split_failed', exit_code=code)
                self.persist()
                raise RuntimeError('Native splitter failed; inspect saved log and receipt, no repeated submission')
            records, images = self.layer_evidence()
            result = {'status': 'actual_native_split_completed', 'receipt': str(self.out / 'execution-receipt.json'),
                      'layers': records, 'review_instruction': 'Now observe all listed actual layers; semantics follow pixels, not labels. Skirt front/back separation remains mandatory.'}
        elif name == 'inspect_layer_details':
            if self.state['status'] != 'native_layer_review_pending':
                raise ValueError('Native layers not ready')
            records = {r['id']: r for r in read(self.state['layer_manifest'])['layers']}
            if not 1 <= len(args['layer_ids']) <= 6:
                raise ValueError('Request one to six actual layers')
            for ident in args['layer_ids']:
                row = records[ident]
                im = Image.open(row['source']).convert('RGBA').crop(tuple(row['qa_crop']))
                for background in ['white', 'black']:
                    path = Path(row['qa_path']).with_name(Path(row['qa_path']).stem.replace('_checker', '_' + background) + '.png')
                    if not path.exists():
                        composite(im, background).save(path)
                    images.append({'label': ident + ' on ' + background + ', actual unscaled RGBA', 'path': str(path)})
            result = {'inspected': args['layer_ids']}
        elif name == 'record_layer_audit':
            if self.state['status'] != 'native_layer_review_pending':
                raise ValueError('No actual layer evidence provided')
            expected = [r['id'] for r in read(self.state['layer_manifest'])['layers']]
            actual = [r['id'] for r in args['layers']]
            if sorted(actual) != sorted(expected):
                raise ValueError('Every actual layer ID must appear exactly once')
            report = {'schema': 'ds-independent-native-layer-review/1', 'frozen_snapshot': self.freeze,
                      'layer_manifest': self.state['layer_manifest'], 'layer_manifest_sha256': sha(self.state['layer_manifest']),
                      'reviewer': 'deepseek-flash actual tool-call workflow', **args,
                      'all_layer_ids_covered': True, 'art_accepted': False, 'codex_secondary_review': 'pending', 'user_acceptance': False}
            path = self.project / ('processed/config/'+self.review_name)
            if path.exists():
                raise ValueError('Audit already recorded; preserve it')
            save(path, report)
            self.state.update(status='pending_codex_layer_secondary_review', review=str(path))
            self.done = True
            result = {'review': str(path), 'layers': len(expected), 'next': 'Codex secondary review, actual ordering/subdivision and binding remain.'}
        else:
            raise ValueError('Unknown split-stage tool')
        self.persist()
        return result, images


def main(project, approval, repair_of=None, repair_id=None):
    stage = Stage(project, approval, repair_of, repair_id)
    plan = {'schema': 'ds-native-split-execution/1', 'frozen_snapshot': stage.freeze,
            'source': str(stage.source), 'source_sha256': sha(stage.source),
            'source_approval': str(approval), 'source_approval_sha256': sha(approval),
            'tools': [{'path': str(ROOT / 'tools' / n), 'sha256': sha(ROOT / 'tools' / n)} for n in
                      ['deepseek_native_split_driver.py', 'deepseek_bounded_tool_loop.py', 'deepseek_workflow_driver.py', 'split_single_front_native.py']],
            'user_acceptance': False}
    if repair_of is not None:plan.update(parent_split_receipt=str(repair_of),parent_split_receipt_sha256=sha(repair_of),repair_id=repair_id)
    rules = '\n\n'.join((ROOT / name).read_text(encoding='utf-8-sig') for name in ['AGENTS.md', 'TOOL.md', 'LAYER.md', 'RIGGING.md'])
    content = '继续你的新角色工作流，正面已由你和Codex检查。用户本次只取一张正面、使用软件原生旋转，不生成九方向。'
    content += '请先从实际图选择覆盖完整帽顶/帽檐/头部/耳饰的head crop，用原图像素坐标。工具会返回实际crop，检查后再调用run_native_split。'
    content += '拆分后逐一看全部24层。按真实内容分类，不按文件名猜，不按颜色删灰片；组合双臂或双眼可用两个互不重叠网格，不能仅因同PNG就拒绝。'
    content += '可见裙后片必须后续分开；此阶段只是记录是否需要原生细分，不能假装已经完成。每层写可见内容、问题、不确定性。'
    content += '工具图是实际原生RGBA，棋盘为透明，白黑细节可按需取。不要声称静态图已通过动态绑定或用户验收。\n实际源尺寸：' + str(Image.open(stage.source).size)
    if repair_of is not None:
        content = ('对同一张正面进行有界原生头组返工，原来的全身、头发、脖子和衣服全部保留。'
                   '原来head crop [230,20,730,562]较宽，headwear只得到帽檐与蝴蝶结，白色帽冠缺失；face留下可辨刘海形状的残影。'
                   '请根据实际原图重新选择更集中于完整帽冠、头饰、面部、耳朵和下巴的头部框；本次只运行group1的11个原生语义，不生成前后发，因此不必为了长发末端包含整个上半身。'
                   '先看工具返回的crop再决定运行。禁止贴回原图、擦颜色、画补丁。完成后逐一检查11个实际层，尤其帽冠是否真正回来、脸底是否残留五官或刘海。'
                   '不要因原来的意见就猜测新结果。此次仅一个新attempt，不能自动重复。\n实际源尺寸：'+str(Image.open(stage.source).size))
    messages = [{'role': 'system', 'content': '你是直接执行项目流程的DeepSeek。仅调用实际提供的工具，不调用shell或子代理。遵守以下规范：\n' + rules},
                {'role': 'user', 'content': [{'type': 'text', 'text': content}, image_part(stage.source)]}]
    if stage.state['status'] == 'native_layer_review_pending':
        records, images = stage.layer_evidence()
        content_parts = [{'type': 'text', 'text': '已完成的实际拆层，继续逐层审核，不重新推理。' + json.dumps(records, ensure_ascii=False)}]
        for im in images:
            content_parts += [{'type': 'text', 'text': im['label']}, image_part(im['path'])]
        messages.append({'role': 'user', 'content': content_parts})
    run(stage.session, plan, messages, TOOLS, stage.execute, lambda: stage.done)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--approval', required=True, type=Path)
    parser.add_argument('--repair-of', type=Path)
    parser.add_argument('--repair-id', choices=['r01','r02'])
    args = parser.parse_args()
    main(args.project.resolve(), args.approval.resolve(),args.repair_of.resolve() if args.repair_of else None,args.repair_id)
