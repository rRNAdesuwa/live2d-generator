"""One bounded, direct-DeepSeek correction of an already reviewed full pose."""
from pathlib import Path
import argparse
from PIL import Image
from deepseek_workflow_driver import ROOT, STRING, function, image_part, read, save, sha
from deepseek_bounded_tool_loop import run
from frozen_docs import verify_frozen_docs
from run_pose_generation import main as generate


class Stage:
    def __init__(self, project, pose, attempt, guide=None):
        self.project, self.pose, self.attempt = project, pose, attempt
        self.freeze = verify_frozen_docs()
        if attempt not in (2, 3):
            raise ValueError('Initial plus at most two visual corrections')
        self.previous = project / f'raw/config/codex_pose_review_{pose}_a{attempt-1:02d}.json'
        self.failure = read(self.previous)
        if self.failure['pass_for_split'] or self.failure['frozen_snapshot'] != self.freeze:
            raise ValueError('Requires an actual rejected previous attempt')
        if sha(self.failure['image']) != self.failure['image_sha256']:
            raise ValueError('Rejected source changed')
        self.request = read(project / 'raw/config/request.json')
        self.reference = Path(self.request['reference'])
        if sha(self.reference) != self.request['reference_sha256']:
            raise ValueError('Approved character reference changed')
        self.session = project / f'raw/config/ds_pose_repair_{pose}_a{attempt:02d}'
        self.session.mkdir(exist_ok=False)
        self.state = {'status': 'ready', 'frozen_snapshot': self.freeze,
                      'previous_rejection': str(self.previous), 'previous_rejection_sha256': sha(self.previous)}
        self.done = False
        self.guide = guide
        if guide is not None and (not guide.is_relative_to(project / 'raw/config/pose_guides') or not guide.is_file()):
            raise ValueError('Pose guide must belong to this project')
        save(self.session / 'state.json', self.state)

    def execute(self, name, args):
        images = []
        if name == 'generate_corrected_pose':
            if self.state['status'] != 'ready':
                raise ValueError('Never resubmit a known job')
            prompt = args['prompt']
            if len(prompt) > 2200 or not all(x in prompt for x in ['960', '1664']):
                raise ValueError('Focused complete-image prompt and exact canvas required')
            plan = dict(self.request, schema='full-character-pose-generation/1',
                        jobs=[{'id': self.pose, 'attempt': self.attempt, 'prompt': prompt}],
                        steps=28, seed=42, prompt_author='DeepSeek actual correction tool call',
                        tool_sha256=sha(ROOT / 'tools/run_pose_generation.py'),
                        graph_implementation_sha256=sha(ROOT / 'tools/psd_workflow.py'),
                        prior_rejection=str(self.previous), prior_rejection_sha256=sha(self.previous))
            if self.guide is not None:
                plan['jobs'][0].update(pose_reference=str(self.guide), pose_reference_sha256=sha(self.guide), seed=42)
            path = self.project / f'raw/config/pose_plan_fresh_{self.pose}_a{self.attempt:02d}.json'
            if path.exists():
                raise FileExistsError(path)
            save(path, plan)
            self.state.update(status='generating', plan=str(path))
            save(self.session / 'state.json', self.state)
            generate(self.project, path)
            folder = self.project / f'raw/generated/{self.pose}/a{self.attempt:02d}'
            image = folder / 'qwen.png'
            receipt = read(folder / 'qwen.json')
            if receipt['status'] != 'completed' or sha(image) != receipt['output_sha256']:
                raise ValueError('No confirmed image')
            crop = self.session / 'upper.png'
            Image.open(image).crop((20, 120, 940, 1060)).save(crop)
            self.state.update(status='needs_actual_review', image=str(image), image_sha256=sha(image))
            result = dict(self.state)
            images = [{'label': 'Actual corrected complete character', 'path': str(image)},
                      {'label': 'Original-resolution upper crop, QA only', 'path': str(crop)}]
        elif name == 'review_corrected_pose':
            if self.state['status'] != 'needs_actual_review':
                raise ValueError('Actual generation must precede review')
            result = dict(args, **{k: self.state[k] for k in ['image', 'image_sha256', 'frozen_snapshot']},
                          pose=self.pose, attempt=self.attempt, reviewer='DeepSeek actual direct image input',
                          user_acceptance=False, codex_secondary_review='pending')
            save(self.session / 'ds_review.json', result)
            self.state['status'] = 'awaiting_codex_secondary_review'
            self.done = True
        else:
            raise ValueError('Unknown bounded operation')
        save(self.session / 'state.json', self.state)
        return result, images


def main(project, pose, attempt, guide=None):
    stage = Stage(project, pose, attempt, guide)
    tools = [function('generate_corrected_pose', 'Generate one corrected full-character pose with Qwen.', {'prompt': STRING}),
             function('review_corrected_pose', 'Judge actual arm, cuff and hand pixels for pose extraction.',
                      {'ready_for_native_split': {'type': 'boolean'}, 'observed_pose': STRING,
                       'visible_defects': {'type': 'array', 'items': STRING}, 'correction': STRING})]
    import json
    prompt = ('先根据真实失败图和二审意见，调用generate_corrected_pose重新生成此一个姿势的完整960x1664立绘。'
              '参考只用通过的同角色基准，修正动作要求放开头。保持白蓬袖和袖口、粉发帽子身份及完整全身。'
              '掌心朝上不是手指朝下、掌心朝镜头：需要双上臂向下，双肘在腰两侧明显折弯，前臂和腕抬到腰上，'
              '两手如在身体两边托着空盘子，掌面是近水平的朝上表面，四指沿左右方向自然伸展、拇指分开。'
              '不要对非取材头部/裙摆的小变化判失败，也不能放过错误手势。拿到实际图后再review_corrected_pose。'
              '仅这一次生成，不能在工具循环内继续新attempt。此前拒绝记录：' + json.dumps(stage.failure, ensure_ascii=False))
    messages = [{'role': 'system', 'content': '使用有界直接API工具，独立改词、生成、审核；无DSH、子代理、shell。'},
                {'role': 'user', 'content': [{'type': 'text', 'text': prompt},
                                            {'type': 'text', 'text': 'Approved identity reference'}, image_part(stage.reference),
                                            {'type': 'text', 'text': 'Rejected previous pose'}, image_part(stage.failure['image'])]}]
    if guide is not None:
        messages.append({'role': 'user', 'content': [{'type': 'text', 'text': '这是最后一次视觉修正。此次工具会将这个纯几何姿态示意作为Qwen第二参考，第一参考仍是原角色。示意不含角色像素，不进入任何模型资产。请明确要求参考1只保持角色/线条/平涂风格，参考2只严格跟随肩肘腕与掌心向上的姿势；不能画示意箭头、线条或文字。把两肘折弯和手腕高于肘的动作放在提示开头，简洁写，别用长身份清单压过动作。不得擅自生成第四次。'}, image_part(guide)]})
    run(stage.session, {'frozen_snapshot': stage.freeze, 'pose': pose, 'attempt': attempt,
                        'implementation_sha256': sha(Path(__file__))}, messages, tools,
        stage.execute, lambda: stage.done, max_rounds=4)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', required=True, type=Path)
    p.add_argument('--pose', required=True, choices=['wave', 'sway_hand', 'palms_up'])
    p.add_argument('--attempt', required=True, type=int)
    p.add_argument('--guide', type=Path)
    a = p.parse_args()
    main(a.project.resolve(), a.pose, a.attempt, a.guide.resolve() if a.guide else None)
