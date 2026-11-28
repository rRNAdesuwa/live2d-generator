"""Schedule targeted Qwen direction repairs while preserving the first plan and receipts."""
import argparse
from pathlib import Path

from prepare_head_turn_grid import file_record
from head_turn_attempts import completed_direction
from psd_workflow import load_run, read, under, write


def repair_prompt(yaw, pitch, motion):
    yaw_limit = max(abs(value) for value in motion['head_yaw_grid_25'])
    pitch_limit = max(abs(value) for value in motion['head_pitch_grid_25'])
    if pitch == 0:
        tilt = '鼻梁、鼻尖和下颌的视角保持水平平视。'
    elif pitch < 0:
        tilt = ('将头部在颈根位置向前俯转，下巴收到领口上沿，缩短可见颈段，下颌底面被遮住，帽顶与鼻梁上面露得更多。'
                if abs(pitch) == pitch_limit else
                '下巴略向领口上沿收，下颌底面比平视少，帽顶多露一点，颈部自然缩短一点。')
    else:
        tilt = ('将头部在颈根位置向上转，清楚露出鼻尖与下颌的少量底面，鼻口方向一起抬高。让颈线保持自然长度，颈根位置固定。'
                if pitch == pitch_limit else
                '下巴稍抬，鼻尖和唇线一起略抬，露出一点下颌底面，俯仰量介于平视与明显抬头之间。')
    if yaw == 0:
        face = '正面朝向，鼻尖、嘴心和下巴沿画面中线。'
    else:
        side = '画面左' if yaw < 0 else '画面右'
        face = (f'只向{side}转出较明显的浅三分之二侧脸，远眼仍完整。' if abs(yaw) == yaw_limit else
                f'只向{side}略转，保留接近正面的双眼宽度和双颊，鼻尖偏向{side}一点。')
    return ('优先修正头部姿态及颈线。' + tilt + face +
            '肩膀、衣领顶缘和蝴蝶结沿用参考位置。颈部两条轮廓从耳下和下颌自然过渡到衣领，保持短而有弧度，'
            '消除直柱形颈段、拉长的颈部和下巴底下的硬直角。眼线保持在同一自然水平面，闭嘴为单条短线，保持清晰的线稿。'
            '沿用参考帽子原本一侧的唯一白绒球与缎带，另一侧没有复制配饰。')


def review_targets(project, plan, decisions_path):
    decisions = read(decisions_path)
    if decisions['release_to_split'] or decisions['user_acceptance']:
        raise ValueError('Targeted repairs require an unresolved direction review')
    if decisions['frozen_snapshot']['bundle_sha256'] != plan['frozen_sha256']:
        raise ValueError('Review and plan use different frozen requirements')
    annotation = under(decisions_path.parent/decisions['imagegen']['output'], project/'processed/config')
    if file_record(annotation)['sha256'] != decisions['imagegen']['output_sha256']:
        raise ValueError('ImageGen annotations changed')
    index = read(under(decisions_path.parent/decisions['imagegen']['input_index'], project/'processed/config'))
    reviewed_sources = {tile['row']['id']: tile['row']['original'] for board in index['boards'] for tile in board['tiles']}
    return {row['id']: {'notes': row['notes'], 'source': reviewed_sources[row['id']]}
            for row in decisions['original_frame_observations'] if row['decision'] in ('reject', 'uncertain')}


def main(project, decisions_paths, final_seed=None):
    project, plan = load_run(project)
    issues = {}
    for path in decisions_paths:
        targets = review_targets(project, plan, path)
        if set(issues) & targets.keys():
            raise ValueError('Overlapping repair reviews')
        issues.update(targets)
    if not issues:
        raise ValueError('No direction repair targets')
    plan_path = project/'raw/config/plan.json'
    backup = plan_path.with_name(f'plan_before_rework_{file_record(plan_path)["sha256"][:12]}.json')
    if backup.exists():
        raise FileExistsError(backup)
    changed = []
    for item in plan['jobs']:
        if item['id'] not in issues:
            continue
        if item['kind'] != 'pose':
            raise ValueError('Only direction poses can be repaired in this stage: ' + item['id'])
        folder, _ = completed_direction(project, item)
        row = issues[item['id']]
        original = file_record(folder/'qwen.png')
        if row['source'] != original:
            raise ValueError('Review is for a different attempt: ' + item['id'])
        item['attempt'] += 1
        prior_prompt = item['prompt']
        if final_seed is not None:
            prior_prompt = prior_prompt.split('\n', 1)[1]
            prefix = ('只做原图局部姿态编辑。沿用参考图原有细灰线、浅粉发丝、柔和低对比阴影和干净浅灰底。'
                      '鼻、嘴和下巴的透视必须随头一起改变。保持全身正面站姿。')
        else:
            prefix = ''
        item['prompt'] = (row['notes']+'\n'+prefix if final_seed is not None else '') + repair_prompt(
            item['yaw'], item['pitch'], plan['motion_policy']) + '\n' + prior_prompt
        changed.append({'id': item['id'], 'new_attempt': item['attempt'], 'replaced_attempt_source': original,
                        'issue': row['notes']})
    if {row['id'] for row in changed} != set(issues):
        raise ValueError('Unrecognized reviewed pose')
    with backup.open('xb') as stream:
        stream.write(plan_path.read_bytes())
    plan.setdefault('direction_revisions', []).append({'reviews': [file_record(path) for path in decisions_paths],
        'previous_plan': file_record(backup), 'changed': changed, 'tool': file_record(Path(__file__).resolve())})
    write(plan_path, plan)
    for item in plan['jobs']:
        if item['id'] in issues:
            (plan_path.parent/(item['id']+'_prompt.txt')).write_text(item['prompt'], encoding='utf-8')
    if final_seed is not None:
        tool = Path(__file__).with_name('continue_head_turn_generation.py').resolve()
        source = completed_direction(project, plan['jobs'][0])[0]/'qwen.png'
        destination = plan_path.parent/f'final_direction_attempts_{file_record(plan_path)["sha256"][:12]}.json'
        write(destination, {'frozen_snapshot': read(plan_path.parent/'freeze_snapshot.json'),
              'plan': file_record(plan_path), 'reference': file_record(source), 'tool': file_record(tool),
              'jobs': [{'id': row['id'], 'attempt': row['new_attempt'], 'seed': final_seed} for row in changed]})
        print(destination, flush=True)
    print(','.join(row['id'] for row in changed), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('reviews', nargs='+', type=Path)
    parser.add_argument('--final-seed', type=int)
    args = parser.parse_args()
    main(args.project.resolve(), [path.resolve() for path in args.reviews], args.final_seed)
