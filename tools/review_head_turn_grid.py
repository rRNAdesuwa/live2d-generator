"""Build review boards from hash-verified Qwen originals for a head direction grid."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from head_turn_attempts import completed_direction, direction_dir
from psd_workflow import load_run, read, write
from prepare_head_turn_grid import file_record


def generation_board(project, output, stage, selection):
    project, plan = load_run(project)
    jobs = {job['id']: job for job in plan['jobs']}
    if selection:
        jobs = {name: jobs[name] for name in ['base_open', *selection]}
    pitch_values = plan['motion_policy']['head_pitch_grid_25']
    canvas = tuple(plan['generation_canvas'])
    # The current project's frame includes the cap, ribbons, hair and the collar
    # inside this pixel-exact crop. The original full frames remain in the index.
    box = (295, 30, 690, 425)
    thumbs = (260, 310)
    font = ImageFont.truetype('arial.ttf', 17)
    rows = []
    for job in jobs.values():
        receipt_path = direction_dir(project, job)/'qwen.json'
        if not receipt_path.is_file() or read(receipt_path)['status'] != 'completed':
            continue
        folder, receipt = completed_direction(project, job)
        image_path = folder/'qwen.png'
        with Image.open(image_path) as im:
            if im.size != canvas:
                raise ValueError(f'{job["id"]} has an unexpected canvas {im.size}')
        rows.append({'id': job['id'], 'yaw': job['yaw'], 'pitch': job['pitch'], 'attempt': job['attempt'],
                     'original': file_record(image_path), 'receipt': file_record(folder/'qwen.json'),
                     'detail_box_xyxy': box, 'output_sha256': receipt['output_sha256']})
    neutral = next(row for row in rows if row['id'] == 'base_open')
    directions = sorted({row['yaw'] for row in rows if row['id'] != 'base_open'})
    if not directions:
        raise ValueError('No direction frames are complete')
    output.mkdir(parents=True, exist_ok=False)
    boards = []
    for yaw in directions:
        by_pitch = {row['pitch']: row for row in rows if row['yaw'] == yaw and row['id'] != 'base_open'}
        tiles = [neutral, *(by_pitch[pitch] for pitch in pitch_values if pitch in by_pitch)]
        # Three columns preserve native-pixel detail while keeping text legible.
        col_width, row_height = box[2]-box[0], box[3]-box[1]+28
        detail = Image.new('RGB', (col_width*3, row_height*((len(tiles)+2)//3)), '#e8ebf0')
        full = Image.new('RGB', (thumbs[0]*3, (thumbs[1]+28)*((len(tiles)+2)//3)), '#e8ebf0')
        detail_text, full_text = ImageDraw.Draw(detail), ImageDraw.Draw(full)
        for index, row in enumerate(tiles):
            column, line = index % 3, index // 3
            label = (f'{index + 1}  Front reference' if row is neutral else
                     f'{index + 1}  X {row["yaw"]:+g}   Y {row["pitch"]:+g}   a{row["attempt"]:02d}')
            with Image.open(row['original']['path']) as image:
                detail.paste(image.convert('RGB').crop(box), (column*col_width, line*row_height))
                image.thumbnail(thumbs, Image.Resampling.LANCZOS)
                full.paste(image.convert('RGB'), (column*thumbs[0]+(thumbs[0]-image.width)//2, line*(thumbs[1]+28)))
            detail_text.text((column*col_width+8, (line+1)*row_height-23), label, font=font, fill='#20232a')
            full_text.text((column*thumbs[0]+8, (line+1)*(thumbs[1]+28)-23), label, font=font, fill='#20232a')
        label = f'yaw_{yaw:+g}'.replace('+', 'p').replace('-', 'm')
        detail_path, full_path = output/(label+'_detail.png'), output/(label+'_full.png')
        detail.save(detail_path)
        full.save(full_path)
        boards.append({'yaw': yaw, 'detail': file_record(detail_path), 'full': file_record(full_path),
                       'tiles': [{'number': i+1, 'row': row} for i, row in enumerate(tiles)]})
    write(output/'index.json', {'stage': stage, 'plan': file_record(project/'raw/config/plan.json'),
                               'frozen_snapshot': read(project/'raw/config/freeze_snapshot.json'), 'boards': boards,
                               'status': 'awaiting_visual_review', 'user_acceptance': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--only', nargs='+')
    args = parser.parse_args()
    generation_board(args.project.resolve(), args.output.resolve(), 'direction_generation', args.only)
