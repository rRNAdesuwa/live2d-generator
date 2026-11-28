"""Capture isolated and registered SeeThrough parts for visual inspection."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from frozen_docs import verify_frozen_docs
from psd_workflow import ROOT, read, sha, write


def artifact(path):
    return {'path': str(path), 'sha256': sha(path)}


def draw_board(parts, path):
    columns, width, height = 4, 256, 248
    rows = (len(parts)+columns-1)//columns
    board = Image.new('RGB', (columns*width, rows*height), '#eef0f3')
    pen = ImageDraw.Draw(board)
    font = ImageFont.truetype('arial.ttf', 16)
    evidence = []
    for index, (record, image) in enumerate(parts):
        x, y = index%columns*width, index//columns*height
        crop = image.getchannel('A').point(lambda value: 255 if value>=16 else 0).getbbox()
        pen.text((x+6,y+6), record['label'], fill='#191f2a', font=font)
        if crop is not None:
            actual = image.crop(crop)
            actual.thumbnail((width-10, height-37), Image.Resampling.LANCZOS)
            black = Image.new('RGBA', actual.size, '#202229')
            white = Image.new('RGBA', actual.size, '#f8f8f8')
            black.alpha_composite(actual)
            white.alpha_composite(actual)
            black.paste(white.crop((actual.width//2,0,actual.width,actual.height)),
                        (actual.width//2,0))
            board.paste(black, (x+(width-actual.width)//2,y+30))
        else:
            pen.text((x+8,y+38), 'no visible alpha at 16/255', fill='#555966', font=font)
        evidence.append({**record, 'tile':index+1, 'native_crop_xyxy':list(crop) if crop else None})
    board.save(path)
    return evidence


def main(split, out):
    freeze = verify_frozen_docs()
    split = split.resolve()
    out = out.resolve()
    project = ROOT/'workspace'/split.relative_to(ROOT/'workspace').parts[0]
    if not split.is_relative_to(project/'raw/splited') or not out.is_relative_to(project/'processed'):
        raise ValueError('Use the matching project raw split and processed evidence')
    path = split/'execution-receipt.json'
    receipt = read(path)
    if receipt['status'] != 'completed' or receipt['frozen_snapshot'] != freeze:
        raise ValueError('Expected a complete native split from the current frozen plan')
    out.mkdir()
    index = {}
    for group in receipt['groups']:
        parts = []
        for part in group['parts']:
            path = Path(part['native_path']).resolve()
            if not path.is_relative_to(split) or sha(path) != part['native_sha256']:
                raise ValueError('Native texture has changed: ' + str(path))
            with Image.open(path) as image:
                if image.mode != 'RGBA':
                    raise ValueError('Expected native RGBA: ' + str(path))
                parts.append(({'label':part['tag'], 'image':artifact(path),
                               'group_to_body':group['group_to_body']}, image.copy()))
        board = out/f'group_{group["group"]}.png'
        index[str(group['group'])] = {'parts':draw_board(parts, board), 'image':artifact(board)}
    write(out/'index.json', {'status':'pending_visual_review', 'groups':index,
          'split':artifact(split/'execution-receipt.json'), 'frozen_snapshot':freeze,
          'user_acceptance':False})
    print(out/'index.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    main(args.split, args.out)
