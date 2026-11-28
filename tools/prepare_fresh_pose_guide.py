"""Draw authored pose coordinates only; no character artwork or anatomy measurements."""
from pathlib import Path
import argparse
from PIL import Image, ImageDraw, ImageFont
from deepseek_workflow_driver import save, sha
from frozen_docs import verify_frozen_docs


def main(project):
    out = project / 'raw/config/pose_guides'
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'palms_up_fresh_a03.png'
    if path.exists():
        raise FileExistsError(path)
    image = Image.new('RGB', (960, 1664), 'white')
    d = ImageDraw.Draw(image)
    gray, red, green = '#a8aeb7', '#cc4148', '#278f7e'
    d.ellipse((390, 115, 570, 310), outline=gray, width=9)
    d.line([(480,310),(480,350),(480,800)], fill=gray, width=10)
    d.line([(368,350),(592,350)], fill=gray, width=10)
    d.line([(415,800),(545,800)], fill=gray, width=10)
    for x, end in [(415, 430), (545, 530)]:
        d.line([(x,800),(end,1130),(end,1530)], fill=gray, width=10)
        d.line([(end-25,1530),(end+25,1530)], fill=gray, width=10)
    chains = [[(368,350),(310,540),(210,460)],[(592,350),(650,540),(750,460)]]
    for chain in chains:
        d.line(chain, fill=red, width=16)
        for x,y in chain:
            d.ellipse((x-10,y-10,x+10,y+10), fill=red)
    for mirror in [False, True]:
        def point(p): return (960-p[0],p[1]) if mirror else p
        palm = [(210,450),(180,432),(145,430),(137,452),(177,470),(210,468)]
        d.polygon([point(p) for p in palm], fill='#d9f1eb', outline=green)
        d.line([point(p) for p in palm+[palm[0]]], fill=green, width=5)
        for y, endx in [(432,85),(440,68),(448,75),(456,93)]:
            d.line([point((145,y)),point((endx,y-8))], fill=green, width=7)
        d.line([point((177,435)),point((155,408)),point((137,406))], fill=green, width=7)
        d.line([point((155,390)),point((155,340))], fill=green, width=5)
        d.polygon([point(p) for p in [(155,326),(143,346),(167,346)]], fill=green)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 24)
    d.text((40,30), 'POSE ONLY: ELBOWS BENT, WRISTS ABOVE ELBOWS', fill='#40454b', font=font)
    d.text((75,580), 'PALMS UP', fill=green, font=font)
    d.text((735,580), 'PALMS UP', fill=green, font=font)
    d.text((40,1600), 'IDENTITY / CLOTHES / STYLE FROM REFERENCE 1', fill='#40454b', font=font)
    image.save(path)
    save(out/'palms_up_fresh_a03.json', {'frozen_snapshot':verify_frozen_docs(), 'path':str(path), 'sha256':sha(path),
        'generator':str(Path(__file__).resolve()), 'generator_sha256':sha(__file__), 'canvas':[960,1664],
        'shoulder_elbow_wrist_chains':chains, 'coordinates_kind':'Authored desired pose instructions; not anatomy measurements or copied character pivots.',
        'contains_character_pixels':False, 'allowed_use':'Qwen pose conditioning only; never imported as an asset'})
    print(str(path))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path)
    main(p.parse_args().project.resolve())
