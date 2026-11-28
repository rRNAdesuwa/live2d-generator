"""Create geometric pose-only conditioning guides, containing no character pixels."""
from pathlib import Path
import argparse, hashlib, json
from PIL import Image, ImageDraw, ImageFont
from frozen_docs import verify_frozen_docs


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main(project):
    freeze=verify_frozen_docs();out=project/'raw/config/pose_guides';out.mkdir(exist_ok=False)
    records=[]
    for pose in ['wave','palms_up']:
        image=Image.new('RGB',(960,1664),'white');draw=ImageDraw.Draw(image)
        body=(145,155,168);arm=(207,65,67);hand=(36,142,132)
        draw.ellipse((340,100,590,350),outline=body,width=10)
        draw.line([(465,350),(465,405),(465,790)],fill=body,width=12)
        draw.line([(370,405),(550,405)],fill=body,width=12)
        draw.line([(405,790),(535,790)],fill=body,width=12)
        for line in [[(405,790),(410,1120),(410,1490),(370,1540),(445,1540)],[(535,790),(530,1120),(530,1490),(505,1540),(575,1540)]]:
            draw.line(line,fill=body,width=12)
        chains=([[(370,405),(275,555),(220,390)],[(550,405),(615,585),(700,770)]] if pose=='wave'
                else [[(370,405),(285,590),(185,575)],[(550,405),(635,590),(735,575)]])
        for chain in chains:
            draw.line(chain,fill=arm,width=16)
            for x,y in chain:draw.ellipse((x-12,y-12,x+12,y+12),fill=arm)
        if pose=='wave':
            palm=[(195,390),(180,340),(195,315),(230,318),(246,349),(232,390)]
            draw.polygon(palm,fill=(217,241,235),outline=hand);draw.line(palm+[palm[0]],fill=hand,width=6)
            fingers=[[(185,363),(163,345),(150,321)],[(190,334),(171,301),(165,276)],
                     [(202,321),(195,286),(194,257)],[(216,320),(222,286),(226,261)],[(230,330),(250,301),(262,280)]]
            for line in fingers:draw.line(line,fill=hand,width=9)
            draw.ellipse((685,765,725,825),outline=hand,width=6)
            for k in range(5):draw.line([(690+k*7,812),(681+k*12,850)],fill=hand,width=5)
            instruction='OPEN PALM FORWARD, FIVE FINGERS SPREAD'
        else:
            for cx,sign in [(145,-1),(775,1)]:
                draw.ellipse((cx-43,553,cx+43,581),fill=(217,241,235),outline=hand,width=5)
                for k in range(5):
                    draw.line([(cx+sign*12,556+k*5),(cx+sign*50,540+k*8),(cx+sign*63,535+k*10)],fill=hand,width=5)
                draw.line([(cx,525),(cx,465)],fill=hand,width=5)
                draw.polygon([(cx,450),(cx-12,470),(cx+12,470)],fill=hand)
            instruction='BOTH FOREARMS OUTWARD, BOTH PALMS FACE UP'
        try:font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',24)
        except OSError:font=ImageFont.load_default()
        draw.text((40,30),'POSE GUIDE ONLY - '+pose.upper(),font=font,fill=(60,65,75))
        draw.text((40,1600),instruction,font=font,fill=(60,65,75))
        path=out/(pose+'.png');image.save(path)
        records.append({'id':pose,'path':str(path),'sha256':sha(path),'canvas':[960,1664],
                        'shoulder_elbow_wrist_chains':chains,'coordinates_kind':'authored target instructions, not measured anatomy',
                        'contains_character_pixels':False,'allowed_use':'pose conditioning only; never a model layer'})
    (out/'guides.json').write_text(json.dumps({'frozen_snapshot':freeze,'generator':str(Path(__file__).resolve()),'generator_sha256':sha(Path(__file__)),'guides':records},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'guides':[r['path'] for r in records]}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);main(p.parse_args().project.resolve())
