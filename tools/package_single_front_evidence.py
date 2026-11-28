"""Package actual frame captures and one bounded visual audit of this trial."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import imageio.v2 as imageio
from PIL import Image,ImageDraw
from package_head_motion_evidence import neutral,main as package_full

def main(folder):
    out=folder/'evidence'
    if (folder/'frames/x_p0_y_p0.png').exists():package_full(folder)
    else:out.mkdir(exist_ok=False)
    head=folder/'head_motion_frames'
    if not head.exists():head=folder/'head_motion_frames_v2'
    frames=sorted(head.glob('motion_*.png'))
    if len(frames)!=120:raise ValueError('Expected all 120 actual head captures')
    with imageio.get_writer(out/'head_closeup_motion.mp4',fps=20,codec='libx264',quality=9,macro_block_size=16) as writer:
        for path in frames:writer.append_data(np.asarray(neutral(path)))
    images=[neutral(p).resize((640,640),Image.Resampling.LANCZOS) for p in frames[::2]]
    images[0].save(out/'head_closeup_motion.gif',save_all=True,append_images=images[1:],duration=100,loop=0,optimize=False)
    full=sorted((folder/'motion_frames').glob('motion_*.png'))
    with imageio.get_writer(out/'fullbody_motion.mp4',fps=20,codec='libx264',quality=9,macro_block_size=16) as writer:
        for path in full:writer.append_data(np.asarray(neutral(path)))
    full_small=[neutral(p).resize((512,512),Image.Resampling.LANCZOS) for p in full[::2]]
    full_small[0].save(out/'fullbody_motion.gif',save_all=True,append_images=full_small[1:],duration=100,loop=0,optimize=False)
    sheet=Image.new('RGB',(4*512,3*536),(218,221,229));draw=ImageDraw.Draw(sheet);evidence=[]
    for i,n in enumerate(range(0,120,10)):
        row,col=divmod(i,4);picture=neutral(frames[n]);dest=out/f'review_head_{n:03d}.png';picture.save(dest)
        sheet.paste(picture.resize((512,512),Image.Resampling.LANCZOS),(col*512,row*536));draw.text((col*512+8,row*536+514),frames[n].stem,fill=(20,20,30))
        evidence.append({'label':f'Actual continuous head-and-body playback frame {n}/120, chronological order','path':str(dest),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()})
    sheet.save(out/'head_continuous_samples.png')
    extra=[('full_front',folder/'motion_frames/motion_000.png')]
    if (folder/'body_frames').exists():extra += [('body_left',folder/'body_frames/body_X_m10.png'),('body_right',folder/'body_frames/body_X_p10.png'),('body_up',folder/'body_frames/body_Y_p10.png'),('body_down',folder/'body_frames/body_Y_m10.png')]
    else:extra += [(f'coupled_full_{n}',folder/f'motion_frames/motion_{n:03d}.png') for n in [15,30,75,90]]
    for name,path in extra:
        dest=out/('review_'+name+'.png');neutral(path).save(dest);evidence.append({'label':name+' actual full-body Core render','path':str(dest),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()})
    spec={'model':'deepseek-flash','effort':'high','max_tokens':24000,'images':evidence,'prompt':'审核这次仅一张新正面全身生成图拆层后的真实Cubism连续帧。前12图按时间顺序为真实近景连续帧，后5图为全身正面及身体独立左右上下极值。确实调用了软件原生自动面部和3D旋转表现，但不因此判成功。只根据像素评估：(1)发根是否有背景穿透空腔/脱离；分清头发造型正常透空与发根破裂；(2)刘海、后发、猫耳是否随头骨自然转动，还是脸在固定发套下滑动；(3)是否有中间帧重影或新增模糊，不要把原图画风柔和直接判失败；(4)脖子/下巴/肩部是否断开；(5)服装是否剧烈变化，身体是微动还是明显立体旋转。身体设定本就只有很小幅度，不因幅度小直接拒绝；若看不出角度则明确不确定。输出简洁JSON: inspected_count,hair_root_cavities,hair_face_registration,midpoint_blur_or_ghosting,neck_join,body_and_clothes,motion_test_acceptable,natural_turn_acceptable,remaining_visible_defects,uncertainty。每字段写具体观察，引用帧号。不做用户验收，不要求额外生成方向图。'}
    if not (folder/'body_frames').exists():spec['prompt']=spec['prompt'].replace('后5图为全身正面及身体独立左右上下极值','后5图为同一个头身联动序列的全身帧，身体跟随已经绑定在模型里').replace('五个全身极值图','五个全身联动图')
    (out/'review_spec.json').write_text(json.dumps(spec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    receipt={'source':'Actual official Core/Framework captures, original atlas textures','model_sha256':json.loads((folder/'binding.json').read_text())['model_sha256'],'head_frames':len(frames),'full_motion_frames':len(full),'body_states':10 if (folder/'body_frames').exists() else 0,'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.suffix in ['.png','.mp4','.gif']},'user_acceptance':False}
    (out/'single_front_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'evidence':str(out),'review_images':len(evidence)}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);a=p.parse_args();main(a.folder.resolve())
