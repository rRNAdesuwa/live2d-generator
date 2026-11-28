"""Package existing actual physics frames without rerunning or changing the rig."""
from pathlib import Path
import json,hashlib
import numpy as np
import imageio.v2 as imageio
from PIL import Image,ImageDraw
from package_head_motion_evidence import neutral

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def main():
    folder=ROOT/'workspace/single_front_native_20261113/rigging/native_inertia_v19'
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    binding=read(folder/'binding.json');data=read(folder/'inertia_audit_retry/runtime_result.json')
    if data['model_sha256']!=sha(binding['model']) or data['states']!=240:raise ValueError('Wrong actual run')
    out=folder/'evidence';out.mkdir(exist_ok=False);frames=data['frames']
    for i,r in enumerate(frames):
        if r['frame']!=i or abs(r['time']-i/30)>1e-8:raise ValueError('Frame sequence broken')
    with imageio.get_writer(out/'hair_inertia.mp4',fps=30,codec='libx264',quality=9,macro_block_size=16) as writer:
        for i in range(240):writer.append_data(np.asarray(neutral(folder/f'inertia_audit_retry/inertia_{i:03d}_head.png')))
    selected=[0,15,30,45,60,75,90,105,120,150,180,239];sheet=Image.new('RGB',(1200,960),(218,221,229));draw=ImageDraw.Draw(sheet);images=[];provenance=[]
    for n,i in enumerate(selected):
        source=folder/f'inertia_audit_retry/inertia_{i:03d}_head.png';dest=out/f'T{i:03d}.png';pic=neutral(source);pic.save(dest)
        images.append({'label':f't={i/30:.3f} seconds','path':str(dest),'sha256':sha(dest)})
        x,y=n%4*300,n//4*320;sheet.paste(pic.resize((300,300),Image.Resampling.LANCZOS),(x,y));draw.text((x+7,y+304),f't={i/30:.2f} s',fill=(20,20,30))
        provenance.append({'frame':i,'source':str(source),'sha256':sha(source)})
    sheet.save(out/'sequence.png');save(out/'provenance.json',provenance)
    controls=list(frames[0]['output']);array=np.array([[r['output'][k] for k in controls] for r in frames]);time=np.array([r['time'] for r in frames])
    settling=np.where((time>=3)&(np.max(abs(array),axis=1)>.01))[0]
    report={'model_sha256':data['model_sha256'],'actual_frames':240,'duration_seconds':8,'input_stops_seconds':3,
            'nonfinite':data['nonfinite'],'flipped_triangles':data['flipped_triangles'],
            'outputs':{k:{'min':float(array[:,i].min()),'max':float(array[:,i].max()),'at_half_second_after_stop':float(array[105,i]),'final':float(array[-1,i])} for i,k in enumerate(controls)},
            'last_output_above_0_01_seconds_after_stop':float(time[settling[-1]]-3) if len(settling) else 0,
            'max_hair_displacement_px':{k:max(r['hair_delta_px'][k] for r in frames) for k in frames[0]['hair_delta_px']},
            'max_root_displacement_px':{k:max(r['root_delta_px'][k] for r in frames) for k in frames[0]['root_delta_px']},
            'max_protected_displacement_px':{k:max(r['protected_delta_px'][k] for r in frames) for k in frames[0]['protected_delta_px']},
            'source_geometry_unchanged':True,'visual_acceptance':False,'user_acceptance':False}
    save(folder/'inertia_verification.json',report)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,3.5))
    for i,k in enumerate(controls):ax.plot(time,array[:,i],label=k)
    ax.axvline(3,color='black',ls='--',lw=1,label='Head input stops');ax.set(xlabel='Seconds',ylabel='Actual physics output',title='Official physics: actual motion and settling');ax.legend(ncol=2);fig.tight_layout();fig.savefig(out/'outputs.png',dpi=140);plt.close(fig)
    save(out/'review_spec.json',{'model':'deepseek-flash','effort':'high','max_tokens':14000,'images':images,
      'prompt':'这些是同一模型8秒动作按时间采样的实际画面，不是视频。前3秒头部运动，3秒后头部输入停止。仅根据画面判断头发与脸/发根有没有脱开、局部尖刺、突然跳变；停止后的发梢运动在这些静态采样中是否可辨。看不出细微运动就明确uncertain，不把头部整体运动当作头发物理摆动。不根据预期猜测有惯性，不声称看了未提供的视频或坐标。输出JSON：root_attachment,visible_defects,motion_before_stop,motion_after_stop,can_judge_inertia_from_samples,overall_visual_opinion,confidence。'})
    print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
