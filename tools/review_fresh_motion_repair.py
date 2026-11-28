"""Actual Editor captures and paired/chronological visual review of a face repair."""
from pathlib import Path
import argparse,json,shutil,time
from PIL import Image,ImageDraw
from capture_neck_roll_editor import open_model
from prepare_head_neck_depth_candidate import api
from deepseek_visual_review import call
from deepseek_workflow_driver import ROOT,read,save,sha
from frozen_docs import verify_frozen_docs


def main(project):
    freeze=verify_frozen_docs();folder=project/'rigging/native_autoface_fresh_v4';old=project/'rigging/native_autoface_fresh_v3'
    binding=read(folder/'binding.json');model=Path(binding['model']);audit=folder/'dynamic_audit';out=folder/'repair_visual_review';out.mkdir(exist_ok=False)
    if sha(model)!=binding['model_sha256'] or binding['frozen_snapshot']!=freeze:raise ValueError('Model changed')
    images=[]
    for name,pose in [('grid_60_0.png','X=30,Y=-30'),('grid_0_60.png','X=-30,Y=30')]:
        sheet=Image.new('RGB',(1024,540),(217,220,228));draw=ImageDraw.Draw(sheet)
        for i,src in enumerate([old/'dynamic_audit'/name,audit/name]):
            im=Image.open(src).convert('RGBA');im=im.resize((512,512),Image.Resampling.LANCZOS);sheet.paste(im,(512*i,0),im)
            draw.text((512*i+8,516),('BEFORE' if i==0 else 'AFTER')+' '+pose,fill='black')
        dest=out/('paired_'+name);sheet.save(dest);images.append({'path':str(dest),'label':'Actual Core before/after, same pose and identical geometry: '+pose})
    data=read(audit/'runtime_result.json');frames=[data['motion'][n] for n in [0,7,15,22,30,37,45,52,60,67,75,82]]
    sheet=Image.new('RGB',(1536,1260),(217,220,228));draw=ImageDraw.Draw(sheet)
    for i,row in enumerate(frames):
        im=Image.open(audit/(row['name']+'.png')).convert('RGBA');im=im.resize((384,384),Image.Resampling.LANCZOS)
        x=i%4*384;y=i//4*420;sheet.paste(im,(x,y),im);v=row['values'];draw.text((x+5,y+386),f"frame {int(row['name'].split('_')[1])}; X={v['ParamAngleX']:.1f} Y={v['ParamAngleY']:.1f}",fill='black')
    sheet.save(out/'chronological_12.png');images.append({'path':str(out/'chronological_12.png'),'label':'12 chronological samples from the actual 90-frame loop; not every video frame is supplied'})
    for name,label in [('sixteen_intermediates.png','Actual 16 non-key positions'),('grid_60_0.png','AFTER actual parameter X=30,Y=-30'),('grid_15_45.png','AFTER actual parameter X=-15,Y=15'),('grid_30_30.png','AFTER actual neutral X=0,Y=0'),('body_combined.png','AFTER body/head maximum combined tests; parameter ±10 is not physical 10 degrees')]:
        images.append({'path':str(audit/name),'label':label})
    before=api({'op':'status'});previous=Path(before['current']['file']);values=api({'op':'extension','action':'parameters','values':{},'reset':False})['values']
    frame=next(w for w in before['windows'] if w['title'].startswith('Live2D Cubism Editor'));captures=[]
    try:
        api({'op':'extension','action':'frame_size','width':1600,'height':1000});open_model(model)
        for i,v in enumerate([{}, {'ParamAngleX':30,'ParamAngleY':-30}]):
            api({'op':'extension','action':'parameters','values':v,'reset':True})
            cap=api({'op':'extension','action':'capture','name':'fresh4_'+str(time.time_ns())})
            if Path(cap['file']).resolve()!=model:raise ValueError('Wrong current native model')
            for row in cap['captures']:
                dest=out/f'editor_{i}.png';shutil.copy2(row['path'],dest);row.update(local_copy=str(dest),sha256=sha(dest))
                images.append({'path':str(dest),'label':'Actual native Editor GL, '+json.dumps(v)})
            captures.append({'values':v,'capture':cap})
        save(out/'editor_captures.json',captures)
    finally:
        open_model(previous);api({'op':'extension','action':'parameters','values':values,'reset':True})
        api({'op':'extension','action':'frame_size','width':frame['width'],'height':frame['height']})
        save(out/'restored_editor.json',{'file':str(previous),'values':values,'ui_input_used':False})
    prompt=('这是实际Cubism纹理修复前后与动作采样。仅脸底采用同角色SeeThrough原生神经LaMa派生，alpha、其他25个ModelImage和全部动作形状保持不变。'
        '先直接看图，不能因为修复已执行或数值很小就判合格。逐项JSON回答decision(candidate/reject/uncertain)、face_residue_change、hair_roots、neck_collar、body_clothes、intermediate_blur、chronological_samples、remaining。'
        '重点比较原来脸底刘海形色块是否真改善；前发图自身的深浅阴影仍可能存在，不能一概当成底图残影，也不能忽略实际明显灰边。'
        '检查头转动时脖子是否仍扭曲/断开、发根空腔、下颌硬接、帽子漂移和衣料异常。'
        '你只获得12个连续环采样和静态格图，不是90帧完整视频，不能声称逐帧看了全片。'
        '数字辅助说明：9键材质接合点误差最大0.000116px；16中间最大0.3561px；90帧最大0.3450px；鞋部位移0.000199px。'
        '颈部4.4px是整体跟随位移，非扭曲量；25个XY状态下网格直角偏差最大0.000117度，仍不代表真实枕骨位置已恢复。'
        'BodyAngle±10映射身体yaw±1.5度/pitch±0.8度；加随头运动后yaw最多3度/pitch1.4度。当前只绑定头身XY，眨眼/嘴/呼吸等尚未绑。'
        '只给实际可见结论与限制，不代替用户验收。')
    for im in images:im['sha256']=sha(im['path'])
    spec={'model':'deepseek-flash','frozen_snapshot':freeze,'candidate':str(model),'model_sha256':sha(model),'prompt':prompt,'images':images,'max_tokens':9000}
    save(out/'spec.json',spec);answer=call(out/'spec.json',out/'ds_review');print(json.dumps(answer,ensure_ascii=True),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);a=p.parse_args();main(a.project.resolve())
