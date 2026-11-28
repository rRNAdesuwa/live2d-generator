"""Blind image reading followed by a deterministic target gate.

The expected target is never included in the vision prompt. A separate Codex
review is still mandatory for this research run. This tool cannot approve PSDs.
"""
from pathlib import Path
import argparse
import json
from PIL import Image
from deepseek_visual_review import call, sha, write

PROMPT = '''比较图A（角色基准）与图B（待审图），只报告图B实际画出来的姿态，不猜目标。A、B各有全图与头部放大图。
请逐一看：鼻尖相对两眼/脸颊的位置、两侧脸宽、近远眼、下巴与颈前连接、能否见下巴底面/鼻底、头顶可见量、眼线斜率。仅瞳孔移位不是转头，仅面部下移不是低头，歪头不是抬头。
头转yaw使用观众画面坐标left/center/right/uncertain，pitch用up/level/down/uncertain。分别报告眼球视线gaze_x、gaze_y（同样的左右与上下枚举）。必须逐区域对比胸口图案/领口/腰饰/袖型/裙长/腿鞋/发型/瞳色，不能因为仍是同一角色就说衣服没变。
输出严格JSON：{"observed":{"yaw":"...","pitch":"...","gaze_x":"...","gaze_y":"...","yaw_confidence":0.0,"pitch_confidence":0.0,"gaze_confidence":0.0,"roll_near_level":true,"both_eyes_open":true},"evidence":{"yaw":"...","pitch":"...","gaze":"...","roll":"..."},"identity_preserved":true,"identity_changes":[],"body_pose_stable":true,"clothing_design_preserved":true,"clothing_changes":[],"linework_clear":true,"defects":[],"can_judge":true}。
无法确定就uncertain，不编精确三维角度。衣纹轻变与设计变化分别指出；疑似缺手指/附件、虹膜颜色漂移、胸口星形或领口变化须指出。只能根据实际图像，不承诺动作能力。'''


def review(reference, candidate, output, yaw, pitch):
    reference, candidate, output = Path(reference).resolve(), Path(candidate).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    images=[]
    for label, path in [('A',reference),('B',candidate)]:
        im=Image.open(path).convert('RGB'); w,h=im.size
        crop=output/(label+'_head_qa.png')
        im.crop((int(w*.18),0,int(w*.82),int(h*.34))).save(crop)
        images.extend([{'label':label+' full','path':str(path),'sha256':sha(path)},
                       {'label':label+' head crop, QA only','path':str(crop),'sha256':sha(crop)}])
    spec=output/'spec.json'
    write(spec,{'prompt':PROMPT,'images':images,'max_tokens':32768})
    answer=call(spec,output/'deepseek')
    obs=answer.get('observed',{})
    failures=[]
    for axis,target in [('yaw',yaw),('pitch',pitch)]:
        if obs.get(axis)!=target or obs.get(axis+'_confidence',0)<.8:
            failures.append(axis+': expected '+target+', observed '+str(obs.get(axis)))
    for key in ('roll_near_level','both_eyes_open'):
        if obs.get(key) is not True:
            failures.append(key)
    # 2026-11-12 user clarification: direction images may contribute only heads.
    # Clothing/body differences are informative, never rejection reasons here.
    for key in ('identity_preserved','linework_clear','can_judge'):
        if answer.get(key) is not True:
            failures.append(key)
    if obs.get('gaze_x')!=yaw or obs.get('gaze_y')!=pitch or obs.get('gaze_confidence',0)<.8:
        failures.append('gaze does not confidently match head target')
    report={'schema':'generation-double-review/1','reference':str(reference),'reference_sha256':sha(reference),
            'candidate':str(candidate),'candidate_sha256':sha(candidate),
            'expected':{'yaw':yaw,'pitch':pitch},'take_scope':'head_only',
            'body_clothing_differences_block':False,'blind_review':str(output/'deepseek/answer.json'),
            'blind_review_sha256':sha(output/'deepseek/answer.json'),
            'automated_gate':'reject' if failures else 'candidate_for_second_review',
            'failures':failures,'second_review':'pending','status':'unapproved','user_acceptance':False}
    write(output/'gate.json',report)
    print(json.dumps({'gate':report['automated_gate'],'failures':failures},ensure_ascii=False),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',required=True,type=Path);p.add_argument('--candidate',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--yaw',required=True,choices=['left','center','right'])
    p.add_argument('--pitch',required=True,choices=['up','level','down'])
    a=p.parse_args();review(a.reference,a.candidate,a.output,a.yaw,a.pitch)
