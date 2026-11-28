"""Blind numerical neck-shear review with actual CMO3 coordinates and no images."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from cubism_doc_api import ModelDocument
from deepseek_visual_review import call
from frozen_docs import verify_frozen_docs

ROOT=Path(__file__).resolve().parents[1]
RIG=ROOT/'workspace/single_front_native_20261113/rigging'
OUT=RIG/'native_integrated_controls_v18/coordinate_review'
def save(p,j):p.write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def prepare():
    freeze=verify_frozen_docs();OUT.mkdir(exist_ok=False)
    old=RIG/'native_neck_body_v5/NeckBody_Coupled_05.cmo3';new=RIG/'native_integrated_controls_v18/Integrated_HeadBody_18.cmo3'
    samples=[];truth=[]
    for label,path,x in [('S0',old,30),('S1',new,30),('S2',old,-30),('S3',old,0)]:
        d=ModelDocument(path);f=next(f for p,f in d.forms(d.source('Warp5')) if p['ParamAngleX']==x and p['ParamAngleY']==0)
        a=np.fromstring(d.field(f,'positions').text,sep=' ').reshape(-1,2)
        top=a[abs(a[:,1]-a[:,1].min())<.001];bottom=a[abs(a[:,1]-a[:,1].max())<.001]
        top=top[np.argsort(top[:,0])][[0,-1]];bottom=bottom[np.argsort(bottom[:,0])][[0,-1]]
        shear=float(top[:,0].mean()-bottom[:,0].mean());height=float(bottom[:,1].mean()-top[:,1].mean())
        rf=next(f for p,f in d.forms(d.source('Rotation2')) if all(v==0 for v in p.values()))
        if rf.get('isReflectX')!='false' or rf.get('isReflectY')!='false':raise ValueError('Unexpected reflected frame')
        angle=np.deg2rad(float(rf.get('angle')));scale=float(rf.get('scale'))
        linear=scale*np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        # Four decimal places omit <0.000024 px for these source transforms.
        rounded=np.round(linear,4)
        if np.max(abs(np.linalg.solve(linear,[-shear,0])-np.linalg.solve(rounded,[-shear,0])))>.001:raise ValueError('Frame rounding exceeds coordinate tolerance')
        samples.append({'id':label,'space':'shared body parent local; parent body rotation already excluded','unit':'model pixel',
                        'top_left':top[0].tolist(),'top_right':top[1].tolist(),'bottom_left':bottom[0].tolist(),'bottom_right':bottom[1].tolist(),
                        'head_displacement_to_shared_parent_linear':rounded.tolist()})
        truth.append({'id':label,'source_model':str(path),'source_sha256':sha(path),'parameter_x':x,'sheared':abs(shear)>.001,
                      'top_center_minus_bottom_center_x':shear,'axis_deviation_deg':float(np.rad2deg(np.arctan2(abs(shear),height))),
                      'required_top_translation_common_parent':[-shear,0]})
    prompt='''以下四组是直接读取 Cubism CMO3 脖子变形器的真实四角坐标，标签未透露版本或结论。本次不发送任何图像，请不要声称看到了图像。坐标已处于同一个身体父坐标系，父级身体转动不属于脖子剪切。要求脖子在此坐标系为直角矩形、固定下边沿，不调整宽高；上边沿允许整体平移。请独立计算每组上/下边沿中心的横向错位，判断是否发生剪切；若是，给出只移动上边沿恢复矩形的平移量，并指出整个头部（脸、头发、饰物）的共同平移量。head_displacement_to_shared_parent_linear 是头部局部位移到共同父坐标的线性映射。给出中间网格行随高度插值的规则，说明何时仅平移上边沿不足以得到矩形，并明确这些坐标能否证明连接在枕骨。输出JSON：samples:[{id,sheared,top_center_minus_bottom_center_x,axis_deviation_deg,top_translation_common_parent:[dx,dy],whole_head_translation_local:[dx,dy]}],interior_rule,limits,anatomical_occiput_proven。数值误差允许0.02px / 0.05度。真实数据如下：\n'''+json.dumps(samples,ensure_ascii=False)
    save(OUT/'input_coordinates.json',{'frozen_snapshot':freeze,'samples':samples})
    save(OUT/'ground_truth.json',{'not_sent_to_model':True,'samples':truth})
    save(OUT/'review_spec.json',{'model':'deepseek-flash','effort':'high','max_tokens':12000,'review_mode':'coordinate_review','images':[],'prompt':prompt})
    call(OUT/'review_spec.json',OUT/'api')

def verify(report_name='test_result.json'):
    truth=json.loads((OUT/'ground_truth.json').read_text(encoding='utf-8'));answer=json.loads((OUT/'api/answer.json').read_text(encoding='utf-8'));rows=[]
    for target in truth['samples']:
        got=next(s for s in answer['samples'] if s['id']==target['id']);delta=target['required_top_translation_common_parent']
        rows.append({'id':target['id'],'detection_correct':got['sheared']==target['sheared'],
                     'shear_error_px':abs(got['top_center_minus_bottom_center_x']-target['top_center_minus_bottom_center_x']),
                     'angle_magnitude_error_deg':abs(abs(got['axis_deviation_deg'])-target['axis_deviation_deg']),
                     'reported_signed_angle_matches_shear':bool(np.sign(got['axis_deviation_deg'])==np.sign(target['top_center_minus_bottom_center_x'])),
                     'top_translation_error_px':float(np.max(abs(np.array(got['top_translation_common_parent'])-delta))),
                     'head_translation_error_px':float(np.max(abs(np.array(got['whole_head_translation_local'])-delta)))})
    valid=all(r['detection_correct'] and r['shear_error_px']<=.02 and r['angle_magnitude_error_deg']<=.05 and r['reported_signed_angle_matches_shear'] and r['top_translation_error_px']<=.02 and r['head_translation_error_px']<=.02 for r in rows)
    report={'schema':'deepseek-coordinate-shear-test/1','samples':rows,'all_numeric_checks_pass':valid,'images_supplied':False,
            'model_claims_anatomical_proof':answer.get('anatomical_occiput_proven'),
            'scope':'Four actual local-deformer coordinate cases. This is assisted geometric auditing, not demonstrated visual diagnosis, autonomous repair or anatomical correctness.',
            'verifier_note':'The answer explicitly defines signed angles (+x positive). Compare magnitudes to unsigned geometric reference and verify sign separately. The initial test_result.json used unsigned subtraction and falsely flagged S2; it is retained. No additional API call was made.',
            'earlier_visual_test':str(RIG/'native_neck_body_v5/neck_visual_review/test_conclusion.json'),'user_acceptance':False}
    dest=OUT/report_name
    if dest.exists():raise ValueError('Do not overwrite an existing review receipt')
    save(dest,report);print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--verify',action='store_true');p.add_argument('--report-name',default='test_result.json');a=p.parse_args()
    if a.verify:verify(a.report_name)
    else:prepare();verify()
