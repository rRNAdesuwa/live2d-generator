"""Record reviewed candidates and remaining full-goal work without changing frozen docs."""
from pathlib import Path
import hashlib,json
from PIL import Image,ImageDraw
from frozen_docs import verify_frozen_docs
from package_head_motion_evidence import neutral

ROOT=Path(__file__).resolve().parents[1]
RIG=ROOT/'workspace/single_front_native_20261113/rigging'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,j):p.write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    freeze=verify_frozen_docs();v17=RIG/'native_integrated_controls_v17';v18=RIG/'native_integrated_controls_v18';b=read(v18/'binding.json')
    if sha(b['model'])!=b['model_sha256'] or b['frozen_snapshot']!=freeze:raise ValueError('Stale candidate')
    coverage=read(v18/'attachment_coverage.json');coords=read(v18/'coordinate_verification.json');exposure=read(v18/'visible_neck_centerline.json')
    prior=read(RIG/'native_neck_depth_v15/body_relative/visible_neck_centerline.json')
    ds=read(v18/'visual_review/api/answer.json');numeric=read(v18/'coordinate_review/test_result_v2.json')
    controls=read(v17/'controls_verification.json');sliders=read(v17/'slider_visibility.json')
    report={'schema':'reviewed-integrated-neck-candidate/1','status':'coordinate_method_verified_visual_anatomy_not_accepted','frozen_snapshot':freeze,
      'model':b['model'],'model_sha256':b['model_sha256'],'actual_editor_opened':True,'editor_receipt':str(v18/'editor_review/capture_receipt.json'),
      'primary_research':read(RIG/'native_neck_depth_v15/body_relative/solution_report.json')['research'],
      'coordinate_method':{
        'joint_canvas':b['joint_canvas'],'canvas_size':[1280,1280],'anatomical_joint_measured':False,'assumed_depth_px':40,
        'readable_data':str(v18/'skeletal_coordinates.json'),'frame_rule':'Transform all points into a shared body parent; never subtract unrelated local spaces.',
        'rectangle_rule':'For parallel equal-width horizontal edges: dx=bottom_center.x-top_center.x. Apply t*dx to neck rows (t=0 bottom,1 top); apply the full vector through inverse head-to-parent linear transform to the whole head group.',
        'movement_rule':'Use neck-top projected pivot and common body/breath carrier. Do not glue the neck to the moving chin. Keep whole-head local face/hair shapes intact.',
        'native_carrier_rule':'Native rotation generation may cancel already animated body ancestors; restore q_new=q_native*T_pose*inverse(T_rest) from actual Core measurements.',
        'exposure_rule':'No adjustment within 0.7–1.8 times neutral visible neck; smooth limits outside. Explicit art prior, not anatomical evidence.'},
      'actual_neck_verification':{'states':104,'nonfinite':coords['nonfinite'],'flipped_triangles':coords['flipped_triangles'],
        'neck_cap_samples':coverage['neck_cap_samples'],'min_neck_cap_covered_fraction':coverage['min_neck_cap_opaque_covered_fraction'],
        'max_right_angle_error_deg':coverage['max_neck_axis_deviation_from_right_angle_deg'],
        'head_hair_translation_spread_px':coords['head_hair_translation_spread_max_px'],
        'neck_body_feet_same_pose_delta_px':coords['neck_body_feet_same_pose_delta_px'],
        'visible_neck_range_px':[exposure['min_length_px'],exposure['max_length_px']],
        'prior_max_px':prior['max_length_px'],'normal_up_prior_px':prior['results'][22]['visible_neck_centerline_length_px'],'normal_up_current_px':exposure['results'][22]['visible_neck_centerline_length_px']},
      'deepseek_visual_review':{'answer':str(v18/'visual_review/api/answer.json'),'images_sent':9,'paired_preferences':[{'pose':s['pose'],'preferred':s['preferred']} for s in ds['pairs']],
        'anatomical_pivot_confirmed':False,'material_error':'P2A is v15 and has 35.610px visible centerline; P2B is v18 and has 29.655px. DS described A as shorter than B. This directional error is retained, so its visual neck-length judgement is not a reliable acceptance gate.'},
      'deepseek_coordinate_test':{'result':str(v18/'coordinate_review/test_result_v2.json'),'images_sent':0,'correct_detection':4,'samples':4,
        'all_numeric_checks_pass':numeric['all_numeric_checks_pass'],'limitation':numeric['scope'],
        'prior_visual_misses':str(RIG/'native_neck_body_v5/neck_visual_review/test_conclusion.json')},
      'codex_second_review':{
        'neck':'Normal up pose retained; extreme exposed neck reduced without the prior blanket compression. Hidden-hair side view confirms the neck is offset behind the moving chin in projection. The straight neck and abrupt jaw intersection still look stylized/tubular; this does not recover a hidden occiput or prove anatomical correctness.',
        'sampled_motion':'Inspected fixed-scale actual sampled neck views. No clear new double contour or detached gap in those inspected frames. Full 60-frame motion is packaged; a contact sheet is not a claim of watching every frame as video.',
        'control_art':'Pupil shrink preserves iris outer ring; spiral replacement is clear. Generic mouth is sharper/flatter than source art. Closed eyelid line is thick with curled inner corners/crease; not final art acceptance.',
        'decision':'Keep v18 as the reproducible coordinate-constrained candidate. Reject v17 as an improvement in ordinary neck exposure. Do not continue arbitrary depth or length tuning and do not freeze an anatomical-success claim.'},
      'controls_inherited_from_v17':{'actual_states':399,'actual_slider_states':90,'visibly_active_parameters':sliders['visibly_changed'],'parameter_count':sliders['parameters'],
        'closed_mouth_sampled_coverage':read(v17/'closed_mouth_coverage.json')['all_sampled_points_covered'],'eye_switch_checks':controls['all_eye_replacement_checks'],
        'unaffected_sources_from_v17':coords['unaffected_sources_checked'],'unexpected_local_changes':coords['unexpected_changes'],
        'atlas_unchanged':all(t['same_as_v17'] for t in coords['native_atlas']),
        'useful_contexts':{'ParamMouthForm':'Mouth open (verified at 0.65)','ParamEyeLSmile':'Left eye partly closed (verified at 0.4)','ParamEyeRSmile':'Right eye partly closed (verified at 0.4)'},
        'hair_physics_limit':'Output amplitude verified. Input stop settled within about two frames in this capture; lingering pendulum-like inertia/naturalness is not established.',
        'runner_limits':[controls['runner_transport'],sliders['runner_limitation']]},
      'source_pixels_modified':False,'frozen_docs_modified':False,'user_acceptance':False,
      'remaining_full_goal':['Neck anatomical/art acceptance','Eye-corner cleanup and mouth style review','Hair inertial response refinement','Full pose branches','DS independent layer/coordinate workflow','Fresh-input end-to-end reproduction','Concrete final documentation and resolution of current user-only freeze rule']}
    save(v18/'solution_report.json',report)
    save(v17/'quality_decision.json',{'status':'neck_limit_rejected_controls_functionally_verified','visual_answer':str(v17/'visual_review/api/answer.json'),
         'codex_review':'Blanket neck-exposure saturation shortened ordinary up-gaze. All 30 controls have actual pixel effects; art limitations remain as recorded in v18 solution_report.json.',
         'user_acceptance':False})
    sheet=Image.new('RGB',(5*320,5*342),(218,221,229));draw=ImageDraw.Draw(sheet)
    for row,y in enumerate([30,15,0,-15,-30]):
        for col,x in enumerate([-30,-15,0,15,30]):
            idx=([-30,-15,0,15,30].index(y))*5+col
            sheet.paste(neutral(v18/'joint_audit'/f'neck_{idx:03d}.png').resize((320,320),Image.Resampling.LANCZOS),(col*320,row*342))
            draw.text((col*320+8,row*342+322),f'X{x:+} Y{y:+}',fill=(20,20,30))
    sheet.save(v18/'evidence/keys_and_midpoints.png')
    plan_path=RIG/'config/active_goal_plan.json';plan=read(plan_path)
    plan.update(current_model=b['model'],current_model_sha256=b['model_sha256'],current_motion=str(v18/'sdk/motions/IdleBreathFinal.motion3.json'),current_preview='http://127.0.0.1:48876/',last_goal_turn_classification='progress')
    updates={
      'head_neck_hair':('coordinate_and_exposure_constraints_verified_art_acceptance_pending',[str(v18/'solution_report.json')],'Coordinates prevent shear and preserve head/hair coupling. Hidden anatomical depth remains an authored prior; no user acceptance.'),
      'mouth':('functional_transition_and_closed_occlusion_verified_style_pending',[str(v17/'closed_mouth_coverage.json'),str(v17/'visual_review/api/answer.json')],'Generic mouth looks sharper/flatter than native source. Review style before final acceptance.'),
      'circle_eyes':('actual_mutually_exclusive_switch_verified',[str(v17/'controls_verification.json'),str(v17/'evidence/E6.png')],'No normal iris at spiral endpoint; closed eye also hides spiral. User acceptance pending.'),
      'pupil_shrink':('actual_local_pupil_contraction_verified',[str(v17/'controls_verification.json'),str(v17/'evidence/E5.png')],'Local pupil footprint shrinks while iris outer-ring vertices stay fixed; highlight tail art remains reviewable.'),
      'all_sliders':('30_of_30_bound_and_visibly_active',[str(v17/'slider_visibility.json'),str(v18/'coordinate_verification.json')],'Mouth-form and eye-smile require active mouth/eye contexts. Geometry/pixel activity does not imply final art quality.'),
      'deepseek_review':('image_transport_and_coordinate_assisted_review_verified_visual_neck_unreliable',[str(v18/'coordinate_review/test_result_v2.json'),str(v18/'visual_review/api/answer.json')],'Four coordinate cases correct; image-only neck diagnosis remains unreliable. Autonomous all-layer workflow and fresh reproduction not yet done.')}
    for item in plan['requirements']:
        if item['id'] in updates:
            status,evidence,remaining=updates[item['id']];item.update(status=status,evidence=evidence,remaining=remaining);item.pop('next',None)
    plan['neck_depth_experiment']={'candidate':b['model'],'sha256':b['model_sha256'],'report':str(v18/'solution_report.json'),'status':report['status'],'merged_into_integrated_controls':True}
    plan['next_stage']='Current neck coordinate method and bounded v18 candidate are recorded. Do not claim recovered occipital anatomy or retune blindly. Preserve current user priority; remaining full-goal stages still include eye/mouth art, physical inertia, poses, DS autonomous replay and documentation.'
    plan['latest_source_snapshot']={'timing':'post-run; earlier source snapshots and API receipts retained','tools':[{'path':str(ROOT/'tools'/name),'sha256':sha(ROOT/'tools'/name)} for name in ['bind_neck_exposure_controls.py','preview_neck_depth_trial.py','complete_integrated_control_review.py','package_neck_band_evidence.py','test_deepseek_neck_coordinates.py','deepseek_visual_review.py','record_integrated_goal_progress.py']]}
    save(plan_path,plan)
    note='''\n## 2026-11-13 v18 颈部候选、DS坐标审核与整合回执\n\n- v18模型 native_integrated_controls_v18/Integrated_HeadBody_18.cmo3，SHA256 37dcec060bbb0ee68cee46572328de7cb596e080faf1f9f6e94737107ea29aa5。保留普通颈长0.7–1.8倍中性范围，仅在范围外平滑限幅；最大头平移9.76685px。不是测得真实枕骨。\n- 官方Core实际104状态完成，browser runner0errors；颈长7.049–29.655px，普通抬头26.980993px与旧v15一致，旧全组最大39.499px。颈顶306点覆盖100%，角度误差0.000105度，头/发共同平移差0.000344px，颈/身体/脚同姿势变化0.000115px数值误差。85无关来源局部形/父级不变，原生图集与v17字节一致。\n- v18 DS九图视觉审核完成：P1/P3 same，P2/P4 uncertain；P2长度方向说反（A旧35.610px，B新29.655px），原文保留。Codex已看P1A/P2B/P3A/P4B/八帧序列及Editor两姿势；正常抬头恢复、极端偏长缩减，仍有平直颈柱/下颌尖角读法，不标解剖正确或用户验收。\n- DS无图坐标辅助测试 coordinate_review/api/answer.json：4组真实CMO3四角，2剪切/2矩形均判对，头和颈上沿修正分别-28.391838/+27.720406px。模型明确不证明枕骨。第一次本地验证把模型明示的有符号角减无符号基准误报，test_result.json保留；test_result_v2.json按角度绝对值及方向分别核验全通过，无第二次API。实际头父角-0.0000472358度，输入矩阵四位小数取整，最大误差0.000024px另存frame_rounding_verification.json。\n- v17既有399状态与90滑条状态完成收尾：30/30滑条有实际画面像素变化（不是只查绑定）；闭嘴通用嘴顶点与三角形中心被Native_face实际alpha覆盖。眉毛都有效；MouthForm需张嘴、EyeSmile需部分闭眼。\n- 物理幅度较v13扩大，根部/脸/颈手动头发控制位移0；停止输入后约两帧回零，尚不能称自然惯性摆动。\n- 当前Editor已API打开v18并复位中性，未覆盖v15/v17。预览48876/session59643；实拍editor_review/capture_receipt.json；4秒颈部和全身视频在evidence。没有UI输入。\n- config/active_goal_plan.json已从v11旧进度更新，13项原目标全部保留。solution_report.json包含GitHub来源、坐标公式、DS失误、功能证据及限制。四正文/锁不变；完整目标active且本轮progress，姿势、DS独立全流程、换图复现、冻结最终文档仍未做。\n'''
    with (ROOT/'WORKLOG.md').open('a',encoding='utf-8') as f:f.write(note)
    print(json.dumps({'report':str(v18/'solution_report.json'),'current_model':b['model'],'goal':'active; progress; full objective unchanged','frozen_bundle':freeze['bundle_sha256']},ensure_ascii=False))

if __name__=='__main__':main()
