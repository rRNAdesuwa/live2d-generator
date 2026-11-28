"""Record a conditional coordinate solution, never promote it to art acceptance."""
from pathlib import Path
import hashlib,json
from frozen_docs import verify_frozen_docs

ROOT=Path(__file__).resolve().parents[1]
RIG=ROOT/'workspace/single_front_native_20261113/rigging'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    freeze=verify_frozen_docs();out=RIG/'native_neck_depth_v15/body_relative';binding=read(out/'binding.json')
    if binding['frozen_snapshot']!=freeze or sha(binding['model'])!=binding['model_sha256']:raise ValueError('Stale model/freeze')
    visual=out/'visual_review/api_retry1b/answer.json';answer=read(visual);identity=read(out/'evidence/blind_identity.json')
    votes=[]
    for row in answer['pose_comparisons']:
        match=next((item for item in identity if item['label']==row['pose']+' sample '+row['best']),None)
        votes.append({'pose':row['pose'],'preferred_depth':match['candidate'] if match else None,'confidence':row.get('confidence')})
    measured=read(out/'coordinate_verification.json');coverage=read(out/'attachment_coverage.json');exposure=read(out/'visible_neck_centerline.json');old_exposure=read(RIG/'native_eyes_v11/visible_neck_centerline.json')
    report={'schema':'coordinate-head-neck-solution/2','status':'geometry_method_verified_depth_candidate_not_accepted','frozen_snapshot':freeze,
      'model':binding['model'],'model_sha256':binding['model_sha256'],'baseline':binding['baseline'],'baseline_preserved':True,
      'research':{
        'searched':'GitHub repository search plus fixed-commit source reads; official Cubism tutorials/manuals',
        'drop_in_anatomical_occiput_locator_verified':False,
        'psd2live':{'url':'https://github.com/tsunehimatoi/psd2live/blob/067ded459b6ed1b7e0d1566ce7b1fd04223bee06/algorithms/binding/src/neckV4/kotlin/io/github/psd2live/algorithms/binding/NeckV4Inputs.kt','finding':'Requires externally supplied common head/neck canvas pivot and body/breath frame; does not discover a hidden anatomical occiput.'},
        'autolive2d':{'url':'https://github.com/Fenglin-Maple/AutoLive2d/blob/d5520a61c1df23dd26f79e4cc54e718a7be72cb3/docs/project-algorithms-and-workflow.md','finding':'Body plus local head carrier, adjustable neck/head pivot and pseudo-depth; not verified as a drop-in CMO repair.'},
        'native_rotation':{'url':'https://docs.live2d.com/en/cubism-editor-manual/apply-3d-rotation-expression-settings/','finding':'Native canvas XY pivot, pre-rotation Z offset and orthographic perspective=0 are available.'},
        'glue':{'url':'https://docs.live2d.com/en/cubism-editor-manual/glue/','finding':'Can join overlapping mesh vertices, but does not choose an anatomical pivot; following a moving chin can still stretch a neck.'}},
      'coordinate_method':{
        'terminology':'Cubism deformers and ArtMesh coordinates, not a pre-existing anatomical bone skeleton',
        'steps':['Read saved CMO3 deformer grids, pivots, hierarchy and parameter forms.',
                 'Use actual Core neck vertices to fit every relevant parent-local frame into one common canvas frame.',
                 'Measure the center of the neck mesh top edge; use it as an explicit projected attachment, never label it a detected occiput.',
                 'Keep neck shape under the body/breath ancestor; move the complete head including hair around the same pivot.',
                 'Represent front-plane depth as an explicit uncertain parameter and compare bounded signed values.',
                 'Native canvas-space generation cancels already animated body ancestors; restore the measured body carrier with q_new=q_native*T_pose*inverse(T_rest) using row vectors.',
                 'Check actual key and intermediate positions, rectangle shear, head/hair agreement, cap coverage, visible neck length and numerical mesh health; then perform separate visual reviews.'],
        'measured_neck_top_mid_canvas':binding['joint_canvas'],'canvas':[1280,1280],'assumed_depth_px':40,
        'anatomical_occiput_measured':False,'local_coordinates_export':str(out/'skeletal_coordinates.json'),
        'parent_frame_fit_max_error_px':binding['max_carrier_fit_error_px']},
      'verification':{k:measured[k] for k in ['states','nonfinite','flipped_triangles','unaffected_sources_checked','unexpected_local_changes','neck_body_feet_max_world_delta_from_baseline_px','neutral_head_max_world_delta_px']},
      'neck_cap':{'samples':306,'minimum_face_covered_fraction':coverage['min_neck_cap_opaque_covered_fraction'],'max_rectangle_angle_error_deg':coverage['max_neck_axis_deviation_from_right_angle_deg'],'note':'Two cap samples in the most extreme combinations fall below face alpha 0.8; no claim of 100 percent coverage.'},
      'exposed_neck_centerline':{'method':exposure['method'],'neutral_px':exposure['neutral_length_px'],'trial_max_px':exposure['max_length_px'],'baseline_max_px':old_exposure['max_length_px'],'trial_up_px':exposure['results'][22]['visible_neck_centerline_length_px'],'baseline_up_px':old_exposure['results'][22]['visible_neck_centerline_length_px']},
      'deepseek':{'image_bytes_sent':True,'model':'deepseek-flash','images':12,'blind_labels':True,'answer':str(visual),'votes':votes,'can_confirm_anatomical_occiput':answer['can_confirm_anatomical_occiput'],
                  'earlier_v5_detection_test':str(RIG/'native_neck_body_v5/neck_visual_review/test_conclusion.json'),'earlier_result':'Missed severe neck shear in three retained tests. Not a standalone acceptance gate.',
                  'retry':'First identical-image call used all 6500 output tokens in reasoning. Retried with 20000 max tokens. A local UTF-8 preparation error created an empty retry1 output before the actual successful retry1b call; no extra image verdict was discarded.'},
      'codex_second_review':{'observed':'Whole-head depth gives the jaw more movement relative to a straight neck, especially lateral turns; face/hair local fitting is retained. At upward and combined tilt extremes the exposed neck is long and block-like. Continuous sampled frames show no new multi-image double contour, but source art remains soft when magnified.',
                            'decision':'Keep +40 as a bounded geometry experiment, not a complete anatomical/naturalness fix. Negative depth compresses the visible neck and was not preferred by the blind reviewer.'},
      'next_required_work':['Separate yaw depth from pitch/roll exposure constraints and retain body-relative evaluation. Do not correct it by pulling the neck toward the moving chin.',
                            'Treat unknown skull-base depth as an authored prior or use a matching side/three-quarter reference for additional anatomical information; 2D bone coordinates alone cannot identify it uniquely.',
                            'Do not merge this candidate into v12-v14 controls or freeze a success claim until the remaining neck-length problem is resolved.'],
      'source_pixels_modified':False,'frozen_docs_modified':False,'user_acceptance':False}
    save(out/'solution_report.json',report)
    sources=['prepare_head_neck_depth_candidate.py','restore_native_head_body_carrier.py','preview_neck_depth_trial.py','package_neck_depth_trial.py','measure_visible_neck_centerline.py','cubism_native_body_ops.py','deepseek_visual_review.py']
    save(out/'source_snapshot.json',{'timing':'post-run snapshot; v15 preparation predates the signed-comparison CLI update and is not falsely re-stamped','tools':[{'path':str(ROOT/'tools'/s),'sha256':sha(ROOT/'tools'/s)} for s in sources]})
    plan_path=RIG/'config/active_goal_plan.json';plan=read(plan_path)
    plan['current_user_priority']='Investigate skull-base/neck attachment using GitHub, native coordinates, actual images and direct DeepSeek audit.'
    plan['neck_depth_experiment']={'candidate':binding['model'],'sha256':binding['model_sha256'],'report':str(out/'solution_report.json'),'status':report['status'],'not_merged_into_v12_v14':True}
    plan['next_stage']='Remain focused on neck attachment. Coordinate conversion and body-relative native generation now work, but pitch/roll visible-neck length remains unresolved. Do not resume unrelated controls or label the full goal complete.'
    save(plan_path,plan)
    note='''\n\n## 2026-11-13 当前用户头颈请求：共同坐标、深度与真实原生生成\n\nGitHub再查psd2live固定067ded459b6ed1b7e0d1566ce7b1fd04223bee06的NeckV4Inputs/Algorithm及AutoLive2d固定d5520a61c1df23dd26f79e4cc54e718a7be72cb3工作流，未验证到自动定位隐藏枕骨的即用修复器。官方原生3D旋转支持画布XY支点与Z偏移，Glue只粘顶点不识别枕骨。研究存native_neck_depth_v15/research.json及body_relative/solution_report.json。\n\n从v11实际Core颈网格上沿测得接点(628.499858,222.999973)，取代之前遮挡重叠中点(628,243)作为本次二维几何试验支点；仍非解剖枕骨测量。tools/prepare_head_neck_depth_candidate.py只改Rotation2支点和整体NativeHeadXY，用安装版真实CRotate3DExtension比较Z=+40(v15)/-40(v16)。tools/cubism_native_body_ops.py增加显式replace_existing及重复扩展拒绝，防止重复原生生成器。四正文和锁未修改，冻结开始/结束通过。\n\n关键发现：在已经有ParamAngleX/Y驱动身体的模型上直接原生生成，生成器会计算并抵消动画父级，原始v15/v16不能当最终候选。tools/restore_native_head_body_carrier.py用同姿势实测颈网格拟合身体坐标框，按行向量q_new=q_native*T_pose*inverse(T_rest)恢复共同身体运动，误差上限0.00006034px。原始试验保留，修正产物在各版本body_relative，均原生保存导出；不覆盖原v11。+40模型SHA75c6d84d8c2e892ea0307767d955c3830c94e39f83c51218c766ba30f21f846e，-40模型SHA33bc1835eb74be3662b12cb357953991e5de6bb34a904ecb6036f896ee13fd3a。\n\n共同姿势104状态（25XY含中间点、16XYZ/身体/呼吸极值、3临时隐藏发诊断、60连续）已分别完成。最终v15body_relative预览48866/session23404；v16body_relative48868/session78659；基准v11对照48862/session55190。原始未校正v15预览48864/session88311不可混用。72无关对象局部形/父级无变化，实际颈/衣/脚与同姿势v11逐点差0；默认头差0.0000763px。左右转时整个脸和头发分别平移约-8.305/+8.327px，组内差<0.003px，未扩大脸或单独甩发。颈矩形偏90度最大0.0001114度，无翻面/非有限。\n\n不能通过：+40最坏颈顶306点中两点面部alpha低于0.8，最低覆盖0.993464，不再写100%。tools/measure_visible_neck_centerline.py按真实三角形与面部/领口alpha测可见颈中线（排除头发遮挡），正面14.098px；+40抬头26.981px（基准21.269），最大组合39.499px（基准29.290）。Codex二审确认左右转更偏下颌后方，但抬头/侧倾组合明显偏长；只是几何试验，不是解决成功。\n\n直接DeepSeek发送12张真实图像，顺序盲化。初次6500输出全被reasoning占用以length结束，保留失败；同一组图片/同一提示提升到20000后api_retry1b成功（中间本地GBK解码错误导致api_retry1空目录，无API调用）。DS四组两组偏好+40、两组偏好基准，-40无优选；不确认解剖枕骨，未独立认证自然。具体answer、blind_identity及两版视频在v15/body_relative/visual_review与evidence。先前v5三次DS漏检仍有效，不能拿本次排序推翻。\n\n当前Editor通过API打开v15/body_relative/HeadNeck_BodyRelative.cmo3，展示X30/Y0；实际GL转头/极值捕获在editor_evidence。skeletal_coordinates.json导出Warp5/Rotation2/NativeHeadXY各关键形原始父坐标。SDK保留v11原待机motion及EyeBlink组。active_goal_plan记录新用户优先事项和未通过状态，v12-v14其他控制尚未合并此次接点试验。下一步必须独立约束yaw深度与pitch/roll可见颈长，不能再拉颈追下巴或靠发遮住问题；真实隐藏枕骨需要额外侧面信息/明确深度假设。没有新Qwen/SeeThrough，没有子代理/DSH/UI输入，没有改冻结文档；全目标继续active，不标完成。\n'''
    with (ROOT/'WORKLOG.md').open('a',encoding='utf-8') as stream:stream.write(note)
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen changed')
    print(json.dumps({'report':str(out/'solution_report.json'),'ds_preferences':votes,'status':report['status']},ensure_ascii=False))

if __name__=='__main__':main()
