"""Record source research, measured anchors and the bounded experiment decision."""
from pathlib import Path
import json
from bind_neck_roll_transition import ROOT, save, sha
from frozen_docs import verify_frozen_docs


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    freeze=verify_frozen_docs()
    rig=ROOT/'workspace/single_front_native_20261113/rigging'
    old=rig/'native_integrated_controls_v18'
    trial=rig/'native_neck_roll_transition_v20'
    binding=read(trial/'binding.json')
    numeric=read(trial/'coordinate_verification.json')
    coverage=read(trial/'attachment_coverage.json')
    ds=read(trial/'visual_review/api/answer.json')
    native=read(trial/'editor_review/status.json')
    pivot=read(rig/'config/17_neck_top_depth_trial.json')
    report={
        'schema':'head-neck-attachment-research/1',
        'frozen_snapshot':freeze,
        'question':'在很弱的图像判断能力下，用实际 Cubism 坐标定位并连接头、颈、身体。',
        'conclusion':'有现成颈部运动算法可借鉴，未核实到能从本模型自动恢复隐藏枕骨的即用方案。现有二维变形器坐标能确定人工转轴和接缝，不能唯一确定枕骨的三维位置。',
        'sources':[
            {'url':'https://github.com/tsunehimatoi/psd2live/blob/067ded459b6ed1b7e0d1566ce7b1fd04223bee06/algorithms/binding/src/main/kotlin/io/github/psd2live/algorithms/binding/NeckAlgorithm.kt',
             'finding':'真实实现按颈高 smoothstep 混合头Z旋转，上部跟头、下部跟身体；只解决颈倾过渡，pivot 是外部输入。'},
            {'url':'https://github.com/tsunehimatoi/psd2live/blob/067ded459b6ed1b7e0d1566ce7b1fd04223bee06/algorithms/binding/src/neckV4/kotlin/io/github/psd2live/algorithms/binding/NeckV4Inputs.kt',
             'finding':'要求 neck pivot 与共同头部 pivot 完全相同，并要求身体/呼吸坐标系一致。'},
            {'url':'https://github.com/tsunehimatoi/psd2live/blob/067ded459b6ed1b7e0d1566ce7b1fd04223bee06/algorithms/binding/src/neckV4/kotlin/io/github/psd2live/algorithms/binding/NeckV4Algorithm.kt',
             'finding':'需要其共享骨架、来源对应、参数范围和上游依赖。不是可直接加载现有任意 CMO3 的修复插件；其参数值不能直接当作本模型真实角度。'},
            {'url':'https://github.com/Fenglin-Maple/AutoLive2d/blob/main/docs/project-algorithms-and-workflow.md',
             'finding':'共用身体运动，再叠加头部局部运动；有可调头颈 pivot、头壳伪深度。不能据此声称自动解剖识别。'},
            {'url':'https://github.com/MangoLion/stretchystudio/blob/24a83a27ba43e43e9d2e3de5e33994594e6199c2/docs/live2d-export/AUTO_RIG_PLAN.md',
             'finding':'提出从几何测量锚点，但相关分析/解剖锚点接线阶段在此文档仍是 deferred。不能把计划表当已交付功能。'},
            {'url':'https://docs.live2d.com/en/cubism-editor-tutorials/deformer/',
             'finding':'基础教程将头部放入同一旋转变形器，并用下巴附近的美术转轴制作头Z；不是枕骨定位教程。'},
            {'url':'https://docs.live2d.com/en/cubism-editor-manual/apply-3d-rotation-expression-settings/',
             'finding':'原生3D旋转可指定画布XY中心、旋转前Z偏移，透视0为平行投影。Z偏移是输入设置，并非解剖测量。'},
            {'url':'https://docs.live2d.com/en/cubism-editor-manual/glue/',
             'finding':'Glue连接重叠网格顶点；没有替代关节定位的能力。'}],
        'actual_readable_coordinates':{
            'model':str(old/'Integrated_HeadBody_18.cmo3'),
            'model_sha256':binding['source_sha256'],
            'space':'1280x1280画布，X向右、Y向下；共同父级与网格自身局部坐标另存，禁止直接混用。',
            'neck_mesh_canvas_bounds':pivot['neck_mesh_bounds_canvas'],
            'upper_attachment_canvas':pivot['joint_canvas'],
            'upper_attachment_shared_parent':pivot['joint_in_common_parent'],
            'neck_parent_to_canvas_row_affine':pivot['neck_parent_to_canvas_affine'],
            'native_depth_prior_px':40,
            'depth_is_measured':False,
            'anatomical_landmark_present':False,
            'full_coordinates':str(old/'skeletal_coordinates.json')},
        'coordinate_workflow':[
            '先读取图层语义、父级、颈部顶点、头部整体变形器和实际运行坐标。Cubism变形器不等于有解剖含义的骨骼。',
            '把头颈连接点、颈底与衣领锚点转换到共同身体坐标系；身体和呼吸只通过共同祖先施加一次。',
            '分别保存二维接缝锚点和三维头部转轴。二维重叠区域、颈顶中心或脸/头发包围盒都不能自动命名为枕骨。',
            '无可靠侧面/深度或带语义模板时，明确指定角色专用的关节位置与深度先验，保存来源和不确定性；不能把自设参数再反推成测量结果。',
            '整体头容器包括脸、前后发、耳和饰物。只对容器施加统一变换，保留内部已有面部和发根关键形。',
            '若修复XY剪切：在共同身体坐标系固定颈底，平移上沿并线性修正各行，头整体用逆父变换施加同一位移。上/下边不平行、宽度不同或内部行非线性时，不能只靠平移恢复矩形。',
            '若制作Z歪头：颈上部随同一头部转轴、下部随身体，内部按高度平滑过渡；这时有意弯曲不能套用全姿态直角矩形判据。',
            '对XY/XYZ和身体/呼吸组合及中间帧检查锚点误差、颈底位移、网格翻面、颈顶/衣领覆盖、头发与脸相对位置，最后用实际画面审核自然程度。'],
        'mathematical_contract':{
            'shared_joint_3d':'p_world = Body(q) * [J + R_head(q) * (p_head - J)]；J是显式语义关节，投影在此后进行。',
            'two_dimensional_join':'对已有有效二维锚点，delta_shared = joint_target_shared - joint_head_shared；delta_head_local = inverse(A_head_parent_to_shared) * delta_shared。',
            'depth_caution':'有Z深度的头部前表面点与隐藏转轴不是同一点。把前表面投影强行粘在颈顶，会抵消正常的深度转头位移。',
            'roll_blend':'p_neck_new = p + w*(R_roll(p-J)+J-p)，w=t*t*(3-2*t)，t=clamp((bottomY-y)/(bottomY-topY),0,1)。'},
        'deepseek_existing_evidence':{
            'coordinate_cases_correct':4,'coordinate_cases_total':4,
            'coordinate_test':str(old/'coordinate_review/test_result_v2.json'),
            'visual_failures':str(rig/'native_neck_body_v5/neck_visual_review/test_conclusion.json'),
            'scope':'坐标辅助审核有效；不能证明独立视觉审核可靠或自动找到了枕骨。'},
        'bounded_experiment':{
            'model':binding['model'],'model_sha256':binding['model_sha256'],
            'change':'仅 Native_neck 添加头Z平滑过渡；85个其他对象关键形/父级不变。',
            'actual_states':numeric['states'],'nonfinite':numeric['nonfinite'],'flipped_triangles':numeric['flipped_triangles'],
            'non_neck_max_delta_px':numeric['non_neck_max_delta_px'],
            'neck_top_center_delta_max_px':numeric['max_top_center_delta_px'],
            'neck_bottom_delta_max_px':numeric['max_bottom_delta_px'],
            'zero_roll_neck_delta_px':numeric['max_zero_roll_neck_delta_px'],
            'neck_cap_min_covered_fraction':coverage['min_neck_cap_opaque_covered_fraction'],
            'collar_overlap_min_retained_fraction':coverage['min_collar_overlap_retained_fraction'],
            'prior_collar_overlap_min_retained_fraction':read(old/'attachment_coverage.json')['min_collar_overlap_retained_fraction'],
            'deepseek_visual_opinion':ds,
            'codex_second_review':'四组实际渲染中，上/下接缝没有明确新空洞，但可见颈段仍有直柱与下颌硬折角感。新旧差异很小，未看到足以确认更自然或枕骨位置正确的证据。Editor另捕获8状态，视图为全身，只用于原生打开/动作证据，不能当颈部细节验收。',
            'decision':'保留机械方法试验，不提升为修复通过，不替换v18。颈部领口重叠指标略退步，且视觉收益未确立。',
            'native_editor_restored_to':native['editor_restored_to'],
            'comparison':str(trial/'evidence/neck_comparison.png'),
            'motion':str(trial/'evidence/neck_motion.mp4')},
        'acceptance':{'geometric_stitching_method_demonstrated':True,'anatomical_pivot_verified':False,
                      'naturalness_verified':False,'user_acceptance':False},
        'frozen_documents_modified':False,
        'next_decision':'先确定可追溯的角色专用隐藏转轴/深度依据，再调整整体头容器；不要靠增加方向关键帧、反复改颈长或仅凭被遮盖无缝来宣称解决枕骨定位。'
    }
    path=rig/'config/23_neck_attachment_research.json'
    if path.exists():raise FileExistsError(path)
    save(path,report)
    decision={'status':'mechanics_verified_visual_benefit_not_established','promoted':False,
              'report':str(path),'report_sha256':sha(path),'user_acceptance':False}
    save(trial/'quality_decision.json',decision)
    plan_path=rig/'config/active_goal_plan.json'
    plan=read(plan_path)
    plan['last_goal_turn_classification']='progress'
    plan['neck_roll_transition_experiment']=decision|{'candidate':binding['model'],'sha256':binding['model_sha256']}
    plan['current_user_priority']='GitHub方案和无视觉坐标定位：接缝/剪切可量化修复，隐藏枕骨位置尚无可靠输入依据。'
    save(plan_path,plan)
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen docs changed')
    print(json.dumps({'report':str(path),'candidate_promoted':False,'anatomical_pivot_verified':False}),flush=True)


if __name__=='__main__':main()
