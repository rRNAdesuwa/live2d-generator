"""Prepare reviewable four-document amendments without editing the frozen originals."""
from pathlib import Path
import argparse
import difflib
from deepseek_workflow_driver import ROOT, read, save, sha
from frozen_docs import verify_frozen_docs


AGENTS_ADD = '''
### 用户指定单张正面与DS执行时

用户明确选择“只生成一张正面全身图，再用Cubism制作头身运动”时，按LAYER第3.1节进入该分支；不额外运行九张/二十五张方向图。默认九向取材规则仍用于用户选择的多方向素材分支，不能把九个参数位置冒称九张生成图。

用户明确要求DS独立执行时，可用官方API向DS提供真实图像和本项目有界工具，由DS实际调用生成、拆层、导入、绑定和审核。仍禁止DSH、子代理、鼠标键盘和模型生成任意shell命令。每步保存实际工具调用与来源；Codex执行过的步骤不得改名成DS操作。复现可以从有完整DS执行证据的检查点续接，必须标明起点，不能称作另一次从零生成。

阶段二审允许继续制作不代表最终美术验收。已有源和几何精确一致时可复用同角色测量，不继承视觉批准；新角色一律重新测量。单个返工次数不会因新目录、重放配方或新审核会话而重置。
'''

LAYER_ADD = '''
### 3.1 用户指定的单张正面原生绑定分支

用户明确选择该路线时，仅生成一张当前角色完整正面全身取材图，保持自然闭嘴、完整睁眼和已要求的站姿；按第4～7节完成该图的原生拆分、来源登记、层序和PSD。随后由RIGGING第8节制作参数运动。九向/二十五向可用于采样同一模型的参数位置，不因此增加Qwen任务，也不代表拥有侧面真实取材。

头发、脸、五官、头饰必须能归入同一完整头部层级。原生头部裁切不足时，只对同张立绘扩大裁切并原生重拆，记录逆变换。脸底保留了会在闭眼或瞳孔运动时露出的重复眉眼时，可以使用已允许的原生神经修补；保留原图、掩码、模型版本、输入输出SHA、alpha及掩码外像素检查和双重审核。不得贴回原立绘或手绘填色。修补图装回模型仍是单独执行步骤，须验证ModelImage对应、放置坐标、图集和原有运动。

用户要求摆手、挥手、摊手等新姿态时，另建当前角色完整姿态图并各自SeeThrough拆分，不用正面手臂硬拉成新的透视姿态。绑定可只选其中完整袖臂手分支，其他部件不因此自动通过。以本角色躯干对应点和肩端重叠定位，每个分支记录来源和配准残差；无独立前臂/手掌图层时，不宣称独立肘腕或翻掌运动。姿态的额外运动继续服从第2节唯一MOTION_POLICY。

该分支不取消图像审核。DS须收到实际像素；文件存在、全图合成相似、数值无异常或旧回执均不能代替逐层可用性判断。无关未采用部件的缺陷不自动要求整套重生成。

'''

TOOL_ADD = '''
## 7. DS直接执行与同角色流程复现

DS执行使用官方API及本项目tools中的有界能力。先确认所用实际模型目录声明接受image输入，再将完整图或明确裁切的真实像素作为图像内容发送；只传本地路径、文件名、OCR或模型自己的文字描述不算看图。API密钥只从环境读取，不写入计划、日志或图片。保存请求摘要、模型响应、图像SHA和工具开始/结束回执，不伪造调用者。

通用循环为`tools/deepseek_bounded_tool_loop.py`，各阶段驱动器只暴露明确输入和可检查输出。工具参数JSON解析失败应保留原响应并反馈格式错误；该错误没有执行动作，不重新提交生成。绑定、导出或渲染发生技术失败时，先查实际输出和进程句柄，已有结果保持，不因超时再次提交同一任务。

同角色续接复现的现有入口包括`deepseek_fresh_replay_face_driver.py`、`deepseek_fresh_replay_controls_driver.py`、`deepseek_fresh_replay_expressions_driver.py`、`deepseek_fresh_replay_hair_driver.py`和`deepseek_fresh_replay_pose_driver.py`，项目计划留在`rigging/config/ds_fresh_replay_*`。这些入口是本次粉发角色的有界路线，包含明确的来源和配方路径，不是任意新角色通用模板。`verify_fresh_replay_source.py`核对实际嵌入RGBA、放置、网格、关键形、逻辑父级与参数范围，只用于允许复用当前角色测量，不授予美术通过。

历史已定稿配方重放与新美术返工分开记录：必须验证原配方SHA、相同设置、原始失败证据和精确匹配的当前源；不得创建虚假拒绝记录来绕过返工门禁。旧计划、失败候选和原工具版本记录不回写。最终新模型重新导出、实际播放并由DS及Codex分别记录意见。

已观察到DS会把文件名索引当角度、把间接身体运动误归给某个局部参数，也曾漏报明显颈部剪切。因此审核图的标签应给出真实参数值和相应物理含义；程序可验证坐标和父级，视觉模型负责描述看见的缺陷，二者结论不互相替代。不把一次答对坐标问题扩展成可靠的独立视觉验收能力。
'''

RIGGING_ADD = '''
## 8. 单张正面：头身、表情、物理与姿态

本节仅用于用户明确选择的单张正面路线。第2节多方向图层切换方案继续用于多方向素材；本路线用当前正面合法素材及真实Cubism网格关键形，不新增不存在的侧面来源。使用原生创建、保存和导出能力，并记录哪些运动由原生功能生成、哪些由项目算法写入关键形，不能把整条路线描述为软件一键自动完成。

### 8.1 先建立共同身体坐标与完整头部

在当前角色原生静态模型读取脸、颈、衣领、发根和脚的实际坐标、父级及对应三角形。身体与呼吸只通过共同祖先施加一次，头部整体容器包括脸、全部五官、前后发、耳和头饰；局部发梢运动置于完整头部跟随之下。不得为了加大发梢运动修改脸部内部形变。

颈上端连接头，颈下端连接身体/衣领，中间平滑过渡。保存二维遮挡接缝与三维虚拟转轴为不同数据；正面网格、透明度包围盒、颈顶中点不能当作已测得枕骨。变更转轴要反算子级偏移以保持中性姿态。只有上下边等宽且平行的剪切网格才可通过平移上边沿恢复矩形；正常歪头允许颈部弯曲，不要求所有姿态都成直角矩形。

使用当前角色的重叠接缝和脚位作为约束，检查头/身体/呼吸最大组合及中间值。父级关系正确、三角形未翻面、接缝被头发遮住都不能单独证明颈部自然。新增导入可能改变旧根节点的父级，导入后需对照旧树；仅在确认是技术性重挂接时恢复原关系，并重新原生保存、导出和验证。

### 8.2 眨眼、视线、眉与局部瞳孔

从当前眼白/睫毛的真实轮廓测量上下眼睑，网格关键形让眼孔逐渐收拢；虹膜尺寸不随眨眼压扁，而由眼白遮罩裁切。闭眼端点不残留虹膜和眼白；笑眼另设两睑形状，检查中间状态是否出现直切边。独立左右眼开合、视线XY及眉毛位置/角度/弧度必须实际改变对应网格。

瞳孔缩小只修改测得的虹膜中央区域，并固定外围环，不能把整只虹膜缩小或按颜色切出新资产。阈值、测量区和保护半径来自当前角色，异形瞳孔需单独确认，不能照搬另一角色数据。

圈圈眼从许可库按ID选取，随同侧眼球父级运动，并使用同侧眼白遮罩。普通虹膜和圈圈眼在0/1端点互斥，闭眼一起隐藏。当前实现采用无淡入淡出的表情文件切换；极窄参数交接区仍有插值，不能宣传任意小数值下都无重叠。

### 8.3 闭嘴与张嘴交接

闭合0保留角色自然嘴线，整组通用张嘴素材收纳在脸底可完全遮住的位置，不以透明度为0代替遮挡验证，也不将通用嘴拉扁冒充角色闭嘴。开始张嘴时，可按当前角色原生嘴线与通用嘴沿的实际轮廓先对齐几何，再交接显示；不得让旧灰嘴轮廓悬在新嘴之外。检查交接区的非关键值、最大张嘴、嘴形组合及闭合恢复。颜色/画风差异仍需视觉记录，不能由坐标重合判通过。

### 8.4 身体、服装与头发运动

身体保持小幅，肩髋不换面、脚位稳定；头身、呼吸、衣摆和物理叠加后的总量服从LAYER第2节。呼吸与服装可以由同一已打包待机动作曲线自动驱动，明确它依赖播放该动作；模型只存在ParamBreath或ParamClothSway不会自行计时摆动。上衣、前裙、后裙分层独立，不能误称服装参数直接驱动了袖臂。

头发先保证整头跟随，再给发梢增加局部形变和物理。发根保护区由本角色测量，前/侧/后发参数要有实际输出；使用导出的官方物理文件播放输入、停止输入和回落尾段。记录实际运动量及是否过于克制；“物理有输出”不等于已足够自然。保护脸、颈、身体和衣服几何不被额外头发参数带动。

### 8.5 姿态切换、能力表与交付

摆手、挥手、摊手使用各自原生完整袖臂分支，肩根在本角色共同坐标内固定，额外摆动受MOTION_POLICY约束。离散姿态用无淡入淡出的姿态/表情文件切换，测试从其他姿态切入；不把多个独立动作段的联系图误读为连续姿态变形。只有整体袖臂分支时，不能声称新增独立肘、腕、翻掌或任意平滑姿态过渡。

逐条读取最终模型参数的实际范围、网格/透明度变化、绑定对象与运行时入口；未绑定项如实列出，不能以软件面板存在滑条算完成。验证关键点、中间点、最大组合和打包动作/物理/表情文件的实际播放。Editor画面、官方Core画面、坐标检查、DS意见、Codex二审和用户验收分别保存。

本次粉发角色的新DS续接分支已实际运行脸底替换、控制、表情、头发和姿势，最终候选33条参数均有实际输出。姿势新审核仍为DS不确定，Codex也未作自然度批准；肩缝、动作幅度、嘴风格与隐藏枕骨限制保留。另有明确执行来源缺口：最初静态Cubism导入由Codex执行，后续新分支仍沿用其后继源，因此不能把这条历史称作DS从零独立完整复现，也不能改写旧操作人来补齐。最新模型和检查结果以`rigging/config/current_stage.json`的`replay_branch`及对应`quality_decision.json`为准，不能从旧候选复制结论。
'''


def main(project, revision='v1'):
    if revision not in {'v1', 'v2'}: raise ValueError('Explicit bounded proposal revision required')
    frozen = verify_frozen_docs(); out = project / ('rigging/config/frozen_docs_proposal_' + revision)
    out.mkdir(exist_ok=False); originals = {n: (ROOT / n).read_text(encoding='utf-8-sig') for n in ['AGENTS.md', 'TOOL.md', 'LAYER.md', 'RIGGING.md']}
    proposed = dict(originals)
    proposed['AGENTS.md'] = proposed['AGENTS.md'].replace('## 冻结与交接', AGENTS_ADD + '\n## 冻结与交接', 1)
    proposed['AGENTS.md'] = proposed['AGENTS.md'].replace('- 当前任务只整理文档、入口与冻结，不调用Qwen、不重生成图片、不重绑已交付09模型。以后只有用户明确要求新建生成项目/重做立绘或差分时才运行Qwen；检查、拆层、绑定不隐含Qwen授权。',
        '- 只有用户明确要求新建生成项目、重做立绘/差分或新增姿态素材时才运行Qwen；检查、拆层、绑定不隐含Qwen授权。已交付09模型只在用户明确要求继续该角色时修改，不作为新项目默认源。')
    proposed['LAYER.md'] = proposed['LAYER.md'].replace('## 4. SeeThrough：每图真实生成，不贴回', LAYER_ADD + '## 4. SeeThrough：每图真实生成，不贴回', 1)
    proposed['TOOL.md'] += '\n' + TOOL_ADD
    proposed['RIGGING.md'] += '\n' + RIGGING_ADD
    records = []; patches = []
    for name, body in proposed.items():
        dest = out / name.replace('.md', '.proposed.md'); dest.write_text(body, encoding='utf-8')
        patches.extend(difflib.unified_diff(originals[name].splitlines(True), body.splitlines(True), fromfile=name, tofile=dest.name))
        records.append({'original': str(ROOT / name), 'original_sha256': sha(ROOT / name),
                        'proposed': str(dest), 'proposed_sha256': sha(dest)})
    (out / 'changes.diff').write_text(''.join(patches), encoding='utf-8')
    save(out / 'proposal_manifest.json', {'status': 'draft_not_applied_not_frozen', 'base_frozen_snapshot': frozen,
        'implementation_sha256': sha(__file__), 'files': records, 'originals_modified': False, 'lock_modified': False,
        'open_items': ['DS continuation v4/v7/v10/v11/v12 completed and newly reviewed, but original static Cubism import was executed by Codex; full independent DS reproduction is not complete.',
                       'Hair/arm naturalness and hidden neck pivot remain artistic limitations; not certified.',
                       'Latest AGENTS says original documents and lock are user-maintained read-only for agents; this proposal does not change that permission.']})
    (out / 'README.txt').write_text('四份建议正文与逐行差异，尚未写入项目正文或重新冻结。\n本提案保留原始冻结规则和唯一MOTION_POLICY，不把阶段通过改成用户验收。\n新续接分支已到33参数候选，但DS和Codex未批准手势自然度。最早静态导入仍是Codex执行，尚不满足从零独立DS复现。\n原正文与锁仍由用户维护；该提案不改变权限。\n', encoding='utf-8')
    if verify_frozen_docs() != frozen: raise ValueError('Frozen originals changed')
    print(str(out))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--revision', choices=['v1', 'v2'], default='v1')
    args = parser.parse_args(); main(args.project.resolve(), args.revision)
