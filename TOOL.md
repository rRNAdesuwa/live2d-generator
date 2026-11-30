# 工具与操作

版本：2026-11-30。本文件管工具入口，流程分别见LAYER、RIGGING。相对路径从本次项目根目录解析。本文主项目的安装示例位于 `E:\work\Programming\live2D generator`，独立绑定测试使用分配给该次会话的目录。

## 1. 校验与用户手动冻结

```powershell
$projectRoot = 'E:\work\Programming\live2D generator'
$taskPython = Join-Path $projectRoot '.local\see-through-env\Scripts\python.exe'
& $taskPython -B (Join-Path $projectRoot 'tools\frozen_docs.py')
```

锁为FROZEN_DOCS.lock.json，必须恰好包含AGENTS.md、TOOL.md、LAYER.md、RIGGING.md。冻结是内容哈希约定，不改Windows只读属性或ACL；代理不得绕过约定。

**用户编辑、保存后，复制下段到系统自带PowerShell即可手动重新冻结。** 不需要pwsh，不执行.ps1，不修改执行策略。四份一起核对并冻结；先备份旧锁，再写新锁。不改旧FROZEN_TECH_PATH及其锁。

```powershell
$ErrorActionPreference = 'Stop'
$projectRoot = 'E:\work\Programming\live2D generator'
$freezeNames = @('AGENTS.md', 'TOOL.md', 'LAYER.md', 'RIGGING.md')
$freezeLockPath = Join-Path $projectRoot 'FROZEN_DOCS.lock.json'
$freezeRecords = @($freezeNames | ForEach-Object {
    $freezeDocPath = Join-Path $projectRoot $_
    [ordered]@{ file = $_; sha256 = (Get-FileHash -LiteralPath $freezeDocPath -Algorithm SHA256).Hash.ToLowerInvariant(); bytes = (Get-Item -LiteralPath $freezeDocPath).Length }
})
foreach ($freezeRecord in $freezeRecords) {
    $freezeCheckPath = Join-Path $projectRoot $freezeRecord.file
    if ((Get-FileHash -LiteralPath $freezeCheckPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $freezeRecord.sha256 -or (Get-Item -LiteralPath $freezeCheckPath).Length -ne $freezeRecord.bytes) { throw '文件在冻结期间发生变化，请先保存，再重试。' }
}
$freezeBackupDir = Join-Path $projectRoot '.local\backups'
[IO.Directory]::CreateDirectory($freezeBackupDir) | Out-Null
if (Test-Path -LiteralPath $freezeLockPath) {
    $freezeBackupPath = Join-Path $freezeBackupDir ('FROZEN_DOCS.lock.user-' + (Get-Date -Format 'yyyyMMddTHHmmssfff') + '-' + [guid]::NewGuid().ToString('N') + '.json')
    Copy-Item -LiteralPath $freezeLockPath -Destination $freezeBackupPath
}
$freezeData = [ordered]@{ schema = 'live2d-frozen-docs/1'; locked_at = (Get-Date).ToString('yyyy-MM-dd HH:mm:ss zzz'); owner = 'user'; agent_permission = 'read-only'; files = $freezeRecords }
$freezeTempPath = $freezeLockPath + '.' + [guid]::NewGuid().ToString('N') + '.tmp'
[IO.File]::WriteAllText($freezeTempPath, (($freezeData | ConvertTo-Json -Depth 8) + [Environment]::NewLine), [Text.UTF8Encoding]::new($false))
Move-Item -LiteralPath $freezeTempPath -Destination $freezeLockPath -Force
'四份文档已冻结。'
```

同一段可全选复制的命令另存在docs/手动重新冻结.txt，它是便利副本，不新增规范。tools/freeze_tech_path.ps1也已改为校验/冻结四文档的兼容入口；没有脚本执行权限时直接用上段。用户可自行执行，也可明确授权评审端为本轮文档修订备份旧锁、重新冻结并校验。授权范围以用户当前任务为准。

## 2. 项目config和批处理入口

```powershell
Set-Location -LiteralPath 'E:\work\Programming\live2D generator'
$taskPython = '.local/see-through-env/Scripts/python.exe'
& $taskPython -B tools/psd_workflow.py new --input '<图片绝对路径>' --project project1
```

`new` 建立参考副本、计划和阶段脚本。默认 `--route native-front`，计划中只有 `base_open`，通过后直接拆分。原生头部单轴、四角和中间帧由绑定阶段产生。用户另行指定正面状态取材时，可重复传 `--state`，例如 `--state special_hand_wave`。已有计划或资产的项目须另取新名。暂未选图可先用 `scaffold --project project1` 建阶段目录。省略 `--project` 时自动生成新项目名。

用户明确要求独立方向图换图时才传 `--route direction-swap --grid 9`（或 `25`）。该路线沿用旧换图批次的状态集，传 `--state` 可限定所需状态。单独传 `--grid` 会在建项前报错。DSH 根操作 `new_project` 与 CLI 同义，默认省略 `route`、`grid` 和 `states`。本次单正面连通性测试的计划固定为一个正面任务，返工写同一任务的新 attempt。

| 阶段 | config内的可执行脚本 | 其他阶段记录 |
|---|---|---|
| 正面立绘 | raw/config/01_generate_base.py | plan.json、每项*_prompt.txt、motion_policy.json、freeze_snapshot.json |
| 已指定的附加取材 | raw/config/02_generate_variants.py | 使用本项目已通过基准。单正面计划直接进入拆层 |
| SeeThrough拆分 | raw/splited/config/03_split.py | split_config.json、各图执行回执 |
| 分类、映射与PSD | processed/config/04_export_psd.py | review.json、mapping.json、parts_review.json |
| 正面 PSD 原生导入 | rigging/config/05_bind.py | `--psd '<本项目正面工作 PSD>' --output '<本项目 rigging/native_autoface_新版本>'`，得到静态 CMO3 |
| 原生转向至导出 | rigging/config/ 中本项目的阶段入口或第 5 节 API | 全身和面部变形器、单轴、四角，再接头发、颈身、眼口、肢体和物理，最后实播 |

运行方式是 `& $taskPython -B '<项目阶段config中的脚本绝对路径>'`。绑定入口按本次计划的 `route` 选用工具并记录实际版本 SHA。原生导入后按第 5 节继续绑定和实际播放。仅显式换图计划的 `05_bind.py` 接受 `--materials '<实际materials.json>' --output '<新目录>'`，现有换图绑定器支持九格。

## 3. 立绘生图后端（小白默认 Qwen / 自定义本地与 HF 任意模型）

- **面向小白用户的默认模式（零配置、最高画质，单图 → Ultra-4K Live2D）**：直接执行 `psd_workflow.py new --input '<单图>' --project <名>`（默认 `--gen-mode default --provider qwen-default`），画幅默认按 `MAX_CANVAS_AREA_PIXELS = 3,260,000`（1792 档，竖版推荐 `1376×2368`，`ImageOps.contain` 等比满幅铺满参考图）估算，并默认路由到 **HF 专享 `1x NVIDIA L40S` (`l40sx1`)**（严禁 ZeroGPU）。
- **自定义模型与多生成模式（`tools/custom_image_gen.py`，配置示例 `config/gen_providers.example.json`）**：
  - 支持 `--gen-mode default | img2img | text2img | direct`：`img2img` 为任意模型图生图，`text2img` 为免参考图自行设计角色（传 `--design-prompt` / `--design-prompt-file` 与可选 `--canvas 1376x2368`），`direct` 直接导入用户已备正面立绘跳过生图进入 SeeThrough。
  - 支持 `--provider` / `--provider-config`（或环境变量 `LIVE2D_GEN_PROVIDER` / `LIVE2D_GEN_CONFIG`）接入任意本机或 HuggingFace 模型：`qwen-default`、`hf-gradio`（任意 HF Space）、`hf-inference`（任意 HF Hub 模型）、`local-diffusers`（任意本机 Diffusers 权重）、`comfyui`（任意自定义 ComfyUI API 工作流 JSON）、`openai-compat`（任意 OpenAI 兼容图像接口）、`custom-cmd`（任意本机脚本）。
  - 移除硬编码的 2 次调用封顶：默认 `--max-attempts 0` 不设硬拦截；需要限制预算时可显式传 `--max-attempts N` 或环境变量 `LIVE2D_MAX_GEN_ATTEMPTS=N`。`psd_workflow.py generate` 与 `psd_workflow.py qwen` 为同义子命令。
  - **自定义模式生图拦截与修图循环**：自定义模式（`--gen-mode img2img|text2img|direct` 或自定义 `--provider`）自动写入 `require_user_approval: true`，`split` 在未获用户明确放行前会硬拦截；用户满意后运行 `psd_workflow.py approve-image --run '<项目>' --variant base_open --notes '用户确认通过'` 放行进入拆层；需继续修图时运行 `psd_workflow.py revise-image --run '<项目>' --variant base_open --notes '<修改意见>' --prefix '<补充提示词>'`（自动保留旧版并递增 `attempt` 后再跑 `generate`）。小白默认模式保持 `require_user_approval: false` 不额外打断。
- 默认内置 Qwen 本机环境：.local/comfy-qwen21-env/Scripts/python.exe；源码：vendor/ComfyUI_qwen21_restored；服务：http://127.0.0.1:47844。旧E:\work\Programming\image入口已淘汰。
- 默认内置 Qwen 权重：models/diffusion_models/qwen_image_2.1_int8_convrot.safetensors、models/text_encoders/qwen3vl_8b_w4a8.safetensors、models/vae/qwen_image_2.1_vae_bf16.safetensors；版本依据config机器锁，不重新下载。
- 仅在用户明确授权生产立绘或差分时调用生图后端。
- **Hugging Face 专享 `1x NVIDIA L40S` (`l40sx1`) 直连入口（默认开启，严禁 ZeroGPU）**：
  - 默认 `LIVE2D_HF_BACKEND=hf_l40s`（仅显式设 `LIVE2D_HF_BACKEND=local` 时切回本机 GPU）。所有远端调用经 `tools/hf_l40s_manager.py` 的 `hf_l40s_session(...)` 自动将 Space 切至专享 `l40sx1`（带 `sleep_time=600` 兜底与断网重试），并在 `tools/hf_zerogpu.py` 提交前硬执行 `assert_not_zerogpu()` 拒绝 `zero-a10g`。
  - 推理完成（含异常 `finally`）后**立即调用 `pause_space_now()` 暂停 Space**，保证空闲计费为 \$0。同 Space 连续两步（如 `split` → `/refine_head`）可临时设 `LIVE2D_HF_KEEP_WARM=1` 复用单次冷启动，第二步结束即刻暂停。
  - Qwen Space (`rrnadesu/live2d-qwen-zerogpu`) 与客户端均支持最高 `4,500,000 px`（默认 1792 档 `1376×2368` = `3.26M px`）。标准命令：
    - `& $taskPython -B tools/hf_gradio_stage.py base --project '<项目目录>'`
    - `& $taskPython -B tools/hf_gradio_stage.py split --project '<项目目录>'`
    - 补拆头饰或提取未缩水原生 `1280×1280` `raw_head/*.png`：`& $taskPython -B tools/refine_head_hat.py --input '<通过的qwen.png>' --output '<项目.../head_refine/hat_01>' --crop 'x0,y0,x1,y1' --headwear-prompt '<无帽或完整时留空; 裁帽时填 headwear, 英文描述>' --backend hf`（宽檐深帽加 `--split-lining`）。
  - 禁止手写 `_diag_hf.py` 探测 ComfyUI Docker 接口或绕开 `hf_l40s_manager.py` 直接在 ZeroGPU 上跑图。
- 本机 ComfyUI 启动前先检查已有服务；健康同项目服务复用。启动入口：scripts/start-local-services.ps1 -Service Comfy -ComfyPython '<上面的Python绝对路径>' -ComfySource '<上面的源码绝对路径>'，先加-CheckOnly检查。代理可使用可用PowerShell运行时；不要要求用户安装pwsh或更改执行策略。
- 默认28步、cfg=1、euler/simple、seed42。按prompt_id查/history和history.outputs，不用文件名前缀、mtime或通配符收图；未知提交先查原请求，不重复提交。
- 提示词真源是LAYER标记块；new读取后固定到raw/config/plan.json，提交用jobs[].prompt。*_prompt.txt是可读副本，不是提交源。旧项目不会随正文自动改词。

### 3.1 眨眼中间帧：描述眼睑位置（2026-11-12 本机实测）

每一帧独立参考同一张双眼全睁、虹膜无遮挡的正面全身基准。中间帧先描述**两眼都留缝、上睑在瞳孔中心的哪一侧、还能露出哪部分虹膜**；分数是辅助目标。单写“眨眼，闭合1/3或2/3”不足以指定这两种静态眼形。

本次使用 `purple_02` 的 `base_open/a02`，960×1664，Qwen Image 2.1 int8，`TextEncodeQwenImage21` 单参考、`resolution=0`，28步、seed 42、CFG 1、Euler/simple、denoise 1。相同参考与采样设置下，旧提示的两张种子42对照均变成单眼眨；下面两条分别生成了双眼半垂和双眼窄缝。

**`blink_1_3`：双眼半垂，仍露瞳孔中心。** 实际提交的完整提示词：

```text
以参考图为唯一角色，编辑这张正面全身立绘。双眼对称、眼孔开度相同，两边都有清楚的眼缝。只移动左右上眼睑和原有上睫毛。双眼自然半垂；两侧上睑从参考图的位置向下落，切过虹膜上部但停在瞳孔中心上方。两个瞳孔中心和虹膜下半部清楚可见，两个眼孔约保留全开高度的三分之二。上下眼睑之间保留眼白与原色虹膜。原虹膜大小、瞳色和视线不变，由上眼睑遮住虹膜。保留下眼睑、内外眼角和眉毛的位置。表情平静，嘴自然合拢，头身、服饰、姿势、光照及角色位置与参考图一致。输出一张宽960高1664像素的完整正面全身立绘。
```

**`blink_2_3`：双眼窄缝，上睑越过瞳孔中心。** 实际提交的完整提示词：

```text
以参考图为唯一角色，编辑这张正面全身立绘。双眼对称、眼孔开度相同，两边都有清楚的眼缝。只移动左右上眼睑和原有上睫毛。双眼都是狭窄的横向眼缝；两侧上睑从参考图的位置向下落到瞳孔中心下方，遮住瞳孔中心。两个眼孔各露出原虹膜下缘的一小段弧形和一点眼白，约保留全开高度的三分之一。上下眼睑之间保留眼白与原色虹膜。原虹膜大小、瞳色和视线不变，由上眼睑遮住虹膜。保留下眼睑、内外眼角和眉毛的位置。表情平静，嘴自然合拢，头身、服饰、姿势、光照及角色位置与参考图一致。输出一张宽960高1664像素的完整正面全身立绘。
```

全睁直接用基准；全闭端点沿用已出图的表情后缀 `正面双眼完全闭合，只见干净闭眼线，无残瞳无露白，嘴自然闭合。`。按“全睁 → 双眼半垂 → 双眼窄缝 → 全闭”选眨眼取材，睁回时反序。两条中间帧提示分别写入当次 `plan.json` 的 `jobs[].prompt`，宽高替换为该项目的统一画幅；可用 `--stage variants --only blink_1_3,blink_2_3` 只跑中间帧。不要在中间帧拼入“最大睁眼”基准句；本节不自动改写LAYER或既有计划。

**眼眶验收：** 两眼在两个中间帧都须有连续可见的眼孔，且后帧明显更窄；全闭才只剩闭眼线。此次两个中间帧都发生了异色瞳漂移，结论限于眼睑形状和开度顺序。按LAYER只取眼眶，原角色的虹膜及其颜色继续用基准部件。没有验证跨角色或其他种子的成功率，也不把提示中的分数当实测精确比例。

证据：[四帧眼眶对照](workspace/blink_prompt_test_20261112/processed/config/eye_sequence.png)、[同种子旧提示对照](workspace/blink_prompt_test_20261112/processed/config/eyes_controls.png)、[实验计划](workspace/blink_prompt_test_20261112/raw/config/plan.json)及[视觉记录](workspace/blink_prompt_test_20261112/processed/config/review.json)。本轮仅生成两张中间帧，未拆层或绑定。

### 3.2 首轮全身立绘

先用原始角色参考统一画风，每个角色各生成一张单人正面全身图。首轮 `base_open` 先交代头、胸口、骨盆、双膝和鞋尖都朝正前，以及双臂的低位 A 字站姿，再写角色专属识别点、画风、原有裙摆遮挡和画幅。新项目的正式提示词由 `new` 从 LAYER 第 3 节读入并保存到 `jobs[].prompt`。

```text
按参考角色的外貌和衣装，重新画一张完全正对镜头的单人全身立绘。镜头居中、水平、正交，垂直面对角色的正面。头颈竖直，脸正对镜头，双瞳中心在同一水平线上，鼻尖、嘴心和下巴在同一条竖直面中线上，左右脸颊的正面宽度接近。两眼充分睁开并直视镜头，完整呈现原有虹膜和瞳孔，嘴自然合拢。胸口和骨盆都朝镜头正前方，左右肩等高，骨盆不扭转。双腿并排自然站立，双膝和脚尖正朝镜头，两只鞋在同一深度、鞋底齐平，保留自然的腿间隙。自然的低位 A 字站姿，双肩放松，两臂在身体两侧朝斜下方展开，双手放低到大腿上半段两侧。两臂和胸口保持在同一画面平面内。从帽顶到鞋底完整入画，角色居中。
```

**验收站姿。** 双瞳连线水平，口鼻下巴沿面中线，脸和视线都正对镜头。肩线等高，胸口、骨盆、膝盖及双鞋朝前。两臂自然斜下，袖口与手轮廓完整，和躯干清楚分开。新生成立绘时优先保留自然姿势和完整双手。已有立绘直接进入绑定，按其中立帧做小幅肢体运动。

**返工。** 首图的正脸、站姿或手臂不合格时保存失败图和原因，保持角色参考、画风、画幅，具体校正要求放到提示词开头，再生成下一次并复核。袖口形状、裙衩、配件与双手完整性随新图一并检查。通过后才选作差分的基准。

**正脸实测。** 六个目标用各自原始参考、同画幅和 seed 42 生成。02–06 首张的正脸姿态通过。01 前两张歪头，第三张加了正脸结构示意后通过姿态检查。01 的靴子系带配色和 03 的裙衩覆盖范围仍需设计复核。见[六张正脸对照](workspace/style_split_20261112/processed/config/front_v2_pose_current.png)和[逐张记录](workspace/style_split_20261112/processed/config/front_v2_review.json)。

旧立绘对照中，强行拉开双臂曾导致腕部截断。已有素材的双手和衣袖自然、完整时，保留这张立绘的中立姿势。


## 4. SeeThrough与PSD

- 环境：.local/see-through-env/Scripts/python.exe，一律-B。源码vendor/see-through固定commit df019de5129d6c4b406587a14c3501669441a783；权重models/see-through/layerdiff和depth。
- 03_split.py调用tools/run_seethrough.py（或默认 HF 专享 `l40sx1` 的 `hf_gradio_stage.py split`），每图独立原生推理；新计划整套统一1280、30步、seed42、group_offload。头部须覆盖角耳饰；确需扩展crop则记录范围、逆变换与来源，不能悄悄回到裁切不全的旧入口。
- **方案 1 Ultra-4K（`3840×3840`）默认画质升级（`tools/upgrade_seethrough_hires.py`）**：SeeThrough V3 Group 1 本身在 `1280×1280` 生成原生头部各层（`raw_head/*.png`，虹膜约 `520px` 宽），但原脚本缩回 1280 全身图会丢失约 90% 面部像素。完成 1280 全身拆层后，**默认执行两步无损升级**：
  1. 复用已热的 HF `l40sx1` SeeThrough Space 调用 `/refine_head`（若无帽或原帽完整传 `--headwear-prompt ""` 防幻觉；戴帽裁切时传自定义 `crop` 与 `headwear_prompt`），保存未缩水的 `raw_head/*.png` 与 `execution-receipt.json`，**随后立即暂停 SeeThrough Space**；
  2. 在本机**纯 CPU**（默认 `--device cpu`，严禁与本机训练任务争抢显存）执行 `& $taskPython -B tools/upgrade_seethrough_hires.py --src-qwen-dir '<1280/qwen>' --head-refine-dir '<hat_01>' --out-qwen-dir '<qwen_hires_3840>' --canvas-size 3840 --device cpu`：Group 1 头部各层由 `raw_head/*.png` 精确仿射直贴至 `3840×3840`（零超分无损原画质）；Group 0 身体/头发用 `models/upscalers/RealESRGAN_x4plus_anime_6B.pth` 对 Voronoi 色彩渗出 RGB 做 4× 超分，**Alpha 通道严格采用平滑 Lanczos 放大（严禁对 Alpha 做 RealESRGAN，防止 1-bit 锯齿硬边）**；伴随 `*_depth.png` 同步放大至 `3840×3840`。
- 若原生 `face.png`（或在 `qwen_hires_3840/face.png`）在额顶/太阳穴补色越界、超出 `front hair.png` 压盖在 `back hair.png` 上导致露头皮，运行 `& $taskPython -B tools/fix_face_scalp.py --face '<face.png>' --front-hair '<front hair.png>' --back-hair '<back hair.png>' --eyebrow '<eyebrow.png>' --eyewhite '<eyewhite.png>' --output '<face_trimmed.png>' --preview '<preview.png>'`，确认 `exposed_scalp_after_px == 0` 后再入 PSD。
- `tools/auto_rig_pipeline.py` 的 `build_psd_and_materials` 会自动优先采用 `qwen_hires_3840/`、同步在 3840 画布修剪头皮、按 `face_w` 比例生成肤色匹配单点鼻（`_make_dot_nose`）、通过 `tools/complete_iris_oval.py` 将上下平切的虹膜补齐为完整竖椭圆（100% 保留中立原像素，消除上下注视露平切线）、通过通用 `_split_wrap_layer_back_front` 按原生 Marigold 深度将环颈围巾/高领（无论位于 `neckwear` 还是并入 `topwear`）拆分为后缘 `< neck <` 前缘、并将鞋子严格置于腿袜前方并按需拆分为 `footwear_back < legwear < footwear`、自动清理头饰层漂浮背景幻觉杂块（`_clean_floating_bg_artifacts`）并写出 3840 PSD 与 `auto_materials.json`。
- **立绘 4 格强制视觉质检（`studio_agent.py`）**：`base_open` 生成后必须输出 4 格高清特写（1. 带青色 0° 水平参考线的面部；2. 画面左手 4× 特写；3. 画面右手 4× 特写；4. 双脚与双鞋特写），逐项核验 `head_level`、`left_hand_fingers == 5`、`right_hand_fingers == 5`（4 指/6 指/糊团/误将围巾末端画成手套均硬退回）与 `feet_shoes_ok`（双鞋对称、鞋底水平齐平、脚踝过渡自然）。
- 合法原生能力：训练语义生成、原生左右细分、depth/LaMa进一步细分。LaMa可在CPU执行原神经权重；这不等于cv2.inpaint或手绘填色。只处理阻碍使用的部件，先读原入口参数，不另写颜色裁切器冒充原生细分。
- optimized/further_extr会贴回输入鼻嘴，不能作为合法拆层来源；raw、原生派生、通用库分别记来源类别。输入整图、中间head、src_img/src_head和预览不是可入PSD的独立层。
- 04_export_psd.py调用tools/psd_workflow.py export；它实际重开PSD比对RGBA、坐标、顺序、可见性。不支持的原生细分先扩展来源注册，不能绕过门禁或假称已支持。最终PSD在output/psd/<项目>/export_NNN，processed保存指向交付的清单。
- 模型串行，不同时占GPU。失败保留日志和attempt；生图尝试次数由项目 `max_attempts`（默认不设硬性 2 次上限）或用户指令控制，SeeThrough 拆层与绑定阶段的局部修复按实际缺陷定点处理并按第 7 节复核，直至通过本阶段验收。

### 4.1 六个目标实测：统一正面画风后再拆裙（2026-11-12）

六张输入均为测试目标。当时先统一画风，再按初版标准选定六张正面，逐张运行 SeeThrough。初版首轮选定 02、04、05、06，01 和 03 经定点修正才进入拆分。总计 9 次 Qwen、6 次 SeeThrough 全身推理。前后裙 6/6 通过二维遮挡检查。01 的画外对话框由用户确认可省略。诊断版另有帽檐浅色部分没有保留。首轮生成按第 3.2 节的正面标准复核。

**第 1 步　统一画风并生成正面。** 每个角色独立参考自己的完整输入，等比放入统一画幅。把画风、角色专属识别点、裙装遮挡和画幅写进同一条提示词，整图一次生成。六张实测均用 960×1664。正式项目仍按 LAYER 估算统一画幅。本轮首发为 Qwen Image 2.1 int8、单参考、28 步、seed 42、CFG 1、Euler/simple、denoise 1。依项目正常 attempt 保存修订，不覆盖原回执。

以下节选初版提示供对照。新首轮用第 3.2 节的正面构图段落。

```text
将参考中的主角统一重绘成清爽的日系二维动画设定稿。采用均匀的细深色轮廓线、哑光平涂和两至三档干净的赛璐璐阴影，光从正前上方柔和照亮。头发大分束清楚，发色、瞳色、服装配色与设计跟随原角色。纯近白浅灰背景，角色与背景边缘清晰。输出一张单人、正交、完全正面、平视的全身立绘，头顶配饰到鞋底全部入画。身体端正自然站立，双脚平落地且稍分开，双腿不交叉，双臂自然垂在躯干两侧。两眼充分睁开直视镜头，虹膜轮廓完整。嘴保持角色自身自然闭合。
```

接上角色自己的发型、瞳色与形状、帽饰、衣物、鞋袜和持物。坐姿、交叉腿或有强透视时，把最重要的姿态改动放到整条提示开头。例如 01 首轮保留了交叉腿，改为“画面左腿从左髋垂直落到画面左侧的完整靴子，右腿从右髋垂直落到右侧的完整靴子。两条腿从裙摆下面到脚踝之间有一条连续可见的浅灰背景缝。两只靴子鞋底同高、鞋尖正对镜头，鞋之间留半只鞋宽”后，双腿和鞋分开。帽檐有倾角的角色可另写“帽檐保留原倾角，帽下脸正对镜头，眼线水平”。01 现有 a03 仍有头部倾斜。03 的“原瞳色”漏掉心形，改写为“浅冰蓝虹膜，中央完整的珊瑚粉心形瞳孔”，用该角色已通过姿态的整张正面作参考，只修这个识别点。修订用了新 attempt 的种子，不能从这些例子推断只改词就必然成功。

裙装追加下面这段，再加该批统一画幅。原有开衩、褶边和不对称版型按角色单独命名。大的后垂袖摆归袖子，先辨认连接位置再写成裙片。

```text
在穿着状态下把裙摆画清楚。前裙片从腰部连到原有下摆，覆盖大腿上部并在腿前方画出连续清楚的下摆边。同一条裙子的后内片自然从腿两侧或原有开口处露出少量布面，后内片的内缘被腿挡住，腿的可见轮廓连续。后内片是同一面料自然较暗的内侧。保留裙长、裙型、原开衩与覆盖范围，褶线和滚边顺着各自布面。画面只呈现穿好衣服的完整角色，四肢与衣片连贯。整张画幅宽960高1664像素，正面全身，留少量边距。
```

先核对完整头饰、人物正面站姿、独立双腿鞋、身份特征和裙腿交界。前摆应在大腿前，后内片有可辨认的回折边或开衩边，腿的轮廓在该遮挡关系中连续。只修有问题的整图，避免把姿态或身份已经错误的图送进耗时的全身拆分。若源图缺鞋，生成的鞋是取材方案中的补画。

**第 2 步　每张正面独立拆分。** 入口和设置见本节上方。SeeThrough 的常规入口输入已通过的整张 `qwen.png`，不接收这段自然语言。V3 的 `bottomwear` 是一个语义层，前后裙通常先出在同一张。提示词能提供清楚的边缘和遮挡线索，不能让该标签直接输出两个部件。每张先保留原生 RGBA、深度与回执。检查 `src_head.png` 是否包含帽顶、两侧饰物。裁切漏件只用同张立绘扩大范围重跑原生头组。真实头饰与伪造背景按轮廓和连接关系判定。

**第 3 步　用真实裙缘拆前后。**

1. 同坐标对照原生 `bottomwear.png`、`bottomwear_depth.png` 和 `legwear.png`。深度确实沿裙缘分开时，用它划分原生像素，保留腿下已经生成的布。03 的原生深度分出了白褶前摆和蓝灰后片，保留原始 RGBA 比采纳带黑边的补全候选干净。
2. 盲分近远簇失败时，按下摆、开衩或单侧回折测边界，用同方向原生深度核对。优先做原生 RGBA 的精确划分，保持原坐标。01 是不对称下摆，02 是双侧开衩，04 是单侧回折，05 要保留会遮住腿上缘的前折。不要套用某一张的坐标、深度阈值或颜色。
3. 仅在原生后片确实缺少腿下延伸时补全。06 用同图原生裙料作条件，在局部掩码内调用 SeeThrough 自带 LaMa，保留源件、遮罩、权重和哈希。出现白边或灰块的候选不能入件。条件图、原图和 `optimized/` 都不能当部件。
4. 分别看前裙、后裙和隐藏前裙的状态，确认后裙真有落到腿下面的布。按 **后裙 → 腿鞋 → 前裙** 合成，检查有无把腿像素带进裙层、有无白边或空洞。六张用相同的小幅纸面摆腿预览（±2.5°），PSD 写出后回读层名、层序、坐标和可见 RGBA。

| 目标 | 原拆层取材 attempt | 前后裙 | 原拆层复核 |
|---|---|---|---|
| 01 黑白尖帽 | a03 | 通过，沿前摆分出腿下布边 | 诊断版。对话框已排除，黑帽已恢复，帽檐仍少浅灰褶边和浅色内缘 |
| 02 蓝帽浅裙 | a01 | 通过，双侧开衩各留后内片 | 通过，贝雷帽范围与原生外圈已区分 |
| 03 蓝灰背带裙 | a02 | 通过，原生深度分出两侧后片 | 通过，粉色心形瞳孔保留 |
| 04 粉发白裙 | a01 | 通过，右侧回折在腿后 | 通过，帽冠、帽带和侧结保留 |
| 05 格纹裙 | a01 | 通过，调整开衩边界后保住腿上缘 | 通过，手机与包独立 |
| 06 深色褶裙 | a01 | 通过，局部原生 LaMa 补足狭窄后片 | 通过 |

盲深度细分的六组候选都经过实物检查。最终裙片采用实际裙缘和同图原生深度重新划分。用户确认 01 左侧白色对话框及其中的红黑图形属于画外内容，现有 PSD 已没有该对话框。重测 01 时按第 3.2 节强化正面姿态和画外元素排除。[01 原图与 PSD 回读对照](workspace/style_split_20261112/processed/config/01_bubble_psd_readback.png)。

实验文件：[实际提示和六图清单](workspace/style_split_20261112/raw/config/targets.json)、[最终正面对照](workspace/style_split_20261112/processed/config/fronts_contact.png)、[前后裙和遮挡](workspace/style_split_20261112/processed/config/skirts_contact.png)、[小幅摆腿对照](workspace/style_split_20261112/processed/config/skirt_motion_contact.png)、[六份 PSD 回读清单](output/psd/style_split_20261112/export_001/manifest.json)。本节是试验记录。新项目的提示仍须明确写入本项目的 `jobs[].prompt`，不自动改写 LAYER。

## 5. Cubism API

安装：C:\Program Files\Live2D Cubism 5.3\app，当前适配5.3.04/JRE17。公共运行参数API与文档写键API不同。使用本地有边界适配，不改安装包、许可证或驱动。

| 任务 | 已有工具（都在tools） |
|---|---|
| HF 专享 L40S 启停与严禁 ZeroGPU 守卫 | hf_l40s_manager.py、hf_gradio_stage.py、hf_zerogpu.py |
| 方案 1 Ultra-4K (`3840×3840`) 原生头组升清与眼球椭圆补齐 | upgrade_seethrough_hires.py、refine_head_hat.py、fix_face_scalp.py、complete_iris_oval.py |
| 全自动闭环绑定与 DeepSeek 视觉质检编排 | auto_rig_pipeline.py、studio_agent.py |
| 导入PSD、网格、图集 | cubism_bootstrap.py、cubism_compact_mesh.py |
| 文档/真实关键形/父级 | cubism_doc_api.py、cubism_authoring_ops.py、cubism_native_hierarchy.py |
| 原生脸部、全身变形器及 3D 旋转 | cubism_native_autoface_ops.py、cubism_native_body_ops.py |
| 全身 2-Bone 腿部 IK、共享骨盆、锁地鞋底与呼吸 | bind_body_stance.py |
| 前发贴廓转向与后发负视差（紧密包围盒） | bind_front_hair_turn.py、hair_turn.py、native_rig_attachments.py |
| GPT 风格粗眼线开口向上眨眼与 Z 轴全量程修正 | bind_eyelids_gpt.py |
| 嘴部同色皮肤上下唇与手绘口腔（v2/v9） | bind_mouth_v2.py |
| 显式换图工程的九方向素材与过渡 | bind_nine_view_rig.py、cubism_direction_blend.py、cubism_contour_keyforms.py |
| 原生物理导入（3 节点稳态欠阻尼多摆链） | cubism_physics_import.py |
| 原生导出（动态 PPU/4096 多页无损图集）、预置动作与能力表 | cubism_native_export.py、build_preview_bundle.py、cubism_model_capabilities.py |
| 内置轻量 Web 预览（鼠标跟随/侧键凝视景深）与 LLM 语义控制桥 | web_preview.py、web_preview.html |
| 真正运行的Editor | cubism_live_editor_api.py、cubism_live_editor_ops.py |
| 官方 SDK 参数、表情、物理及动作实播 | cubism_sdk_probe.py |
| 显式换图工程的九格检查 | check_live_nine_view_rig.py |

绑定顺序见 RIGGING。桥为 127.0.0.1:47849/api，正常启动真实可见 Editor，原生操作经 Swing EDT。

```json
{"op":"status"}
{"op":"open","file":"最终CMO3绝对路径"}
{"op":"extension","action":"bindings"}
{"op":"extension","action":"parameters","values":{"ParamAngleX":30,"ParamAngleY":20}}
{"op":"extension","action":"capture","name":"本次唯一名称"}
```

parameters读取真实min/max再设置运行值，不创建关键形；角度和归一化滑块按各自单位换算。写键使用文档API：确认目标真实源、deformer和参数轴，再建立/修改keyforms、写点与透明度，原生保存并回读。set_parameter定义API只改min/max/default，不冒称写完动画。

原生转向在项目 `rigging/native_autoface_*` 下的新版本执行。首先用 `native_body/auto_deformers` 建全身变形器，再核对实际挂接与面部 Part。调用 `native_autoface/create` 后，从 `native_create_receipt.json` 读取各部位产生的真实 ID，从全身分类回执取 `FACE_ROT` 对应 ID。按 RIGGING 第 2 节在静态工程接通左右眼根和公共头部，可用 `cubism_native_hierarchy.py` 的 `reparent_preserve` 保留画布位置。`set_parent_part` 管理面板里的 Part 归属。原生保存、重开后回读两侧完整变形器父链、同侧剪贴和中立画面，再生成单轴。

本机面部适配器按 Part ID 查找素材。脸和嘴使用 `Part_FACE`、`Part_MOUTH`，左右两侧各有 `Part_LEFT_EYE`、`Part_LEFT_EYE_BALL`、`Part_LEFT_BROW` 及其 `RIGHT` 对应项。可选 ID 为 `Part_LEFT_EAR`、`Part_RIGHT_EAR`、`Part_NOSE`。在 `create` 前逐侧把实际 ArtMesh 放进对应 Part，并对照原图确认左右归属。

面部先执行 `cardinals`。本机原生引擎要求 `ParamAngleX/Y` 均为 −30、0、+30 的参数范围，俯仰的实际形变与取材幅度仍按 LAYER 限制。规格使用 `schema: cubism-native-face-phase/1`，`creation_receipt_sha256` 指向与源工程同目录的创建回执。`settings.X` 与 `settings.Y` 各有 `shift` 和 `deformation`，每组对 `FACE、EYE、BROW、EAR、MOUTH、NOSE_MINUS、NOSE_PLUS` 分别填 0–25 的整数，按本角色中立和端点画面校准。保存单轴模型并按 RIGGING 第 2 节验收。然后以通过的同一份 CMO3 为输入执行 `corners`，在规格的 `cardinal_review` 提供本次通过回执的 `path` 和 `sha256`。保留两份原生回执及对应画面。之后才给发饰分支和身体准备键格，用 `native_body/rotate3d` 分别生成转向。

```json
{"op":"extension","action":"native_body","phase":"inspect"}
{"op":"extension","action":"native_autoface","phase":"cardinals","spec":"本项目 rigging/config 内的单轴规格绝对路径"}
{"op":"extension","action":"native_autoface","phase":"corners","spec":"本项目 rigging/config 内的四角规格绝对路径"}
{"op":"extension","action":"native_body","phase":"rotate3d","spec":"本项目 rigging/config 内的旋转调用规格绝对路径"}
```

每份调用规格固定 `phase`、源 CMO3 路径和 SHA、`frozen_snapshot`。旋转规格的 `objects` 逐项记录实际目标 ID、两条参数轴、画布旋转中心、角度范围、深度偏移及透视，并指定新输出文件名。脸部生成记录实际移动和变形等级。保留原生回执，再用文档 API 写接缝补偿、开合、离散状态和小幅摆动的关键形。每份规格与回执归属当前角色和输出版本。

本机适配器固定 Cubism 5.3.04，部分调用限于已准备的项目路径、分类名和实际父级。可参考 `bind_fresh_native_head_body.py`、`bind_fresh_native_controls.py`、`bind_fresh_native_expressions.py`、`bind_fresh_hair_motion.py` 和 `bind_fresh_pose_arms.py` 的阶段实现。接入新角色时按实际素材和 ID 配置项目入口，实测支持范围。导入物理时先核对最终参数 ID 和输出键。若工程已有物理，把需保留的设置合并到本次 `.physics3.json`，再按导入工具要求显式替换整个集合并另存 CMO3。

捕获用Editor GLJPanel自身FBO；多采样先blit到单采样FBO再glReadPixels，最终恢复GL状态。它与离线SDK预览分开标记。官方Core6/Framework支持离屏混合；ImageBitmap创建时设premultiplyAlpha，预览缩图不修改生产纹理。

**坐标空间与通用工具速查（减少重复探测）：**
- ArtMesh 源 `positions` 为画布像素；WarpDeformer 键形坐标一律是 `parent_local`（父级为 Warp 时为归一化 `0..1`，父级为 Rotation/根时为局部像素坐标），换算画布像素统一用 `cubism_attachment.affine(local_v, canvas_v)` 实测拟合，不要手猜单位。
- 官方 SDK `geometry_pose_*.json` 为 Cubism unit 坐标，换算画布像素统一为 `x = origin[0] + u * ppu`，`y = origin[1] - v * ppu`（`origin_pixels` 与 `pixels_per_unit` 读同目录 `native_settings.json`）。
- 四角复核通过后，优先直接调用 `tools/bind_front_hair_turn.py --source <四角后CMO3> --runtime <同版.model3.json> --output <新目录>` 建立前发与后发各自的紧密包围盒转向并自动输出验证拼图与覆盖指标；禁止把前发和后发塞进同一个 `[0,0,1,1]` 全画布 Warp 或对前发套用平面 `rotate3d`。
- 眨眼与头部 Z 轴倾角优先直接调用 `tools/bind_eyelids_gpt.py --source <CMO3> --output <新目录>`：先测量双目眼白质心连线得出原始面部倾斜角 `face_tilt` 统一对齐双眼闭眼基线，基于眼白与睫毛真实纹理自动划密网格（32×24），按四带分级压缩（主上睫毛保持 86%–88% 粗度、上方双眼皮柔和压贴、下眼睑紧贴收融至 4% 彻底消除闭眼上下幽灵外框线与下方残线），闭眼时同步隐藏眼白与虹膜，并自动核查/修复所有旋转变形器使其最外侧键位覆盖参数完整 `[minValue, maxValue]`（杜绝拉大 `ParamAngleZ` 超过子区间后头部消失）。
- 嘴部默认调用 `tools/bind_mouth_v2.py --source <CMO3> --face <face.png> --mouth <mouth.png> --output <新目录> --kind <normal|canine|shark|vampire>`：按官方 Live2D Cubism 教程实现**角色同色皮肤上下嘴唇闭合 + 瘦牙版手绘笔触口腔内件（`assets/library/mouths/art_v2/`）+ 剪贴蒙版**，自动按目标画布嘴宽做预乘 Alpha 分辨率自适应柔化以融入原画笔触，自动给嘴部 XY 父变形器施加 3D 鼻突/下巴内收垂直深度错切与远窄近宽透视（使鼻–下巴连线穿过嘴部几何中心），全程 `opacity=1.0` 连续 3×3 变形并输出官方 Web SDK 15 帧实拍验证图。
- 全身运动优先调用 `tools/bind_body_stance.py`（已内置于 `auto_rig_pipeline.py`）：纯解析数学实现（零神经网络、纯 CPU），为 `UPPER_BODY_Z` / `UPPER_BODY_Y` / `BREATH` / `LOWER_BODY` 写入共享骨盆偏移、3D 椭圆躯干偏航、二次腰部杠杆侧倾、高斯胸廓呼吸与 **2-Bone 解析腿部 IK（`knees_in_deg=12°`、`knees_in_rest_deg=4°`，100% 锁地鞋底 `foot_dx=0, floor_dy=0`）**，并将 `Native_neckwear_back` 移挂至 `BREATH`（躯干层）避免转头脱位。
- 头发/衣摆摆动与物理（已内置于 `auto_rig_pipeline.py`）：按 `face_w` 比例自适应写入 `ParamHairFront/Side/Back` 与 `ParamClothSway` 关键形（`0.055 / 0.115 / 0.19 / 0.08 × face_w`，后发用平滑单调权重 `v^1.85` 带到发梢不钉死、叠 `swing^2` 上卷弧度），配合 **3 节点稳态欠阻尼多摆 `.physics3.json`**（`Mobility=0.87–0.915`、`Acceleration=0.88–0.94`、`VertexIndex=2`、`X` 惯性 `65–68` 辅以 `Angle 22–24`），头停后约 1.25 秒自然柔和收敛。
- 导出与 Web 预览：Ultra-4K 工程动态设置 `PPU = max(canvas)`（如 `3840`），由 `cubism_native_export.py` 导出无损多页 `4096×4096` 纹理图集；`tools/web_preview.html` 内置鼠标全身联动追踪（头+眼+身体 XYZ）与鼠标侧键（前/后侧键或快捷键）实时 3D 凝视景深 / 斗鸡眼（`gazeConvergence`）交互。

### 5.1 空对话绑定测试的文件接口

工作区的 `artwork/character.psd` 是已审分层，`artwork/composite.png` 是其中立回读图，`artwork/layers.json` 给出原图层登记位置与前后方向。`artwork/library/` 只放本次获准使用的未绑定库图及其来源。按 RIGGING 第 1～8、10 节从素材开始。需要的网格、父级、关键形和物理增益均由本次会话决定。工作区以外的角色工程及配方不作为输入。

绑定专用空会话先读本工作区 `config/binding_input.json`。其中列出唯一角色输入、由它产生的已审 PSD、项目目录和本次接口。若有 `current_guide`，按 AGENTS 的逐页模式执行。操作 `current_step` 只发布本会话当前一页。上下文压缩后再校验冻结、取当前页并重读，查本轮目标、待办和最近回执。其他模式按开工顺序重读四份规范。对已验收的面部沿用既定原生转向，发型复核只借额面确定转向。手臂自然略张可直接进入小摆绑定。外部验收在本轮制作结束后进行。

若用户点名让 DS 参加独立绑定测试，由测试端启动新会话，使用新的 `DshHome`、`workspace-write` 和只含本次素材的 `Workspace`。首条消息使用用户的原文。逐页模式将四份完整正文和对应的原锁封存在本轮服务目录，工作区接收冻结的入口片段、锁和当前一页。文件接口逐字节校验完整原件并与 `rigging/config/standards.json` 对照。Windows 上 DSH 的 ACL 临时目录必须在工作区之外，Cubism Java 的图像缓存单独放在本项目 service/tmp。保持 DSH 工作区写入权限，项目操作通过文件接口执行。制作方独立做建模决定，中途只读观察，外部评审在首次结束后进行。

可用图像读取工具查看原图与裁切后的近景。绑定会话把请求写入工作区 `operations/<唯一序号>_<名称>.json`，由本轮专用 Cubism 执行。读取同名 `.result.json` 的 `status` 和 `data` 或 `error`，完成依赖项后再提交下一项。相对路径从该工作区开始，每次另存选择新目录或文件名。下表列出请求顶层字段，各操作的详细选项可查工作区 `toolkit/` 下的通用模块。

| 操作 | 输入和使用时机 |
|---|---|
| `compose_psd`、`bootstrap`、`compact_mesh` | 合入库图用 `source,output,layers`，每项含 `name,png,rect:[x,y,width,height],trim_alpha,index`，index 从最底层起算。导入用 `source,folder,name,atlas`。自动网格失败可传 `no_auto_mesh:true`，再用 `compact_mesh` 的 `source,spec,output` 对选定部件划分网格。登记表的 bbox 是 `[left,top,right,bottom]`，使用矩形前须换算宽高。 |
| `inspect`、`edit`、`hierarchy` | 用 `source` 查新建对象。修改另给 `output` 及 `operations` 数组，或 `generator` 指向自己写的纯 JavaScript 文件。函数 `build(ctx)` 返回操作数组。`ctx.layers` 为 PSD 登记表，`ctx.sources[].xy` 为默认形状的父级局部扁平坐标。用本次读取的数组长度和顶点配对数互查，各关键形的 `template_parameters` 指定对应的已有形状。画布像素、局部变形器坐标与 SDK 模型单位须分别记录。给关键形写顶点时按接口要求组成 `[[x,y],…]`，注明 `space:"parent_local"`。新建 Warp 或 Rotation、保留位置重挂接用 `hierarchy`。 |
| `native` | 传 `source,action,phase,options`。工作 CMO3 放在 `rigging/native_autoface_<新名称>/`，源目录内的创建回执随阶段保留。`action` 取 `native_body` 或 `native_autoface`。单轴在 `options.settings` 传上述两轴设置，四角在 `options.cardinal_review_file` 传本版本单轴验收文件的工作区路径。客户端填充实际文件哈希。 |
| `align_brows` | 原生四角首次生成后传 `source,runtime,output`。工具按登记素材核对当前四角、半程和单轴上的眉与额面，保留中立和独立眉部表情。用返回的工程取四角原帧，提交同版检查点。 |
| `capture`、`checkpoint` | 取原帧传 `source,poses`，每个独立姿势从模型缺省值开始。打开返回图片核对取景。提交复核传 `source,stage,images`，images 为本模型的 Editor 或官方 SDK 实拍 PNG。逐页模式顺序为 `static,cardinals,corners,hair_body,blink,physics,expressions,final`，从已验发型继续构建眼睑和其他控件。其他模式按本轮计划。普通复核收到同版 `passed` 后推进。无人干预模式收到实际记录后继续，独立视觉复核在首次结束后进行。 |
| `bind_controls`、`audit_controls` | 首次 `prepare_front` 时登记可用的通用表情素材。构建表情和局部摆动传 `source,output`，后续从返回的 CMO3 继续。审核传 `source,runtime,output`，使用项目 `export` 产生的正式同版运行包。在默认和相应的激活姿势分别驱动全部公开滑条，检查眼睑、眉形、腮红、发丝等各自的局部反馈，加载表情、物理及待机。返回的每项故障在本会话修复并重播。 |
| `current_step`、`verify_submission` | 前者发布下一步或重发当前页。后者读取 `submission/RESULT.json` 的 `final_model,final_sdk,hair_audit,final_audit,controls_audit`、同一工作区的八个检查点、运行包全引用哈希和 DSH 真实待办。先收齐最终实测，再勾最后一项并提交核验。收到 `verified_submission` 后才将 DSH 总目标标为完成。 |
| `rig_attachments` | 项目操作。用 `action: route` 读取本次 PSD 实测的发型、颈饰、取样点与遮挡。外部未绑定 PSD 用 `action: register` 并传 `psd,front,declaration`，front 为同一角色、同尺寸同机位的原画，declaration 为 LAYER 第 5 节所述 rigging 对象的 JSON 文件。肩前双马尾第一次写发型键时用 `action: bind_tails`，传 `source,runtime,output`。用 `action: audit` 在原生导出的运行模型上测量，传同样三项及 `phase: hair` 或 `phase: final`。用 `combined` 指定本轮非零头身及呼吸参数 JSON，测眉位时表情归中。可用 `export_receipt` 指定同一 CMO3 的原生导出回执。output 使用本项目的新目录。 |
| `physics`、`export`、`copy` | 物理用 `source,spec,output` 原生写入，导出用 `source,folder,ppu`，ppu 按本画布选取。用 `copy` 的 `source,output` 留存本次工程。按最终运行入口逐个加载表情、物理及动作，在第 10 节规定的组合上复核。 |

将针对性的原帧并入现有阶段回执。`static` 记录两侧眼根至头部、眉至同侧上脸的父链，以及颈皮、项圈和前领的显隐。`hair_body` 对应上述 `hair` 回执，检查刘海近远两半的宽度、发结贴合、下半段弧长与梢端在画面及同侧肩参照下的反向移动，以及固定眼形的头身叠加。`final` 对应 `final` 回执，提交 checkpoint 时另传 `runtime` 指向本项目准备交付的 model3.json。接口核对 CMO3、运行包与其全部引用文件、PSD 登记和冻结版本。数值达标后仍须看最差姿势的原帧，并按 RIGGING 第 10 节从正式包原样重播完整 `combined`。独立无人干预试验中，制作会话自行纠正失败项并重验，视觉验收按本轮配置在首次结束后由评审方进行。

测试端用本次根目录的 `tools/ds_trial_io.py <工作区> <操作记录目录>` 提供文件接口，使用该目录的 `tools/cubism_live_editor_api.py` 和工作区 `toolkit/editor_client.py` 所指的同一端口。取景异常时，先打开本次工作模型并核对状态中的文件路径。可对 Editor 调用 `extension/review_camera`，传当前 `file`、以画布像素表示的 `center:[x,y]` 和视野 `height`。用实测的脸部范围定位，捕获后按返回的 `previous` 恢复相机。检查前打开当次原帧，按第 7 节调用生图检查并逐项对照。把当前模型的判定写到本次请求返回的 `decision.json`。若单轴通过，另将符合原生四角接口的 `review_file` 路径写入判定。绑定会话读取本次请求返回的判定。提交后在原会话等待同一文件；接口返回 `waiting` 时继续轮询，耗时可达数分钟。每次只提交一个待审版本。保留本阶段的文件和来源链，收到 `passed` 再从获准版本继续。收到 `failed` 就在同阶段另存修订，换目录、换文件名或生成近似动作不会取得原生阶段回执。诊断模型可导出到工作目录。最终模型在所有必查阶段通过后写入 submission。

评审端同时记录首条任务到会话首次结束的结果和后续各轮的结果。每次改文档后，用新的 DSH 工作目录和空历史重测，只放本轮文档、未绑定素材与通用工具。基准模型、对照图片、旧脚本及聊天均专供评审端保管。模型能打开、动作能播放、画面达到参考效果分别核对。

#### 5.1.1 不得标记阻塞，必须实时监督直到完成

执行 AGENTS 的无限额度与持续推进要求。**任何 `blocked` 状态、目标接口 blocked 动作或“任务阻塞／本会话无法完成”的收束均禁止。** 不需要省 token、推理次数或费用，不以预计数小时／数天为由结束会话，不用节省额度的额外投研替代执行。没有用户规定的时限，就不得自行增加制作时限。

DSH 从首次提交长操作起，必须使用可复用的项目监测脚本保持监督。每隔 15～60 秒采样一次：请求 ID 和回执状态、提交／运行队列、所属 PID 与子进程及退出码、GPU 当前利用率和显存、日志 mtime／字节数和新增末行、已完成产物及其本轮来源。采样写入项目阶段监测回执，时间戳明确，界面只报告有意义的变化。等待由脚本执行，禁止高频空读把上下文耗尽；一次等待命令返回仍在运行时继续监督同一请求，保留 prompt_id，不重复提交。

进度判断必须实时更新，旧的 ETA、早期初始化／编译／换页速度、一次 GPU 低负载或单个没有更新的文件均不足以证明任务卡死。GPU 空闲且阶段未完成时，立即检查请求是否实际发出、服务是否就绪、进程是否已退出、是否在模型加载／CPU／I/O／等待回执，以及后续操作是否真正启动；有实际错误就诊断并在同一制作会话内修复，已有计算仍在前进就继续等待。不得因为等待或估时而降配、退出、请求评审端重跑或杀进程。

任务首次退出与进程终止必须分别记录。启动器不得把制作会话退出或 GPU 空闲等同于取消推理，不得在无条件 `finally` 中杀掉仍在推进的任务进程。评审端保持只读，不替制作会话补救；用户明确要求终止／重开时，按归属清单停止该会话及附带进程，再开始新的空历史轮次。结束会话前必须核对无未处理请求、无仍运行的推理、全部阶段和最终实际播放已经完成；未完成就继续当前会话。

本轮测试必须在 DeepSeek Harness 窗口显式显示实际制作会话，并核对会话 ID、工作目录及实时进度与记录一致。API/CLI 派发和窗口显示均在本轮开始前配置，仍禁止鼠标／键盘模拟；用户观察不构成人工制作步骤。运行期间评审端只读分析，制作决定和自主修复都属于同一 DSH 会话。

## 6. 集中固有资产：只读调用，不重复制作

统一位置是 `assets/library/`，调用索引 `INDEX.json`；inventory.json保存当前资产路径/哈希，供按需核对，不重新生成素材。目录含：

| ID | 位置 | 用途 |
|---|---|---|
| mouth-art-v2 | mouths/art_v2 | **默认推荐**：手绘笔触感日系口腔内件（normal/canine/shark/vampire 四类口腔、舌头、上牙），配合 `tools/bind_mouth_v2.py` 从角色自身 `face.png` + `mouth.png` 抽离的同色皮肤上下嘴唇实现官方标准闭合 |
| mouth-art-v1 | mouths/art_v1 | 旧版通用嘴型（平牙、犬牙、鲨鱼齿、吸血鬼牙各9方向；保留兼容旧脚本） |
| mouth-rig-v10 | mouths/rig_v10 | 四类现有九方向CMO3、源PSD、最终SDK |
| mouth-source-psd-9views | mouths/source_psd_9views | 36份五层方向源PSD |
| mouth-front-template-v9 | mouths/front_template_v9 | 重建时所需旧正面模板，不是当前显示入口 |
| character-rig-template-03 | rig_templates/character_03 | 已有角色的静态层级、写键规格、标签、物理；仅此角色适用，旧大动作未自动限幅 |
| spiral-eye-v1 | expressions/spiral_eye_v1 | 透明圈纹，库存正面规格，用角色的眼球变形器和眼白遮罩放置 |

```powershell
& $taskPython -B tools/library_assets.py list
& $taskPython -B tools/library_assets.py mouth --kind shark --yaw 0 --pitch 0 --state wide
& $taskPython -B tools/library_assets.py expression --asset spiral-eye-v1 --yaw 0 --pitch 0
```

`mouth` 返回既有五部件 SVG/PNG 路径、SHA 及绑定入口。输出 `parts_bottom_to_top` 为口腔 → 舌 → 上牙 → 下唇线 → 上唇线。进入项目时记录实际库 ID、方向、哈希和变换，来源标为通用资产。角色的闭嘴线和皮肤遮挡由项目分层提供。source_readme 和历史 manifest 用于核对来源。

圈圈眼调用返回索引内的正面 SVG/PNG、锚点和使用范围。核对实际 PNG 的 SHA 后，记录每侧眼的放置和剪贴 ID。原生转向模型由同一头部和眼球父级带动圈纹。需要九方向替换时，按每方向的实际眼形验收适配。

未来新增固定配件也放assets/library/<类别>/<版本>，更新同一索引，记录来源/授权/用途/版本；不可按最新文件自动选择，不复制一堆候选冒充当前库。缺所需固有资产时明确缺件，按用户要求补库，不擅自用Qwen生成部件塞进PSD。

## 7. 生图模型异常检查与阶段放行

1. **取当前版本的实际画面。** 立绘和差分使用生成原图及参考基准，拆层使用孤立部件、遮挡合成和小幅移位，PSD 使用实际回读，绑定使用实际 Editor 或指定运行端的帧。可以裁切或做有编号的对照图，但每格须能回到原始路径、SHA、状态和参数值。涉及速度、节奏或切换时另查连续帧或实际播放。
2. **把画面送进内置生图工具或本会话视觉复核。** 会话提供内置 ImageGen 工具时，按本阶段的部位和预期变化请模型在原帧上标记可见异常，要求保留原有画面和格位，标出具体帧和部位，对辨认不清的项目标为待确认；禁止用 Qwen 执行此项检查。保存实际调用的工具、版本或调用标识、输入输出路径和 SHA 及标注结果。若当前会话本身具备原生图像读取能力（如 DSH 的 `read_image`）且无独立内置 ImageGen 工具，则用 `tools/build_review_sheet.py` 将同阶段原帧拼成 1–2 张带编号对照图，在当前会话内直接核查拼图与必要局部放大原帧并记录结构化回执；**禁止在 DSH 会话内反复调用外部 `tools/session_image_review.py`（避免重复请求 DeepSeek API 造成多余调用与重试）**。
3. **逐项回看原帧并记录结论。** 生图模型可能改画或误标。每处标记要回到原图，记帧号/参数、部位、原图观察和处理结果。模型重绘造成的差异在原图证据上核销。标签错位、画面看不清或未覆盖的必查项记为待确认，补清楚的输入重查。本角色已由用户接受的局部外观差异（如发夹或鼻缘）沿用该角色的裁决。原始画面另查蒙版、遮挡、参数响应和运动连续性。绑定阶段按 RIGGING 复核原画露颈与项圈遮挡、当前发型各束的转向幅度、眉与同侧脸的跟随，以及组合眼位。只凭模型生成的 OK 字样、文件存在或旧回执无法放行。
4. **阶段通过才放行。** 在项目阶段 config 保存本版本受检产物的 SHA、必查项、模型回执、原图复核及明确的通过/失败/待确认。每个必查项均已检查且无未解决的异常，才可进入下一生产阶段或提交用户验收。失败或待确认保留原证据和诊断版，修复后以新的产物 SHA 重新检查受影响的部位与组合。生成的标注图只进检查记录，绑定和封装使用原有合法素材。
