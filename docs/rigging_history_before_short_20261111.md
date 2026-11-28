# Cubism 绑定流程与接口核验

## 当前执行入口：先完成绑定，禁止再调用 Qwen

2026-11-10 用户最新指令优先于本文的历史阶段记录：**嘴部沿用现有通用资产，不再制作嘴；禁止调用 Qwen；只有拆分不合理、确实影响绑定时才继续调用 SeeThrough；全程 API；交付整模绑定和 DeepSeek 可执行工艺。** 不因旧指南的“最大张嘴”要求重新取材，不继续扩大检查或研发其他方案。冻结文档及锁仍只读，不能让代理修改。

本角色当前输入固定为 `.local/psd_runs/20261109T105456Z_5685c4ad/` 的正面中心及周围八张真实差分。07 的新 Qwen 试验到此作废为绑定输入，本次绑定调用 Qwen **0 次**。不得重新生成差分或恢复旧的正面投影转头。

### 给 DeepSeek 的工艺顺序

1. **收齐现成九方向。** 读取当前 run 的 `plan.json`、各差分选定 attempt 的 `raw-parts.json`、SeeThrough 回执。`base_open` 是现有 run 的历史中心 ID，不表示今后仍需张嘴；自然闭嘴的其他表情不能偷偷顶替九格中心。固定 yaw={-30,0,30}、pitch={-20,0,20}，正 yaw 朝画面左，正 pitch 抬头。
2. **一次建立语义单射。** 每个方向的一件源图只归入一个 slot。已有合法 raw 直接使用；成对的眼、眉、耳、翼、腿、鞋、手袖调用 SeeThrough 原生 `part_lr_split`。已经分好的不再拆。上衣前后和裙前后仍合在一起时，只对这两种目标件调用原生 `cluster_inpaint_part(inpaint='lama')`；不得对整套重新推理。保留灰色后披片并排序，不能按颜色删除。
3. **保持原坐标导入。** 单位缩放、同一 1280 画布封装 PSD，再用原生 PSD 导入 API 建立 ArtMesh 和图集。很细的眉、鼻可能使自动轮廓网格为空；使用完整原生导入图像和规则网格，不能丢件、画补片或重新生成角色。网格是几何，不改变源 PNG。
4. **先静态层级，后参数动画。** 对本角色复用 03 的静态骨架及已完成通用嘴；隐藏旧的 `char_*` 角色网格。用原生 `reparent_preserve` 把各方向的新 ArtMesh 放进下表的对应父级，再写关键形。分组 Part 与变形父级是不同关系，二者分别设置。
5. **逐格真正使用对应图片。** 对每个 slot 的九方向建立独立承载图片的 ArtMesh；每个分支写完整 AngleX×AngleY 九格关键形。属于该方向的一格 opacity=1，其他格=0。Cubism 的 ModelImage 绑定在 ArtMesh 源上，不能谎称把 PNG 路径写进某一个关键形就换了纹理。周围八格不能出现正面分支贡献。该格自己的几何保留原生导入位置；相邻隐形格根据同 slot 的实际轮廓写过渡几何，不把参考图用于正面旋转。
6. **处理过渡与遮挡。** 同 slot 的图片分支放进独立离屏 Part，组内 NORMAL 颜色＋DISJOINT alpha 相加，组本身 NORMAL＋OVER 叠入模型，避免两个半透明来源叠成 0.75 alpha。该路径要求 Cubism 5.3 高级混合/Core 6 渲染支持。前后裙共享 `Rig_Skirt`，排序为后裙→腿鞋→前裙；披片在肢体后，前发在脸和五官前。眼珠只剪贴到同方向、同侧的眼白。
7. **复用次级动作与物理。** 复用已有 Body、HeadZ、Arm、Elbow、Leg、Wing、Gaze、Brow、Hair、Skirt、Tail、Breath 键及 physics03。删除旧的 HeadXY/HairHeadXY/Ear/Neck 的正面投影角度造型，BackTail 去掉旧 AngleX/Y/Z 投影，仅保留发尾/尾巴次级动作。嘴不返工。
8. **做一次短验收后交付。** 原生保存并导出 SDK；运行九格，确认活动图片来自对应差分；看一次左右转头，以及身体、手臂、腿、翼、头发裙摆各一次动作。只修实际出现的接错父级、错图、漏层、排序和运行错误。不能把文件存在当完成，也不重复做数千组与交付无关的检查。素材已有缺失如实列明；用户保留最终美术裁决。

| 图层 slot | 变形父级 | 控制/排序要点 |
|---|---|---|
| 脸、鼻、眼白、睫毛、头饰 | `Rig_HeadXY` | XY 来自本方向图片；Z 跟随 HeadZ |
| 左右眼珠 | `Rig_EyeGazeL/R` | 同方向同侧眼白蒙版 |
| 左右眉 | `Rig_BrowL/R` | 眉抬起/角度复用已有键 |
| 左右耳/耳饰 | `Rig_EarL/R` | 不再使用旧正面投影角度键 |
| 前发 | `Rig_HairFront` | HeadZ→HairHeadXY→前发次级动作 |
| 后发/组合尾巴、独立尾巴 | `Rig_BackTail` | 组合件仍如实记组合，不能宣称独立发片 |
| 颈 | `Rig_Neck` | 现有方向的颈图，取消旧伪转头 |
| 上衣、后披片 | `Rig_BodyXY` | 后披片在腿、手袖后 |
| 前裙、后裙 | **同一个** `Rig_Skirt` | 后裙在腿鞋后，前裙在前 |
| 左右手袖、腿鞋、翼 | `Rig_ArmWarpL/R`、`Rig_LegL/R`、`Rig_WingWarpL/R` | 同侧绑定，不能左右串接 |

### 本角色可复现入口

在 `E:\work\Programming\live2D generator` 执行。普通脚本一次批量完成，无需多次调用 DSH。**本脚本固定使用本角色的九方向与现有静态骨架；换角色必须重新确定关节坐标及 slot，不能直接套本角色坐标。**

```powershell
$py = '.local/see-through-env/Scripts/python.exe'
# 已有 materials_for_binding.json 时从下一步开始，不重复 SeeThrough。
& $py -B tools/prepare_nine_view_rig.py --output '.local/rigging_runs/<新编号>/materials'
& $py -B tools/bind_nine_view_rig.py --materials '.local/rigging_runs/<新编号>/materials/materials.json' --output '.local/rigging_runs/<新编号>/binding'
# 只在后续写键失败而静态模型已保存时续作，避免重导入：
& $py -B tools/bind_nine_view_rig.py --materials '<实际素材清单>' --output '<原绑定目录>' --resume-static '<已保存静态cmo3>'
# 用本地页面 API 跑实际 MOC；浏览器只导航，不点击或拖动：
& $py -B tools/preview_nine_view_rig.py --sdk '<绑定目录>/sdk' --materials '<实际素材清单>' --output '<新的短验收目录>'
```

本次具体记录：`.local/rigging_runs/20261110_character_08/materials/materials_for_binding.json` 和 `binding_03/binding.json`。252 个实际图层分支、2268 个图片选择关键形，附加同语义轮廓过渡几何，保留四组已完成物理；不据此宣称原素材的缺角、合并发片及遮挡下缺失已被修好。原生导出和短运行结果以本次文件为准，下文较早的 0/9、45 分支试验是历史记录。

教程依据：[添加参数键](https://docs.live2d.com/zh-CHS/cubism-editor-manual/edit-parameters/)、[X/Y 关键形](https://docs.live2d.com/zh-CHS/cubism-editor-manual/keyform-xydirection/)、[脸部 XY](https://docs.live2d.com/zh-CHS/cubism-editor-tutorials/xy/)、[离屏绘制](https://docs.live2d.com/zh-CHS/cubism-editor-manual/offscreen-drawing/)、[高级混合](https://docs.live2d.com/en/cubism-editor-manual/blend-mode/)。九方向实际纹理的限制是用户规定；离屏相加是为此增加的工程实现，不能说成原 B 站教程逐字要求。

---

状态：进行中，2026-11-10。本文件是用户要求的新总结，可随实测更新；冻结技术栈正文和锁文件保持只读。整模绑定尚未完成，不能将本阶段独立嘴部测试写成角色已可直播。

最新硬要求：**中心用正面拆分，周围8个AngleX/Y关键形必须且只能逐部件使用各自对应角度的SeeThrough图像。脸、身体、头发全部遵守；新增角度键沿用正面纹理直接失败。** 本文及规范此前允许“保留正面纹理、只按参考变形”的例外已撤销。已核对官方“向参数追加/删除键”“关键点添加X/Y移动”及“添加脸部XY动作”教程；原B站分P元数据可读取，但字幕需登录、播放接口未成功，未冒称已完整观看。

06新增`tools/cubism_directional_keyforms.py`及`tools/cubism_verify_directional_runtime.cjs`，把图片来源绑定、真实九格关键形及实际Core核验串起来。9方向×5个脸/身体/头发raw=45个实际分支，405个关键形，原生编译后官方Core验证外围8格正面贡献0；15种来源/残留图层错误均拒绝。位置与源图不改，输入/冻结文档不改。**这是来源接口实验，不是完整整模成果**：当前只用5个组合slot，未做跨方向网格对应，透明度交叉淡化不等于连续转头合格，旧素材质量判定及正式美术覆盖0/9保持。试验工程与证据都留在`.local/rigging_runs/20261110_character_06/`，不更新生产入口。

## 用户否决转头后的新门槛

最新执行限制：**全程API，不使用鼠标点击、拖拽或键盘模拟兜底。** 优先官方公开接口；本地原生文档适配必须注明版本、方法签名、输入输出、来源保存与实际运行核验。不能把“成功找到方法”写成“完成调用”，不能把独立原生JVM文件导出写成点击了Editor导出。没有接口的步骤明确记为未实现。

用户已明确：九张方向差分用于制作九个转头关键形。此前整模虽然有 Angle X/Y 的九格键，造型来自正面素材的自制投影，没有按九张拆分逐格完成部件对应与造型。这是执行错误；原来的1657状态数值检查不构成九方向美术验收，当前用途完成数记为 **0/9**。

后续必须遵守 [九方向差分与关键形规范](docs/九方向差分与关键形规范.md)：每格记录参考源SHA、部件对应、实测点、实际关键形对象/索引、同参数原生运行捕获及视觉对照。正面旋转、通用投影、自动创建九个键和Cubism自动生成均不能替代这些证据。内置“面部动作自动生成”只作独立比较基线，不能覆盖成正式完成结果。

新核查在 `.local/rigging_runs/20261110_character_05/`：重新检查207个raw部件、176个PSD实际层和九宫格参考。九套均不能作为完整素材通过。SeeThrough确实逐张运行、来源哈希匹配；但有缺角、头饰异常结构、脸底残留/透明洞、合并发片、五张裙层的大幅半透明背景等问题。旧PSD还有9/9上衣被整体排除、部分裙/手臂/尾巴漏入和旧通用嘴问题。

旧export_001的manifest将最后一张的19项provenance重复给另外八个方向；新逐像素核对确认实际PSD仍各自对应本图raw，不能将元数据错误说成已证实跨图借像素。旧报告不再用于验收，原件未改，错配清单见 `nine_source_visual_review.json`。

裙前后与嘴部成果保留。04阶段已经完成28件源素材的3+1 identity测量，并恢复实际Editor控制：物理03在Editor实际保存、关闭、重开，重新原生导出的MOC/四张纹理/cdi/physics共7文件与候选逐字节一致。副本位于 `20261110_character_03/character_physics_03_EDITOR_CHECK.cmo3`，SHA为 `d604242ea379e97c6429818b7ad8b88caee25111225572414198475784b576c9`。这些通过不改变用户对头部不合格的判定。下方尚未恢复GUI/尚未完成锚点等文字为旧阶段记录，以本段与04证据为准；跨方向对应仍未完成。

## 当前整模候选与裙前后修正

用户明确要求裙子前后也必须真实分割。只调整整张裙子的顺序、复制整裙或让整裙与腿一起动，都不算满足要求。独立胴体则已由用户明确淘汰，不再作为门槛。

新候选在 `.local/rigging_runs/20261110_character_03/`：28 层角色源 PSD、38 个唯一参数和 33 个实际 drawable。`char_skirt_front`、`char_skirt_back` 为两个不同的 SeeThrough 输出；另把上衣前身 `char_topwear` 与后垂布 `char_topwear_back` 分开。默认从后向前为后垂布/后裙 → 腿/鞋 → 上衣前身/前裙；前后裙挂同一个 `Rig_Skirt`，后垂布下摆也使用 `ParamSkirt`。不能因同骨架而省掉两个实际源部件。

可供用户检查的副本：`output/psd/20261110_skirt_front_back_DRAFT_01/character_skirt_front_back_DRAFT.psd`、`output/rigging/20261110_skirt_front_back_DRAFT_01/character_skirt_front_back_DRAFT.cmo3`。后者附 SDK、裙腿运行采样和 REVIEW.json；复制前后哈希一致。均是草稿，不是生产入口或最终验收通过记录。

本次使用 pinned SeeThrough 原生 `load_part` 与 `cluster_inpaint_part(inpaint='lama')`，只输入本差分已经生成的 bottomwear/topwear 及同次 Marigold 深度图，不运行 `further_extr`，不采用 optimized，不贴回 Qwen/原图，不调用 CPU `cv2.inpaint`。这是 **SeeThrough 官方深度细分与其自带神经 LaMa 补全**，不能冒称 untouched LayerDiff raw，也不能用左右细分的“所有子像素原样来自父层”证明套用到补全区域。

初次因缺权重且官方下载连接超时失败；从此前使用的镜像获取后，按仓库 LFS SHA256 `11d30fbb3000fb2eceae318b75d9ced9229d99ae990a7f8b3ac35c8d31f2c935` 校验 204,544,673 字节权重。本次裙片和上衣细分各约 4 秒，CUDA 峰值分别约 0.78/0.99 GB。来源回执及黑白底检查在上一候选目录 `20261110_character_02/skirt_depth_refine_02/`、`topwear_depth_refine_01/`，新 manifest 逐项记录这两份回执的哈希。

全裙原层不再进入新 PSD。28 层重新打开后与各实际来源图核对 RGBA、原坐标、顺序、可见性与 opacity=255；没有重复 alpha 蒙版。新组合已经从真实裙开口露出腿；隐藏前裙的检查同时显示一侧大腿原本就缺失，以及官方后裙补全的深色/羽化边缘。后者保留原生结果并检查遮挡，不能按灰色或深色比例整件删除，也不能自行涂色修复。图层数量、静态露腿均不等于最终动态验收。

此前 `20261110_character_02` 的 26 层版本及不同 head-map 实验是诊断历史，不是新入口。粗源网格与单独刚性发壳造成遮眼，强曲率候选出现脸和后发三角翻转，已排除。当前加密脸/前发/眼部源 ArtMesh 并减轻曲率；来源 PNG 不变。1657 组采样中角色头、身体和衣物没有记录到反向三角；通用嘴部缩到角色尺寸后仍有 float32 级的微小负面积候选，原始计数保留，不能写成“绝无翻转”。

闭嘴藏层位置从嘴线附近移到其下方 4 像素处的实测全不透明原生 face 区域 `[638,245]`，张嘴锚点仍为 `[638,241]`。五个通用嘴部保留 opacity=1，通过父级缩小并排在原生 face 后方；原生闭嘴线在 face 前。27 组头 XY/Z 的运行采样均满足脸三角覆盖、4×4 纹理邻域 alpha=1 和最终排序检查，收起范围不超过 0.0233 文档像素。这是采样证据，仍须实际 Editor 过渡检查；闭嘴微表情还没有角色闭嘴差分可用，不能拿通用张嘴 SVG 拉平补上。

仍未完成：全部素材的 3 个实测锚点与独立检查点、完整跨差分单射、角/耳饰缺件、独立后发/尾巴、生产物理与闭嘴微表情，以及最终用户裁决。当前整模文件始终标 DRAFT，不宣称可直播或完整验收通过。

### DS 复用时的短流程

1. 先核对冻结正文与锁内 SHA，读取明确的当前指针/manifest；不要按版本号或扫描旧产物猜入口。四类嘴部继续用 `CURRENT_MOUTH_RIG.json` 的 v10，不重建、不加入脸或肤色到通用库。
2. 合并的前后衣物先真实细分。当前已验证的调用格式为 `tools/refine_seethrough_depth.py --input 本差分已登记的raw部件.png --output 全新候选目录`；只接受本流程登记的首代 raw 输入，固定官方神经后端，不是任意文件裁切器。一次批量看黑/白/透明背景，标明实际前后语义，不能用 cluster 序号直接代替语义判断。
3. 完成每件 3 个实际锚点与独立检查点、跨差分单射后，按原坐标封装并重新打开 PSD。对神经细分结果，比较 PSD 与该次新输出，不拿旧父 PNG 要求补全区完全相同；同时保留 Qwen→SeeThrough→原生再细分→实际部件→PSD 的链。
4. 用 `cubism_bootstrap.py` 向选定嘴部模板导入角色 PSD；只给新件自动网格，薄眉等显式跳过后补网格。保留参数去重回执。先用 `cubism_native_hierarchy.py` 建最终静态层级，再用 `cubism_doc_api.py apply` 写参数网格。裙前后两个源共同挂裙摆 Warp，腿/鞋另挂腿控制；嘴部局部角度与整头曲面避免叠加两次。
5. 原生 SDK 导出后，按 drawable 的 ModelImage GUID 核对实际源图与摆位，检查联合参数、夹层、遮挡和过渡。普通脚本处理等待、哈希、PSD 封装、导出与采样，DS 集中处理语义和视觉决策；不逐图新开 DSH，不对 GPU 并发推理。
6. 实际 Editor 检查并保存、重开、重导出，再验证对应字节或几何和全部源图。Open=0 必须是角色原生皮肤覆盖收起父级，不能以 SVG 拉平或透明度消失通过。编辑器未响应时保留候选与未完成项，不把运行采样写成已经亲自在 Editor 验收。

本轮另对裙摆 -1/0/+1 与左右腿 -1/+1 做了 15 个实际 Core 状态：后裙/后垂布始终在腿鞋后，前裙在腿前；六幅放大的右腿组合已肉眼检查。该图由官方 Core 输出软件复绘，明确不是 Editor 截图。当前 Editor 已打开，但后续鼠标/热键输入未生效；按用户授权已重连控制并启动 Viewer，仍没有把未完成的滑块测试或保存重导出记为通过。

## 目标与当前证据

| 要求 | 已完成 | 待完成 |
|---|---|---|
| 四类嘴部固有资产 | 平牙、犬牙、鲨鱼齿、吸血鬼牙各九方向；透明自绘 SVG、完整五层源图；v9 修复 40 份 PSD 的重复透明蒙版，200 层经原生导入像素核验 | 用户最终美术验收 |
| 嘴部实际绑定检查 | v10 四类嘴部九方向，保留发音/开度/嘴角；实际 Editor 保存并重导出，方向×口型 16,096 组采样和 100 个运行捕获 | 用户美术验收；角色原生闭嘴皮肤覆盖留到整模阶段 |
| DS 可调用的接口 | CAFF 读写、15 项文档操作、原生 PSD 导入/自动分网格、首个根变形器、单位比例多页图集、原生保坐标层级、SDK 导出和 physics3 导入；模板追加导入保留已有嘴部口型已实测 | 任意已有网格拓扑替换、角色九方向对应、复杂物理与最终整模需另核验 |
| 当前角色完整绑定 | 已取消独立胴体门槛；前后裙与后垂布真实细分，整模草稿 38 个唯一参数、33 个 ArtMesh；实际 Editor 已打开 | 编辑器运动/保存重导出、物理、缺件、闭嘴微表情与逐件锚点仍待完成；不是最终验收 |

## 当前资产入口

- 当前指针：`output/mouth_assets/CURRENT_MOUTH_RIG.json`。
- 当前工程：`output/mouth_assets/20261110_mouth_rig_v10/<normal|canine|shark|vampire>/mouth_<type>_direction.cmo3`；当前只含嘴部，等待用户美术验收；v9 作为已修复源 PSD 和旧正面绑定来源保留。v4～v8 为历史版本；v7 的单中心网格未通过几何检查，v8 的源 PSD 后发现重复 alpha 蒙版，均不要作为新入口。
- 每套有五层源 PSD；实际 Editor 保存后的正式运行文件在 `sdk_editor/`，与 `sdk/` 核验字节一致。`direction_qa.json` 与 `center_pose_preservation.json` 分别记录当前检查和正面旧口型保留。
- 总记录：`output/mouth_assets/20261110_mouth_rig_v10/verified_manifest.json`；使用与逐层验收见同目录《打开与验收.md》，对照图为《四类嘴部九方向实际运行.png》《四类嘴部发音实际运行.png》。对照图是官方 Core 计算后软件复绘，不能冒称 Editor 截图。
- 九方向源 PSD：`output/mouth_assets/20261110_mouth_rig_v9/source_psd/`；SVG 母版：`assets/mouth_library/open_mouths_v1/`。

v5 的四套工程均在实际 Cubism 5.3.04 打开、保存、导出。20 个内嵌源 PNG 与母版派生 PNG 逐像素一致，含 alpha。每套实际 MOC3 检查 651 个 Form×Open 参数组合，共 2,604 组，无网格翻转和无效坐标；另检查 44 个实际运行状态的复绘。四套 MOC3 分别与 v4 对应几何文件逐字节一致。v4 的原生 UI 检查涉及小口、I、宽口和 O；v5 的原生 UI 再检查四类 A。数值通过不代表用户最终美术通过。

v6 增加独立 `ParamMouthMood`：-1 下撇、0 保留 v5、+1 微笑。四套均在真实 Editor 检查 A 及两端嘴角状态并保存、导出；每套检查 3,255 组 Form×Open×Mood 状态，合计 13,020 组，68 个运行口型复绘。Mood=0 时，每套原有 651 组口型的顶点误差为 0；半程插值最大误差约 3e-8 模型单位。20 个内嵌源图仍逐像素一致。

几何判据沿用 A 基准与当前三角有向双面积乘积小于 -1e-15、坐标须有限。v6 另保留未加权的微小负面积候选：每套有 3 项，双面积绝对值约 0.000003～0.000006 像素平方，其中一项 Mood=0 时也存在。不能把带容差的数值通过写成任意精度下绝无负面积。放大 O 口又发现左上缘小缺口，逐层检查确认来自轮廓映射；数值判据不能掩盖这项可见问题。

**v8 已修正该缺口，v10 沿用其源 ArtMesh 拓扑。** 用原始 SVG 的 256 个轮廓采样点、8 圈内部点和 2 像素径向覆盖余量重建口腔网格，唇网格重新与其三角映射一致。口腔为 2,049 点/3,840 三角，下唇 3,172 点/5,505 三角，上唇 2,351 点/4,043 三角。单中心扇形网格会在小口微笑时翻转，故 v7 在本地检查后被拒绝；增加内部圈后本地关键形和实际导出检查均通过。没有改动原始 SVG、PNG、PSD 图层或蒙版来源。

v8 四类实际打开并放大检查 A/O，左上缺口已消除；吸血鬼牙另复查 U/E/I、小口下撇和小口微笑。四类口腔、上下唇在 17 个实际捕获状态的坐标、UV、三角、透明度、顺序及蒙版完全一致，记录在各自 `contour_runtime_verification.json`；牙型单独核对。四套实际导出模型合计 13,020 组几何检查，按记录判据问题为 0，68 个状态复绘，20 个保存后的内嵌源图仍与母版 PNG 逐像素一致。网格已改变，**不能再把 v6 与 v5 顶点逐项一致的历史证据套到 v8**。

**v9 修复源 PSD 的重复 alpha 蒙版。** 本机 psd-tools 的 `PixelLayer.frompil` 会自动创建像素蒙版；RGBA 文档的像素本身又有透明通道，二者同时保留会使原生 Cubism 导入时重复乘 alpha，边缘差异最高 64。旧检查只读 `layer.topil()`，没有核查 `has_mask()`，因此漏检。修复只删除与原始 alpha 逐像素相同的冗余蒙版，不反算 alpha、不改 SVG/PNG、不重画部件。

40 份 PSD（四份正面绑定源 + 36 份方向源）移除了 200 张重复蒙版；全部原生导入、保存，200 个内嵌源部件 RGBA 与母版完全一致。四份 v9 CMO3 实际打开、保存；鲨鱼齿另在约 208% 放大检查 A/O、宽口和小 I。16 个 SDK 文件（四套 MOC3、纹理、model3、cdi3）与 v8 对应文件逐字节相同，所以原来的 13,020 组和 68 张复绘证据继续适用，**本轮没有把它们伪写成新跑的样本**。记录见 v9 `native_source_reimport_verification.json` 和 `verified_manifest.json`。

## 整模素材前置复核的历史记录

**2026-11-10 用户澄清优先：独立胴体是旧 Qwen 单件路径的遗留要求，已经淘汰，不是缺件或绑定前置门槛。** 下文两次胴体试验是历史失败记录，不能据此要求用户另找胴体，也不能继续用它阻止整模工作。冻结技术路径本身没有写独立胴体要求；此前把这条旧要求提升为硬门槛是代理的判断错误。用户会自行修改 AGENTS/PSD 指南，本次不改这两份规则文件或冻结文件。

2026-11-10 新证据保存在 `.local/rigging_runs/20261110_character_01/character_asset_preflight.json`。当前嘴部 v10 不变，没有加入背景脸；本节仅记录最后整模阶段的前置问题。冻结正文和锁保持只读，正文 SHA 与锁内字段匹配。旧 run 的计划和检查记录也未重写。

**独立胴体仍缺。** SeeThrough V3 当前身体模型是固定 13 类，没有独立 torso/skin 类；`neck` 只给出短颈部。沿用原生 13 帧分别把 objects、neck 文本改为胴体描述，两次实际生成都没有得到独立胴体：前者接近穿衣整人，后者带出大片后发/衣物。两套实验输出全部排除，不能因回执成功就改名为身体。源码里存在旧版 `skin` 标签，不等于本机已有支持它的可用权重。自由改标签不是可靠新增类别的方法。

**官方左右细分的来源证明不等于素材合格。** 已直接调用未修改的 `part_lr_split`，18 个差分×9 类共 162 项；143 项满足记录的像素门槛，19 项未纳入。每个可见子像素来自本差分 raw 的相同坐标，不重复覆盖，并统计官方流程舍弃的 alpha≤15 像素；不是全 RGBA 无损声明。正面 `rest_closed` 的九类均满足该门槛。新文件和位置在 `lr_probe_01/lr_audit.json`；当前只对该正面图集做了语义复核，不能将全部 18 张写为视觉通过。

逐件观察仍发现以下整模问题：

- `handwear` 左右两件各自仍包含裸露手臂和长袖，未实现皮肤/服装独立。
- `legwear` 虽分成两侧，其中一侧只生成小腿段，隐藏的大腿没有恢复完整。
- `back hair` 同时包含长后发和龙尾，独立 `tail` 无有效内容；不能复制该层分别命名后发和尾巴。
- `front hair` 含刘海与两侧发束，仍需可动发片细分。头饰层和耳饰层为空，但参考整图有角、花饰和耳边挂件，属于缺件。
- `topwear` 保留上衣，同时包含肩/髋部皮肤和灰色后方衣物轮廓。应恢复这件并解决排序与细分，不能再按灰色比例整件删除。裙前后关系也尚未证明能独立露出腿部。

这些是粒度、缺失与层序问题，不据此推断 SeeThrough 在欺骗填色。透明像素里的 RGB 也不是可见背景：观察 raw 必须正确合成 alpha；本轮棋盘缩放图仅作 QA，不能进入 PSD，更不能把缩放包围框的角点当实测解剖锚点。旧 `parts_review.json` 的 pass 与自动轮廓点不直接继承为新验收。

另实测了一次后发的原生二次生成：仅把本差分合法后发 raw 在原画布合成白底作为模型条件，固定 13 个原标签、1280/20/seed42，不切件、不贴回、不做 optimized。结果后发层仍带龙尾，独立 tail 只有 25 个 alpha>15 的淡像素，最高 alpha=37，未形成尾巴。该整套实验输出已排除，证据为 `hair_tail_refine_01/semantic_review.json`。这说明该次递归调用没有解决粒度问题，不能据此宣称任意权重或所有二次拆分都不可能。条件图与检查图均不准进 PSD。

`rest_closed/mouth.png` 主要是极小嘴线，不是带皮肤的闭嘴覆盖块。最后整模闭口时，皮肤须来自同差分原生 face，并在实际 Cubism 中证明能完全遮住收起的五个张嘴部件。当前没有运行这项角色皮肤覆盖检查。按冻结文档 §1.5，素材集合齐备并通过单射检查后才进入整模绑定；本轮没有生成新的完整角色 PSD/CMO3，也没有以不完整模型冒充最终绑定。

环境另有可复用修复：原 `image/.venv` 已不存在，SeeThrough 项目内 `.pth` 改为只读引用本机 `anima/.venv` 的兼容 Torch 2.11.0+cu128；只修改本项目链接并保留备份，两次真实 CUDA 推理已验证。详见 `runtime_repair.json`。旧 Qwen Comfy 源目录与服务仍不可用，这项 Torch 修复没有恢复 Qwen；重跑 Qwen 前须重新查明实际入口，不按旧文档直接启动缺失路径。

## v10 九方向嘴部与 DS 短流程

当前 v10 新增三个角度 Warp：口腔/上下唇共享曲面，上牙和舌分别后退；它们使用 `build_reusable_mouths.project` 的同一曲面/深度投影，九键为 X=-30/0/+30、Y=-20/0/+20。yaw=-AngleX，pitch=AngleY。原有 Form/Open/Mood 留在内部，不增加脸、皮肤或身体，也不通过九套 PNG 的透明度轮换实现转向。

1. 读取 `CURRENT_MOUTH_RIG.json` 选牙型，直接使用对应 v10 CMO3；先在实际 Editor 检查，勿自动重建已有资产。
2. 只有确需重建嘴部角度控制时才运行 `tools/build_mouth_direction_rig.py --kind shark --output-dir NEW_DIRECTORY`。它只接受已记录哈希的 v9 源工程，使用原生层级转换，保留源像素，创建新目录。
3. 用 `cubism_native_export.py` 导出新文件；检查九方向×口型、源图、蒙版、保存重开与实际运行。成功回执本身不代表质量通过。
4. 最后整模阶段才通过 `cubism_bootstrap.py --template MOUTH.cmo3` 加入合法同画布角色 PSD，保留嘴部原层级；缺少的角色资产先按冻结路线补齐，不伪造完整性。
5. 整模摆位使用独立父级与实测锚点。嘴部中心随头部移动，局部九方向保持牙舌透视；避免头部 Warp 和嘴部角度 Warp 重复压缩同一张嘴。角色的转头仍须依据角色差分，不能用嘴部转向代替头部绑定。
6. 角色原生闭嘴及皮肤遮挡最后加入。Open=0 整组缩入其下，闭嘴微表情来自角色差分；不把通用 SVG 拉扁、不画通用肤色补片。

本次初始 3×2 贝塞尔/12×8 角度网格在 4,024 组联合采样中有 21 组翻转，涉及上下唇和口腔；失败件保留于 `mouth_direction_01`，未发布。加密为 8×8 贝塞尔/32×32 细分后，四类各 4,024 组无触发记录判据的问题，共 100 个 Core 运行捕获。该密度是此套细源网格的实测修正，不宣称任意模型都应如此。源 ArtMesh 拓扑和素材像素没有修改。

四套实际 Editor 保存后再导出的 16 个 SDK 文件与核验候选逐字节相同，故复用对应字节的记录，不能把继承写成重跑。正面各 3,255 组原口型最大坐标差 0.01472 文档像素，容差为 0.02 像素；不是逐顶点位级相同。20 个内嵌源部件 RGBA 仍与母版完全一致。完整证据与实际 UI 观察分别列在 v10 清单；当前用户美术验收与整模闭口覆盖仍待验。

## 嘴部流程

1. 选定牙型及 yaw/pitch；正 yaw 朝画面左，正 pitch 抬头。五层由下到上为 `mouth_inner → tongue → teeth_upper → lip_lower → lip_upper`。无附着皮肤、无默认下牙。上牙和舌必须保留遮挡下完整内容。
2. 导入完整源图，先核对图层像素及位置，再核对 Editor 内嵌源图和纹理。不要把“合成看起来相同”写成像素一致。
3. 整组张嘴部件置于 `Mouth_StowRoot` 下；摆位由更外层父级处理。当前 Open=0 时整组父级 scale=0.001，Open≥0.2 时为 1。内部 Open=0 保留小口形，**没有把通用 SVG 压成闭嘴线**。
4. 口腔和唇采用明确的 Form×Open 关键形。Form=-1 为 U/O 圆口，0 为 A，+1 为宽口 I/E；Open 键为 0、0.2、0.5、1。圆口用共享轮廓映射，唇网格与口腔映射保持一致，避免接缝与翻转。不是简单横向压窄出菱形。
5. 上牙与舌保持独立控制，并用口腔作剪贴蒙版。上牙采用覆盖完整牙弓的网格，不能沿鲨鱼齿外露轮廓建网格后直接替换其他牙型。当前 `Mouth_TeethForm` 在圆口时收起牙齿，避免白帽；`Mouth_TongueRound` 调整圆口内舌的位置。
6. 实际打开 Editor 检查 A/I/U/E/O、小中大口、表情及过渡；保存后重开、导出，再用官方 Core 检查导出模型。运行几何和纹理需对应同一版文件及哈希。
7. **最后整模阶段**才加入角色原生脸和带皮肤的闭嘴素材。闭嘴时显示角色自己的闭嘴层，并把整组张嘴部件缩入其覆盖范围；闭嘴微表情来自角色差分关键帧。独立嘴部消失不能算皮肤覆盖通过。当前 `rest_closed` 主要是嘴线，届时还须核对同差分原生脸层提供的皮肤遮挡。

当前文档保留两个旧的未使用 Warp：`Mouth_VowelWarp`、`Mouth_OpenWarp`。当前圆口实际由 ArtMesh 关键形产生，不能把这两个未使用对象写成现行绑定方法。它们的贝塞尔 3×2 设置只是此前原生操作证据。

## DS 可调用接口：已实测部分

本机目标为 Cubism Editor 5.3.04，文档 schema `503040001`。`tools/cubism_archive.py` 读写用户 CMO3 的 CAFF 容器；`tools/cubism_doc_api.py` 提供结构化 JSON 编辑，写入新文件且禁止覆盖源文件。它们不是官方公开的 Editor 编辑 API。

调用方式：用项目 Python 执行 `tools/cubism_doc_api.py inspect <输入.cmo3> --output <检查.json>`，或 `apply <输入.cmo3> --spec <操作.json> --output <新输出.cmo3>`。所有位置必须明确为父级局部坐标；它不会自动转换世界坐标，也不会替 DS 决定美术关键形。

```json
{
  "operations": [
    {
      "op": "set_rotation_key",
      "target": "Mouth_TeethForm",
      "parameters": {"ParamMouthForm": 1},
      "values": {"originY": -99}
    }
  ]
}
```

| 操作 | 用途 | 真实导出核验 |
|---|---|---|
| `set_rotation_key` | 已有旋转变形器的角度、位移、缩放、反射键 | 牙齿位移 1 像素，Core 误差约 1.8e-8 模型单位 |
| `set_draw_order` | 已有 ArtMesh 绘制顺序 | 下唇实际排序变为最后 |
| `set_clipping` | ArtMesh 蒙版列表及反向选项 | 舌的两个蒙版 ID 对应正确；反向选项尚未单独测试 |
| `set_key_opacity` | 已有 ArtMesh 的关键形透明度 | 目标状态透明度 0.400000006 |
| `set_form_positions` | 已有 ArtMesh/warp 的同顶点数关键形坐标 | ArtMesh 位移 2 像素，Core 误差约 8.9e-9；新增 Warp 三键位移另经实际导出核验 |
| `set_visibility` | 静态源可见性，不是动画透明度 | 隐藏上唇后实际只导出四个 drawable |
| `set_parameter` | 已有参数范围及默认值 | 实际 Editor 和 Core 默认 Open=0.5；边界键不能越界 |
| `create_parameter` | 新建 NORMAL 参数，登记唯一 ID/GUID，并同时写入参数源表和所属分组 | 实际 Editor 出现嘴角参数，Core 参数数增加 1，范围/默认值正确 |
| `set_keyform_grid` | 以完整笛卡尔参数网格替换目标的关键形，复制明确指定的旧模板并覆盖坐标/旋转等值 | 132 个新关键形实际编译；Mood=0 的 651 组旧状态完全保留，中间 Mood 线性插值正确 |
| `create_rotation` | 从同版本模板创建新的单关键形旋转变形器，登记源表及所属 Part | 新父级平移、旋转 15°、缩放 1.1 后，子对象经转换仍保持原外观 |
| `create_warp` | 创建规则矩形 Warp；可保留原生贝塞尔编辑扩展 | 实际保存后保留 3×2 贝塞尔、12×8 细分；新增三键导出位移正确 |
| `create_part` | 创建普通分组并登记源表与父组 | 五个实际 drawable 的所属 Part 均正确 |
| `reparent_preserve` | 在原父级与目标之间插入静态坐标系，转换已有全部关键形 | ArtMesh 和旋转变形器均实测；3,255 组旧口型保持，最大位置误差 1.79e-7 模型单位 |
| `set_parent_part` | 更改对象所属 Part，同时维护两侧成员表 | 五个嘴部对象移入新组并实际编译；排序须另显式指定 |
| `set_part_stack` | 按 `front_to_back` 指定一个组的全部直接成员 | 相同 drawOrder 时，五层实际运行顺序与指定前后关系一致 |

诊断工程和结果在 `.local/cubism_api/checks/probe_api_properties.*`、`probe_ops.json`、`probe_api_result.json`。诊断工程故意修改了外观，只是接口核验件，不能作为交付素材。对应 MOC3 SHA256 为 `5784946553e4809ffb3b34625ddf8ecd5e573e4bf8b925f3e0d4209762e37538`。

新参数与关键形网格测试工程为 `.local/cubism_api/checks/probe_mood_keygrid_02.*`，结果为 `probe_mood_keygrid_result.json`。真实 MOC3 SHA256 为 `7857cc0c200e7b1a8e10b361ced2139ef368cdb6576893be39a67b5dab1a5cac`。首个 `probe_mood_keygrid.cmo3` 因排列次序错误已淘汰，不能使用。

`set_keyform_grid` 必须给出 `keys` 参数轴、完整 `forms` 列表、每项的 `parameters` 与 `template_parameters`；坐标明确为 `space: parent_local`。所有组合必须唯一且齐全，不能省略交叉关键形。**本机编译路径要求第一参数轴变化最快**；工具已自动排序。仅写正确的访问键、却用错误的列表顺序，实际 Editor 会读成另一口型。不能只检查 XML 中的参数标签。

新增层级操作实现于 `tools/cubism_authoring_ops.py`，仍由同一个 JSON 入口调用。完整调用顺序、选项与限制见 `docs/Cubism_API.md`。层级诊断工程为 `.local/cubism_api/checks/probe_authoring_03.*`，实际结果为 `probe_authoring_result.json`；MOC3 SHA256：`9a77dd704c1446215b9d933067fa727b2bf7a08bd8a2d3a3c8d2569a5917a1e4`。新 Warp 的运行位移最大误差为 7.98e-8 模型单位。前两个诊断版本包含排序或普通 Part 透明度试验，不能作为成功模板。

**顺序要求：先创建静态父级，保坐标插入子对象，再给新父级添加动画键。** 离线 `reparent_preserve` 仅支持在原父级之下插入未绑定参数的旋转/仿射规则 Warp；不支持任意跨层移动到已有动画或非线性父级。旋转子对象还要求插入坐标系为正向等比相似变换。它现明确拒绝 Warp 下旋转的混合单位情况；这些结构改用下述原生入口。离线创建需要同类模板；原生创建已能从 BASIC 建立首个根节点。

**分组和形变父级是两种关系。** `set_parent_part` 不会替代 `reparent_preserve`，也不会自动保证遮挡顺序。相同 drawOrder 时，Cubism 会依据 Part 成员的前后顺序决定遮挡；移组后必须显式给出完整 `front_to_back`，再导出检查。嘴部由前到后为上唇、下唇、上牙、舌、口腔。

普通 Part 的 `CPartForm.opacity` 不能用来宣称实现子对象的关键形透明度。本轮试验中，它在未启用离屏绘制时不改变实际嘴部；相关试验接口已撤回。当前使用 ArtMesh 透明度关键形。官方说明 Part 的这类绘制属性需要离屏绘制；运行 SDK 的 Part opacity 又是另一条接口，不能混同。[官方离屏绘制说明](https://docs.live2d.com/cubism-editor-manual/offscreen-drawing/)、[SDK 参数与 Part opacity](https://docs.live2d.com/cubism-sdk-manual/parameters/)。

工具检查图引用、对象唯一性、参数范围、坐标数量、有限数值等结构条件；结构合法仍须实际 Editor 重开和运行核验。当前 15 项文档编辑操作不包含创建 ArtMesh 或自动分网格；这两项由下述原生初始化入口提供，physics3 导入也有独立原生入口。生产嘴部沿用 v9 的轮廓修正网格；任意已有网格拓扑修改尚未推广为通用接口。

## 从合法 PSD 建立工程并保留嘴部绑定

`tools/cubism_bootstrap.py` 已封装原生 PSD 导入、仅新层自动分网格、首个根旋转/Warp、单位比例多页图集与原生保存。`--template` 可向已有嘴部工程追加同画布 PSD：保留嘴部整个既有变形器链及关键形，只对新增未绑定对象分网格，再将原顶层链整体放进新外层父级。**当前只以嘴部追加嘴部作诊断；脸与身体仍留到最后整模阶段。**

完整命令、约束和本机原生方法签名见 `docs/Cubism_API.md`。源 PSD 不得带重复 alpha 蒙版，不隐式缩放或重配准；纹理保持源像素比例。PSD 的 clipping 标记没有自动进入 Cubism，须额外设置上牙/舌的口腔剪贴蒙版并检查排序。自动分网格只是起点，不能用它替代 v9 已检查的生产网格。白底上看到的浅色带还须核对牙层和 alpha；当前平牙候选该处是实际不透明牙齿，并非透明缺口。

实测新建五层工程为 `.local/cubism_api/checks/bootstrap_cli_01/`，五个源 PNG 的 RGBA 保持一致，原生导出成功。追加模板件为 `bootstrap_template_01/`：两张单位比例图集，隐藏新增五个诊断层后，原有五层在 3,255 组口型下的位置、三角、透明度、蒙版与相对排序保留，最大位置误差 1.49e-8 模型单位；结果见该目录 `template_runtime_result.json`。这项证据保证的是已有绑定的保留，不是全身素材或美术完成。

`tools/cubism_native_hierarchy.py` 提供原生创建和保坐标插入。Warp 下旋转的 origin 使用归一化位置，其 ArtMesh 子对象仍为像素坐标，不能用普通仿射单位直接相减。旧离线插入曾使默认位置误差达到约 0.155 模型单位；已加拒绝条件，改为 Cubism 原生 `deformer.k` 转换。新原生诊断在 `bootstrap_02/bootstrap_native_animated.cmo3`：XY 完整九键加 Z 三键，343 组 Core 采样的最大解析位置误差 1.87e-7 模型单位，蒙版与透明度正确。此 XY 是平移诊断，不能写成九方向头部绑定。

新建 PSD 文档没有旧绑定工程中的关键形类型声明；首次写入绑定必须补全 `KeyOnParameter`、`KeyformBindingSource` 和插值类型的 XML import。`cubism_doc_api.py` 已按实际使用补齐。此前只测已有嘴部工程漏掉了这一边界，故图引用正确也仍须原生重读。

独立 JVM 保存新模型会触发缩略图渲染，本机该 OpenGL 路径曾使测试进程崩溃。新初始化改用本 PSD 的 CPU 合成缩略图，仅作 16/32/64 像素元数据，并转换为 Java TYPE_INT_ARGB 类型 2。类型 6 会序列化失败，而 `saveModel` 仍可能返回 true；当前工具同时检查日志、重读文档与内嵌源 RGBA。不得将返回 true 当作交付通过。

## 已验证的原生 SDK 导出

`tools/cubism_native_export.py` 可将保存过、已有纹理图集的 CMO3 导出为 MOC3、纹理 PNG、model3 和 cdi3。它在独立 JVM 中调用已安装程序的转换与文件打包方法，不更改安装文件。输出目录必须不存在，输入文件始终只读；哈希、设置、日志及成功/失败状态写入该目录。命令见 `docs/Cubism_API.md`。

已核实入口：`CubismStaticFilterLibrary.INSTANCE.initFilter()` → 读取并验证 `CModelSource` → 配置 `CMocExportSetting` → `com.live2d.cubism.doc.model.exporter.w`（原名 `CMocExporter`）的设置/转换方法 → `exporter.b$a`（`CEmbeddedModelExporter.Companion`）的 SDK 文件打包。混淆后的 `a` 同时是方法、字段和内部类名，封装通过明确参数类型的反射调用，不能按名字直接猜调用方式。

初次直接导出的 XML 快照空引用来自缺少序列化过滤器初始化。对照原生 `saveModel` 入口发现并补齐 `initFilter()` 后，**原本的完整导出入口已正常工作**，无需分步重演转换，也无需跳过内部快照或预处理。早期私有 fresh-source 分步方案仅为定位试验，当前工具已移除它。原生图集检查、模型验证、内部快照和扩展插值处理均保留。

两份独立核验件已通过：v8 平牙工程及新增父级/分组/Warp 的 `probe_authoring_03`。各自产生的 MOC3、纹理 PNG、model3、cdi3 共八个文件，均与实际 Editor 导出的对应文件**逐字节一致**。因此对应既有 Core 几何和 UI 证据适用于这些导出字节，无需重复制造一套数值证据。记录为 `.local/cubism_api/checks/native_export_result.json`。

当前固定 SDK 5.3、原尺寸纹理、扩展边缘颜色、排除隐藏部件和隐藏网格；参数需明确 pixels-per-unit，原点默认为画布中心，也可给出像素坐标。还未据此证明所有 Editor 特性兼容：复杂物理、MotionSync、别名、离屏组等须单独核验。默认回执为 `generated_needs_runtime_and_visual_qa`，生成成功不能替代模型视觉检查。

## 已验证的物理导入与保存

`tools/cubism_physics_import.py` 使用原生 `CPhysicsJsonLoader` 将 physics3 Version 3 导入，再由原生 `CModelSource.saveModel` 保存新工程。它先校验真实参数 ID、粒子索引、元数据数量、归一化范围和数值；原生导入出现错误、缺参数或版本警告即失败，不自动接受不兼容版本。

原生导入会替换整个物理设置集合，并非增量合并。源文件已有物理时必须明确给 `--replace-existing`；这只是调用语义，不修改旧文件。输入 CMO3 和 JSON 保持只读，先保存到私有临时路径、重新检查图引用，再独占写入新输出。命令与参数见 `docs/Cubism_API.md`。

嘴部诊断 `probe_physics_01.cmo3` 已实际在 Editor 的“建模 → 物理模拟设置”打开：输入 Angle X/位置 X/100%，输出 `ParamApiProbeWarp`、粒子 1、倍率 0.03；改变 Angle X 后摆锤图发生位移，窗口记录最大输出 2.325%。这是小幅接口试验，不能当角色嘴部生产物理或美术验收。

最终封装输出 `probe_physics_02.cmo3` 通过原生重新读取、保存和 SDK 再导出；physics3 的所有设置值完全保留。原生导出重建了设置 Id（例如 PhysicsSetting1），所以按参数引用与设置名称核对，不把不稳定设置 Id 当跨版本标识。29 张内嵌 PNG 像素全部不变，MOC3 与纹理亦逐字节不变；新增效果只来自独立的 physics3。未知参数、非法粒子索引及数量错误三个反例均被拒绝。记录：`.local/cubism_api/checks/physics_import_result.json`。

## 本轮发现与修复

- 旧的“嘴部独立”CMO3 仍嵌有脸和原生闭嘴源图；已从新版文档和资源中去除。只隐藏图层不能证明资源独立。
- 最初复用鲨鱼齿轮廓网格会裁掉其他牙型的完整牙弓，已改为覆盖完整牙弓的 65 顶点网格。
- 旧导入链中四个内嵌源图的透明边缘发生 alpha 差异，最大为 64；v5 已修复内嵌图像。本轮对保留的源 PSD 又复现重复 alpha 蒙版问题：去掉重复蒙版后五层原生重导入差异均为 0。确认的是当前 PSD 生成与检查步骤存在缺陷，不能把它归咎于 Qwen、SeeThrough 或 Cubism 随意改图；未逐步重放的全部历史过程不作额外断言。
- CAFF 的随机键是带符号 32 位整数。Java 将负键转 long 后再 OR 会符号扩展；初版按无符号重复键会在 Editor 保存后的部分文档上解码失败，已修正。正负键的新文档均已真实打开并导出。

## 来源与接口边界

已安装程序归档 SHA256：`c9bb3e9960bf49908a531b7010421c393a8dd5f9376745eb6fdb273f41a1cf5d`。REA 归档核验 Evidence：`ev_429baa6f3a16a22b4698edb487c29bbe237c6722f2a35f80dbf7e1f132a99efb`。Java 语义来自本机 CFR 对 ArchiveReader/ArchiveWriter/RandomAccess/CompressOption 等类的补充分析，不能冒称静态方法名已经证明运行可用。

官方稳定版外部 API 主要提供信息读取和参数控制，不能据此声称 5.3.04 支持完整模型编辑。官方 5.4 alpha2 的编辑 API 属于另一版本；该测试版使用期限已于 2026-10-18 结束，不改变日期、不修改程序来绕过期限。

参考：[官方发音口型教程](https://docs.live2d.com/cubism-editor-tutorials/mouth-aiueo/)、[官方 XY 教程](https://docs.live2d.com/zh-CHS/cubism-editor-tutorials/xy/)、[剪贴蒙版](https://docs.live2d.com/en/cubism-editor-manual/clipping-mask/)、[外部 API](https://docs.live2d.com/en/cubism-editor-manual/external-application-integration-api/)、[5.4 alpha2 手册](https://cubism.live2d.com/editor-alpha/doc/manual/alpha2/ja/index.html)、[alpha 发布页](https://www.live2d.com/en/information/cubism-5_4-alpha/)。
