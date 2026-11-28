# 口部改用本地素材库：实施设计与待决事项

> 历史接入设计，不是当前执行入口。文中的旧哈希不再描述当前锁状态，代理禁止据此同步或修改锁。当前自绘张嘴库为 `assets/mouth_library/open_mouths_v1/`，绑定入口见 `output/mouth_assets/CURRENT_MOUTH_RIG.json` 和 `rigging.md`；透明五层，无皮肤、无默认下牙，不提供通用闭嘴。当前只做嘴部，角色原生闭嘴与皮肤在最后整模阶段添加。

时间：2026-11-09。依据用户新一轮指令：**口部（嘴/舌/牙）改为从公开素材库取用并建立本地库，
每次按人设选一套；眼与瞳孔仍由 SeeThrough 从最大睁眼的取材图采样。**

## 1. 文档状态（2026-11-09 22:57 用户已更新）

用户已修改 `FROZEN_TECH_PATH.md`：

- 新增 §0「部分无法生成的部分已经或需要编辑为固有资产」：允许从资产库取用牙齿、口腔、上下唇线条等；
  资产缺失时必须上报，用户补齐后才能填入，否则留空。
- §2 改为「所有图层必须出自 SeeThrough 对差分图的拆分结果，**或者已经提前准备好的通用部件**」。

因此库口部在冻结文档层面已合法。仍然需要注意：
- `AGENTS.md`（本轮约定）尚未同步该例外，仍写“任何非 SeeThrough 生成部件进入 PSD 都非法”。
- `FROZEN_TECH_PATH.lock.json` 未同步：锁内仍是旧 SHA256 `fefd5609…`，实际文档已是 `86bc087d…`（4710 字节），
  导致 `tools/psd_workflow.py` 与 `run_seethrough.py` 的 `frozen()` 校验失败、拆分与导出全部中止。
  **锁文件只有用户能改**，代理不得自行修复。

## 2. 现有导出器的硬闸门

`tools/psd_workflow.py` 的 `export_psds()` 只接受：

- `source` 必须出现在本差分 `raw-parts.json`；
- `Path(source).stem` 必须在 `RAW_TAGS` 内；
- 该层还要有 `parts_review` 的 `pass` 记录。

库素材会被 `non-raw source` 直接拒绝。启用本库必须改这个门禁，建议改动：

1. `mapping.json` 每层新增 `source_kind: "seethrough_raw" | "library"`（缺省按旧行为）。
2. `library` 层追加 `set_id` / `license` / `license_url` / `evidence` / `file_sha256`。
3. 导出器对 `library` 层校验：文件在 `assets/mouth_library/sets/<set_id>/` 内、
   SHA 与 `manifest.json` 一致、许可字段齐全、且该 set 不在“禁止再分发”状态。
4. `output/psd/<run>/manifest.json` 逐层写出来源与许可，便于用户/第三方复核。

## 3. 画布与坐标

库素材若不是 1280×1280，必须先做**相似变换（等比缩放+平移）**外加记录，
不得非等比拉伸；也可以直接把库素材按统一画布对齐后另存为新文件并记 SHA。
无论哪种，都要在 `parts_review` 里记录变换类型、锚点与检查点，零变换记 `identity`。

## 4. 人设→口部套件的选择依据

`select_mouth.py` 只用可陈述的判据打分：肤色、画风、口宽像素、牙列风格（是否需要獠牙/尖牙）、
口腔深度。选择结果写入 `assets/mouth_library/selections/<run>.json`，含理由与全部 SHA，
不写“看起来像”这类不可复核的理由。

## 5. 本轮现状

- 本机 SeeThrough 语义表没有 `teeth_upper/teeth_lower/tongue/pupil` 独立标签；
  眼与瞳孔可从 `eyewhite/irides/eyelash/eyebrow` 拿到（已完成拆分）。
- 口部套件尚未入库：`assets/mouth_library/manifest.json` 的 `sets` 为空，
  候选来源与许可判定见 `candidates.json`。
- 因此本轮 PSD 若在用户拍板前导出，口部只能沿用 raw `mouth` 并标注为缺件，
  或暂不导出、等库与门禁就绪后统一重出。
