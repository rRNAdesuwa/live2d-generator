# 单图到 Live2D 生成器

> **文档分工（人机隔离）**
> - **本文件 `README.md` 及 `deploy/`、`docs/` 仅供人类用户阅读**，用于了解环境安装、本机/Hugging Face 部署和上手步骤。
> - **AI Agent（如 DSH / Codex / Antigravity）不读 `README.md`**，只按当前任务最小化读取冻结规范：[AGENTS.md](AGENTS.md)（总入口）、[TOOL.md](TOOL.md)（工具接口）、[LAYER.md](LAYER.md)（生图/拆层/PSD）、[RIGGING.md](RIGGING.md)（Cubism 绑定与实播）。

Windows x64 源码工程，面向 **「LLM 语义感知表情与动作驱动」** 的轻量 Live2D 生产与预览工具链（不卷 VTB 面捕路线）。

- **面向小白默认零配置**：输入 1 张角色参考图 → 默认正面化生成 → **SeeThrough** 原生拆层 → **Live2D Cubism 5.3.04** 原生绑定与导出 → 自动附带预置巡检动作 `.preview.motion3.json`、LLM 语义预设 `.preview_presets.json` 与内置轻量 Web 预览。
- **面向自定义用户完全开放**：移除默认 Qwen 与强制图生图限制，支持在本地或 Hugging Face 部署调用任意生图模型（`hf-gradio`、`hf-inference`、`local-diffusers`、`comfyui`、`openai-compat`、`custom-cmd`），支持**图生图（`img2img`）**、**免参考图自行设计（`text2img`）**或**直导正面立绘（`direct`）**；自定义模式自动在生图后**拦截待用户确认**，满意放行拆层、不满意继续修图。
- **已取消 DeepSeek Harness（DSH）依赖**：改为内置轻量 Web Studio（[tools/web_preview.py](tools/web_preview.py)）与后台自带 Agent（[tools/studio_agent.py](tools/studio_agent.py)），放行拆分后自动接管质检、头皮/缺件返工判定与绑定衔接，无需向外部 Agent 注入大段规范文档、彻底杜绝系统提示词污染。

生图与 SeeThrough 拆层均支持**纯本地部署**或**部署到 Hugging Face 云端 GPU**，两段可以分别独立选择本机或云端。

**核心取材与绑定特性：**
- **支持戴帽子角色**：SeeThrough 默认整图拆层的 `src_head.png` 只按头部外扩 20%，大帽檐/尖顶帽会被裁掉导致 `headwear` 为空；现在正面立绘完整保留原帽，遇到默认拆层裁帽时直接用 [tools/refine_head_hat.py](tools/refine_head_hat.py)（支持本机 GPU 与 HF ZeroGPU `/refine_head`）按自定义头框 `crop_xyxy` + `headwear_prompt` 补跑 Group 1，宽檐/深帽再按原生深度拆为 `hat_front`（压前发前）与 `hat_lining`（压后发后）。
- **自定义模式生图拦截与次数可配**：不再硬编码 2 次生图封顶（如需限制可显式设置 `--max-attempts N` 或 `LIVE2D_MAX_GEN_ATTEMPTS`）；自定义模式生图后强制等待用户确认放行（`approve-image`）或继续修图（`revise-image`）。
- **自动头皮修剪、倾角无残线眨眼与遮罩式 3D 口腔**：拆层后自动用 [tools/fix_face_scalp.py](tools/fix_face_scalp.py) 修剪 `face.png` 越界头皮；眨眼按实测面部倾角对齐并四带压缩消除上下残线（[tools/bind_eyelids_gpt.py](tools/bind_eyelids_gpt.py)）；嘴部由 [tools/bind_mouth_v2.py](tools/bind_mouth_v2.py) 实现**纯头部旋转静态口腔内件 + 上下同色皮肤唇遮罩开合 + 3D 鼻突/下巴内收错切 + 分辨率自适应柔化**；后发与肩下发束统一至连续变形器消除肩线割裂。

---

## 一、基础客户端环境（本机与云端方案均需执行）

偷懒可以直接让agent先帮忙搞一个，正式运行要换会话。

先准备 Git、NVIDIA 驱动（本机推理需要）和 Windows 64 位 [Python 3.12](https://www.python.org/downloads/release/python-31210/)。在项目根目录打开 PowerShell：

```powershell
# 1. 校验四份冻结规范（应返回 "status": "frozen"）
py -3.12 -B tools/frozen_docs.py

# 2. 创建项目主环境（本机拆层、内置 Web Studio 与云端客户端共用此 venv）
py -3.12 -m venv .local/see-through-env
$taskPython = '.\.local\see-through-env\Scripts\python.exe'
& $taskPython -m pip install -r config/requirements-client.txt

# 3. 复制环境配置模板并填写你自己的 API Key（已取消 DSH 支持，改为网页内置后台 Agent）
Copy-Item .env.example .env
# 编辑 .env，填入 LIVE2D_AGENT_API_BASE / LIVE2D_AGENT_MODEL / LIVE2D_AGENT_API_KEY
# （如使用私有 Hugging Face Space / Inference，同时填入 HF_TOKEN；.env 已被 .gitignore 排除不会提交）
```

> **快速启动内置 Web Studio（生图制作 + 后台自动 Agent + Live2D 语义预览）**：
> ```powershell
> .\.local\see-through-env\Scripts\python.exe -B tools/web_preview.py --open
> ```
> 打开浏览器访问 `http://127.0.0.1:8765`，也可直接在左侧「0. 环境与内置 Agent API Key 配置（.env）」面板填写并保存到本地 `.env`。自定义生图模型模板见 [config/gen_providers.example.json](config/gen_providers.example.json)。

通用嘴组（手绘笔触新版 `mouths/art_v2`、兼容旧版 `mouths/art_v1`、`mouths/rig_v10`）与表情贴图（`expressions/`）已直接随本仓库发布（索引见 [assets/library/INDEX.json](assets/library/INDEX.json)），clone 后即可直接使用，无需额外下载素材包。嘴部默认采用 Live2D 官方教程的**同色皮肤上下嘴唇闭合 + 手绘口腔蒙版**方案（[tools/bind_mouth_v2.py](tools/bind_mouth_v2.py)），从角色自身拆出的 `face.png` + `mouth.png` 抽离带皮肤羽化外缘的上下唇，无 0.05 突变与肤色接缝。

---

## 二、软件与模型版本锁总览

只安装你所选路线需要的组件。容量按十进制计，仅含指定模型文件。

| 用途 | 软件或模型 | 固定版本与本地目标位置 | 官方来源 |
|---|---|---|---|
| 本机生图引擎 | ComfyUI | `0.42.0`（commit `8f04fd6ecf4a548937971e840af2a985529fab76`），放入 `vendor/ComfyUI_qwen21_restored/` | [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) |
| 本机生图权重 | Qwen Image 2.1（约 14.24 GB） | commit `aacf31a6d48e707f352ecba714cee0680da3479b`；放 `models/diffusion_models/qwen_image_2.1_int8_convrot.safetensors`、`models/text_encoders/qwen3vl_8b_w4a8.safetensors`、`models/vae/qwen_image_2.1_vae_bf16.safetensors` | [Comfy 量化权重](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) · [许可](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) |
| 本机拆层源码 | See-through 原生代码 | commit `df019de5129d6c4b406587a14c3501669441a783`，放入 `vendor/see-through/` | [See-through](https://github.com/shitagaki-lab/see-through) |
| 透明语义图层 | SeeThrough LayerDiff 3D v0.0.2（约 10.16 GB） | commit `4477e6ce529bc6a141732e1a55a4932176db3b89`，放入 `models/see-through/layerdiff/` | [LayerDiff](https://huggingface.co/layerdifforg/seethroughv0.0.2_layerdiff3d) |
| 深度与遮挡 | SeeThrough Marigold v0.0.1（约 3.28 GB） | commit `4f4ffc46050b6feb764b628859968a26e76e6b6a`，放入 `models/see-through/depth/` | [Marigold](https://huggingface.co/layerdifforg/seethroughv0.0.1_marigold) |
| 原生局部细分 | LaMa（约 205 MB） | commit `ff1a30bac3d13d942ebac7532ccecfba784207a3`，文件 `lama_large_512px.ckpt` 放入 `.local/cache/see-through-torch/hub/checkpoints/` | [LaMa](https://huggingface.co/dreMaz/AnimeMangaInpainting) |
| 编辑与绑定 | Live2D Cubism Editor **5.3.04 for Windows**（附 JRE 17）+ JPype1 **1.7.1** | `C:\Program Files\Live2D Cubism 5.3\app` 或 `.local/cache/cubism-5.3.04/app` | [Cubism Editor](https://www.live2d.com/en/cubism/download/editor/) · [JPype1](https://pypi.org/project/jpype1/1.7.1/) |
| 实播验收 | Cubism 5 SDK for Web R5 Core + 官方 Web Framework + Chrome | Framework 固定 `d4da0aa07e47d2c1e4f5fa7ea6047861ea5e5d0b`；Node.js 24 + TypeScript 5.9.3 | [Web SDK](https://www.live2d.com/en/sdk/download/web/) · [Framework](https://github.com/Live2D/CubismWebFramework) |

---

## 三、路线 A：纯本机部署 Qwen 和 SeeThrough（无需 Hugging Face）

适合本机有 NVIDIA 独立显卡（建议 16 GB+ 显存；Qwen 与 SeeThrough 串行执行、不会同时占卡）、不想或无法使用 Hugging Face 云端 GPU 的用户。

### 3.1 本机部署 Qwen Image 2.1（ComfyUI）

```powershell
$taskPython = '.\.local\see-through-env\Scripts\python.exe'
New-Item -ItemType Directory -Force vendor | Out-Null

# 1. 拉取固定版本的 ComfyUI
git clone --filter=blob:none --no-checkout https://github.com/Comfy-Org/ComfyUI.git vendor/ComfyUI_qwen21_restored
git -C vendor/ComfyUI_qwen21_restored checkout --detach 8f04fd6ecf4a548937971e840af2a985529fab76

# 2. 创建 Qwen 独立环境并安装 PyTorch CUDA 与依赖
py -3.12 -m venv .local/comfy-qwen21-env
$qwenPython = '.\.local\comfy-qwen21-env\Scripts\python.exe'
& $qwenPython -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
& $qwenPython -m pip install -r vendor/ComfyUI_qwen21_restored/requirements.txt transformers==5.20.1

# 3. 下载并逐文件校验 Qwen 权重（可不加 --download 仅核对已有权重）
& $taskPython -B tools/prepare_release_models.py qwen --download

# 4. 启动本机 ComfyUI 服务（默认监听 http://127.0.0.1:47844）
& .\scripts\start-local-services.ps1 -Service Comfy `
    -ComfyPython (Resolve-Path $qwenPython).Path `
    -ComfySource (Resolve-Path vendor/ComfyUI_qwen21_restored).Path
```

如需仅检查本机 ComfyUI 服务是否就绪，可加 `-CheckOnly`。权重锁位于 [config/model-locks/qwen21.json](config/model-locks/qwen21.json)。

### 3.2 本机部署 SeeThrough（含 LayerDiff / Marigold / LaMa）

```powershell
$taskPython = '.\.local\see-through-env\Scripts\python.exe'
New-Item -ItemType Directory -Force vendor | Out-Null

# 1. 拉取固定版本的 SeeThrough 推理源码
git clone --filter=blob:none --no-checkout https://github.com/shitagaki-lab/see-through.git vendor/see-through
git -C vendor/see-through checkout --detach df019de5129d6c4b406587a14c3501669441a783

# 2. 在主环境安装 PyTorch CUDA 与 SeeThrough 依赖
& $taskPython -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
& $taskPython -m pip install -r deploy/huggingface/seethrough/requirements.txt

# 3. 下载并逐文件校验 LayerDiff、Marigold 和 LaMa 权重
& $taskPython -B tools/prepare_release_models.py seethrough --download
```

全部权重校验通过后会自动生成 `.local/see-through-download-status.json`（权重锁见 [config/model-locks/seethrough.json](config/model-locks/seethrough.json)）。下载模型若需走镜像或代理，可在运行前设置 `$env:HF_ENDPOINT` 或 `$env:HTTPS_PROXY`。

### 3.3 确认本机后端已就绪

**不要设置任何 `LIVE2D_*SPACE` / `LIVE2D_HF_BACKEND` 环境变量**，直接跑预检：

```powershell
& $taskPython -B tools/psd_workflow.py preflight
```

返回 `"backends": {"qwen": "local", "seethrough": "local"}` 即代表完全走本机。

---

## 四、路线 B：部署到 Hugging Face 云端 GPU（本机仅需 CPU）

如果本机没有大显存显卡，可以把 Qwen 与 SeeThrough 部署到自己的私有 Hugging Face Space。提供两种云端模板：

| 方案 | 计费方式 | 部署目录 | 本地直连客户端 | 详细说明 |
|---|---|---|---|---|
| **B1. ZeroGPU Gradio Space（推荐）** | HF PRO 共享 ZeroGPU（每日基础额度 + 按秒超额） | `deploy/huggingface/qwen-zerogpu/`<br>`deploy/huggingface/seethrough-zerogpu/` | `tools/hf_zerogpu.py` / `tools/hf_gradio_stage.py` | [deploy/huggingface/ZEROGPU.md](deploy/huggingface/ZEROGPU.md) |
| **B2. Docker GPU Space** | 独立单卡按开机分钟计费（如 L4 / L40S） | `deploy/huggingface/qwen/`<br>`deploy/huggingface/seethrough/` | `tools/hf_spaces.py` | [deploy/huggingface/README.md](deploy/huggingface/README.md) |

### 4.1 B1 方案：部署两个私有 ZeroGPU Space（推荐）

先登录 Hugging Face（需要有权创建和写入 Space 的 Token；若需代理请先设 `$env:HTTPS_PROXY`）：

```powershell
$env:Path = (Resolve-Path .local\see-through-env\Scripts).Path + ';' + $env:Path
hf auth login
hf auth whoami

$account = '你的HF用户名'

# 1. 创建两个私有 ZeroGPU Gradio Space
hf repos create "$account/live2d-qwen-zerogpu" --repo-type space --sdk gradio --flavor zero-a10g --private
hf repos create "$account/live2d-seethrough-zerogpu" --repo-type space --sdk gradio --flavor zero-a10g --private

# 2. 上传部署源码（每个目录包含 README.md、demo.py、requirements.txt）
hf upload "$account/live2d-qwen-zerogpu" .\deploy\huggingface\qwen-zerogpu . --repo-type space --include README.md --include demo.py --include requirements.txt
hf upload "$account/live2d-seethrough-zerogpu" .\deploy\huggingface\seethrough-zerogpu . --repo-type space --include README.md --include demo.py --include requirements.txt
```

等待两个 Space 在 HF 网页端构建变为 **Running** 后，记下各自的直接应用域名：
- `https://<你的用户名>-live2d-qwen-zerogpu.hf.space`
- `https://<你的用户名>-live2d-seethrough-zerogpu.hf.space`

（注意：HF 子域名会将用户名中的下划线 `_` 转为 `-` 并全部小写，请以 Space 页面 **Embed this Space** 显示的实际 `https://*.hf.space` 为准。）

### 4.2 B2 方案：部署两个私有 Docker GPU Space（可选）

```powershell
$account = '你的HF用户名'
hf repos create "$account/live2d-qwen" --repo-type space --space-sdk docker --private
hf repos create "$account/live2d-seethrough" --repo-type space --space-sdk docker --private
hf upload "$account/live2d-qwen" .\deploy\huggingface\qwen . --repo-type space
hf upload "$account/live2d-seethrough" .\deploy\huggingface\seethrough . --repo-type space

# 在 HF Settings 或用 CLI 选卡（建议 Qwen 用 L4 24GB，SeeThrough 用 L40S 48GB）并设空闲休眠
hf spaces settings "$account/live2d-qwen" --hardware l4x1 --sleep-time 900
hf spaces settings "$account/live2d-seethrough" --hardware l40sx1 --sleep-time 900
```

### 4.3 部署到 HF 后，本地哪些配置/文件需要改？

#### 方式 1：只改环境变量（推荐，不改动任何源码文件）

- **如果你部署的是 ZeroGPU（B1）**，在运行项目脚本或启动 Agent 的 PowerShell 窗口中设置：
  ```powershell
  $taskPython = '.\.local\see-through-env\Scripts\python.exe'
  $env:LIVE2D_HF_BACKEND = 'zerogpu'
  $env:LIVE2D_HF_QWEN_SPACE = 'https://<你的用户名>-live2d-qwen-zerogpu.hf.space'
  $env:LIVE2D_HF_SEETHROUGH_SPACE = 'https://<你的用户名>-live2d-seethrough-zerogpu.hf.space'

  # 验证两个 Space 在线且模型哈希匹配（不消耗 GPU 配额）
  & $taskPython -B tools/hf_zerogpu.py info both
  ```
  设好后，`01_generate_base.py` 与 `03_split.py` 会自动路由到你自己的 ZeroGPU Space；也可以直接运行 `tools/hf_gradio_stage.py base|split --project <项目目录>`。

- **如果你部署的是 Docker Space（B2）**，设置（注意**不要**设置 `LIVE2D_HF_BACKEND=zerogpu`）：
  ```powershell
  $taskPython = '.\.local\see-through-env\Scripts\python.exe'
  $env:LIVE2D_QWEN_SPACE = 'https://<你的Qwen子域名>.hf.space'
  $env:LIVE2D_SEETHROUGH_SPACE = 'https://<你的SeeThrough子域名>.hf.space'

  # 验证连通性与远端 CUDA 设备
  & $taskPython -B tools/psd_workflow.py preflight
  & $taskPython -B tools/hf_spaces.py both
  ```
  只设置其中一个变量时，另一个阶段自动留在本机运行；想切回纯本机时用 `Remove-Item Env:LIVE2D_*` 清除即可。

#### 方式 2：想把你自己的 ZeroGPU Space 写成项目永久默认地址（改这 2 个文件）

项目仓库里默认写的是原作者私有 Space 占位地址；如果不想每次开终端都设环境变量，直接把下面 **2 个文件**中的 URL 替换成你自己的 `https://*.hf.space` 即可：

1. **`tools/hf_zerogpu.py`**（约第 22–25 行）：修改 `SPACES` 字典中的 `"qwen"` 和 `"seethrough"` 地址。
2. **`tools/hf_gradio_stage.py`**（约第 20–23 行）：修改 `GRADIO_SPACES` 字典中的 `'qwen'` 和 `'seethrough'` 地址。

> **注意**：`tools/psd_workflow.py` 在创建新项目时会记录关键工具的哈希，改完上述两个文件后再新建项目即可；不要改四个冻结文档（`AGENTS.md` / `TOOL.md` / `LAYER.md` / `RIGGING.md`），以免触发冻结校验报错。私有 Space 鉴权统一读取 `hf auth login` 本机凭据或 `$env:HF_TOKEN`。

---

## 五、Live2D Cubism 绑定与官方 SDK 播放环境

安装官方 **Live2D Cubism Editor 5.3 for Windows** 并完成授权（默认路径 `C:\Program Files\Live2D Cubism 5.3\app`，也支持放入 `.local/cache/cubism-5.3.04/app`）。适配器会校验 `lib/Live2D_Cubism.jar` 的 SHA-256 为 `c9bb3e9960bf49908a531b7010421c393a8dd5f9376745eb6fdb273f41a1cf5d`。

由于免费pro试用仅42天，建议毕其功于一役，虽然想不到一般人做一大堆live2D是用来干啥。

```powershell
$taskPython = '.\.local\see-through-env\Scripts\python.exe'
# 1. 安装绑定桥隔离依赖 JPype1
& $taskPython -m pip install --target .local/cubism_api/python JPype1==1.7.1

# 2. 配置官方 Cubism 5 SDK for Web R5 Core 与 Web Framework（需安装 Chrome 与 Node.js 24）
$sdkCore = 'C:\你的下载目录\CubismSdkForWeb\Core\live2dcubismcore.min.js'
$coreDir = '.local/reference_study/official_mouths/web_sdk'
New-Item -ItemType Directory -Force $coreDir, 'vendor' | Out-Null
Copy-Item -LiteralPath $sdkCore -Destination $coreDir

git clone --filter=blob:none --no-checkout https://github.com/Live2D/CubismWebFramework.git vendor/CubismWebFramework_physics_checks
git -C vendor/CubismWebFramework_physics_checks checkout --detach d4da0aa07e47d2c1e4f5fa7ea6047861ea5e5d0b
npm.cmd install --prefix .local/sdk-build --no-save typescript@5.9.3
& .\.local\sdk-build\node_modules\.bin\tsc.cmd -p vendor/CubismWebFramework_physics_checks/tsconfig.json --module commonjs --target ES2020 --noCheck --declaration false --declarationMap false --sourceMap false --rootDir vendor/CubismWebFramework_physics_checks/src --outDir .local/cubism_api/framework_cjs
```

原生导出后可用 `tools/cubism_sdk_probe.py --model <本次.model3.json> --spec <本次探针配置.json> --output <新目录>` 在真实 Chrome WebGL 中生成实播回执。

---

## 六、使用方式（Web Studio 一键制作 / CLI 批处理 / LLM 语义驱动）

### 6.1 推荐：使用内置轻量 Web Studio（已脱离 DSH）

1. 按第一节复制 `.env.example` 为 `.env` 并填入自己的 `LIVE2D_AGENT_API_KEY`（及可选 `HF_TOKEN`）；
2. 启动服务：
   ```powershell
   .\.local\see-through-env\Scripts\python.exe -B tools/web_preview.py --open
   ```
3. 在 **`🎨 角色生图与自动制作`** 页面：
   - **小白默认**：拖入 1 张参考图 → 点击「创建项目并开始生图」→ 自动正面化并直通拆层与绑定；
   - **自定义模式**：选择 `img2img` / `text2img`（自行设计）/ `direct`（直导正面立绘）并任选本机或 HF 模型 → 出图后页面自动拦截对照 → 不满意填写意见点「继续修图」，满意点击「✅ 满意，放行并自动完成拆层与绑定」交由内置后台 Agent 自动推进；
4. 在 **`✨ Live2D 预览与语义控制`** 页面体验实时 WebGL2 渲染、预置巡检动作 `.preview.motion3.json`、12 组情绪/微动作预设，或从外部 LLM 后端实时推送：
   ```bash
   curl -X POST http://127.0.0.1:8765/api/intent \
     -H "Content-Type: application/json" \
     -d '{"emotion":"shy","intensity":0.9,"action":"curious_tilt","speaking":true,"text":"你好呀~"}'
   ```

### 6.2 命令行模式（小白默认 & 自定义模型）

```powershell
$taskPython = '.\.local\see-through-env\Scripts\python.exe'
& $taskPython -B tools/psd_workflow.py preflight

# 小白默认：单图输入 -> 默认正面化 -> 直通拆层
& $taskPython -B tools/psd_workflow.py new --input .\input\character.png --project my_avatar
& $taskPython -B tools/psd_workflow.py generate --run .\workspace\my_avatar --stage base

# 自定义自行设计（免参考图，任意本机/HF 模型，生图后自动拦截等待用户确认）
& $taskPython -B tools/psd_workflow.py new --gen-mode text2img `
    --provider hf-flux-dev --provider-config config/gen_providers.example.json `
    --design-prompt "银发蓝瞳双马尾水手服少女，正面全身站立" --canvas 960x1664 --project my_custom
& $taskPython -B tools/psd_workflow.py generate --run .\workspace\my_custom --stage base
# 满意放行：
& $taskPython -B tools/psd_workflow.py approve-image --run .\workspace\my_custom --notes "用户确认通过"
# 或继续修图：
& $taskPython -B tools/psd_workflow.py revise-image --run .\workspace\my_custom --notes "改成双马尾" --prefix "超长双马尾，"
```

---

## 七、测试记录（Test Records）

| 日期 | 测试项 / 版本 | 覆盖内容 | 实测结论 |
|---|---|---|---|
| 2026-11-29 | **戴帽全流程 & 绑定精修 (`strawhat_blue_01` v1–v5)** | 宽檐草帽自定义头框补拆（`refine_head_hat.py`）+ 前后帽分层（`hat_lining < hair_back < hair_front < hat_front`）；`face.png` 越界头皮修剪（`fix_face_scalp.py`，露头皮 `3738px -> 0px`）；实测面部倾角对齐（`-4.222°`）四带压缩无残线眨眼；瘦牙版手绘口腔 + 3D 鼻突/下巴内收错切 + 预乘 Alpha 分辨率自适应柔化 | 官方 Cubism Web SDK 实播全部通过（`nonfinite=0, flipped=0`），用户验收通过；空会话绑定独立验收 27/28 公开参数有效响应、5 组 `.exp3.json` 表情与 4s 循环待机正常 |
| 2026-11-29 | **口腔静态遮罩重做 & 肩部断发修复 (`strawhat_blue_01` v6–v9)** | 将 `MouthV2_inner / teeth_upper / tongue` 完全解绑 `ParamMouthOpenY/Form`（0 开合键位，纯随头部 `Warp34` 旋转），放大静态腔体并上移覆盖（消除 `open_pout` 上缘露皮）；给上下皮肤唇改用角部加密非均匀拓扑网格（`630–675` 顶点，`|nx|∈[0.78,1.04]` 集中 9 列）+ 去嘴角暗须 + 超椭圆圆润曲线并抬高上唇拱位；将 `Native_hair_locks` 统一重挂入 `NativeBackHairTurn` 并还原未切割完整 `back hair.png` 消除 `y=280` 1px 横缝 | 官方 SDK 1024×1024 原生超清实拍：`v8 → v9` 嘴角圆润度 `H@92%` 提升 2 倍（`half_0: 0.235→0.551`、`open_0: 0.248→0.504`、`open_smile: 0.273→0.488`、`open_pout: 0.270→0.537`），`H@95%` 从 `0.16–0.20` 提升至 `0.32–0.42`，`open_smile` 上唇相对嘴角抬升 `+4.94px → +5.83px`，全 6 嘴型与肩部大幅摆发（`Z=±25°, HairBack=±0.9`）全部 `nonfinite=0, flipped=0, errors=[]` |
| 2026-11-29 | **可自定义生图后端 & 自定义模式用户拦截门禁** | 端到端自动化验证 4 种模式：`default`（小白单图直通 `require_user_approval=False`）、`text2img`（免参考图自行设计）、`direct`（直导正面立绘）、`custom-cmd`（自定义脚本 `img2img`）；验证自定义模式 `a01` 即使写入 Agent `accept` 仍被硬拦截 → `revise-image` 保留 `a01` 生成 `a02`（仍拦截）→ `approve-image` 核验 `a02` SHA 后解锁拆层 | 全部断言通过（5/5 拦截与修图循环检查点通过），`tools/frozen_docs.py` 校验 `frozen` |
| 2026-11-29 | **内置轻量 Web Studio + 预置 JSON + 脱离 DSH 后台 Agent** | 导出自动生成 `.preview.motion3.json`（14s 巡检）与 `.preview_presets.json`（12 组 LLM 语义情绪/微动作）；无头与交互式 Chrome 实测双页工作台（`🎨 角色生图与自动制作` + `✨ Live2D 预览与语义控制`）、`.env` 密钥配置读写、`POST /api/intent` SSE 实时情绪推流与 `v9` 实机渲染 | 0 控制台报错、0 网络报错、SSE 推流与预置 Motion3 播放正常，彻底脱离 DSH |
| 2026-11-30 | **脱离 DSH 纯网页端多模态 `deepseek-flash` 全自动本地闭环 (`earmuff_winter_local_01–04`)** | 单图输入强俯拍+歪头冬季毛绒耳罩角色（无帽），全程由网页内置 `deepseek-flash` 视觉自主完成：① 看参考图编写无帽子暗示+强制 0° 扶正头部+自然微拢五指的 `960×1664` 提示词；② 本机 RTX 5060 Ti 16GB ComfyUI Qwen 生图 + 拆层前 DS 3 格高清特写复核（带青色 0° 水平网格的面部放大图 + 左右手 4× 放大特写，自动拦截歪头与 4 指/爪手并返工至 `a02` 通过）；③ 自动调用 ComfyUI `/free` 释放显存 → 本机 SeeThrough 原生拆层 → DS 看拼图修剪越界头皮（`1503px→20px`）+ 大头框补拆耳罩并经前景连通域过滤剔除背景漂浮幻觉块（`8170px` 纯净耳罩）；④ 补齐 `handwear` 等全部 18 个 SeeThrough 语义层，按原生 Marigold 深度排前后层序并沿透明中缝自动拆出独立左右臂；⑤ Cubism 5.3.04 原生全流程绑定（含眼白倾角对齐的 `bind_mouth_v2`、身体三轴、独立左右臂摆动 `ParamArmL/R`、呼吸、视线、双眉、Z 轴全量程、前发紧密包围盒、无残线眨眼、v9 圆润嘴部与头发/衣摆 4 组原生 `.physics3.json`）；⑥ 官方 Cubism WebGL2 SDK 9 格实拍验收并自动载入网页预览 | **脱离 DSH 纯网页端全面追平并超越原 DSH 基准**：全程零 DSH、零 ZeroGPU、零手动介入；官方 SDK 实播 `nonfinite=0, flipped=0, load_errors=[]`，实测面部倾角 **`0.95°`**，**`25` 组响应参数**（超过原 DSH `strawhat_v9` 的 15 组，含独立左右臂摆动），4 组原生 `.physics3.json` 经官方 Framework 加载并验证实测摆动（`15.22px` 阻尼回稳），9 格实拍全身双臂五指/外套/裙/中筒袜/靴与 8 组头部表情姿态纯净无杂块全部通过 |

---

## 八、可选工具与许可说明

| 使用情形 | 下载与配置 |
|---|---|
| 配置网页内置后台 Agent 与云端 Token | 复制 `.env.example` 为 `.env` 并填写 `LIVE2D_AGENT_API_BASE`、`LIVE2D_AGENT_MODEL`、`LIVE2D_AGENT_API_KEY`（及可选 `HF_TOKEN`），也可在 Web Studio 左侧「0. 环境配置」面板中直接保存。**已取消对 DeepSeek Harness（DSH）的依赖。** |
| 单独启动 CPU 视觉辅助服务 | 下载 llama.cpp **b12015 Windows x64 CPU** 放入 `vendor/llama.cpp/b12015/`，运行 `tools/prepare_release_models.py vision --download`，再用 `scripts/start-local-services.ps1 -Service Vision` 启动（锁见 [config/model-locks/vision.json](config/model-locks/vision.json)）。 |
| 打包校验发布 ZIP | `py -3.12 -B tools/package_project_release.py --version YYYY.MM.DD` 或 `--verify <zip>`。 |

第三方软件、模型权重与原始角色的授权及署名见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。个人输入图、工程文件、`.env` 凭据与本机日志默认已被 `.gitignore` 排除，请自行妥善保管。
