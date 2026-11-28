# 单图到 Live2D 生成器

Windows x64 源码发布包。默认用 Qwen Image 2.1 生成一张同角色正面全身立绘，再用 SeeThrough 拆出原生 RGBA 图层和深度图，整理为分层 PSD。绑定阶段可生成可编辑的 Cubism 工程 `.cmo3`，导出运行模型 `.moc3`、`.model3.json` 和纹理。Qwen 和 SeeThrough 可分别选择本机或 Hugging Face GPU。

**角色取材边界：**
- **有帽子的角色不做帽子。** 若参考角色戴有帽子（草帽、贝雷帽、礼帽、尖帽、鸭舌帽、兜帽等），生成正面立绘时一律去掉帽子，按角色原有发色与发型完整画出自然发顶；发卡、小丝带、兽耳或角饰仍按原设计保留。避免 SeeThrough 对帽子遮挡或 `headwear` 丢层导致无效返工。
- **单正面项目不得调用 3 次及以上 Qwen。** 每个项目最多调用 2 次 Qwen（首图 `a01` + 至多 1 次定点返工 `a02`），脚本端同步硬拦截。
- 使用私有 ZeroGPU Gradio Space 时，设置 `$env:LIVE2D_HF_BACKEND = 'zerogpu'` 后可直接运行项目 `01_generate_base.py` / `03_split.py`，或直接运行 `tools/hf_gradio_stage.py base|split --project <项目目录>`。

## 解压与第一次运行

发布目录提供程序包 `*-windows-x64.zip`、配套素材包 `*-project-assets.zip` 和整包校验文件 `SHA256SUMS.txt`。程序包含源码、PSD 写入器、阶段入口、模型版本锁、两套云端部署模板和操作手册。需要通用嘴组、表情或角色专用模板时，把对应版本的素材包解压到与程序包相同的位置。两者合并成一个项目目录。素材包保留索引中的使用范围和来源，部分素材仅有项目内使用记录，公开转发前需取得相应授权。[素材索引](assets/library/INDEX.json)

以下命令在 PowerShell 运行，以 2026.11.21 版为例。先对照 `SHA256SUMS.txt` 核对下载文件。从发布目录解压后进入项目根目录。

```powershell
Get-FileHash -Algorithm SHA256 -Path .\live2d-generator-2026.11.21-*.zip
Expand-Archive -LiteralPath .\live2d-generator-2026.11.21-windows-x64.zip -DestinationPath .
Expand-Archive -LiteralPath .\live2d-generator-2026.11.21-project-assets.zip -DestinationPath .
Set-Location -LiteralPath .\live2d-generator-2026.11.21

py -3.12 -B tools/frozen_docs.py
py -3.12 -m venv .local/see-through-env
$taskPython = '.\.local\see-through-env\Scripts\python.exe'
& $taskPython -m pip install -r config/requirements-client.txt
```

冻结检查应返回 `"status": "frozen"`。Windows 64 位 Python 3.12 用于项目脚本，环境名 `see-through-env` 也是云端模式的本机客户端位置。需要检验 ZIP 内的每个文件时，可运行 `py -3.12 -B tools/package_project_release.py --verify '..\live2d-generator-2026.11.21-windows-x64.zip'`，素材包同理。[Python 3.12.10 官方安装程序](https://www.python.org/downloads/release/python-31210/)

## 需要另行下载的模型和软件

只安装实际执行阶段需要的组件。表中容量按十进制计算，仅含指定模型文件。Git 和 NVIDIA 驱动分别由官方提供。[Git for Windows](https://git-scm.com/downloads/win) · [NVIDIA 驱动](https://www.nvidia.com/en-us/drivers/) · [PyTorch 对应版本](https://pytorch.org/get-started/previous-versions/)

| 用途 | 软件或模型 | 版本、文件及目标位置 | 官方来源 |
|---|---|---|---|
| 本机生图 | ComfyUI | 0.42.0，提交 `8f04fd6ecf4a548937971e840af2a985529fab76`，放入 `vendor/ComfyUI_qwen21_restored/` | [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) |
| 本机生图权重 | Qwen Image 2.1，约 14.24 GB | 提交 `aacf31a6d48e707f352ecba714cee0680da3479b`。在 `models/` 下使用 `diffusion_models/qwen_image_2.1_int8_convrot.safetensors`、`text_encoders/qwen3vl_8b_w4a8.safetensors` 和 `vae/qwen_image_2.1_vae_bf16.safetensors` | [Comfy 量化权重](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) · [Qwen 研究许可](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) |
| 本机拆层 | See-through 原生推理代码 | 提交 `df019de5129d6c4b406587a14c3501669441a783`，放入 `vendor/see-through/` | [See-through 源码](https://github.com/shitagaki-lab/see-through) |
| 透明语义图层 | SeeThrough LayerDiff 3D v0.0.2，约 10.16 GB | 提交 `4477e6ce529bc6a141732e1a55a4932176db3b89`，完整仓库放入 `models/see-through/layerdiff/` | [LayerDiff 权重与许可](https://huggingface.co/layerdifforg/seethroughv0.0.2_layerdiff3d) |
| 深度与遮挡 | SeeThrough Marigold v0.0.1，约 3.28 GB | 提交 `4f4ffc46050b6feb764b628859968a26e76e6b6a`，完整仓库放入 `models/see-through/depth/` | [Marigold 权重与许可](https://huggingface.co/layerdifforg/seethroughv0.0.1_marigold) |
| 原生局部细分 | LaMa，约 205 MB | 提交 `ff1a30bac3d13d942ebac7532ccecfba784207a3`，文件 `lama_large_512px.ckpt` 放入 `.local/cache/see-through-torch/hub/checkpoints/` | [LaMa 权重](https://huggingface.co/dreMaz/AnimeMangaInpainting) |
| 编辑、绑定与导出 | Live2D Cubism Editor **5.3.04 for Windows**，附带 JRE 17；JPype1 **1.7.1** | 适配器校验 Editor JAR，安装目录和命令见下文 | [Cubism Editor 下载及旧版入口](https://www.live2d.com/en/cubism/download/editor/) · [JPype1](https://pypi.org/project/jpype1/1.7.1/) |
| 实际播放验收 | Cubism 5 SDK for Web R5 的 Core、官方 Web Framework、Google Chrome | Core 由 Live2D 官方 SDK 提供。Framework 固定 `d4da0aa07e47d2c1e4f5fa7ea6047861ea5e5d0b`。编译使用 Node.js 24 和 TypeScript 5.9.3 | [Web SDK](https://www.live2d.com/en/sdk/download/web/) · [Framework](https://github.com/Live2D/CubismWebFramework) · [Chrome](https://www.google.com/chrome/) · [Node.js](https://nodejs.org/en/download) · [TypeScript](https://www.npmjs.com/package/typescript/v/5.9.3) |

**使用云端 GPU。** 两个私有 ZeroGPU Space 分别提供 Qwen 生图和 SeeThrough 拆层。可以在网页上传图片，或在 PowerShell 运行本地客户端。[ZeroGPU 接口与调用示例](deploy/huggingface/ZEROGPU.md)

项目原有阶段脚本也支持独立的 Docker Space，分别提供 ComfyUI 和拆层任务 API。云端构建时下载权重，本机通过下列环境变量选择相应后端。额外调用的局部原生细分工具仍按本地配置运行。[Docker 部署、硬件选择与计费说明](deploy/huggingface/README.md)

```powershell
& .\.local\see-through-env\Scripts\hf.exe auth login
$env:LIVE2D_QWEN_SPACE = 'https://你的生图应用子域名.hf.space'
$env:LIVE2D_SEETHROUGH_SPACE = 'https://你的拆层应用子域名.hf.space'
& $taskPython -B tools/hf_spaces.py both
```

只设置一个地址时，把 `both` 换成 `qwen` 或 `seethrough`。下列本机安装命令适用于相应阶段留在本机的情况。

### 本机 Qwen

```powershell
New-Item -ItemType Directory -Force vendor | Out-Null
git clone --filter=blob:none --no-checkout https://github.com/Comfy-Org/ComfyUI.git vendor/ComfyUI_qwen21_restored
git -C vendor/ComfyUI_qwen21_restored checkout --detach 8f04fd6ecf4a548937971e840af2a985529fab76
py -3.12 -m venv .local/comfy-qwen21-env
$qwenPython = '.\.local\comfy-qwen21-env\Scripts\python.exe'
& $qwenPython -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
& $qwenPython -m pip install -r vendor/ComfyUI_qwen21_restored/requirements.txt transformers==5.20.1
& $taskPython -B tools/prepare_release_models.py qwen --download
& .\scripts\start-local-services.ps1 -Service Comfy -ComfyPython $qwenPython -ComfySource (Resolve-Path vendor/ComfyUI_qwen21_restored).Path
```

### 本机 SeeThrough

```powershell
New-Item -ItemType Directory -Force vendor | Out-Null
git clone --filter=blob:none --no-checkout https://github.com/shitagaki-lab/see-through.git vendor/see-through
git -C vendor/see-through checkout --detach df019de5129d6c4b406587a14c3501669441a783
& $taskPython -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
& $taskPython -m pip install -r deploy/huggingface/seethrough/requirements.txt
& $taskPython -B tools/prepare_release_models.py seethrough --download
```

下载器逐文件核对字节数与 SHA-256，复用已匹配的文件。省略 `--download` 即可检查手动下载或从已有安装复制的权重。SeeThrough 的全部权重验证通过后才会在本机写入 `.local/see-through-download-status.json`。[Qwen 文件锁](config/model-locks/qwen21.json) · [SeeThrough 与 LaMa 文件锁](config/model-locks/seethrough.json)

## 从一张新参考图开始

将自己的角色图保存为 `input/character.png`，在最终使用的项目位置建计划；新建的阶段脚本会记住该位置。先检查所选两个后端，再启动生图。

```powershell
& $taskPython -B tools/psd_workflow.py preflight
& $taskPython -B tools/psd_workflow.py new --input .\input\character.png --project my_avatar
& $taskPython -B .\workspace\my_avatar\raw\config\01_generate_base.py
```

在本次立绘的画面复核和回执通过后运行 `raw/splited/config/03_split.py`。核对脸底、发层、颈领和衣物层序，并完成语义映射后运行 `processed/config/04_export_psd.py`。正面 PSD 的导入入口为 `rigging/config/05_bind.py`，之后按绑定手册生成、导出和播放。冻结文档内提及的历史案例保存在开发工作区，发布包供接收方从新输入建立自己的项目。[项目入口](AGENTS.md) · [工具与回执](TOOL.md) · [生图至 PSD](LAYER.md) · [绑定与导出](RIGGING.md)

## 绑定与 SDK 环境

安装官方 Cubism Editor 5.3.04 并按厂商要求完成授权。本机桥读取 `C:\Program Files\Live2D Cubism 5.3\app`，也支持项目内 `.local/cache/cubism-5.3.04/app`。核对 `lib/Live2D_Cubism.jar` 的 SHA-256 为 `c9bb3e9960bf49908a531b7010421c393a8dd5f9376745eb6fdb273f41a1cf5d`。准备绑定桥的隔离依赖。

```powershell
& $taskPython -m pip install --target .local/cubism_api/python JPype1==1.7.1
```

播放验收使用官方 Core 和 Framework。解压从 Live2D 下载的 **Cubism 5 SDK for Web R5**，将下方 `$sdkCore` 指向其中的实际文件。安装 Windows 版 Chrome 到 `C:\Program Files\Google\Chrome\Application\chrome.exe`。在项目根目录运行以下命令准备 SDK。

```powershell
$sdkCore = 'C:\下载目录\CubismSdkForWeb\Core\live2dcubismcore.min.js'
$coreDir = '.local/reference_study/official_mouths/web_sdk'
New-Item -ItemType Directory -Force $coreDir, 'vendor' | Out-Null
Copy-Item -LiteralPath $sdkCore -Destination $coreDir
git clone --filter=blob:none --no-checkout https://github.com/Live2D/CubismWebFramework.git vendor/CubismWebFramework_physics_checks
git -C vendor/CubismWebFramework_physics_checks checkout --detach d4da0aa07e47d2c1e4f5fa7ea6047861ea5e5d0b
npm.cmd install --prefix .local/sdk-build --no-save typescript@5.9.3
& .\.local\sdk-build\node_modules\.bin\tsc.cmd -p vendor/CubismWebFramework_physics_checks/tsconfig.json --module commonjs --target ES2020 --noCheck --declaration false --declarationMap false --sourceMap false --rootDir vendor/CubismWebFramework_physics_checks/src --outDir .local/cubism_api/framework_cjs
```

原生导出后用 `tools/cubism_sdk_probe.py --model <本次.model3.json> --spec <本次探针配置.json> --output <新目录>` 生成实播回执。Web Framework 的 shader 从上述源码树读取。Core、Editor 和用户许可证均由使用者通过 Live2D 官方渠道取得。[官方 Core 获取方式](https://docs.live2d.com/en/cubism-sdk-manual/cubism-core/) · [SDK 条款](https://www.live2d.com/en/terms/)

### 可选工具

| 使用情形 | 下载与配置 |
|---|---|
| 在 DeepSeek Harness 内运行整轮制作测试 | 安装 Windows 版 DSH，使用自己账号登录。现有桌面适配参考 0.2.1-rc.3。按 TOOL 第 5.1 节发起可见的新会话。测试目录准备器要求 `.local/cache/cubism-5.3.04` 指向已获授权的完整 5.3.04 安装目录，素材包也需就位。使用 JavaScript 数学运算接口时，另运行 `& $taskPython -m pip install quickjs==1.19.4`。[DeepSeek Harness 发布页](https://github.com/deepseek-ai/deepseek-harness/releases) · [QuickJS Python 绑定](https://pypi.org/project/quickjs/1.19.4/) |
| 单独启动 CPU 视觉辅助服务 | 下载 llama.cpp **b12015 Windows x64 CPU** 压缩包，将 `llama-server.exe` 及其配套 DLL 放入 `vendor/llama.cpp/b12015/`。执行 `tools/prepare_release_models.py vision --download` 准备 Qwen3-VL-2B-Instruct 的 Q4_K_M 和 Q8 视觉投影，再用 `scripts/start-local-services.ps1 -Service Vision` 启动。[llama.cpp b12015](https://github.com/ggml-org/llama.cpp/releases/tag/b12015) · [Qwen 视觉权重](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF) · [文件锁](config/model-locks/vision.json) |
| 复用旧版动漫面部定位或 PSD2Live 工具 | 按需取 anime-face-detector 及 HRNetv2、YOLOv3 模型，或 PSD2Live 3.6.7。默认正面生成、原生拆层和 Cubism 导出可直接按上面的步骤运行。[检测器](https://github.com/hysts/anime-face-detector) · [HRNetv2](https://huggingface.co/hysts/anime-face-detector-hrnetv2) · [YOLOv3](https://huggingface.co/hysts/anime-face-detector-yolov3) · [PSD2Live](https://github.com/tsunehimatoi/psd2live) |

作者、软件与模型许可、原始角色的既有署名见第三方说明。自己的角色输入、旧工程、凭据和本机日志由使用者保管。[第三方来源与许可](THIRD_PARTY_NOTICES.md)
