# 将 Qwen 和 SeeThrough 分别部署到 Hugging Face

已部署的两个私有 Gradio 演示使用共享 ZeroGPU。使用网页、PowerShell 客户端和命名接口的步骤见 [ZeroGPU 生图与拆层用法](ZEROGPU.md)。下文介绍接入项目原有阶段脚本的 Docker 方案。

建立两个私有 Docker Space。Qwen 负责用单张参考图生成正面立绘，使用项目现有的 Qwen Image 2.1 INT8 ComfyUI 工作流。SeeThrough 负责把已通过审图的立绘拆成原生 RGBA 和深度图。两条线路可以单独切换。权重由 Hugging Face 在构建容器时下载，PSD 封装、Cubism 绑定和验收仍在本地执行。

| Space 建议名称 | 上传目录 | 本地配置变量 | 运行结果 |
|---|---|---|---|
| `live2d-qwen` | `deploy/huggingface/qwen` | `LIVE2D_QWEN_SPACE` | `qwen.png`、Comfy 工作流、历史及任务 ID |
| `live2d-seethrough` | `deploy/huggingface/seethrough` | `LIVE2D_SEETHROUGH_SPACE` | `qwen/*.png`、`*_depth.png`、原生派生目录、日志与执行回执 |

## 1. 创建和上传

HF 目前要求个人账号开通 PRO 才能创建 Docker Space，组织账号需要 Team 或 Enterprise。套餐费用和 GPU 运行费用分别计算。[HF 创建条件](https://huggingface.co/docs/hub/spaces-overview) · [HF 硬件计费](https://huggingface.co/docs/hub/spaces-gpus)

在项目根目录打开 PowerShell。若本机访问 Hub 需要代理，请使用自己已经配置的地址。下列示例来自开发机，只对当前窗口和从中启动的程序生效。能直连的机器可以跳过。

```powershell
$env:HTTPS_PROXY = 'http://127.0.0.1:7890'
$env:HTTP_PROXY = $env:HTTPS_PROXY
$env:NO_PROXY = '127.0.0.1,localhost,::1'
```

登录自己的 Hugging Face 账号。部署时使用有权创建及写入这两个 Space 的 token，按登录提示输入。项目运行时可以使用有权读取这两个私有 Space 的 token，客户端读取当前的 HF 登录，也支持 `HF_TOKEN` 环境变量。[HF 访问令牌](https://huggingface.co/docs/hub/security-tokens)

如果 PowerShell 找不到 `hf`，安装根目录 README 的客户端依赖后，运行 `$env:Path = (Resolve-Path .local/see-through-env/Scripts).Path + ';' + $env:Path` 即可在当前窗口调用虚拟环境内的 CLI。

```powershell
hf auth login
hf auth whoami

$hfAccount = '你的HF用户名'
$qwenRepo = "$hfAccount/live2d-qwen"
$splitRepo = "$hfAccount/live2d-seethrough"

hf repos create $qwenRepo --repo-type space --space-sdk docker --private
hf repos create $splitRepo --repo-type space --space-sdk docker --private
hf upload $qwenRepo .\deploy\huggingface\qwen . --repo-type space
hf upload $splitRepo .\deploy\huggingface\seethrough . --repo-type space
```

也可以在网页分别新建两个 Space，选择 **Docker → Blank、Private**，把对应目录内的文件上传到各自的仓库根目录。每个根目录都应能直接看到自己的 `Dockerfile` 和 `README.md`。构建日志显示下载权重与安装依赖的进度。两个容器在 7860 端口提供服务。[创建 Space](https://huggingface.co/new-space) · [Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker) · [私有 Space](https://huggingface.co/docs/hub/spaces-overview)

## 2. 选择 GPU 并控制开机时间

在两个 Space 的 **Settings → Hardware** 独立选择单卡，保持一个副本。建议先将 Qwen 放在 **L4 24 GB**，SeeThrough 1280 分辨率放在 **L40S 48 GB**。这是根据当前量化权重、分辨率和 group offload 给的起测配置，实际峰值随图像而变。核查时 HF 列价分别为 **0.80 美元/小时**和 **1.80 美元/小时**。每个实例按运行分钟单独计费，付费 GPU 默认空闲也会持续运行。可设置空闲休眠。项目分阶段运行，本机取回当前阶段产物后即可在 Settings 暂停对应 Space。重启或暂停可能会丢失默认临时盘上的任务和结果。[HF 官方 GPU 规格、计费与暂停](https://huggingface.co/docs/hub/spaces-gpus) · [Space 存储](https://huggingface.co/docs/hub/spaces-storage)

HF CLI 2.x 也可以在 PowerShell 分阶段开卡，只执行当前要启用的那一行。实例运行后可用 `hf spaces settings $qwenRepo --sleep-time 900` 设为闲置 15 分钟休眠，或用 `hf spaces pause $qwenRepo` 立即暂停。拆层实例使用 `$splitRepo`。使用本机拆层固定的 1.7.2 版 CLI 时，硬件及休眠可从 Space 的 Settings 配置。[HF CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)

```powershell
hf spaces settings $qwenRepo --hardware l4x1
hf spaces settings $splitRepo --hardware l40sx1
```

## 3. 在本机接入

从各自 Space 的 **Embed this Space** 或应用链接复制实际的 **https://…hf.space** 根地址，再在运行项目或启动 DSH 的 PowerShell 中设置。每配一个地址，仅对应阶段走云端。

```powershell
$env:LIVE2D_QWEN_SPACE = 'https://你的Qwen子域名.hf.space'
$env:LIVE2D_SEETHROUGH_SPACE = 'https://你的SeeThrough子域名.hf.space'
$projectPython = '.\.local\see-through-env\Scripts\python.exe'

& $projectPython -B tools/psd_workflow.py preflight
& $projectPython -B tools/hf_spaces.py both
```

`preflight` 显示各阶段的实际后端。后一条会联网，检查 Qwen 的 CUDA 设备、节点与权重名，以及 SeeThrough 的 CUDA 设备和版本。分别检查时，将 `both` 改成 `qwen` 或 `seethrough`。应用显示 Running 后再测。私有地址返回 401、403 或 404 时核对当前登录权限及应用根地址。502/503 时先看 Space 的构建、启动日志与硬件状态。

单独切回本机，在下一次提交前运行相应命令。DSH 空会话从配置好线路的同一环境启动。

```powershell
Remove-Item Env:LIVE2D_QWEN_SPACE -ErrorAction SilentlyContinue
# 或只将拆层切回本机
Remove-Item Env:LIVE2D_SEETHROUGH_SPACE -ErrorAction SilentlyContinue
```

## 4. 沿用项目原有阶段

下一轮另取新项目名，避免修改已有计划锁定的工具哈希。将自己的测试图放在 `input/character.png` 或替换命令中的路径。第一条只建计划，第二条才提交生图。

```powershell
& $projectPython -B tools/psd_workflow.py new --input '.\input\character.png' --project hf_front_01
& $projectPython -B .\workspace\hf_front_01\raw\config\01_generate_base.py
```

按 LAYER 和 TOOL 第 7 节核对这次生成的原图并记录回执。立绘通过后提交拆层。

```powershell
& $projectPython -B .\workspace\hf_front_01\raw\splited\config\03_split.py
```

两次请求分别上传该阶段的参考 PNG 或已验收的立绘。拆层的原始像素落在项目的 `raw/splited/<状态>/<attempt>/qwen/`。继续做脸底、发际、遮挡和小幅移位检查，通过后再导出 PSD。后续另外调用的局部原生细分工具仍按本地配置执行。

遇到断线，保持原 Space 地址，重跑同一阶段。Qwen 按本地保存的 `prompt_id` 查询队列或历史。SeeThrough 按输入哈希与推理参数恢复同一个任务，下载完成后才提交本地目录。若 Qwen Space 已重启且任务记录已丢失，核对 Space 后按项目规则另开 attempt。两套 Space 使用的版本见各自 Dockerfile。[Qwen 权重](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) · [SeeThrough 原生实现](https://github.com/shitagaki-lab/see-through)
