# Live2D Generator Studio

把单张角色参考图（或已备正面全身立绘）一键加工为 **Ultra-4K (`3840×3840`) 可编辑 Live2D Cubism 工程与可播放 WebGL2 运行包** 的桌面 Web 工作台。

---

## 能做到什么

- **正面全身立绘生成与原位局部编辑**：
  - 上传单张角色图即可生成 `1376×2368` 正交正面全身立绘；提示词留空时由配置的 API 模型按「强锚定原图」策略自动编写。
  - 立绘阶段完全由用户目视审核，支持框内滚轮放大/拖动检查、历史版本自由回退选定放行，以及直接基于选中版本做 **20 步固定种子局部图像编辑**（不从头重画）。
  - 支持导入现成正面全身立绘跳过生图，也支持接入任意自定义本机/云端生图模型。
- **全自动拆层、Ultra-4K 升清与修补**：
  - 用户确认放行后，由后台 Agent 自动接管 SeeThrough 原生分层、保留原生 `1280×1280` 头部五官并通过纯 CPU RealESRGAN（RGB）+ 平滑 Lanczos（Alpha）无损升级至 `3840×3840`。
  - 自动执行拆层视觉质检与修复：额顶越界头皮修剪、戴帽角色自定义头框补拆与前后帽衬分层、围巾/高领与鞋袜按原生深度自动前后分层、虹膜完整竖椭圆补齐、肤色匹配单点鼻，并封装为验证通过的 4K PSD。
- **Live2D Cubism 5.3 原生绑定与实播验收**：
  - 通过 Cubism 5.3 API 自动完成全身/面部 3D 转向、紧密包围盒前发贴廓与后发负视差、无残线自然眨眼、同色皮肤上下唇与手绘口腔（v2/v9）、全身 2-Bone 解析腿部 IK 与 100% 锁地鞋底、以及 3 节点稳态欠阻尼头发/衣摆物理（`.physics3.json`）。
  - 导出无损多页 `4096×4096` 图集运行包，在官方 Cubism WebGL2 SDK 中自动完成数值与 9 格实拍验收。
- **内置 Live2D 预览与 LLM 语义控制**：
  - Cubism 5 风格暗色工作台，支持鼠标全身联动追踪、侧键实时调节注视景深、情绪/动作语义预设与 `POST /api/intent` 实时驱动，以及每项目 Token、缓存命中率、上下文长度统计与一键安全暂停（含云端 GPU 自动停费）。

## 当前边界（不能做到什么）

- **仅支持正面原生转向路线**：头部支持约 yaw ±30° / pitch ±20° / roll 侧倾，身体与四肢为受限小幅摆动；**不支持**大角度侧身/背身转身、大幅举臂挥舞或复杂持物互动动作。
- **依赖本机安装 Live2D Cubism 5.3 Editor**：绑定与导出阶段需要在 Windows 本机运行 Live2D Cubism 5.3（当前适配 `5.3.04`）。
- **极端原画仍需一次人工微调**：强透视、严重遮挡（如卧姿/复杂道具）或极复杂非对称服饰在首图生成时，可能需要结合你的局部编辑意见修 1～2 次后再放行拆层。

---

## 快速启动

```bash
python start.py
```

启动后自动打开 `http://127.0.0.1:8765`。常用参数：

```bash
python start.py --port 8765 --tab studio     # 指定端口与默认标签页 (studio / preview)
python start.py --no-open                    # 仅启动服务，不自动弹浏览器
python start.py --model path/to/model3.json  # 启动时预载指定 Live2D 模型
```

---

## 环境与 API Key 配置（`.env`）

复制 `.env.example` 为项目根目录下的 `.env`（或直接在网页左上角「0. 环境与内置 Agent API Key 配置」表单填写并保存，`.env` 不会被提交到 Git）：

```env
# 1. 多模态视觉 Agent 接口（兼容 DeepSeek 或任意 OpenAI 兼容多模态接口）
#    用于：留空自动写词、局部图像编辑写词、拆层质检与自动绑定编排
LIVE2D_AGENT_API_BASE=https://api.deepseek.com/v1
LIVE2D_AGENT_MODEL=deepseek-flash
LIVE2D_AGENT_API_KEY=sk-xxxxxxxxxxxxxxxx

# 2. Hugging Face Token（使用云端 GPU Space 或私有 HF 模型时必填，需 Write 权限以便自动启停硬件）
HF_TOKEN=hf_xxxxxxxxxxxxxxxx

# 3. 默认推理用卡（也可在网页下拉框随时切换）
#    可选值：hf_l40s | hf_a10g | hf_a100 | hf_zerogpu | local
LIVE2D_HF_BACKEND=hf_l40s
```

---

## Hugging Face 云端 GPU 配置教程

不想占用本机显卡（或本机显存不足 / 正在跑其他训练任务）时，推荐直接用 Hugging Face 云端 GPU 跑 Qwen 生图与 SeeThrough 拆层，本机仅运行纯 CPU 升清、PSD 封装与 Cubism 绑定。

### 1. 准备 Hugging Face Token
1. 登录 Hugging Face，在 **Settings → Access Tokens** 创建一个 **Write** 权限 Token（需要 Write 权限才能在推理结束后自动暂停 Space 停止计费）。
2. 将 Token 填入 `.env` 的 `HF_TOKEN=...`（或在网页左上角环境面板保存，也可执行 `hf auth login` 登录本机缓存）。

### 2. 部署你自己的两个私有 Gradio Space（首次部署）
本仓库 `deploy/huggingface/` 已提供完整可部署的 Space 源码：
- **Qwen 生图 Space**：使用 `deploy/huggingface/qwen-zerogpu/` 部署为私有 Gradio Space（详见 `deploy/huggingface/ZEROGPU.md`）。
- **SeeThrough 拆层 Space**：使用 `deploy/huggingface/seethrough-zerogpu/` 部署为私有 Gradio Space。

部署完成后，在 `.env` 中指向你自己的 Space 地址（不填则使用默认配置）：

```env
LIVE2D_HF_QWEN_SPACE=https://<你的用户名>-<qwen-space名>.hf.space
LIVE2D_HF_SEETHROUGH_SPACE=https://<你的用户名>-<seethrough-space名>.hf.space
```

### 3. 网页端选择推理用卡与防误扣费机制
在网页左侧「2. 生图模型配置 → 推理用卡」可随时切换：
- **`HF 专享 L40S`（默认，48GB）**：按分钟计费，若遇 HF 排队超 4 分钟未分卡会自动回退到 `a10g-large`。
- **`HF 专享 A10G Large`（24GB）**：排队快、性价比高（约 $0.025 / 分钟）。
- **`HF 专享 A100 Large`（80GB）**：最高速专享卡。
- **`HF ZeroGPU`**：使用 Hugging Face 每日免费共享额度；网页会自动调用 HF 官方接口实时展示当前剩余分钟数与重置时间。
- **自动停费保护**：所有专享卡在每次推理完成、异常退出或点击网页 **「⏹ 暂停/停止当前步骤」** 后都会立即自动调用 `pause_space` 暂停 Space，确保空闲计费为 $0。

### 4. 接入其他第三方 HF 模型（可选）
点击网页「编辑配置 JSON」（或复制 `config/gen_providers.example.json` 为 `config/gen_providers.json`）即可添加任意 HF Space（`hf-gradio`）或 HF Inference API 模型（`hf-inference`，例如 `black-forest-labs/FLUX.1-dev`）。

---

## 本机部署模型与配置教程（Local GPU）

如果你希望全程在本机 NVIDIA 显卡上免费运行（无需 HF 算力费用），请按以下步骤准备环境与权重：

### 1. 基础环境要求
- **系统与硬件**：Windows 10/11 + NVIDIA GPU（建议 **≥ 16GB 显存**，32GB 以上内存）。
- **Live2D 软件**：安装 **Live2D Cubism 5.3 Editor**（默认路径 `C:\Program Files\Live2D Cubism 5.3\app`）。
- **Python 虚拟环境**：
  - `.local/see-through-env`：主运行环境（Web Studio、SeeThrough V3、Ultra-4K RealESRGAN 升清、PSD 与 Cubism 绑定脚本）。
  - `.local/comfy-qwen21-env`：本机 Qwen Image 2.1 ComfyUI 独立推理环境（源码位于 `vendor/ComfyUI_qwen21_restored`）。

### 2. 下载并放置模型权重
按以下目录结构将权重放入项目根目录的 `models/` 下：

```text
models/
├── diffusion_models/
│   └── qwen_image_2.1_int8_convrot.safetensors   # Qwen Image 2.1 主扩散权重
├── text_encoders/
│   └── qwen3vl_8b_w4a8.safetensors               # Qwen3-VL 文本/视觉编码器
├── vae/
│   └── qwen_image_2.1_vae_bf16.safetensors       # Qwen Image 2.1 VAE
├── see-through/
│   ├── layerdiff/                                # SeeThrough V3 分层权重
│   └── depth/                                    # Marigold 深度权重
└── upscalers/
    └── RealESRGAN_x4plus_anime_6B.pth            # Ultra-4K 升清权重（纯 CPU 可跑）
```

### 3. 启动本机 Qwen ComfyUI 服务并切换本地模式
1. 启动本机 ComfyUI 服务（默认监听 `http://127.0.0.1:47844`）：

```powershell
# 先检查本机服务状态
powershell -ExecutionPolicy Bypass -File scripts/start-local-services.ps1 -Service Comfy -CheckOnly

# 启动本机 ComfyUI 服务
powershell -ExecutionPolicy Bypass -File scripts/start-local-services.ps1 -Service Comfy
```

2. 切换为本机显卡运行（二选一）：
   - 在 `.env` 中设置 `LIVE2D_HF_BACKEND=local`；
   - 或直接在网页左侧「推理用卡」下拉框选择 **「本机显卡（Local GPU）」**。

### 4. 接入其他自定义本机生图模型（可选）
复制 `config/gen_providers.example.json` 为 `config/gen_providers.json`（或在网页点「编辑配置 JSON」），可配置以下本机后端：
- `local-diffusers`：直接加载任意本机或 Hugging Face Diffusers 权重（如 `cagliostrolab/animagine-xl-4.0`）。
- `comfyui`：对接你本机已有的 ComfyUI（如 `http://127.0.0.1:8188`）与任意自定义 API 工作流 JSON。
- `openai-compat`：对接任意本机或云端 OpenAI 兼容图像接口。
- `custom-cmd`：调用你自己的本地 Python / Shell 生图脚本。
