# 第三方来源、作者与许可

本项目使用下列工具、模型或设计作为实现基础。源码、模型权重和角色美术各自遵循原许可。下载版本及哈希见发布包的 `config/model-locks/` 和各次运行的回执。

## 角色与设计来源

| 来源 / 作者 | 引用 | 许可与署名说明 |
| --- | --- | --- |
| phoiex / AAAAGENT | [作者主页](https://github.com/phoiex)、[项目](https://github.com/phoiex/AAAAGENT)、[原设计](https://github.com/phoiex/AAAAGENT/tree/main/assets/original-design) | 项目采用 [Noncommercial and Attribution License 1.0](https://github.com/phoiex/AAAAGENT/blob/main/LICENSE)；保留原设计目录的素材来源说明 |
| ZipZipPipe | [作者主页](https://space.bilibili.com/4168597) | 蓝色大肥鱼相关创作署名；不将其作品改署为生成器作者作品 |
| 上善无形 | [作者主页](https://space.bilibili.com/4456176) | 上游记录的 OC「溟月」相关设计署名 |
| QYQCAMIAO 及原设计目录其他署名作者 | [上游设计说明](https://github.com/phoiex/AAAAGENT/tree/main/assets/original-design) | 按具体素材的原记录保留署名；未确认的个人主页不补造 |
| fornarwhal / deepseek-whale-girl-icon | [项目](https://github.com/fornarwhal/deepseek-whale-girl-icon) | 上游标注 CC BY-NC-SA 4.0；具体图片来源说明随素材保留 |

## 主要工具和模型

| 组件 | 作者 / 来源 | 本地使用与许可 |
| --- | --- | --- |
| DeepSeek Harness | DeepSeek，[源码](https://github.com/deepseek-ai/deepseek-harness) | 本机 0.2.1-rc.3，MIT；调用 DeepSeek-V4.1-Flash 服务与本地图像模型分别记录 |
| Qwen-Image-2.1 | Qwen，[模型](https://huggingface.co/Qwen/Qwen-Image-2.1)、[许可](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) | Qwen-Image Research License，研究/评估用途；保留完整模型许可 |
| Qwen-Image-2.1 ComfyUI 权重包 | Comfy-Org，[量化分发](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) | 锁定 `aacf31a6d48e707f352ecba714cee0680da3479b`；模型遵循上游研究许可 |
| ComfyUI | Comfy-Org 与贡献者，[源码](https://github.com/Comfy-Org/ComfyUI) | 本机只读复用 0.42.0 源码，独立运行目录；GPL-3.0 |
| See-through | Jian Lin、Chengze Li、Haoyun Qin、Kwun Wang Chan、Yanghua Jin、Hanyuan Liu、Stephen Chun Wang Choy、Xueting Liu，[源码](https://github.com/shitagaki-lab/see-through) | SIGGRAPH 2026 语义分层 RGBA；代码 Apache-2.0，锁定 `df019de5129d6c4b406587a14c3501669441a783`；权重继承下表许可 |
| See-through layerdiff 模型 | layerdifforg，[模型与 NOTICE](https://huggingface.co/layerdifforg/seethroughv0.0.2_layerdiff3d/blob/main/NOTICE) | 锁定 `4477e6ce529bc6a141732e1a55a4932176db3b89`，保留 NOTICE 与组件许可 |
| See-through 深度模型 | layerdifforg，[模型与 NOTICE](https://huggingface.co/layerdifforg/seethroughv0.0.1_marigold/blob/main/NOTICE) | 锁定 `4f4ffc46050b6feb764b628859968a26e76e6b6a`，保留 NOTICE 与组件许可 |
| See-through 原生细分使用的 LaMa | dreMaz，[AnimeMangaInpainting 权重](https://huggingface.co/dreMaz/AnimeMangaInpainting) | 锁定 `ff1a30bac3d13d942ebac7532ccecfba784207a3`，文件 `lama_large_512px.ckpt` |
| anime-face-detector | hysts，[源码](https://github.com/hysts/anime-face-detector) | 28 点 CPU 定位；MIT，锁定 `98a9fb480fa04bdd96acbe4d98da191a898267f3`；嵌入的 OpenMMLab 部分另保留 Apache-2.0 声明 |
| Qwen3-VL-2B-Instruct-GGUF | Qwen，[官方模型](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF) | Q4_K_M + Q8 视觉投影，CPU 姿态判断；Apache-2.0，锁定 `52d6c8ffea26cc873ac5ad116f8631268d7eb503` |
| llama.cpp | ggml-org 与贡献者，[源码](https://github.com/ggml-org/llama.cpp) | 官方 b12015 CPU 二进制；MIT |
| PSD2Live | tsunehimatoi 与贡献者，[作者主页](https://github.com/tsunehimatoi)、[项目](https://github.com/tsunehimatoi/psd2live) | 外部应用 3.6.7，GPL-3.0；项目使用独立实例/存储 |
| P2LPlayer / PSD2Live 导出运行时 | PSD2Live contributors，[项目](https://github.com/tsunehimatoi/psd2live) | 导出运行时自带 MIT 声明，Copyright 2026 PSD2Live contributors；该许可与编辑应用的 GPL-3.0 分别保留 |
| Live2D Cubism Editor、Core 与 Framework | Live2D Inc.，[Editor](https://www.live2d.com/en/cubism/download/editor/)、[Web SDK](https://www.live2d.com/en/sdk/download/web/)、[官方 Framework](https://github.com/Live2D/CubismWebFramework)、[条款](https://www.live2d.com/en/terms/) | Editor 5.3.04 保存 `.cmo3` 并可导出 `.moc3`、`.model3.json` 和纹理。Editor 与 SDK 由使用者从厂商取得 |

### See-through 权重中的上游组件

See-through 的 Apache-2.0 代码许可不覆盖全部基础模型。随下载包保留以下来源和各自许可全文：

| 组件 | 作者与来源 | 上游标注许可 |
| --- | --- | --- |
| Animagine XL 4.0 | Cagliostro Research Lab，[模型](https://huggingface.co/cagliostrolab/animagine-xl-4.0) | CreativeML Open RAIL++-M |
| Stable Diffusion XL Base 1.0 | Stability AI，[模型](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | CreativeML Open RAIL++-M |
| LayerDiffuse | Lvmin Zhang / lllyasviel，[模型](https://huggingface.co/lllyasviel/LayerDiffuse_Diffusers) | CreativeML Open RAIL-M |
| SDXL VAE FP16 Fix | madebyollin，[模型](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) | MIT |
| Marigold Depth v1.1 | PRS-ETH，[模型](https://huggingface.co/prs-eth/marigold-depth-v1-1) | CreativeML Open RAIL++-M |
| Stable Diffusion 2 | Stability AI，[模型](https://huggingface.co/stabilityai/stable-diffusion-2) | CreativeML Open RAIL++-M |

## Python 与推理依赖

以下是当前部署涉及的主要运行依赖。发布包的客户端安装清单和模型服务依赖列出可复现的版本约束。[客户端依赖](config/requirements-client.txt) · [拆层推理依赖](deploy/huggingface/seethrough/requirements.txt)

| 依赖 | 作者 / 来源 | 许可 |
| --- | --- | --- |
| PyTorch / torchvision | [PyTorch contributors](https://github.com/pytorch/pytorch)、[vision](https://github.com/pytorch/vision) | BSD-3-Clause / BSD；附带组件另见各项目声明 |
| NumPy | [NumPy developers](https://github.com/numpy/numpy) | BSD-3-Clause，保留内置依赖声明 |
| SciPy | [SciPy developers](https://github.com/scipy/scipy) | BSD-3-Clause，保留内置依赖声明 |
| Pillow | [python-pillow contributors](https://github.com/python-pillow/Pillow) | See-through 隔离环境中的 12.1.1 为 MIT-CMU；各环境保留安装版本自带声明 |
| OpenCV | [OpenCV team](https://github.com/opencv/opencv) | 当前 4.13 为 Apache-2.0 |
| psd-tools | [psd-tools contributors](https://github.com/psd-tools/psd-tools) | MIT |
| scikit-learn | [scikit-learn developers](https://github.com/scikit-learn/scikit-learn) | BSD-3-Clause |
| scikit-image | [scikit-image developers](https://github.com/scikit-image/scikit-image) | BSD-3-Clause 与项目内逐项声明 |
| pycocotools | [COCO API contributors](https://github.com/cocodataset/cocoapi) | FreeBSD |
| Transformers / Diffusers / Accelerate / Hub | Hugging Face，[Transformers](https://github.com/huggingface/transformers)、[Diffusers](https://github.com/huggingface/diffusers)、[Accelerate](https://github.com/huggingface/accelerate)、[Hub](https://github.com/huggingface/huggingface_hub) | Apache-2.0 |
| Safetensors / Tokenizers | Hugging Face，[Safetensors](https://github.com/huggingface/safetensors)、[Tokenizers](https://github.com/huggingface/tokenizers) | Apache-2.0 |
| PyYAML | [PyYAML contributors](https://github.com/yaml/pyyaml) | MIT |
| aiohttp | [aio-libs contributors](https://github.com/aio-libs/aiohttp) | Apache-2.0 AND MIT |

## 交付保留内容

交付包应保留直接使用或复制部分的作者、来源、许可全文，以及模型版本和哈希。角色原图及衍生部件保留相应美术署名。配套素材沿用各自的来源说明与使用范围。[Qwen 许可全文](licenses/Qwen-Image-2.1-LICENSE.txt) · [素材索引](assets/library/INDEX.json)

模型和环境通常由锁定下载器在本地准备，避免把大权重、缓存、凭据、个人对话或私人日志混入发布包。
