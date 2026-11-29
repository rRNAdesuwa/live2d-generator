# 用两个私有 ZeroGPU Space 生图和拆层

使用有权访问 `rrnadesu` 私有 Space 的 Hugging Face 账号登录。两个页面均可直接上传图片，也可以由本地脚本分别调用。

| 任务 | 打开演示 | Gradio 接口 | 默认参数 | 下载内容 |
|---|---|---|---|---|
| Qwen Image 2.1 生图 | [打开 Qwen Space](https://huggingface.co/spaces/rrnadesu/live2d-qwen-zerogpu) | `/generate` | 28 步，种子 42，CFG 1，Euler/simple | 一张 PNG、推理回执 |
| SeeThrough 原生拆层 | [打开 SeeThrough Space](https://huggingface.co/spaces/rrnadesu/live2d-seethrough-zerogpu) | `/split` | 分辨率 1280，30 步，种子 42 | 原生图层 ZIP、预览、执行回执 |
| SeeThrough 帽子/大头饰补拆 | [打开 SeeThrough Space](https://huggingface.co/spaces/rrnadesu/live2d-seethrough-zerogpu) | `/refine_head` | 自定义 `crop_xyxy` + `headwear_prompt`，分辨率 1280，30 步 | 对齐 1280 画布的头组与深度图 ZIP、执行回执 |

**从网页使用。** 在 Qwen 的 App 页上传参考图，填写提示词，点击「生成 PNG」，下载结果。项目正式制作时，先按 LAYER 和 TOOL 审核这张正面立绘。打开 SeeThrough 的 App 页，上传刚下载的原始 PNG，点击「拆分图层」，下载 ZIP。手头已有合适的 PNG 时可以直接使用 SeeThrough。

## PowerShell 调用

在项目根目录运行。此客户端只需 CPU 和项目的客户端依赖，权重由云端 Space 下载。下列路径按当前开发机填写。路径包含空格，因此 `-LiteralPath` 后保留引号。

```powershell
Set-Location -LiteralPath 'E:\work\Programming\live2D generator'
$py = '.\.local\see-through-env\Scripts\python.exe'
hf auth whoami
& $py -B tools/hf_zerogpu.py info both
```

首次使用可运行 `hf auth login`。客户端使用 `HF_TOKEN` 或本机 HF 登录凭据，需要两个私有仓库的读取权限。代理按本机网络选用。当前开发机可在同一窗口设置 `$env:HTTPS_PROXY = 'http://127.0.0.1:7890'` 和 `$env:HTTP_PROXY = $env:HTTPS_PROXY`。如需安装客户端依赖，运行 `& $py -m pip install -r config/requirements-client.txt`。

**生成一张 PNG。** 可直接用 JPG 或 PNG 作参考图，每张参考图最多 2,097,152 像素。示例输出路径与本次实测目录分开。

```powershell
& $py -B tools/hf_zerogpu.py generate --reference '.\input\4a1b30f7c5ad76e166a9588c2fd1d7a1.jpg' --prompt '保留参考角色的发型、服装和配色，绘制一张正面全身立绘。双眼完全睁开，自然闭嘴，双臂稍离身体，双脚完整入画，纯色背景。' --output '.\workspace\hf_demo_01\qwen.png'
```

已有项目生成计划时，可用同一计划的参考画布和正式提示词。将 `<项目名>` 替换为实际目录名。可选的 `--guide` 用于第二张姿势参考图。

```powershell
$config = '.\workspace\<项目名>\raw\config'
& $py -B tools/hf_zerogpu.py generate --reference "$config\qwen_reference.png" --prompt-file "$config\base_open_prompt.txt" --output '.\workspace\hf_demo_02\qwen.png'
```

**拆分一张 PNG。** 输入上限为 16,777,216 像素。按原文件字节上传，拆层回执中的 `input_sha256` 应等于本地 PNG 的 SHA-256。

```powershell
& $py -B tools/hf_zerogpu.py split --input '.\workspace\hf_demo_01\qwen.png' --output '.\workspace\hf_demo_01\seethrough.zip'
Expand-Archive -LiteralPath '.\workspace\hf_demo_01\seethrough.zip' -DestinationPath '.\workspace\hf_demo_01\layers'
```

ZIP 内的 `qwen/<部件>.png` 与 `qwen/<部件>_depth.png` 成对，`qwen/info.json` 保存原生索引。根目录还有 `inference.log` 与 `execution-receipt.json`。客户端会校验 ZIP 的 SHA-256、CRC、图层配对及源图哈希。Qwen 输出会核对 PNG 格式、尺寸、种子和步数。每个输出旁都保留 `*.request.json` 和 `*.receipt.json`，后者记录实际设备与输出哈希。

同一命令中途断线时，保留原输出名重新运行。已保存的事件 ID、下载路径或本地成品可复用。服务已明确返回推理失败时，排查 Space 的 Runtime logs，再用 `--retry` 提交新的计算。若 Space 已重启，原事件或临时下载链接可能失效，此时换新的输出名重新提交。两项同时在同一账号运行会共用 GPU 配额。

## 接其它程序

| 服务 | 应用根地址 | 命名接口与参数顺序 |
|---|---|---|
| Qwen | `https://rrnadesu-live2d-qwen-zerogpu.hf.space` | `/generate(reference, prompt, steps, seed, guide)`，其中 `guide` 可传 `null`。返回 PNG 文件和 JSON 回执 |
| SeeThrough | `https://rrnadesu-live2d-seethrough-zerogpu.hf.space` | `/split(image, resolution, steps, seed)`；`/refine_head(image, crop_xyxy, headwear_prompt, resolution, steps, seed)`（帽子/大头饰头框补拆并附带深度图）。均返回 ZIP 文件、缩略图列表及 JSON 回执 |

两个 Space 都提供无 GPU 的 `/model_info()`。按应用根地址访问 `GET /gradio_api/info` 可以读取在线参数定义。私有请求带 `Authorization: Bearer <HF_TOKEN>`。本地客户端上传文件至 `POST /gradio_api/upload`，向 `POST /gradio_api/call/<接口名>` 提交 `{"data":[...]}`，再从 `GET /gradio_api/call/<接口名>/<event_id>` 等待结果并下载。网页中的「Use via API」也可查看调用示例。[HF Spaces API](https://huggingface.co/docs/hub/spaces-api-endpoints)

Agent 可通过 Streamable HTTP 分别连接 `https://rrnadesu-live2d-qwen-zerogpu.hf.space/gradio_api/mcp/` 和 `https://rrnadesu-live2d-seethrough-zerogpu.hf.space/gradio_api/mcp/`，使用与私有 Space 相同的 Bearer 认证。两端的 MCP 握手和 `tools/list` 均已实测。生图工具名是 `live2d_qwen_zerogpu_generate`，拆层工具名是 `live2d_seethrough_zerogpu_split`。两个服务还各有一个 `model_info` 工具。

这两个 Gradio Space 使用 [hf_zerogpu.py](../../tools/hf_zerogpu.py)。原有项目阶段脚本的 `LIVE2D_QWEN_SPACE` 与 `LIVE2D_SEETHROUGH_SPACE` 分别接受原生 ComfyUI 与拆层任务服务地址，部署方式见 [Docker 模板](README.md)。

## 配额、模型和重新部署

两个空间都使用共享 ZeroGPU，按每次实际分配的 GPU 计时。HF 当前为 PRO 账号提供每日 40 分钟基础额度，两个 Space 和同账号调用的其他 ZeroGPU Space 共用。默认 `large` 分配 48 GB 显存，额度按 1 倍计算。可用 `hf spaces zero-gpu quota --format json` 查看账户实际剩余量、重置时间及超额用量。超出基础额度后使用预付余额的条件以账号设置为准。[HF 官方 ZeroGPU 配额和硬件说明](https://huggingface.co/docs/hub/spaces-zerogpu)

2026-11-21 用 `4a1b30f7c5ad76e166a9588c2fd1d7a1.jpg` 实测。Qwen 在 28 步下返回 864 × 1216 RGBA PNG，SeeThrough 在 1280、30 步下返回 23 对非空的原生图层与深度图。逐对回读图像后核对了源 PNG 的哈希、ZIP 的哈希和 CRC。测试图与两个回执位于本机 `workspace/hf_zerogpu_smoke_20261121/`，额度记录为 `quota.json`。正式生产的立绘质量继续按项目审图流程验收。

| 时点 | HF 账户剩余额度 | 本步实扣 | Space 执行回执 |
|---|---:|---:|---:|
| 启动两项推理前 | 2,400.00 秒 | — | — |
| Qwen 完成后 | 2,343.77 秒 | 56.23 秒 | 49.46 秒 |
| SeeThrough 完成后 | 2,052.47 秒 | 291.30 秒 | 290.08 秒 |

两步实扣 347.53 秒（5 分 47.53 秒），约占这天基础额度的 14.48%。HF 返回的超额用量为 0。表中的实扣按相邻账户余额相减得到，运行回执只计服务端对应代码段的用时。

生图服务使用固定版本的 ComfyUI 和 Qwen Image 2.1 INT8，启动时核对三个权重的 SHA-256。拆层服务使用固定提交的 SeeThrough 原生程序以及 LayerDiff、Marigold 和 LaMa 权重。线上 `/model_info` 和本次调用的回执都可核对版本。[Qwen 模型](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) · [SeeThrough 源码](https://github.com/shitagaki-lab/see-through/tree/df019de5129d6c4b406587a14c3501669441a783) · [LayerDiff](https://huggingface.co/layerdifforg/seethroughv0.0.2_layerdiff3d) · [Marigold](https://huggingface.co/layerdifforg/seethroughv0.0.1_marigold) · [LaMa](https://huggingface.co/dreMaz/AnimeMangaInpainting)

本地部署源码位于 [qwen-zerogpu/demo.py](qwen-zerogpu/demo.py) 和 [seethrough-zerogpu/demo.py](seethrough-zerogpu/demo.py)。各目录的 `README.md` 指定 Gradio SDK、Python 版本及入口，`requirements.txt` 指定推理依赖。需要更新已有 Space 时，使用具有仓库写入权限的账号，从项目根目录运行相应行。每次提交会触发该 Space 重新构建。

```powershell
hf upload rrnadesu/live2d-qwen-zerogpu .\deploy\huggingface\qwen-zerogpu . --repo-type space --include README.md --include demo.py --include requirements.txt
hf upload rrnadesu/live2d-seethrough-zerogpu .\deploy\huggingface\seethrough-zerogpu . --repo-type space --include README.md --include demo.py --include requirements.txt
```

要在另一个账号创建同样的两个空间，可用 HF CLI 2.x 执行下列命令，再将上面两条上传命令的账号替换为自己的用户名。`zero-a10g` 是 HF API 对共享 ZeroGPU 的硬件标识。网页操作可在 [创建 Space](https://huggingface.co/new-space) 填写名称，选择 Gradio、ZeroGPU 和 Private，各创建一次，再上传各自目录中的三个文件。

```powershell
$account = '你的HF用户名'
hf repos create "$account/live2d-qwen-zerogpu" --type space --sdk gradio --flavor zero-a10g --private
hf repos create "$account/live2d-seethrough-zerogpu" --type space --sdk gradio --flavor zero-a10g --private
```
