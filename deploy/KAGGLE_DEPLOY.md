# 使用免费 Kaggle GPU (T4 × 2 · 每周 30 小时免费) 作为替代云端算力

如果没有本机 16GB+ CUDA 显卡，也不想为 Hugging Face 付费显卡（L40S / A10G）充值，可以直接使用 **Kaggle 免费 GPU T4 × 2（双 16GB 共 32GB 显存，每周免费 30 小时，单次会话最长 12 小时）** 运行 SeeThrough V3 拆层与头框补拆，本机仅跑纯 CPU Ultra-4K 升清与 Cubism 5.3 绑定。

## 3 分钟接入步骤

1. **导入 Notebook 到 Kaggle**
   - 登录 [Kaggle](https://www.kaggle.com/)（需先完成手机号验证以开启 GPU 与联网权限）。
   - 新建 Notebook → `File` → `Import Notebook` → 上传本仓库的 `deploy/kaggle_live2d_worker.ipynb`。
   - 右侧设置面板开启：
     - **Accelerator**：`GPU T4 x2`
     - **Internet**：`On`
2. **启动云端推理服务与免费隧道**
   - 点击 **Run All**，等待 Cell 4 输出类似如下信息：
     ```text
     LIVE2D_KAGGLE_URL   = https://xxxx-xxxx.trycloudflare.com
     LIVE2D_KAGGLE_TOKEN = xxxxxxxxxxxxxxxx
     ```
   - 隧道使用免费免注册的 Cloudflare Quick Tunnel，无需绑定银行卡或 Ngrok Token。
3. **在 Live2D Generator Studio 中一键启用**
   - 打开本机 Web Studio (`python start.py`) → 左侧 **`0. 环境配置 (.env)`**：
     - 填入 **Kaggle Worker URL** 与 **Kaggle Worker Token** → 点击 **保存环境配置** → 点击 **🔍 检测 Kaggle 连通性**。
   - 在左侧 **GPU 算力选择** 下拉框选中 **`☁️ 免费云端 Kaggle GPU (T4×2 · 每周30h免费)`** 即可全流程调用。

## 可选：通过 Kaggle CLI 自动推送 Notebook

如果你配置了 `~/.kaggle/kaggle.json`，也可以在本地一键生成 `kernel-metadata.json` 并推送：

```powershell
.\.local\see-through-env\Scripts\python.exe -B tools\kaggle_gpu_backend.py init-metadata --username <你的Kaggle用户名>
kaggle kernels push -p deploy
```

> **使用提示**：Kaggle 免费 Notebook 为个人实验与研究算力，请按需开启、用完即在 Kaggle 页面点击 `Stop Session` 节省每周 30 小时免费额度。
