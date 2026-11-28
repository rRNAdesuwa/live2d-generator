---
title: Live2D Qwen 单参考立绘
emoji: 🎨
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: demo.py
short_description: Qwen Image 2.1 INT8 单参考图生图与 PNG 下载
models:
  - Comfy-Org/Qwen-Image-2.1
startup_duration_timeout: 1h
---

上传一张参考图，输入希望生成的画面，点击「生成 PNG」。透明度随 PNG 保留。项目的正面立绘使用 28 步、种子 42、CFG 1、Euler/simple。参考图尺寸按 ComfyUI 原生规则取整至 32 的倍数。可选的第二张图作为姿势参考。

Gradio 接口为 `/generate`，参数依次是 `reference`、`prompt`、`steps`、`seed`、`guide`，返回 PNG 和实际运行参数。`/model_info` 提供固定版本及默认参数。服务使用共享 ZeroGPU，访问这个私有 Space 需登录获授权的 HF 账号。

模型来自 [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1)，许可见 [Qwen Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE)。推理调用 [ComfyUI 的固定提交](https://github.com/Comfy-Org/ComfyUI/tree/8f04fd6ecf4a548937971e840af2a985529fab76)。
