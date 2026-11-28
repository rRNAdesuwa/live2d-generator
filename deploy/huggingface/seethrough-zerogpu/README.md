---
title: Live2D SeeThrough 原生拆层
emoji: 🧩
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: demo.py
short_description: 从一张角色 PNG 提取原生透明图层和深度图
models:
  - layerdifforg/seethroughv0.0.2_layerdiff3d
  - layerdifforg/seethroughv0.0.1_marigold
  - dreMaz/AnimeMangaInpainting
startup_duration_timeout: 1h
---

上传一张 PNG 立绘，点击「拆分图层」后可查看缩略图，下载包含原生 RGBA、深度图、图层索引、日志和执行回执的 ZIP。正式参数为 1280 分辨率、30 步、种子 42。拆层在本 Space 的共享 GPU 上执行。

Gradio 接口为 `/split`，参数依次是 `image`、`resolution`、`steps`、`seed`。返回 ZIP、原生图层缩略图和运行回执。`/model_info` 提供固定版本和默认参数。源代码来自 [SeeThrough](https://github.com/shitagaki-lab/see-through/tree/df019de5129d6c4b406587a14c3501669441a783)。
