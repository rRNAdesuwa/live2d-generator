# .local/psdkit —— 真实分层 PSD 写入与回读验证

状态：**完成，自测 55/55 PASS（真实运行）**。完整 stdout 见第 5 节，原始 transcript 另存
`test/selftest_run.txt`。

交付文件：

| 文件 | 作用 |
| --- | --- |
| `.local/psdkit/psd_builder.py` | 写入器 + 回读校验 + 合成 + 纯 Python 字节解析器 |
| `.local/psdkit/selftest.py` | 自测（55 项检查 + 大画布性能评估） |
| `.local/psdkit/example_usage.py` | 可直接运行的最小调用示例（真实输出见 3.2 末尾） |
| `.local/psdkit/test/out.psd` | 主自测产物（7 层、嵌套组、半透明、隐藏层、全透明层） |
| `.local/psdkit/test/out_hidden_group.psd` / `out_rgb.psd` / `out_interleaved.psd` / `out_opacity.psd` | 各专项行为验证产物 |
| `.local/psdkit/test/large_perf.psd` | 3294x2306、30 层的规模自测产物（45.1 MiB，可删） |
| `.local/psdkit/test/selftest_run.txt` | 自测完整 transcript（UTF-8） |

## 1. 结论（TL;DR）

- 写出的是**真实分层 PSD**：8BPS v1、8 bit、RGB 色彩模式、4 通道（文档级 alpha + 每层 alpha
  通道 id -1），真实图层名（`luni` UTF-16BE，中文/Unicode 可用）、真实图层 bbox 与偏移、
  真实 layer section 分组（每个组 2 条 divider 记录）、每层可见性标志。没有蒙版、没有伪造的
  合并层，图层像素与输入 RGBA **逐字节相同**。
- 三套独立回读交叉验证全部一致：psd-tools 1.14.2、Pillow、以及本模块自带的纯 Python 字节解析器
  （`parse_psd_raw`，不经过 PIL / psd-tools，直接解 RLE 通道）。
- 默认可见层叠加结果与 `PIL.Image.alpha_composite` 顺序合成的结果**逐像素完全相等**
  （小画布 max|diff| = 0，大画布 max|diff| = 0），满足「允许 ±1 舍入」的要求。
- 规模：3294x2306、30 个 RGBA 图层 → 写入 30.3 s、回读校验 1.6 s、合成 1.1 s、
  文件 45.1 MiB、进程峰值工作集 2326 MB（其中 1057 MB 是调用方持有的 30 张全画布输入图）。

## 2. 环境与依赖

| 项 | 值 |
| --- | --- |
| 解释器 | `E:/work/Programming/live2D generator/.local/see-through-env/Scripts/python.exe`（既有 venv，未做任何修改） |
| Python | 3.12.10 |
| psd-tools | **1.14.2**（`.local/see-through-env/Lib/site-packages/psd_tools`，MIT License） |
| Pillow | 12.1.1 |
| numpy | 2.2.6 |
| 平台 | Windows（PowerShell 调用），内存 63.8 GB（测试时可用 20.5 GB） |

依赖来源与许可证：psd-tools（https://github.com/psd-tools/psd-tools ，MIT License；
其 dist-info 中 `License-Expression: MIT`）。
按主代理指示**直接复用已有 see-through-env**，没有向任何 venv 安装/升级/修改包，也没有联网安装。
补充说明：在收到该指示之前，本会话曾按任务原文把 psd-tools 1.26.0 `pip install --target` 到
`.local/pylibs`（71.8 MB）；收到指示后已**整目录删除**，交付物只依赖 see-through-env。

### 2.1 psd-tools 1.14.2 写入器的三个坑（本模块已处理）

1. **自动给每个 RGBA 图层加蒙版**：`PixelLayer.frompil` 会把 alpha 再写成一个
   `USER_LAYER_MASK`（channel id -2）图层蒙版。这不适合部件图层，因此建层后调用
   `layer.remove_mask()`；自测用原始字节校验「所有记录 mask_len == 0 且不存在 -2 通道」。
2. **图层名 legacy 字段是 macroman Pascal 字符串**：中文名直接 `UnicodeEncodeError` 崩溃。
   处理方式：legacy 字段写 ASCII 回退名（如 `body` / `layer_000`），真实名字写入
   `luni` 标记块（UTF-16BE）。psd-tools 与 Photoshop 都以 `luni` 为准。
3. **`PSDImage.composite()` 在线性光空间混合**：与 PIL 的 source-over 差别很大（自测里同一像素
   psd-tools 给 [190,0,64]，PIL 给 [127,0,128]）。所以**不要**拿它做逐像素断言；本模块的
   `composite_psd()` 用 PIL 语义自行合成（psd-tools composite 仅作形状/观感对照）。

## 3. 主代理如何调用（最小可复制片段）

### 3.1 导入

```python
import os, sys
from PIL import Image      # 输入图层必须是 PIL RGBA，且与画布同尺寸

PROJECT = r"E:/work/Programming/live2D generator"      # 换成实际项目根
sys.path.insert(0, os.path.join(PROJECT, ".local", "psdkit"))
import psd_builder as psdk                             # psd_tools 只在需要时懒加载
```

必须用 see-through-env 的解释器运行：

```
E:/work/Programming/live2D generator/.local/see-through-env/Scripts/python.exe
```

### 3.2 写 PSD + 回读校验（最小例子）

```python
W, H = 3294, 2306
layers = [
    # list 顺序 = 叠放顺序（bottom -> top），最后一项在最上面
    {"name": "脸底",      "group": "角色/头",  "image": img_face,   "visible": True},
    {"name": "左眼_虹膜", "group": "角色/头",  "image": img_eye_l,  "visible": True},
    {"name": "闭嘴线",    "group": "角色/口",  "image": img_mouth,  "visible": False},   # 隐藏层
    {"name": "原图参考",  "group": None,       "image": img_source, "visible": False},
]

result = psdk.build_psd(
    canvas_size=(W, H),
    layers=layers,
    out_path=os.path.join(PROJECT, "runs", "candidate", "part.psd"),
    keep_channels=True,            # 默认 True：保留每层 alpha（RGBA）
)
print(result["layer_count"], result["groups"], result["stack_order"], result["elapsed_s"])

info = psdk.verify_psd(result["path"])          # 回读校验（psd-tools）
assert info["canvas_size"] == (W, H)
for L in info["layers"]:
    print(L["name"], L["group"], L["size"], L["offset"], L["visible"],
          L["has_alpha"], L["non_transparent_pixels"])

rgba = psdk.composite_psd(result["path"])       # 按可见性合成 -> (H, W, 4) uint8
Image.fromarray(rgba, "RGBA").save("composite_preview.png")
```

要点：

- `image` 必须是 **RGBA、且尺寸 == canvas_size**（模块内部会裁到 alpha bbox 并写偏移；
  不要自己先裁，否则抛 `ValueError`）。numpy 数组请先 `Image.fromarray(arr, "RGBA")`。
- `group` 三种形式：`None`（根）、`str`（单层组）、`list[str]`（嵌套组，外层在前）。
- 默认 `crop_to_content=True`：每层裁到非透明 bbox，尺寸/偏移在回读里如实反映（无损、文件更小）。
  全透明层写成真实的 1x1 透明层（保留层名与可见性），不影响 canvas。
- 交织的组引用会被收拢成连续子树（PSD 组本身就是连续子树），实际顺序见
  `result["stack_order"]`；与输入不同时 `result["reordered"] == True` 并带 warning。
- 可选参数：`crop_to_content`、`compression`（`"rle"` 默认 / `"raw"` /
  `"zip"` / `"zip_prediction"`）、`overwrite`、
  `group_visibility={"角色/参考": False}`（整组隐藏）、每层 `"opacity": 0..255`、
  `"blend_mode": "NORMAL"`。

可直接运行的最小示例 `.local/psdkit/example_usage.py`（256x192、4 层、2 个组；真实输出）：

```text
build: {'layer_count': 4, 'groups': ['角色', '角色/头部'], 'stack_order': ['身体', '眼睛', '腮红', '参考_隐藏'], 'bytes': 212626, 'elapsed_s': 0.5318, 'warnings': []}
verify canvas: (256, 192) channels: 4 layers: 4 groups: ['角色', '角色/头部']
   身体 | group: 角色 | size: (141, 141) | offset: (58, 40) | visible: True | alpha: True | opaque_px: 15373
   眼睛 | group: 角色/头部 | size: (21, 21) | offset: (100, 70) | visible: True | alpha: True | opaque_px: 317
   腮红 | group: 角色/头部 | size: (53, 53) | offset: (102, 92) | visible: True | alpha: True | opaque_px: 2121
   参考_隐藏 | group: None | size: (193, 192) | offset: (32, 0) | visible: False | alpha: True | opaque_px: 28916
composite: (192, 256, 4) uint8 max|diff|: 0 pixels>0: 0
wrote: E:\work\Programming\live2D generator\.local\psdkit\test\example_usage.psd
wrote: E:\work\Programming\live2D generator\.local\psdkit\test\example_usage_composite.png
```

### 3.3 返回结构速查

`build_psd` 返回 dict：

```
path, canvas_size, channels, keep_channels, depth, layer_count, group_count,
groups, stack_order, input_order, reordered, compression, crop_to_content,
bytes, elapsed_s, warnings
```

`verify_psd` 返回 dict：

```
path, bytes, canvas_size, channels, depth, color_mode, layer_count, group_count,
groups, groups_detail[{path,name,visible,effective_visible,size,offset}],
top_level_groups, top_level_order, stack_order, psd_tools,
layers[{name, group, group_path, size, offset, visible, effective_visible,
        opacity, kind, channel_ids, has_alpha, non_transparent_pixels,
        alpha_min, alpha_max, rgba_sha256}]
```

```
composite_psd(path) -> numpy.uint8 (H, W, 4)     # 可见性 + 层 opacity 的 source-over
parse_psd_raw(path, decode_layers=None) -> dict  # 纯 Python 字节级校验（不需要 PIL/psd-tools）
dependency_info() -> dict                        # 当前解释器/库版本
```

## 4. 规模评估（3294x2306、30 层，真实运行）

| 指标 | 实测 |
| --- | --- |
| 生成 30 张全画布输入 RGBA | 1.85 s，峰值 RSS 1057 MB（这部分是调用方内存） |
| `build_psd`（含 RLE 压缩、写盘） | **30.3 s**（约 1.0 s/层） |
| `verify_psd`（含逐层像素统计） | 1.6 s |
| `composite_psd` | 1.1 s，与 alpha_composite 期望图 max diff = 0 |
| 文件大小 | 45.1 MiB（内容约占画布 1/3，RLE） |
| 进程峰值工作集 | **2326 MB** |

建议：30 层 3294x2306 的写入按 **30-40 s / 2.5 GB 峰值**预留预算。内存主要在调用方持有的
30 张全画布 RGBA（约 0.9 GB）与 psd-tools 的转换/压缩副本。`crop_to_content` 默认已开启，
写进文件里的层数据只有 bbox 那么大。

## 5. 自测真实输出

运行命令（真实执行，退出码 0）：

```
$env:PYTHONIOENCODING="utf-8"; E:/work/Programming/live2D generator/.local/see-through-env/Scripts/python.exe E:/work/Programming/live2D generator/.local/psdkit/selftest.py
```

完整 stdout：

```text
psdkit selftest
======================================================================
dependency_info: {'python': '3.12.10', 'executable': 'E:\\work\\Programming\\live2D generator\\.local\\see-through-env\\Scripts\\python.exe', 'pillow': '12.1.1', 'numpy': '2.2.6', 'psd_tools': '1.14.2', 'psd_tools_path': 'E:\\work\\Programming\\live2D generator\\.local\\see-through-env\\Lib\\site-packages\\psd_tools'}
test dir: E:\work\Programming\live2D generator\.local\psdkit\test

--- TEST 1: out.psd -- 7 layers, nested groups, alpha, hidden layer ---
build(): {'channels': 4, 'depth': 8, 'layer_count': 7, 'group_count': 2, 'groups': ['角色', '角色/头部'], 'stack_order': ['身体_body', '眼睛左_eye_L', '眼睛右_eye_R', '腮红_blush', '阴影_隐藏层', '高光_highlight', '全透明_empty'], 'reordered': False, 'bytes': 330718, 'elapsed_s': 0.4567, 'warnings': ["layer '全透明_empty' is fully transparent; stored as a real 1x1 transparent layer at (0, 0)"]}
PASS  build.layer_count == 7
PASS  build.group_count == 2   [['角色', '角色/头部']]
PASS  build.groups == ['角色', '角色/头部']   [['角色', '角色/头部']]
PASS  build.channels == 4 (RGBA)
PASS  build.stack_order == input order   [['身体_body', '眼睛左_eye_L', '眼睛右_eye_R', '腮红_blush', '阴影_隐藏层', '高光_highlight', '全透明_empty']]
PASS  build.reordered is False
PASS  file exists and is > 1 KiB   [330718 bytes]
verify_psd(): layers = [('身体_body', '角色', (191, 191), (65, 45), True, True, 28345), ('眼睛左_eye_L', '角色/头部', (27, 27), (125, 92), True, True, 529), ('眼睛右_eye_R', '角色/头部', (27, 27), (169, 92), True, True, 529), ('腮红_blush', '角色/头部', (83, 83), (119, 117), True, True, 5497), ('阴影_隐藏层', '角色', (80, 70), (40, 20), False, True, 5600), ('高光_highlight', None, (67, 67), (229, 25), True, True, 3593), ('全透明_empty', None, (1, 1), (0, 0), True, True, 0)]
PASS  verify.canvas_size == (320, 240)
PASS  verify.layer_count == 7
PASS  verify.group_count == 2   [['角色', '角色/头部']]
PASS  verify unicode layer names preserved exactly   [['身体_body', '眼睛左_eye_L', '眼睛右_eye_R', '腮红_blush', '阴影_隐藏层', '高光_highlight', '全透明_empty']]
PASS  verify group path per layer   [['角色', '角色/头部', '角色/头部', '角色/头部', '角色', None, None]]
PASS  verify has_alpha True for every layer
PASS  verify visible flags   [[True, True, True, True, False, True, True]]
PASS  verify layer size == alpha bbox size
PASS  verify layer offset == alpha bbox origin
PASS  verify non_transparent_pixels == expected
PASS  psd-tools layer pixels are byte-identical to input crops
parse_psd_raw(): header = {'signature': '8BPS', 'version': 1, 'channels': 4, 'size': (320, 240), 'depth': 8, 'color_mode': 3, 'layer_count': 11, 'layer_count_raw': 11}
parse_psd_raw(): record names = [(0, '</Layer group>', 3, 0), (1, '身体_body', None, 0), (2, '</Layer group>', 3, 0), (3, '眼睛左_eye_L', None, 0), (4, '眼睛右_eye_R', None, 0), (5, '腮红_blush', None, 0), (6, '头部', 1, 0), (7, '阴影_隐藏层', None, 0), (8, '角色', 1, 0), (9, '高光_highlight', None, 0), (10, '全透明_empty', None, 0)]
PASS  raw header 8BPS v1, 4 channels, 8 bit, RGB, 320x240
PASS  raw layer record count == 11 (7 layers + 4 group dividers)   [count=11]
PASS  raw luni names for pixel layers are the real unicode names   [['</Layer group>', '身体_body', '</Layer group>', '眼睛左_eye_L', '眼睛右_eye_R', '腮红_blush', '头部', '阴影_隐藏层', '角色', '高光_highlight', '全透明_empty']]
PASS  raw group section dividers present (2 bounding + 2 named)   [bounding=2 named=['头部', '角色']]
PASS  raw group divider names are the unicode group names   [['头部', '角色']]
PASS  raw: no layer mask on any record (mask_len == 0)
PASS  raw: every pixel layer has an alpha channel (id -1)
PASS  raw: no user-layer-mask channel (id -2) anywhere
PASS  raw decoded RGBA pixels equal the input crops byte-for-byte
composite_psd(): shape=(240, 320, 4) max|diff|=0 pixels>1=0 pixels>0=0
PASS  composite is RGBA uint8 of canvas size
PASS  composite max|diff| <= 1 vs PIL alpha_composite   [max=0]
PASS  composite has zero pixels differing by > 1
PASS  hidden layer really is excluded from the composite   [delta if included=200]

--- TEST 2: hidden PSD group hides its children in the composite ------
verify groups_detail = [{'path': '隐藏组', 'name': '隐藏组', 'visible': False, 'effective_visible': False, 'size': (0, 0), 'offset': (0, 0)}]
PASS  hidden group stored with visible=False   [[{'path': '隐藏组', 'name': '隐藏组', 'visible': False, 'effective_visible': False, 'size': (0, 0), 'offset': (0, 0)}]]
PASS  children keep their own visible=True but effective_visible=False   [[('under', True, True), ('in_group_a', True, False), ('in_group_b', True, False)]]
PASS  composite excludes hidden group children (max|diff| <= 1)   [max=0]

--- TEST 3: keep_channels=False writes a 3-channel RGB PSD ------------
keep_channels=False -> header channels=3, layer channel_ids=[[-1, 0, 1, 2], [-1, 0, 1, 2]], layer alpha min/max=[(255, 255), (255, 255)]
PASS  keep_channels=False gives a 3-channel document
PASS  keep_channels=False: layer alpha is fully opaque (alpha dropped)
PASS  RGB PSD composite matches the documented alpha-dropped semantics (max|diff| <= 1)   [max=0]

--- TEST 4: interleaved group references are made contiguous ----------
stack_order=['A_in_group', 'C_in_group', 'B_root'] reordered=True warnings=['input order had interleaved group references; a PSD group is a contiguous subtree, so the effective order is stack_order']
PASS  interleaved input reports reordered=True
PASS  effective stack order is A, C, B (group is contiguous)   [['A_in_group', 'C_in_group', 'B_root']]
PASS  composite follows the reported stack order (max|diff| <= 1)   [max=0]

--- TEST 4b: layer opacity is stored and honoured by composite_psd ----
layer opacity read back: [('base', 255), ('over_at_half', 128)]
PASS  layer opacity stored and read back   [[255, 128]]
PASS  composite_psd honours layer opacity (max|diff| <= 1)   [max=0]

--- TEST 5: independent readers (Pillow, psd-tools composite) ---------
Pillow opened 'E:\\work\\Programming\\live2D generator\\.local\\psdkit\\test\\out.psd': size=(320, 240) mode=RGBA
PASS  Pillow can open the PSD and sees the right canvas size
Pillow composite vs psdkit composite: max|diff|=1 mean|diff|=0.04
PASS  Pillow composite is close to psdkit composite (mean|diff| <= 6)   [mean=0.04]
psd-tools composite() vs psdkit composite: mean|diff| on covered pixels = 0.10 (psd-tools blends in linear light)
PASS  psd-tools composite has the same shape

--- TEST 6: input validation ------------------------------------------
PASS  empty layer list rejected   [ValueError]
PASS  wrong layer size rejected   [ValueError]
PASS  unknown compression rejected   [ValueError]
PASS  missing 'image' key rejected   [KeyError]

--- TEST 7: big canvas 3294x2306 with 30 RGBA layers ------------------
generated 30 layers of 3294x2306 RGBA in 2.14s (peak rss 1056 MB)
build_psd: 30.33s, 30 layers, 6 groups, 47258246 bytes (45.1 MiB), peak rss 2326 MB
verify_psd: 1.57s
composite_psd: 1.07s, max|diff|=0, pixels>1=0, peak rss 2326 MB
PASS  large PSD has 30 layers and 6 groups (5 nested + 1 outer)   [layers=30 groups=6 ['角色', '角色/身体', '角色/头', '角色/头发', '角色/服装', '角色/细节']]
PASS  large PSD composite matches alpha_composite (max|diff| <= 1)   [max=0]
PASS  large write time <= 240s   [30.33s]
PASS  large verify time <= 180s   [1.57s]
PASS  large composite time <= 180s   [1.07s]
PASS  large peak working set <= 8192 MB   [2326 MB]
SUMMARY large: write=30.33s verify=1.57s composite=1.07s file=45.1 MiB peak_rss=2326 MB

--- SUMMARY -----------------------------------------------------------
checks: 55 passed, 0 failed, 55 total
large canvas: {'write_s': 30.328, 'verify_s': 1.566, 'composite_s': 1.067, 'file_mib': 45.1, 'peak_rss_mb': 2326.0}
RESULT: PASS
```

覆盖的检查面（55 项）：真实层数/组数/嵌套组名、Unicode 层名、每层 bbox 尺寸与偏移、每层可见性、
每层 alpha 通道与非透明像素数、每层像素逐字节相等、原始字节层面的 header/记录数/divider 数/
无蒙版/无 -2 通道/RLE 独立解码、隐藏层与隐藏组不影响合成、keep_channels=False 的语义、
组交织重排、图层 opacity、Pillow 与 psd-tools 独立回读、输入校验异常、大画布性能与内存。

## 6. 已知限制

写入侧（本模块有意不做的部分）：

- **只支持 RGB 8 bit**（`8BPS` v1、color mode 3）。不写 CMYK / Lab / 灰度 / 16·32 bit / PSB。
- **没有图层蒙版**（psd-tools 自动加的那个已显式删除）、**没有矢量蒙版**、**没有调整层**、
  **没有文字层**、**没有智能对象**、**没有图层效果/描边/混合选项**、**没有剪贴蒙版**。
  下游若需要这些要另加实现（psd-tools 部分支持，但写入路径未经验证）。
- **没有写 image resources 里的分辨率（0x03ED）等结构**：文件里只有 psd-tools 写的
  `0x0421`（Version Info）资源块，color mode data 长度为 0。多数读取器按 72 dpi 处理；
  若某个下游强制要求 dpi 资源，需要补写。
- **组是 PASS_THROUGH 混合模式**，只支持整组可见/隐藏（`group_visibility`），
  不支持组级不透明度与组级混合模式。
- **非 NORMAL 混合模式**虽可通过 `"blend_mode"` 写进图层记录，但 `composite_psd`
  只做 source-over；这时合成结果不代表 Photoshop 观感（也不代表其它工具观感）。
- 交织的组引用会被重排成连续子树（PSD 格式限制），通过 `stack_order` / `reordered`
  如实告知，不会静默改变叠放顺序。

读取侧：

- `composite_psd` 只用「可见性 + 层 opacity + source-over」合成，忽略蒙版/矢量蒙版/
  剪贴/图层效果/非 NORMAL 混合；因此它适合校验我们自己写出的文件，不是通用 PSD 渲染器。
- `verify_psd` 的 `size/offset` 是层记录里的 bbox，不等于整幅画布；
  `non_transparent_pixels` 也是层 bbox 内的计数。
- `parse_psd_raw` 的独立解码只支持 compression 0（raw）与 1（RLE）；zip 通道会显式报错。

未做的验证（如实记录）：本机没有 Photoshop、Live2D Cubism、PSD2Live，所以**没有**在这些程序里实测
打开效果。当前证据是 psd-tools 1.14.2 + Pillow + 自写字节解析器三方一致；若需要 Photoshop 层面的
验收，需要在装有 Photoshop 的机器上打开 `test/out.psd` 确认图层组与图层名。

## 7. 复现 / 维护

```powershell
# 自测（会重写 test 里的 psd 与 selftest_run.txt；退出码 0 = 全 PASS）
$env:PYTHONIOENCODING="utf-8"
& "E:/work/Programming/live2D generator/.local/see-through-env/Scripts/python.exe" "E:/work/Programming/live2D generator/.local/psdkit/selftest.py"
```

- `test/large_perf.psd` 有 45 MiB，确认不需要后可直接删除（自测会重新生成）。
- 本模块不修改项目源码（src/、scripts/、models/ 等未触碰），不启动服务、不占 GPU。
