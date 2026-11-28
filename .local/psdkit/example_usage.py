# -*- coding: utf-8 -*-
"""Minimal runnable example of the psdkit API (copy/paste friendly).

Run with the psd-tools interpreter:
  .local/see-through-env/Scripts/python.exe .local/psdkit/example_usage.py
"""

import os
import sys

import numpy as np
from PIL import Image

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJECT, ".local", "psdkit"))
import psd_builder as psdk

W, H = 256, 192


def disc(cx, cy, r, color):
    yy, xx = np.mgrid[0:H, 0:W]
    mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r
    arr = np.zeros((H, W, 4), np.uint8)
    arr[mask] = color
    return Image.fromarray(arr, "RGBA")


layers = [
    {"name": "身体", "group": "角色", "image": disc(128, 110, 70, (198, 92, 74, 255))},
    {"name": "眼睛", "group": ["角色", "头部"], "image": disc(110, 80, 10, (40, 44, 66, 255))},
    {"name": "腮红", "group": ["角色", "头部"], "image": disc(128, 118, 26, (255, 128, 132, 150))},
    {"name": "参考_隐藏", "group": None, "image": disc(128, 96, 96, (60, 60, 60, 255)),
     "visible": False},
]

out_path = os.path.join(PROJECT, ".local", "psdkit", "test", "example_usage.psd")
result = psdk.build_psd(canvas_size=(W, H), layers=layers, out_path=out_path,
                        keep_channels=True)
print("build:", {k: result[k] for k in
                 ("layer_count", "groups", "stack_order", "bytes", "elapsed_s", "warnings")})

info = psdk.verify_psd(out_path)
print("verify canvas:", info["canvas_size"], "channels:", info["channels"],
      "layers:", info["layer_count"], "groups:", info["groups"])
for layer in info["layers"]:
    print("  ", layer["name"], "| group:", layer["group"], "| size:", layer["size"],
          "| offset:", layer["offset"], "| visible:", layer["visible"],
          "| alpha:", layer["has_alpha"],
          "| opaque_px:", layer["non_transparent_pixels"])

rgba = psdk.composite_psd(out_path)
expected = Image.new("RGBA", (W, H), (0, 0, 0, 0))
for spec in layers:
    if spec.get("visible", True):
        expected = Image.alpha_composite(expected, spec["image"])
exp = np.array(expected)
diff = np.abs(rgba.astype(np.int16) - exp.astype(np.int16))
print("composite:", rgba.shape, rgba.dtype, "max|diff|:", int(diff.max()),
      "pixels>0:", int((diff > 0).sum()))
preview = os.path.join(PROJECT, ".local", "psdkit", "test", "example_usage_composite.png")
Image.fromarray(rgba, "RGBA").save(preview)
print("wrote:", out_path)
print("wrote:", preview)
