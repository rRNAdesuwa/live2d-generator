"""Option-1 Hi-Res SeeThrough layer upgrade (2560 / 3840 canvas) with 0 model weight changes.

Why this works:
  SeeThrough V3 Group 1 already generates head/face/eye/lash/mouth/ear layers at native
  1280x1280 on the cropped head (`raw_head/*.png`), but `inference_utils.py` immediately
  downsamples them back to ~220-260px inside the 1280x1280 full-body canvas (~90% pixel loss).

This tool:
  1. Places native 1280x1280 Group 1 `raw_head/*.png` directly onto a 2560 or 3840 canvas
     via exact affine transform (zero upscaling on eyes/lashes/face/mouth).
  2. Upscales Group 0 body & hair layers (`front hair`, `back hair`, clothing, limbs) to the
     target canvas using pure-PyTorch `RealESRGAN_x4plus_anime_6B` on Voronoi color-bled RGB
     (zero dark/white halo) while preserving silky anti-aliased edges via Lanczos alpha.
  3. Upscales companion Marigold `*_depth.png` maps to match the target canvas so downstream
     `auto_rig_pipeline.py` (Marigold scarf back/front split, dot nose, 3D turn, PPU=canvas)
     runs seamlessly and exports lossless multi-page 4096x4096 Cubism texture atlases.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

try:
    import native_fast as _native_fast
except Exception:
    _native_fast = None

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ESRGAN = ROOT / "models/upscalers/RealESRGAN_x4plus_anime_6B.pth"
HEAD_TAGS = (
    "headwear", "face", "irides", "eyebrow", "eyewhite",
    "eyelash", "eyewear", "ears", "earwear", "nose", "mouth",
)
GROUP0_TAGS = (
    "front hair", "back hair", "topwear", "bottomwear", "legwear",
    "footwear", "handwear", "neck", "neckwear", "tail", "wings", "objects",
)


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat: int, num_grow_ch: int = 32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb3(self.rdb2(self.rdb1(x)))
        return out * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, num_in_ch: int = 3, num_out_ch: int = 3, scale: int = 4,
                 num_feat: int = 64, num_block: int = 6, num_grow_ch: int = 32):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat=num_feat, num_grow_ch=num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


def load_esrgan(weights_path: Path, device: str = "cuda") -> tuple[RRDBNet, torch.dtype]:
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    net = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=6, num_grow_ch=32)
    sd = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    if "params_ema" in sd:
        sd = sd["params_ema"]
    elif "params" in sd:
        sd = sd["params"]
    net.load_state_dict(sd, strict=True)
    net.eval().to(device=device, dtype=dtype)
    return net, dtype


def bleed_rgb_into_transparent(rgba: np.ndarray) -> np.ndarray:
    """Voronoi-bleed opaque edge RGB into transparent region so SR produces zero dark/white halos."""
    if _native_fast is not None:
        fast_rgb = _native_fast.voronoi_bleed_rgba(rgba, alpha_thresh=12, semi_thresh=40)
        if fast_rgb is not None:
            return fast_rgb
    rgb = rgba[..., :3].astype(np.float32)
    a = rgba[..., 3]
    mask = a > 12
    if not mask.any():
        return rgba[..., :3].copy()
    inv = (~mask).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.where(mask)
    filled = rgb.copy()
    bg = ~mask
    idx = labels[bg] - 1
    filled[bg] = rgb[ys[idx], xs[idx]]
    semi = (a > 0) & (a <= 40)
    if semi.any():
        w_s = a[semi, None].astype(np.float32) / 40.0
        filled[semi] = rgb[semi] * w_s + filled[semi] * (1.0 - w_s)
    return np.clip(filled, 0, 255).astype(np.uint8)


@torch.no_grad()
def sr_rgb_tiled(net: RRDBNet, dtype: torch.dtype, rgb_u8: np.ndarray,
                 device: str = "cuda", tile: int = 512, pad: int = 32) -> np.ndarray:
    h, w, _ = rgb_u8.shape
    out = np.zeros((h * 4, w * 4, 3), dtype=np.uint8)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, x0 = max(0, y - pad), max(0, x - pad)
            y1, x1 = min(h, y + tile + pad), min(w, x + tile + pad)
            patch = rgb_u8[y0:y1, x0:x1]
            t = torch.from_numpy(patch).to(device=device, dtype=dtype).permute(2, 0, 1).unsqueeze(0) / 255.0
            sr = net(t).clamp(0, 1).squeeze(0).permute(1, 2, 0).mul(255.0).round().to(torch.uint8).cpu().numpy()
            cy0, cx0 = (y - y0) * 4, (x - x0) * 4
            cy1 = cy0 + min(tile, h - y) * 4
            cx1 = cx0 + min(tile, w - x) * 4
            out[y * 4:(y + min(tile, h - y)) * 4, x * 4:(x + min(tile, w - x)) * 4] = sr[cy0:cy1, cx0:cx1]
    return out


def upscale_layer(
    src_path: Path,
    target_size: int,
    net: RRDBNet | None = None,
    dtype: torch.dtype = torch.float16,
    device: str = "cuda",
) -> Image.Image:
    """Upscale a 1280 RGBA layer to target_size: RealESRGAN RGB + smooth anti-aliased Lanczos alpha."""
    arr = np.asarray(Image.open(src_path).convert("RGBA"))
    h0, w0 = arr.shape[:2]
    a = arr[..., 3]
    ys, xs = np.where(a > 2)
    if xs.size == 0:
        return Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))

    margin = 16
    x0, y0 = max(0, int(xs.min()) - margin), max(0, int(ys.min()) - margin)
    x1, y1 = min(w0, int(xs.max()) + 1 + margin), min(h0, int(ys.max()) + 1 + margin)
    crop = arr[y0:y1, x0:x1]
    scale = target_size / float(w0)
    dx0, dy0 = int(round(x0 * scale)), int(round(y0 * scale))
    dx1, dy1 = int(round(x1 * scale)), int(round(y1 * scale))
    dw, dh = max(1, dx1 - dx0), max(1, dy1 - dy0)

    rgb_bled = bleed_rgb_into_transparent(crop)
    if net is not None:
        sr_rgb = sr_rgb_tiled(net, dtype, rgb_bled, device=device)
        rgb_final = np.asarray(Image.fromarray(sr_rgb, "RGB").resize((dw, dh), Image.Resampling.LANCZOS))
    else:
        rgb_final = np.asarray(Image.fromarray(rgb_bled, "RGB").resize((dw, dh), Image.Resampling.LANCZOS))

    # Keep alpha smooth & anti-aliased via Lanczos (avoids 1-bit staircase edges from SR on alpha)
    a_final = np.asarray(Image.fromarray(crop[..., 3], "L").resize((dw, dh), Image.Resampling.LANCZOS))
    rgba_crop = np.dstack([rgb_final, a_final])

    canvas = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
    canvas.paste(Image.fromarray(rgba_crop, "RGBA"), (dx0, dy0))
    return canvas


def place_native_head(
    raw_head_dir: Path,
    receipt_path: Path,
    dst_qwen_dir: Path,
    canvas_size: int,
    tags: tuple[str, ...] = HEAD_TAGS,
) -> dict[str, int]:
    """Place native Group 1 `raw_head/*.png` directly onto `canvas_size` without 1280 downsampling."""
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    base_res = float(receipt.get("resolution", 1280))
    s = canvas_size / base_res
    factor = float(receipt["group_to_body"]["scale"]) * s
    offset = [float(v) * s for v in receipt["group_to_body"]["translation"]]
    placed: dict[str, int] = {}

    def _place_one(tag: str) -> tuple[str, int] | None:
        raw_p = raw_head_dir / f"{tag}.png"
        if not raw_p.is_file():
            return None
        part = Image.open(raw_p).convert("RGBA")
        if int((np.asarray(part)[..., 3] > 16).sum()) == 0:
            return None
        aligned = part.transform(
            (canvas_size, canvas_size),
            Image.Transform.AFFINE,
            (1.0 / factor, 0, -offset[0] / factor, 0, 1.0 / factor, -offset[1] / factor),
            resample=Image.Resampling.BICUBIC,
        )
        aligned.save(dst_qwen_dir / f"{tag}.png", compress_level=4)
        return tag, int((np.asarray(aligned)[..., 3] > 16).sum())

    max_workers = min(len(tags), max(1, (os.cpu_count() or 4)))
    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for item in pool.map(_place_one, tags):
                if item is not None:
                    placed[item[0]] = item[1]
    else:
        for tag in tags:
            item = _place_one(tag)
            if item is not None:
                placed[item[0]] = item[1]
    return placed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-qwen-dir", type=Path, required=True, help="Original 1280 SeeThrough raw/splited/.../qwen dir")
    ap.add_argument("--head-refine-dir", type=Path, required=True, help="Dir containing raw_head/*.png & execution-receipt.json")
    ap.add_argument("--extra-headwear-dir", type=Path, default=None, help="Optional extra refine dir for headwear.png if empty")
    ap.add_argument("--out-qwen-dir", type=Path, required=True, help="Destination high-res qwen dir")
    ap.add_argument("--canvas-size", type=int, default=3840, choices=[2560, 3840])
    ap.add_argument("--esrgan-weights", type=Path, default=DEFAULT_ESRGAN)
    ap.add_argument("--device", default=os.environ.get("LIVE2D_HIRES_DEVICE", "cpu"))
    ap.add_argument("--no-sr", action="store_true", help="Use pure Lanczos RGB+A instead of RealESRGAN")
    args = ap.parse_args()

    args.out_qwen_dir.mkdir(parents=True, exist_ok=True)
    placed = place_native_head(
        args.head_refine_dir / "raw_head",
        args.head_refine_dir / "execution-receipt.json",
        args.out_qwen_dir,
        args.canvas_size,
    )
    if "headwear" not in placed and args.extra_headwear_dir and args.extra_headwear_dir.is_dir():
        hw_placed = place_native_head(
            args.extra_headwear_dir / "raw_head",
            args.extra_headwear_dir / "execution-receipt.json",
            args.out_qwen_dir,
            args.canvas_size,
            tags=("headwear",),
        )
        placed.update(hw_placed)

    net, dtype = None, torch.float32
    if not args.no_sr and args.esrgan_weights.is_file():
        net, dtype = load_esrgan(args.esrgan_weights, device=args.device)

    # Fallback: if ANY Group 1 head layer (e.g. eyewhite, headwear, eyebrow) came out empty in
    # raw_head/*.png, first check extra_headwear_dir/raw_head, then upscale from base 1280 src_qwen_dir!
    head_fallbacks: dict[str, str] = {}
    for tag in HEAD_TAGS:
        if placed.get(tag, 0) >= 16:
            continue
        if args.extra_headwear_dir and (args.extra_headwear_dir / "raw_head" / f"{tag}.png").is_file():
            extra_p = place_native_head(
                args.extra_headwear_dir / "raw_head",
                args.extra_headwear_dir / "execution-receipt.json",
                args.out_qwen_dir,
                args.canvas_size,
                tags=(tag,),
            )
            if extra_p.get(tag, 0) >= 16:
                placed.update(extra_p)
                head_fallbacks[tag] = f"extra_raw_head:{args.extra_headwear_dir.name}"
                continue
        sp = args.src_qwen_dir / f"{tag}.png"
        if sp.is_file():
            s_px = int((np.asarray(Image.open(sp).convert("RGBA"))[..., 3] > 16).sum())
            if s_px >= 16:
                up = upscale_layer(sp, args.canvas_size, net=net, dtype=dtype, device=args.device)
                up.save(args.out_qwen_dir / f"{tag}.png")
                placed[tag] = int((np.asarray(up)[..., 3] > 16).sum())
                head_fallbacks[tag] = "upscaled_base_1280"

    for tag in GROUP0_TAGS:
        sp = args.src_qwen_dir / f"{tag}.png"
        if not sp.is_file():
            continue
        up = upscale_layer(sp, args.canvas_size, net=net, dtype=dtype, device=args.device)
        up.save(args.out_qwen_dir / f"{tag}.png", compress_level=4)

    depth_paths = list(args.src_qwen_dir.glob("*_depth.png"))
    if depth_paths:
        def _upscale_depth(dp: Path) -> None:
            Image.open(dp).convert("L").resize((args.canvas_size, args.canvas_size), Image.Resampling.BILINEAR).save(
                args.out_qwen_dir / dp.name, compress_level=4
            )
        with ThreadPoolExecutor(max_workers=min(len(depth_paths), max(1, (os.cpu_count() or 4)))) as pool:
            list(pool.map(_upscale_depth, depth_paths))

    if net is not None:
        del net
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    print(json.dumps({"ok": True, "canvas_size": args.canvas_size, "native_head_placed": placed, "head_fallbacks": head_fallbacks}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
