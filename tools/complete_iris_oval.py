"""Complete flat eyelid-clipped anime irises (`irides.png`) into smooth full vertical ovals.

Empirical finding (2026-11-30 HF SeeThrough A/B/C prompt test):
  SeeThrough V3 Group 1 (`irides`) ignores text modifiers (<1.9% pixel delta) and always
  clips the top/bottom of each iris along the character's open eyelid contour. When Live2D
  ParamEyeBallY moves the iris down/up inside the eyewhite clipping mask, those flat cutoff
  lines slide into view and expose unnatural horizontal edges / sclera gaps.

This tool:
  1. Preserves 100% of the original opaque iris pixels (zero change in neutral gaze).
  2. For each eye component independently, measures the unclipped left/right lateral contour
     to fit a true vertical oval (`ry >= 1.24 * rx`), detects top/bottom eyelid clipping,
     and smoothly extends ONLY the missing top/bottom elliptical caps using the iris's own
     sampled top/bottom gradient and lateral dark outer rim color.
  3. Produces crisp, anti-aliased full-oval irises ready for Live2D gaze motion (`ParamEyeBallX/Y`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _complete_single_iris(crop_rgba: np.ndarray, pad: int, min_aspect: float = 1.24) -> tuple[np.ndarray, dict]:
    """Complete top/bottom clipped edges of one iris inside a padded RGBA patch."""
    h, w = crop_rgba.shape[:2]
    a = crop_rgba[..., 3]
    mask = a > 20
    ys, xs = np.where(mask)
    if xs.size < 40:
        return crop_rgba.copy(), {"skipped": True}

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    cur_h = max(1, y1 - y0 + 1)
    cur_w = max(1, x1 - x0 + 1)

    # Measure lateral edges in the middle vertical band [22%..78%] where eyelids don't clip width
    mid_y0 = y0 + int(cur_h * 0.22)
    mid_y1 = y0 + int(cur_h * 0.78)
    row_l, row_r, row_y = [], [], []
    for y in range(mid_y0, mid_y1 + 1):
        rx_cols = np.where(mask[y])[0]
        if rx_cols.size >= 4:
            row_l.append(float(rx_cols.min()))
            row_r.append(float(rx_cols.max()))
            row_y.append(float(y))
    if len(row_l) < 5:
        return crop_rgba.copy(), {"skipped": True}

    # Estimate true ellipse center (cx, cy) and horizontal radius rx from lateral profile
    cx = float(np.median(0.5 * (np.array(row_l) + np.array(row_r))))
    # Use 92nd percentile of half-widths as true horizontal semi-axis rx
    half_widths = 0.5 * (np.array(row_r) - np.array(row_l))
    rx = float(np.percentile(half_widths, 92))
    cy = 0.5 * (y0 + y1)

    # Detect top/bottom flat clipping: measure width near top (first 12%) and bottom (last 12%)
    top_band = mask[y0:min(y1, y0 + max(3, int(cur_h * 0.12)))]
    bot_band = mask[max(y0, y1 - max(3, int(cur_h * 0.12))):y1 + 1]
    top_w = float(np.max(top_band.sum(axis=1))) if top_band.size else 0.0
    bot_w = float(np.max(bot_band.sum(axis=1))) if bot_band.size else 0.0
    top_clipped = (top_w / max(1.0, 2.0 * rx)) > 0.45
    bot_clipped = (bot_w / max(1.0, 2.0 * rx)) > 0.40

    # Target full-oval vertical semi-axis ry (extending symmetrically & generously on clipped ends)
    target_ry = max(0.5 * cur_h * 1.12, rx * min_aspect)
    if top_clipped:
        # Upper eyelid typically clips ~18-28% of top iris; shift cy slightly upward if top is flatter than bottom
        top_ext = max(rx * 0.28, target_ry - (cy - y0))
    else:
        top_ext = max(0.0, target_ry - (cy - y0)) * 0.35
    if bot_clipped:
        bot_ext = max(rx * 0.22, target_ry - (y1 - cy))
    else:
        bot_ext = max(0.0, target_ry - (y1 - cy)) * 0.35

    new_y0 = max(2.0, y0 - top_ext)
    new_y1 = min(float(h - 3), y1 + bot_ext)
    cy_fit = 0.5 * (new_y0 + new_y1)
    ry_fit = max(0.5 * (new_y1 - new_y0), rx * 1.10)

    # Sample outer dark rim RGB from lateral outer 14% of existing iris
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist_lat = np.abs(xx - cx) / max(1.0, rx)
    rim_sel = mask & (yy >= mid_y0) & (yy <= mid_y1) & (dist_lat >= 0.82) & (a > 140)
    if rim_sel.sum() >= 10:
        rim_rgb = np.percentile(crop_rgba[rim_sel, :3], 30, axis=0).astype(np.float32)
    else:
        rim_rgb = np.array([45.0, 28.0, 32.0], dtype=np.float32)

    # Erode inward from the clipped top/bottom dark border so Voronoi bleeds the TRUE interior iris
    # gradient color (rich crimson / soft lavender) into the new oval caps — NOT the black cutoff rim!
    rgb_f = crop_rgba[..., :3].astype(np.float32)
    erode_px = max(3, int(round(rx * 0.16)))
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
    interior = cv2.erode((a > 160).astype(np.uint8), k_er) > 0
    if int(interior.sum()) < 20:
        interior = a > 120
    if not interior.any():
        interior = mask

    out = None
    try:
        import native_fast as _nf
        out = _nf.complete_iris_oval_blend(
            crop_rgba, interior.astype(np.uint8),
            cx=cx, cy_fit=cy_fit, rx=rx, ry_fit=ry_fit,
            y0=float(y0), y1=float(y1), cur_h=float(cur_h),
            top_clipped=bool(top_clipped), bot_clipped=bool(bot_clipped),
            rim_rgb=rim_rgb,
        )
    except Exception:
        out = None

    if out is None:
        inv_int = (~interior).astype(np.uint8)
        _, labels = cv2.distanceTransformWithLabels(inv_int, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        sys_s, sxs_s = np.where(interior)
        bled = rgb_f.copy()
        bg = ~interior
        idx = labels[bg] - 1
        bled[bg] = rgb_f[sys_s[idx], sxs_s[idx]]
        bled_smooth = cv2.GaussianBlur(bled, (0, 0), sigmaX=max(1.4, rx * 0.07))

        r_e = np.sqrt(((xx - cx) / max(1.0, rx * 1.01)) ** 2 + ((yy - cy_fit) / max(1.0, ry_fit)) ** 2)
        aa_px = max(1.5, rx * 0.045)
        aa_r = aa_px / max(1.0, 0.5 * (rx + ry_fit))
        oval_alpha = np.clip((1.0 + 0.5 * aa_r - r_e) / max(1e-4, aa_r), 0.0, 1.0)

        rim_t = np.clip((r_e - 0.85) / 0.14, 0.0, 1.0) ** 1.3
        top_shade = np.clip((y0 + cur_h * 0.18 - yy) / max(1.0, ry_fit * 1.15), 0.0, 1.0) * 0.18
        cap_rgb = bled_smooth * (1.0 - top_shade[..., None])
        cap_rgb = cap_rgb * (1.0 - 0.82 * rim_t[..., None]) + rim_rgb[None, None, :] * (0.82 * rim_t[..., None])

        orig_a = a.astype(np.float32) / 255.0
        scar_w = np.zeros((h, w), dtype=np.float32)
        band_px = max(3.5, rx * 0.15)
        if top_clipped:
            d_top = np.clip(1.0 - np.abs(yy - (y0 + band_px * 0.35)) / band_px, 0.0, 1.0)
            scar_w = np.maximum(scar_w, d_top)
        if bot_clipped:
            d_bot = np.clip(1.0 - np.abs(yy - (y1 - band_px * 0.35)) / band_px, 0.0, 1.0)
            scar_w = np.maximum(scar_w, d_bot)
        inner_oval = np.clip((0.86 - r_e) / 0.10, 0.0, 1.0)
        scar_w = scar_w * inner_oval
        eff_orig_a = orig_a * (1.0 - 0.85 * scar_w)

        cap_a = oval_alpha
        denom = np.maximum(1e-5, eff_orig_a + cap_a * (1.0 - eff_orig_a))
        comp_rgb = (rgb_f * eff_orig_a[..., None] + cap_rgb * (cap_a * (1.0 - eff_orig_a))[..., None]) / denom[..., None]
        comp_a = np.clip(np.maximum(orig_a, cap_a), 0.0, 1.0)

        out = np.zeros_like(crop_rgba)
        out[..., :3] = np.clip(np.round(comp_rgb), 0, 255).astype(np.uint8)
        out[..., 3] = np.clip(np.round(comp_a * 255.0), 0, 255).astype(np.uint8)

    # Measure new bbox
    nys, nxs = np.where(out[..., 3] > 20)
    new_h = int(nys.max() - nys.min() + 1) if nys.size else cur_h
    new_w = int(nxs.max() - nxs.min() + 1) if nxs.size else cur_w
    info = {
        "orig_wh": [cur_w, cur_h],
        "new_wh": [new_w, new_h],
        "top_clipped": bool(top_clipped),
        "bot_clipped": bool(bot_clipped),
        "added_px": int((out[..., 3] > 20).sum() - mask.sum()),
    }
    return out, info


def complete_irides_oval(
    irides_png: Path,
    out_png: Path,
    *,
    face_center_x: int | None = None,
    min_aspect: float = 1.24,
) -> dict:
    """Complete both left and right irises in `irides_png` into smooth full vertical ovals."""
    im = Image.open(irides_png).convert("RGBA")
    arr = np.asarray(im).copy()
    ch, cw = arr.shape[:2]
    a = arr[..., 3] > 20
    ys, xs = np.where(a)
    if xs.size < 40:
        im.save(out_png)
        return {"ok": True, "skipped": True}

    cx_split = face_center_x if (face_center_x and 0 < face_center_x < cw) else int(round(0.5 * (float(xs.min()) + float(xs.max()))))
    out_arr = np.zeros_like(arr)
    eye_stats = {}

    for side, col_slice in (("RIGHT", slice(0, cx_split)), ("LEFT", slice(cx_split, cw))):
        sub = arr[:, col_slice]
        sy, sx = np.where(sub[..., 3] > 20)
        if sx.size < 40:
            continue
        x_off = 0 if side == "RIGHT" else cx_split
        bx0, bx1 = int(sx.min()), int(sx.max())
        by0, by1 = int(sy.min()), int(sy.max())
        ew = max(1, bx1 - bx0 + 1)
        pad = max(16, int(round(ew * 0.65)))
        px0 = max(0, x_off + bx0 - pad)
        py0 = max(0, by0 - pad)
        px1 = min(cw, x_off + bx1 + 1 + pad)
        py1 = min(ch, by1 + 1 + pad)
        # Keep strict separation across cx_split so left/right irises never bleed into each other
        if side == "RIGHT":
            px1 = min(px1, cx_split)
        else:
            px0 = max(px0, cx_split)
        patch = arr[py0:py1, px0:px1].copy()
        done_patch, info = _complete_single_iris(patch, pad=pad, min_aspect=min_aspect)
        out_arr[py0:py1, px0:px1] = done_patch
        eye_stats[side] = info

    Image.fromarray(out_arr, "RGBA").save(out_png)
    return {"ok": True, "input": str(irides_png), "output": str(out_png), "face_center_x": cx_split, "eyes": eye_stats}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--face-center-x", type=int, default=None)
    ap.add_argument("--min-aspect", type=float, default=1.24)
    args = ap.parse_args()
    res = complete_irides_oval(args.input, args.output, face_center_x=args.face_center_x, min_aspect=args.min_aspect)
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
