"""Detect and trim SeeThrough face.png scalp over-painting that protrudes past front_hair over back_hair.

Why this happens:
  SeeThrough often inpaints a full bald dome on face.png extending up to the crown and wider than
  front_hair.png (when crown/temple hair shell pixels belong to back_hair.png). In standard Live2D
  layer order (back_hair -> face -> front_hair), those protruding scalp pixels cover back_hair and
  create a visible skin halo/band above the bangs at neutral and large exposed scalp patches during
  ParamAngleX/Y head turns.

Safe, cross-character native alpha trimming rule:
  - Never modifies pixels below eye level (cheeks, jaw, chin remain 100% untouched).
  - Never removes genuinely bare forehead pixels (where back_hair has no alpha).
  - Above eye level, constructs the row-wise filled hull of front_hair (preserving normal gaps
    between bangs!), erodes its outer/top margin slightly by `inward_margin_px` for head-turn
    clearance, and smoothly feathers out face pixels that lie outside that safe hull while sitting
    over back_hair (i.e. pixels that belong to hair in the original illustration).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def trim_face_scalp(
    face_png: Path,
    front_hair_png: Path,
    back_hair_png: Path,
    output_png: Path,
    eyebrow_png: Path | None = None,
    eyewhite_png: Path | None = None,
    inward_margin_px: int = 8,
    top_cap_ratio: float = 0.36,
    feather_px: float = 3.0,
    preview_png: Path | None = None,
) -> dict:
    face = np.asarray(Image.open(face_png).convert("RGBA")).copy()
    hf = np.asarray(Image.open(front_hair_png).convert("RGBA"))
    hb = np.asarray(Image.open(back_hair_png).convert("RGBA"))
    h, w = face.shape[:2]

    fa = face[..., 3]
    hfa = hf[..., 3]
    hba = hb[..., 3]

    face_ys, face_xs = np.where(fa > 20)
    if len(face_ys) == 0:
        raise ValueError(f"face_png is empty: {face_png}")
    y_face_top, y_face_bot = int(face_ys.min()), int(face_ys.max())
    x_face_l, x_face_r = int(face_xs.min()), int(face_xs.max())

    # Determine anatomical eye / brow rows
    y_ew_top = None
    if eyewhite_png and eyewhite_png.exists():
        ew = np.asarray(Image.open(eyewhite_png).convert("RGBA"))[..., 3]
        ew_ys = np.where(ew > 20)[0]
        if len(ew_ys):
            y_ew_top = int(ew_ys.min())

    y_brow_top = None
    y_brow_bot = None
    if eyebrow_png and eyebrow_png.exists():
        br = np.asarray(Image.open(eyebrow_png).convert("RGBA"))[..., 3]
        br_ys = np.where(br > 20)[0]
        if len(br_ys):
            y_brow_top, y_brow_bot = int(br_ys.min()), int(br_ys.max())

    if y_ew_top is None:
        y_ew_top = (y_brow_bot + 6) if y_brow_bot is not None else int(y_face_top + 0.52 * (y_face_bot - y_face_top))
    if y_brow_top is None:
        y_brow_top = max(y_face_top, y_ew_top - int(0.24 * (y_face_bot - y_ew_top)))
    if y_brow_bot is None:
        y_brow_bot = min(y_ew_top - 2, y_brow_top + 14)

    face_h_lower = max(24, y_face_bot - y_ew_top)
    # Safe upper forehead cap above brow: bang gaps live near brow..mid-forehead; above that is dense crown hair
    y_forehead_cap = int(round(y_brow_top - top_cap_ratio * face_h_lower))

    # Row-wise horizontal span hull of front_hair (preserves gaps between bangs!)
    hf_mask = (hfa > 48).astype(np.uint8)
    hf_hull = np.zeros((h, w), dtype=np.uint8)
    hf_ys_all = np.where(hf_mask.any(axis=1))[0]
    y_hf_top = int(hf_ys_all.min()) if len(hf_ys_all) else y_brow_top
    for y in range(max(0, y_face_top - 10), min(h, y_ew_top + 16)):
        xs = np.where(hf_mask[y] > 0)[0]
        if len(xs) >= 2:
            hf_hull[y, xs.min():xs.max() + 1] = 1

    # Smooth hull slightly then erode inward by `inward_margin_px` so head turns never expose scalp
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    hf_hull = cv2.morphologyEx(hf_hull, cv2.MORPH_CLOSE, k_close)
    if inward_margin_px > 0:
        ks = 2 * inward_margin_px + 1
        k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
        hf_safe = cv2.erode(hf_hull, k_erode)
    else:
        hf_safe = hf_hull.copy()

    # Cap crown top with a natural rounded forehead arch (higher at center for bang gaps,
    # smoothly curving down at temples so ±30° head turns never expose temple corners!)
    y_crown_limit = max(y_forehead_cap, y_hf_top + max(12, inward_margin_px * 2))
    face_cx = 0.5 * (x_face_l + x_face_r)
    face_hw = max(20.0, 0.5 * (x_face_r - x_face_l))
    arch_drop = max(14.0, 0.36 * (y_brow_bot - y_crown_limit))

    # Back-hair coverage (dilate slightly by 4px so feather reaches cleanly behind back_hair border)
    hb_mask = (hba > 32).astype(np.uint8)
    hb_cov = cv2.dilate(hb_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    # Measure pre-trim scalp protrusion OUTSIDE front_hair hull over back_hair
    exposed_before_px = int(((fa[:y_ew_top] > 20) & (hf_hull[:y_ew_top] == 0) & (hba[:y_ew_top] > 128)).sum())

    native_res = None
    try:
        import native_fast as _nf
        native_res = _nf.trim_face_scalp_rgba(
            face, hf_safe, hb_cov,
            face_cx=face_cx, face_hw=face_hw, y_crown_limit=float(y_crown_limit),
            arch_drop=arch_drop, y_brow_bot=y_brow_bot, y_ew_top=y_ew_top,
            feather_px=float(feather_px),
        )
    except Exception:
        native_res = None

    if native_res is not None:
        trimmed, trimmed_px = native_res
        new_a = trimmed[..., 3]
    else:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx_face = np.clip((xx - face_cx) / face_hw, -1.5, 1.5)
        y_arch_limit = y_crown_limit + arch_drop * (nx_face ** 2)
        hf_safe[yy < y_arch_limit] = 0

        keep_upper = np.ones((h, w), dtype=np.float32)
        remove_bin = ((hb_cov > 0) & (hf_safe == 0) & (yy < y_ew_top + 2)).astype(np.uint8)

        if feather_px > 0.5:
            dist_out = cv2.distanceTransform(1 - remove_bin, cv2.DIST_L2, 5)
            keep_upper = np.clip(dist_out / float(feather_px), 0.0, 1.0)
            keep_upper = cv2.GaussianBlur(keep_upper, (0, 0), sigmaX=max(0.8, feather_px * 0.45))

        cheek_blend = _smoothstep(float(y_brow_bot - 4), float(y_ew_top + 4), yy)
        final_keep = np.maximum(keep_upper, cheek_blend)

        trimmed = face.copy()
        new_a = np.round(fa.astype(np.float32) * final_keep).astype(np.uint8)
        trimmed[..., 3] = new_a
        trimmed[new_a == 0, :3] = 0
        trimmed_px = int(((fa > 20) & (new_a <= 20)).sum())

    output_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(trimmed, mode="RGBA").save(output_png, compress_level=4)

    exposed_after_px = int(((new_a[:y_ew_top] > 20) & (hf_hull[:y_ew_top] == 0) & (hba[:y_ew_top] > 128)).sum())

    t_ys, t_xs = np.where(new_a > 20)
    bbox_before = [x_face_l, y_face_top, x_face_r, y_face_bot]
    bbox_after = [int(t_xs.min()), int(t_ys.min()), int(t_xs.max()), int(t_ys.max())] if len(t_xs) else None

    result = {
        "status": "trimmed" if trimmed_px > 0 else "unchanged",
        "source_face": str(face_png),
        "source_face_sha256": sha256_file(face_png),
        "output_face": str(output_png),
        "output_face_sha256": sha256_file(output_png),
        "params": {
            "inward_margin_px": inward_margin_px,
            "top_cap_ratio": top_cap_ratio,
            "feather_px": feather_px,
        },
        "anatomy": {
            "y_brow": [y_brow_top, y_brow_bot],
            "y_ew_top": y_ew_top,
            "y_chin": y_face_bot,
            "y_hf_top": y_hf_top,
            "y_crown_limit": y_crown_limit,
        },
        "exposed_scalp_before_px": exposed_before_px,
        "exposed_scalp_after_px": exposed_after_px,
        "trimmed_px": trimmed_px,
        "bbox_before": bbox_before,
        "bbox_after": bbox_after,
    }

    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        cx = int(0.5 * (x_face_l + x_face_r))
        box = (max(0, cx - 180), max(0, y_face_top - 40), min(w, cx + 180), min(h, y_face_bot + 60))

        def comp(face_arr, hf_shift_x=0):
            bg = Image.new("RGBA", (w, h), (36, 42, 52, 255))
            bg.alpha_composite(Image.fromarray(hb, "RGBA"))
            bg.alpha_composite(Image.fromarray(face_arr, "RGBA"))
            hf_im = Image.fromarray(hf, "RGBA")
            if hf_shift_x != 0:
                shifted = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                shifted.paste(hf_im, (hf_shift_x, 0))
                hf_im = shifted
            bg.alpha_composite(hf_im)
            return bg.crop(box).convert("RGB").resize((320, 320), Image.Resampling.LANCZOS)

        def solo(arr):
            bg = Image.new("RGBA", (w, h), (36, 42, 52, 255))
            bg.alpha_composite(Image.fromarray(arr, "RGBA"))
            return bg.crop(box).convert("RGB").resize((320, 320), Image.Resampling.LANCZOS)

        tiles = [
            ("Before: face.png solo", solo(face)),
            ("After: face_trimmed solo", solo(trimmed)),
            ("Before: neutral comp", comp(face, 0)),
            ("After: neutral comp", comp(trimmed, 0)),
            ("Before: front_hair -10px", comp(face, -10)),
            ("After: front_hair -10px", comp(trimmed, -10)),
            ("Before: front_hair +10px", comp(face, +10)),
            ("After: front_hair +10px", comp(trimmed, +10)),
        ]
        cols, rows = 4, 2
        cw, ch, hdr = 320, 320, 26
        sheet = Image.new("RGB", (cols * cw, rows * (ch + hdr)), (18, 20, 26))
        draw = ImageDraw.Draw(sheet)
        for i, (lab, im) in enumerate(tiles):
            r, c = divmod(i, cols)
            x0, y0 = c * cw, r * (ch + hdr)
            draw.text((x0 + 8, y0 + 6), lab, fill=(240, 242, 248))
            sheet.paste(im, (x0, y0 + hdr))
        sheet.save(preview_png)
        result["preview_png"] = str(preview_png)

    return result


def main():
    ap = argparse.ArgumentParser(description="Trim SeeThrough face.png scalp protrusion over back_hair.")
    ap.add_argument("--face", required=True, type=Path)
    ap.add_argument("--front-hair", required=True, type=Path)
    ap.add_argument("--back-hair", required=True, type=Path)
    ap.add_argument("--eyebrow", type=Path, default=None)
    ap.add_argument("--eyewhite", type=Path, default=None)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--inward-margin", type=int, default=8)
    ap.add_argument("--top-cap-ratio", type=float, default=0.36)
    ap.add_argument("--feather", type=float, default=3.0)
    ap.add_argument("--preview", type=Path, default=None)
    args = ap.parse_args()

    res = trim_face_scalp(
        face_png=args.face,
        front_hair_png=args.front_hair,
        back_hair_png=args.back_hair,
        output_png=args.output,
        eyebrow_png=args.eyebrow,
        eyewhite_png=args.eyewhite,
        inward_margin_px=args.inward_margin,
        top_cap_ratio=args.top_cap_ratio,
        feather_px=args.feather,
        preview_png=args.preview,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
