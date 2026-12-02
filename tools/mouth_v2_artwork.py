"""Painterly anime Live2D mouth artwork (v2) + character-native skinned upper/lower lip extractor.

Inspired by public Live2D Cubism official tutorials and painterly anime illustration conventions
(Hiyori / Mao-style layered structure — 100% original procedural brushwork, zero copied pixels):
  DrawOrder bottom -> top:
    1. Native_face
    2. MouthV2_inner        (luminous watercolor coral-rose oral cavity; Cubism Clipping Mask)
    3. MouthV2_tongue       (airy peach-sakura watercolor tongue with soft brush sheen; clipped)
    4. MouthV2_teeth_upper  (warm ivory teeth with tapered G-pen bottom contour; clipped)
    5. MouthV2_lip_lower    (character-matched feathered lower skin + G-pen tapered lip + watercolor gloss + specular droplets)
    6. MouthV2_lip_upper    (character-matched feathered upper skin + G-pen calligraphic upper lip + soft corner shade)

At ParamMouthOpenY = 0, upper and lower skinned lips meet seamlessly on the closed mouth curve
while their feathered skin skirts completely occlude the collapsed cavity — zero opacity popping,
zero skin color mismatch.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image

MouthKind = Literal["normal", "canine", "shark", "vampire"]

CANON_SIZE = 512
CANON_CX = 256.0
CANON_CY = 256.0
CANON_HW = 128.0


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _painterly_brush_field(h: int, w: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic organic watercolor/G-pen brush fields in [-1, 1]:
      - broad_stroke: soft horizontal painterly brush variation (watercolor wash feel)
      - fine_grain  : subtle organic hand-drawn nib pressure micro-variation
    """
    rng = np.random.default_rng(seed)
    # Coarse anisotropic horizontal brush strokes (stretched 3.5:1 horizontally like real lip brush sweeps)
    c_grid = rng.standard_normal((max(8, h // 28), max(8, w // 96))).astype(np.float32)
    broad = cv2.resize(c_grid, (w, h), interpolation=cv2.INTER_CUBIC)
    broad = cv2.GaussianBlur(broad, (0, 0), sigmaX=14.0, sigmaY=5.0)
    broad = broad / (np.max(np.abs(broad)) + 1e-6)

    # Fine nib-pressure / watercolor paper grain
    f_grid = rng.standard_normal((max(16, h // 10), max(16, w // 18))).astype(np.float32)
    fine = cv2.resize(f_grid, (w, h), interpolation=cv2.INTER_CUBIC)
    fine = cv2.GaussianBlur(fine, (0, 0), sigmaX=3.5, sigmaY=2.2)
    fine = fine / (np.max(np.abs(fine)) + 1e-6)
    return broad, fine


def _eval_lip_curves_canon(nx: np.ndarray, open_y: float = 1.0, form: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Return canonical (y_upper, y_lower) offsets relative to CANON_CY for normalized x in [-1, 1]."""
    ax = np.clip(np.abs(nx), 0.0, 1.0)
    # Soft superelliptical dome (exponent 0.44 on 1-ax^2): vertical-tangent rounded anime corners
    # (NO hexagonal plateau, NO sharp < > needle corners when paired with corner-dense lip mesh!).
    dome_upper = np.power(np.maximum(0.0, 1.0 - ax * ax), 0.45)
    dome_lower = np.power(np.maximum(0.0, 1.0 - np.power(ax, 2.1)), 0.44)

    # Closed mouth curve baseline:
    #   - When closed (open_y=0): cute classic anime smile (form=+1 -> corners lift -18, form=-1 -> +18).
    #   - As mouth opens (open_y->1): soften corner lift (-18 -> -8) so open_smile keeps a high,
    #     youthful arched upper lip instead of a low/flat smug grin.
    smile_lift = (-18.0 * (1.0 - 0.55 * open_y)) * form
    neutral_arch = -2.5
    y_closed = neutral_arch * (1.0 - ax * ax) + smile_lift * (ax ** 1.65)

    # Lifted, youthful anime opening heights (upper lip lifts cleanly on neutral & smile; soft round O on pout)
    up_amp = (64.0 + 4.0 * form - 6.0 * max(0.0, -form)) * open_y
    lo_amp = (68.0 + 10.0 * form - 6.0 * max(0.0, -form)) * open_y

    y_upper = y_closed - up_amp * dome_upper
    y_lower = y_closed + lo_amp * dome_lower
    return y_upper, y_lower


def render_v2_mouth_interiors(kind: MouthKind = "normal", size: int = CANON_SIZE) -> dict[str, Image.Image]:
    """Render supersampled 512x512 painterly anime mouth interior layers (100% original brushwork):
      - mouth_inner : luminous coral-cherry watercolor cavity (Cubism Clipping Mask)
      - tongue      : airy peach-sakura watercolor tongue with soft brush highlights (clipped)
      - teeth_upper : warm ivory teeth with delicate G-pen bottom contour (clipped)
    """
    ss = size * 2  # 2x supersampled (1024 -> 512)
    scale = ss / float(CANON_SIZE)
    cx = CANON_CX * scale
    cy = CANON_CY * scale
    hw = CANON_HW * scale

    yy, xx = np.mgrid[0:ss, 0:ss].astype(np.float32)
    nx = (xx - cx) / hw
    dy = (yy - cy) / scale
    ax = np.abs(nx)

    broad, fine = _painterly_brush_field(ss, ss, seed=107)
    y_up, y_lo = _eval_lip_curves_canon(nx, open_y=1.0, form=0.15)

    # 1. MOUTH_INNER: luminous watercolor coral-rose cavity (Hiyori/Mao airy warmth, not muddy maroon!)
    inside_x = 1.0 - _smoothstep(0.985, 1.015, ax)
    inside_top = _smoothstep(-1.4, 1.4, dy - y_up)
    inside_bot = _smoothstep(-1.4, 1.4, y_lo - dy)
    cavity_a = inside_x * inside_top * inside_bot

    span = np.maximum(1.0, y_lo - y_up)
    v = np.clip((dy - y_up) / span, 0.0, 1.0)
    r_center = np.sqrt((nx * 0.86) ** 2 + ((v - 0.62) * 1.12) ** 2)

    # Luminous Japanese anime oral palette:
    #   Upper cast shadow : warm cherry-rose #A84A54 (168, 74, 84)
    #   Mid cavity wash   : warm coral-rose  #D46870 (212, 104, 112)
    #   Lower warm bounce : soft peach-coral #E78D90 (231, 141, 144)
    c_top = np.array([164.0, 72.0, 82.0], dtype=np.float32)
    c_mid = np.array([212.0, 104.0, 112.0], dtype=np.float32)
    c_bot = np.array([232.0, 144.0, 146.0], dtype=np.float32)

    # Slight organic brush-stroke modulation of gradient transition
    v_brush = np.clip(v + 0.035 * broad + 0.012 * fine, 0.0, 1.0)
    t1 = _smoothstep(0.0, 0.42, v_brush)[..., None]
    t2 = _smoothstep(0.40, 0.94, v_brush)[..., None]
    oral_rgb = c_top * (1.0 - t1) + c_mid * t1
    oral_rgb = oral_rgb * (1.0 - t2) + c_bot * t2

    # Soft vignette toward upper corners + subtle watercolor brush texture
    corner_shade = 1.0 - 0.14 * _smoothstep(0.58, 1.08, r_center)[..., None]
    brush_tint = 1.0 + 0.035 * broad[..., None] + 0.012 * fine[..., None]
    oral_rgb = np.clip(oral_rgb * corner_shade * brush_tint, 0, 255)

    inner_rgba = np.zeros((ss, ss, 4), dtype=np.uint8)
    inner_rgba[..., :3] = oral_rgb.astype(np.uint8)
    inner_rgba[..., 3] = np.clip(cavity_a * 255.0, 0, 255).astype(np.uint8)

    # 2. TONGUE: airy peach-sakura watercolor tongue (soft feathered top transition, painterly sheen, ZERO hard black box!)
    tongue_top_center = 16.0
    mound_arch = (
        23.0 * (ax ** 2)
        - 7.5 * np.exp(-((ax - 0.30) / 0.25) ** 2)
        + 2.8 * np.exp(-((ax / 0.17) ** 2))
        + 1.2 * broad  # gentle hand-painted edge wobble
    )
    y_tongue_top = tongue_top_center + mound_arch
    tongue_w_mask = 1.0 - _smoothstep(0.84, 1.02, ax)
    # Soft watercolor edge (3.2px transition) like Hiyori/Mao painted tongue!
    tongue_top_mask = _smoothstep(-3.0, 3.2, dy - y_tongue_top)
    tongue_bot_mask = 1.0 - _smoothstep(142.0, 152.0, dy)
    tongue_a = tongue_w_mask * tongue_top_mask * tongue_bot_mask

    tv = np.clip((dy - y_tongue_top) / 86.0, 0.0, 1.0)
    tv_b = np.clip(tv + 0.03 * broad, 0.0, 1.0)
    # Luminous sakura-peach watercolor palette:
    #   Lit top crest  : #FFB9B2 (255, 185, 178)
    #   Soft body      : #FA9B9B (250, 155, 155)
    #   Warm base      : #E47B84 (228, 123, 132)
    tg_hi = np.array([255.0, 188.0, 182.0], dtype=np.float32)
    tg_mid = np.array([250.0, 154.0, 154.0], dtype=np.float32)
    tg_lo = np.array([226.0, 120.0, 130.0], dtype=np.float32)
    tt1 = _smoothstep(0.0, 0.38, tv_b)[..., None]
    tt2 = _smoothstep(0.38, 0.96, tv_b)[..., None]
    tg_rgb = tg_hi * (1.0 - tt1) + tg_mid * tt1
    tg_rgb = tg_rgb * (1.0 - tt2) + tg_lo * tt2

    # Gentle central cleft + painterly soft specular brush highlights on left/right tongue mounds
    cleft = np.exp(-((nx / 0.12) ** 2)) * _smoothstep(0.04, 0.25, tv) * (1.0 - _smoothstep(0.35, 0.68, tv))
    tg_rgb = tg_rgb * (1.0 - 0.08 * cleft[..., None])
    # Diagonal painterly highlight strokes (slightly asymmetric like hand-brushed anime art)
    hl_l = np.exp(-(((nx + 0.28 + 0.12 * tv) / 0.20) ** 2)) * np.exp(-(((tv - 0.16) / 0.10) ** 2))
    hl_r = np.exp(-(((nx - 0.24 - 0.08 * tv) / 0.16) ** 2)) * np.exp(-(((tv - 0.19) / 0.09) ** 2))
    sheen = np.clip(hl_l * 0.95 + hl_r * 0.75, 0.0, 1.0)
    tg_rgb = np.clip(tg_rgb + np.array([26.0, 22.0, 20.0]) * (0.65 * sheen[..., None]), 0, 255)
    # Delicate warm watercolor rim wash (no dark stroke!)
    rim_wash = np.exp(-(((dy - y_tongue_top - 2.0) / 4.0) ** 2))
    tg_rgb = np.clip(tg_rgb * (1.0 - 0.09 * rim_wash[..., None]) * (1.0 + 0.025 * broad[..., None]), 0, 255)

    tongue_rgba = np.zeros((ss, ss, 4), dtype=np.uint8)
    tongue_rgba[..., :3] = tg_rgb.astype(np.uint8)
    tongue_rgba[..., 3] = np.clip(tongue_a * 255.0, 0, 255).astype(np.uint8)

    # 3. TEETH_UPPER: warm ivory with delicate hand-drawn G-pen bottom contour (subtle slim anime rim!)
    teeth_base_y = -34.5 - 9.0 * (ax ** 2.0) + 0.35 * fine
    if kind == "normal":
        y_teeth_bot = teeth_base_y
    elif kind == "canine":
        # Cute little anime yaeba fang on viewer-right side (nx ≈ +0.44), smoothly organic tip
        fang = 12.5 * np.power(np.maximum(0.0, 1.0 - np.abs(nx - 0.43) / 0.13), 1.42)
        y_teeth_bot = teeth_base_y + fang
    elif kind == "vampire":
        fang_r = 13.5 * np.power(np.maximum(0.0, 1.0 - np.abs(nx - 0.44) / 0.12), 1.32)
        fang_l = 13.5 * np.power(np.maximum(0.0, 1.0 - np.abs(nx + 0.44) / 0.12), 1.32)
        y_teeth_bot = teeth_base_y + np.maximum(fang_l, fang_r)
    elif kind == "shark":
        tooth_period = 0.27
        phase = ((nx + 0.135) % tooth_period) / tooth_period
        tri = 1.0 - np.abs(phase * 2.0 - 1.0)
        env = 1.0 - _smoothstep(0.74, 0.96, ax)
        y_teeth_bot = teeth_base_y - 2.5 + 13.0 * np.power(tri, 1.15) * env
    else:
        raise ValueError(f"Unknown mouth kind: {kind}")

    teeth_w_mask = 1.0 - _smoothstep(0.92, 1.05, ax)
    teeth_top_mask = _smoothstep(-108.0, -100.0, dy)
    teeth_bot_mask = _smoothstep(-1.4, 1.4, y_teeth_bot - dy)
    teeth_a = teeth_w_mask * teeth_top_mask * teeth_bot_mask

    # Warm translucent ivory enamel + soft coral-cream upper lip cast shadow
    tv_teeth = np.clip((dy - (y_up - 4.0)) / np.maximum(12.0, (y_teeth_bot - (y_up - 4.0))), 0.0, 1.0)
    t_sh = np.array([240.0, 218.0, 216.0], dtype=np.float32)
    t_wh = np.array([255.0, 253.0, 251.0], dtype=np.float32)
    w_blend = _smoothstep(0.0, 0.46, tv_teeth + 0.02 * broad)[..., None]
    teeth_rgb = t_sh * (1.0 - w_blend) + t_wh * w_blend

    # G-pen calligraphic bottom contour (like Mao's upper teeth!):
    # delicate thin warm cocoa-rose line (#854B48), ultra-airy near center, gently crisp toward sides/fangs
    line_w = 1.7 + 1.1 * _smoothstep(0.25, 0.85, ax) + 0.25 * fine
    edge_dist = np.abs(dy - (y_teeth_bot - 0.6))
    gpen_teeth = np.exp(-((edge_dist / np.maximum(0.8, line_w * 0.65)) ** 2))
    gpen_alpha = (0.34 + 0.34 * _smoothstep(0.18, 0.78, ax)) * gpen_teeth
    if kind in ("canine", "vampire", "shark"):
        # Make fang/sawtooth tips read extra crisp with G-pen accent
        gpen_alpha = np.maximum(gpen_alpha, 0.55 * gpen_teeth)
    gpen_color = np.array([128.0, 68.0, 66.0], dtype=np.float32)
    teeth_rgb = np.clip(teeth_rgb * (1.0 - gpen_alpha[..., None]) + gpen_color * gpen_alpha[..., None], 0, 255)

    teeth_rgba = np.zeros((ss, ss, 4), dtype=np.uint8)
    teeth_rgba[..., :3] = teeth_rgb.astype(np.uint8)
    teeth_rgba[..., 3] = np.clip(teeth_a * 255.0, 0, 255).astype(np.uint8)

    def down(arr: np.ndarray) -> Image.Image:
        return Image.fromarray(arr, mode="RGBA").resize((size, size), Image.Resampling.LANCZOS)

    return {
        "mouth_inner": down(inner_rgba),
        "tongue": down(tongue_rgba),
        "teeth_upper": down(teeth_rgba),
    }


def apply_resolution_adaptive_blur(
    img: Image.Image,
    px_per_canon: float,
    blur_strength: float = 0.36,
    blur_alpha: bool = True,
) -> Image.Image:
    """Adaptively soften a 512x512 canonical mouth texture to match the target character's canvas resolution.

    When a high-res 512px mouth texture is mapped onto a small mouth on a 1280px full-body canvas
    (e.g. ~20px wide, down_ratio ~12x), overly sharp synthetic lines clash with the softer painterly
    antialiased pixels of the surrounding SeeThrough face/eyes. Premultiplied-alpha Gaussian softening
    proportional to `1 / px_per_canon` blends the mouth seamlessly into any character resolution
    without dark fringe halos.
    """
    if px_per_canon <= 0.0 or blur_strength <= 0.0:
        return img
    down_ratio = 1.0 / float(px_per_canon)  # canonical pixels per target canvas pixel
    sigma = float(np.clip(blur_strength * down_ratio, 0.45, 4.2))
    rgba_u8 = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    try:
        import native_fast as _nf
        fast_out = _nf.premul_gaussian_blur_rgba(rgba_u8, sigma=sigma, blur_alpha=blur_alpha)
        if fast_out is not None:
            return Image.fromarray(fast_out, mode="RGBA")
    except Exception:
        pass
    arr = rgba_u8.astype(np.float32)
    rgb = arr[..., :3]
    a = arr[..., 3:4] / 255.0

    # Premultiplied-alpha blur MUST divide by blurred alpha (never raw alpha!)
    # so sharp alpha cuts (like lip seam borders) never darken into gray lines!
    premul = rgb * a
    premul_b = cv2.GaussianBlur(premul, (0, 0), sigmaX=sigma, sigmaY=sigma)
    a_blurred = cv2.GaussianBlur(a[..., 0], (0, 0), sigmaX=sigma, sigmaY=sigma)[..., None]

    denom = np.maximum(a_blurred, 1e-4)
    rgb_out = np.where(a_blurred > 1e-3, premul_b / denom, rgb)
    a_out = a_blurred if blur_alpha else a
    out = np.zeros_like(arr, dtype=np.uint8)
    out[..., :3] = np.clip(np.round(rgb_out), 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(np.round(a_out[..., 0] * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def extract_character_skinned_lips(
    face_png: Path,
    mouth_png: Path,
    size: int = CANON_SIZE,
) -> dict:
    """Extract painterly character-native skinned upper & lower lips from SeeThrough face.png + mouth.png.

    Combines:
      - True character skin color & natural lighting gradient sampled directly from face.png
      - G-pen calligraphic lip lineart (bold warm taper at corners, airy delicate center, subtle brush texture)
      - Watercolor peach-rose lower-lip blush + dual glossy white specular droplets (Hiyori/Mao style)
      - Wide cosine-feathered skin skirts that blend invisibly into Native_face at every mouth pose
    """
    face = np.asarray(Image.open(face_png).convert("RGBA"))
    mouth = np.asarray(Image.open(mouth_png).convert("RGBA"))
    fh, fw = face.shape[:2]

    ma = mouth[:, :, 3]
    ys, xs = np.where(ma > 16)
    if len(xs) == 0:
        raise ValueError(f"mouth.png has no visible pixels: {mouth_png}")

    mx0, mx1 = int(xs.min()), int(xs.max())
    my0, my1 = int(ys.min()), int(ys.max())
    cx = float(0.5 * (mx0 + mx1))
    cy = float(0.5 * (my0 + my1))
    raw_w = float(max(6, mx1 - mx0 + 1))

    # SeeThrough V3 raw_head/mouth.png often outputs a wide skin-patch pillow around the closed mouth
    # with a faint dark anti-aliased outer border. Erode the opaque mask to locate the true interior
    # dark lip stroke so we measure the real lip width & vertical center rather than the skin halo.
    lip_w = raw_w
    opaque = (ma > 200).astype(np.uint8)
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    interior = cv2.erode(opaque, erode_k) > 0
    if int(interior.sum()) >= 30:
        iys, ixs = np.where(interior)
        irgb = mouth[iys, ixs, :3].astype(np.float32)
        iluma = 0.2126 * irgb[:, 0] + 0.7152 * irgb[:, 1] + 0.0722 * irgb[:, 2]
        skin_luma = float(np.percentile(iluma, 80))
        lip_mask = iluma < (skin_luma - 18.0)
        if int(lip_mask.sum()) >= 6:
            lxs, lys = ixs[lip_mask], iys[lip_mask]
            lip_w = float(max(6, lxs.max() - lxs.min() + 1))
            cx = float(0.5 * (lxs.min() + lxs.max()))
            cy = float(0.5 * (lys.min() + lys.max()))
        else:
            lip_w = raw_w * 0.65

    fa = face[:, :, 3]
    face_row = np.where(fa[int(round(cy)), :] > 128)[0]
    face_w_at_mouth = float(face_row[-1] - face_row[0]) if len(face_row) > 4 else lip_w * 5.0
    # Keep closed mouth dainty and true to anime facial proportions (~12.4% to 18.4% of lower-face width)
    mouth_hw = float(np.clip(lip_w * 0.42, face_w_at_mouth * 0.062, face_w_at_mouth * 0.092))

    # Sample character's lip line color and harmonize with warm anime cocoa-crimson ink (#5A2422)
    m_rgb = mouth[ys, xs, :3].astype(np.float32)
    m_luma = 0.2126 * m_rgb[:, 0] + 0.7152 * m_rgb[:, 1] + 0.0722 * m_rgb[:, 2]
    dark_mask = m_luma <= np.percentile(m_luma, 35)
    lip_rgb = np.median(m_rgb[dark_mask], axis=0) if dark_mask.any() else np.array([96.0, 48.0, 48.0])
    lip_luma = float(0.2126 * lip_rgb[0] + 0.7152 * lip_rgb[1] + 0.0722 * lip_rgb[2])
    if lip_luma > 135.0:
        lip_rgb = lip_rgb * (105.0 / lip_luma)
    warm_ink = np.array([92.0, 40.0, 38.0], dtype=np.float32)
    lip_rgb = np.clip(lip_rgb * 0.48 + warm_ink * 0.52, 46.0, 128.0)

    # Sample local clean skin gradient field from face.png around (cx, cy)
    px_per_canon = mouth_hw / CANON_HW
    half_span_face = 256.0 * px_per_canon
    pad_r = int(math.ceil(half_span_face)) + 6
    x0 = max(0, int(math.floor(cx)) - pad_r)
    y0 = max(0, int(math.floor(cy)) - pad_r)
    x1 = min(fw, int(math.ceil(cx)) + pad_r)
    y1 = min(fh, int(math.ceil(cy)) + pad_r)

    local_face_rgb = face[y0:y1, x0:x1, :3].copy()
    local_face_mask = (face[y0:y1, x0:x1, 3] > 220).astype(np.uint8)
    if not local_face_mask.all() and local_face_mask.any():
        local_face_rgb = cv2.inpaint(local_face_rgb, (1 - local_face_mask).astype(np.uint8), 5, cv2.INPAINT_TELEA)

    cy_loc = int(np.clip(round(cy - y0), 0, local_face_rgb.shape[0] - 1))
    cx_loc = int(np.clip(round(cx - x0), 0, local_face_rgb.shape[1] - 1))
    r_samp = max(3, int(round(mouth_hw * 0.9)))
    patch = local_face_rgb[
        max(0, cy_loc - r_samp):min(local_face_rgb.shape[0], cy_loc + r_samp + 1),
        max(0, cx_loc - r_samp):min(local_face_rgb.shape[1], cx_loc + r_samp + 1),
    ]
    skin_median = np.median(patch.reshape(-1, 3), axis=0).astype(np.float32)

    ss = size * 2
    scale = ss / float(CANON_SIZE)
    yy, xx = np.mgrid[0:ss, 0:ss].astype(np.float32)
    map_x = ((xx / scale - CANON_CX) * px_per_canon + cx - x0).astype(np.float32)
    map_y = ((yy / scale - CANON_CY) * px_per_canon + cy - y0).astype(np.float32)
    skin_ss = cv2.remap(
        local_face_rgb.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    skin_ss = cv2.GaussianBlur(skin_ss, (0, 0), sigmaX=7.0, sigmaY=7.0)

    broad, fine = _painterly_brush_field(ss, ss, seed=211)
    nx = (xx / scale - CANON_CX) / CANON_HW
    dy = yy / scale - CANON_CY
    ax = np.abs(nx)

    # Neutral closed lip curve y_closed(nx) with tiny hand-drawn organic flow
    y_closed = -2.5 * (1.0 - np.clip(ax, 0.0, 1.0) ** 2) + 0.35 * fine

    # Soft crescent-shaped feathered skin skirts with wide 100%-opaque core
    # so closed/narrowed skin lips completely mask the generous static oral cavity behind them
    # and seal airtight (+2.5px overlap) across y_closed when closed.
    rx_u = (nx / 2.32) ** 2
    ry_u = (np.maximum(0.0, y_closed - dy) / 172.0) ** 2
    outer_feather_u = 1.0 - _smoothstep(0.76, 0.99, np.sqrt(rx_u + ry_u))
    cut_upper = _smoothstep(-1.0, 1.0, (y_closed + 2.5) - dy)
    alpha_u = outer_feather_u * cut_upper

    rx_l = (nx / 2.32) ** 2
    ry_l = (np.maximum(0.0, dy - y_closed) / 182.0) ** 2
    outer_feather_l = 1.0 - _smoothstep(0.76, 0.99, np.sqrt(rx_l + ry_l))
    cut_lower = _smoothstep(-1.0, 1.0, dy - (y_closed - 2.5))
    alpha_l = outer_feather_l * cut_lower

    # === UPPER LIP: Calligraphic G-pen brushwork with soft rounded corner fade (no pointy whiskers!) ===
    in_lip_x = 1.0 - _smoothstep(0.80, 0.955, ax)
    flank_swell = np.exp(-(((ax - 0.60) / 0.25) ** 2))
    tip_taper = np.sqrt(np.maximum(0.0, 1.0 - np.clip((ax - 0.68) / 0.275, 0.0, 1.0) ** 2))
    thick_u = (2.8 + 3.4 * flank_swell + 0.40 * fine) * (0.18 + 0.82 * tip_taper)

    d_up = y_closed - dy  # positive upward into upper lip
    stroke_u = in_lip_x * _smoothstep(-0.8, 0.9, d_up + 0.8) * (1.0 - _smoothstep(thick_u - 1.0, thick_u + 1.1, d_up))
    # Subtle warm ink density modulation: deeper at flank presses, slightly softer & warmer at center!
    center_warmth = 0.74 + 0.26 * _smoothstep(0.12, 0.65, ax)
    # Soft coral-peach watercolor lip halo just above upper lip line
    halo_u = in_lip_x * _smoothstep(-0.5, 3.0, d_up) * (1.0 - _smoothstep(thick_u, thick_u + 14.0, d_up)) * (0.85 + 0.15 * broad)
    # Keep corner dimple strictly inside ax < 0.93 so no dark whisker pokes outside rounded open corners
    corner_dimple = (
        np.exp(-(((ax - 0.86) / 0.09) ** 2))
        * np.exp(-(((d_up - 1.5) / 6.5) ** 2))
        * (1.0 - _smoothstep(0.88, 0.96, ax))
    )

    # Harmonize blush/tint colors to the character's own skin luminance!
    lip_peach = np.clip(skin_median * np.array([1.0, 0.77, 0.75], dtype=np.float32), 0, 255)
    lip_coral = np.clip(skin_median * np.array([0.99, 0.67, 0.66], dtype=np.float32), 0, 255)

    rgb_u = skin_ss.copy()
    rgb_u = rgb_u * (1.0 - 0.30 * halo_u[..., None]) + lip_peach * (0.30 * halo_u[..., None])
    rgb_u = rgb_u * (1.0 - 0.16 * corner_dimple[..., None]) + lip_rgb * (0.16 * corner_dimple[..., None])
    ink_mix_u = np.clip(0.95 * stroke_u * center_warmth, 0.0, 1.0)
    rgb_u = rgb_u * (1.0 - ink_mix_u[..., None]) + lip_rgb * ink_mix_u[..., None]

    upper_ss = np.zeros((ss, ss, 4), dtype=np.uint8)
    upper_ss[..., :3] = np.clip(rgb_u, 0, 255).astype(np.uint8)
    upper_ss[..., 3] = np.clip(alpha_u * 255.0, 0, 255).astype(np.uint8)

    # === LOWER LIP: G-pen corner strokes + airy watercolor coral gloss + dual glossy highlight droplets! ===
    d_lo = dy - y_closed  # positive downward into lower lip
    # Like Mao & Hiyori: lower lip line is crisp at the flanks/corners, gracefully gossamer-thin at center
    flank_l = np.exp(-(((ax - 0.74) / 0.26) ** 2))
    thick_l = (1.9 + 3.4 * flank_l + 0.35 * fine) * (0.25 + 0.75 * tip_taper)
    # Soft fade in the middle so the watercolor lip gloss + white specular shine take center stage!
    center_air = 0.42 + 0.58 * _smoothstep(0.16, 0.68, ax)
    stroke_l = in_lip_x * center_air * _smoothstep(-0.8, 0.9, d_lo + 0.7) * (1.0 - _smoothstep(thick_l - 0.9, thick_l + 1.0, d_lo))

    # Watercolor peach-coral lower lip cushion gloss right beneath the lower lip center (Mao signature!)
    gloss_x = np.exp(-((nx / 0.52) ** 2))
    gloss_y = _smoothstep(0.5, 6.5, d_lo) * (1.0 - _smoothstep(10.0, 28.0, d_lo))
    watercolor_gloss = gloss_x * gloss_y * np.clip(0.88 + 0.18 * broad, 0.65, 1.12)
    # Deeper core coral blush right under the lip crease
    core_blush = np.exp(-((nx / 0.36) ** 2)) * np.exp(-(((d_lo - 6.5) / 5.5) ** 2))

    # Subtle soft lower-lip chin shadow slightly beneath the glossy lip cushion
    chin_shadow = np.exp(-((nx / 0.28) ** 2)) * np.exp(-(((d_lo - 28.0) / 7.5) ** 2))
    shade_rgb = np.clip(skin_median * np.array([0.92, 0.81, 0.81], dtype=np.float32), 0, 255)

    # Dual glossy white anime lip specular highlights (Mao/Hiyori painterly charm: one soft oval + one tiny dot!)
    # Positioned gently on the lower-lip cushion so they shine both when closed AND when smiling open!
    spec1 = np.exp(-(((nx - 0.06) / 0.115) ** 2 + ((d_lo - 12.5) / 3.8) ** 2))
    spec2 = np.exp(-(((nx + 0.14) / 0.055) ** 2 + ((d_lo - 13.8) / 2.6) ** 2))
    specular = np.clip(0.82 * spec1 + 0.68 * spec2, 0.0, 1.0)
    spec_white = np.array([255.0, 252.0, 252.0], dtype=np.float32)

    lower_ink_rgb = lip_rgb * 0.76 + np.array([158.0, 74.0, 76.0], dtype=np.float32) * 0.24

    rgb_l = skin_ss.copy()
    rgb_l = rgb_l * (1.0 - 0.42 * watercolor_gloss[..., None]) + lip_peach * (0.42 * watercolor_gloss[..., None])
    rgb_l = rgb_l * (1.0 - 0.28 * core_blush[..., None]) + lip_coral * (0.28 * core_blush[..., None])
    rgb_l = rgb_l * (1.0 - 0.20 * chin_shadow[..., None]) + shade_rgb * (0.20 * chin_shadow[..., None])
    rgb_l = rgb_l * (1.0 - specular[..., None]) + spec_white * specular[..., None]
    rgb_l = rgb_l * (1.0 - 0.88 * stroke_l[..., None]) + lower_ink_rgb * (0.88 * stroke_l[..., None])

    lower_ss = np.zeros((ss, ss, 4), dtype=np.uint8)
    lower_ss[..., :3] = np.clip(rgb_l, 0, 255).astype(np.uint8)
    lower_ss[..., 3] = np.clip(alpha_l * 255.0, 0, 255).astype(np.uint8)

    lip_upper_img = Image.fromarray(upper_ss, mode="RGBA").resize((size, size), Image.Resampling.LANCZOS)
    lip_lower_img = Image.fromarray(lower_ss, mode="RGBA").resize((size, size), Image.Resampling.LANCZOS)

    return {
        "lip_upper_skin": lip_upper_img,
        "lip_lower_skin": lip_lower_img,
        "meta": {
            "mouth_center": [round(cx, 2), round(cy, 2)],
            "measured_mouth_bbox": [mx0, my0, mx1, my1],
            "mouth_half_width_px": round(mouth_hw, 2),
            "face_width_at_mouth_px": round(face_w_at_mouth, 2),
            "px_per_canon": round(px_per_canon, 5),
            "sampled_lip_rgb": [round(float(c), 1) for c in lip_rgb],
            "sampled_skin_rgb": [round(float(c), 1) for c in skin_median],
        },
    }
