"""Bind official Live2D Cubism skinned-lips mouth (v2) into any character CMO3.

Implements the official Live2D Cubism tutorial mouth workflow:
  1. Extracts character-matched skinned upper & lower lips directly from the
     character's own SeeThrough face.png + mouth.png (zero skin color mismatch).
  2. Pairs them with redesigned anime v2 mouth interiors from assets/library/mouths/art_v2/
     (normal / canine / shark / vampire).
  3. Imports the 5 ArtMeshes natively via cubism_bootstrap.py, sets Cubism Clipping Mask
     (MouthV2_tongue & MouthV2_teeth_upper clipped by MouthV2_inner), constant DrawOrder,
     and parents all 5 to Native_mouth's native head/mouth deformer.
  4. Writes a continuous 3x3 keyform grid (ParamMouthOpenY in [0, 0.35, 1] x
     ParamMouthForm in [-1, 0, +1]) with opacity=1.0 throughout — upper & lower skinned
     lips close cleanly over the collapsed oral cavity with zero opacity popping.
  5. Exports .moc3/.model3.json and optionally renders a real official Web SDK
     verification contact sheet (3x3 mouth grid + head turns closed & open).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / ".local/psdkit"))

from bind_fresh_native_head_body import affine, points, run_native, transform
from cubism_authoring_ops import install_single_form
from cubism_compact_mesh import apply as compact
from cubism_doc_api import ModelDocument
from cubism_sdk_probe import probe
from mouth_v2_artwork import (
    CANON_CX,
    CANON_CY,
    CANON_HW,
    CANON_SIZE,
    _eval_lip_curves_canon,
    apply_resolution_adaptive_blur,
    extract_character_skinned_lips,
    render_v2_mouth_interiors,
)
from psd_builder import build_psd

OPEN_KEYS = [0.0, 0.35, 1.0]
FORM_KEYS = [-1.0, 0.0, 1.0]
SLOTS = ["mouth_inner", "tongue", "teeth_upper", "lip_lower_skin", "lip_upper_skin"]
IDS = {
    "mouth_inner": "MouthV2_inner",
    "tongue": "MouthV2_tongue",
    "teeth_upper": "MouthV2_teeth_upper",
    "lip_lower_skin": "MouthV2_lip_lower",
    "lip_upper_skin": "MouthV2_lip_upper",
}


def default_form(doc: ModelDocument, src):
    """Pick the neutral/default keyform (all params closest to parameter defaults)."""
    defaults = {}
    for pid, pnode in doc.parameters.items():
        val = doc.field(pnode, "defaultValue")
        defaults[pid] = float(val.text) if val is not None and val.text else 0.0
    best = None
    best_dist = float("inf")
    for pmap, form in doc.forms(src):
        dist = sum((float(v) - defaults.get(k, 0.0)) ** 2 for k, v in pmap.items())
        if dist < best_dist:
            best_dist = dist
            best = form
    return best


def read_draw_order(doc: ModelDocument, ident: str) -> int:
    src = doc.source(ident)
    f0 = default_form(doc, src)
    return int(next(n.text for n in f0.iter() if n.get("xs.n") == "drawOrder"))


def ensure_parameter(doc: ModelDocument, pid: str, name: str, min_v: float, max_v: float, def_v: float):
    if pid in doc.parameters:
        return
    doc.apply({
        "op": "create_parameter",
        "parameter": pid,
        "name": name,
        "minValue": min_v,
        "maxValue": max_v,
        "defaultValue": def_v,
        "template": "ParamAngleX",
    })


def deform_vertices_canon(slot: str, pts_canon: np.ndarray, open_y: float, form: float) -> np.ndarray:
    """Exact forward vertex map in canonical 512x512 space for each mouth ArtMesh slot."""
    x = pts_canon[:, 0].astype(np.float64)
    y = pts_canon[:, 1].astype(np.float64)

    # Width factor: smile (+1) widens +14%, pout/O (-1) narrows -22%
    w_factor = 1.0 + 0.14 * form - 0.10 * max(0.0, -form) * open_y
    x_dst = CANON_CX + (x - CANON_CX) * w_factor

    # Normalized x in [-1, 1] along mouth width (same for src & dst since x scales by w_factor!)
    nx = (x - CANON_CX) / CANON_HW
    ax = np.abs(nx)

    y_up_t, y_lo_t = _eval_lip_curves_canon(nx, open_y=open_y, form=form)
    y_up_0 = -2.5 * (1.0 - np.clip(ax, 0.0, 1.0) ** 2)  # neutral closed curve in lip textures
    y_up_ref, y_lo_ref = _eval_lip_curves_canon(nx, open_y=1.0, form=0.15)  # reference open curve in interior textures

    if slot == "lip_upper_skin":
        # Anchor outer skin edges gently to face while moving the lip edge cleanly to y_up_t
        corner_falloff = np.exp(-((np.maximum(0.0, ax - 1.0) / 0.55) ** 2))
        dist_above = np.maximum(0.0, (CANON_CY + y_up_0) - y)
        vert_falloff = np.exp(-((dist_above / 105.0) ** 2))
        y_dst = y + (y_up_t - y_up_0) * corner_falloff * vert_falloff
    elif slot == "lip_lower_skin":
        corner_falloff = np.exp(-((np.maximum(0.0, ax - 1.0) / 0.55) ** 2))
        dist_below = np.maximum(0.0, y - (CANON_CY + y_up_0))
        vert_falloff = np.exp(-((dist_below / 105.0) ** 2))
        y_dst = y + (y_lo_t - y_up_0) * corner_falloff * vert_falloff
    elif slot == "mouth_inner":
        ref_span = np.maximum(4.0, y_lo_ref - y_up_ref)
        t_v = ((y - CANON_CY) - y_up_ref) / ref_span
        if open_y <= 1e-4:
            # Collapse oral cavity strictly onto the closed seam behind the meeting lips (height ~0.1px)
            y_closed = 0.5 * (y_up_t + y_lo_t)
            y_dst = CANON_CY + y_closed + (t_v - 0.5) * 0.1
        else:
            # Tuck +2.5px behind upper & lower lip strokes so zero gap ever appears
            eff_up = y_up_t - 2.5
            eff_lo = y_lo_t + 2.5
            y_dst = CANON_CY + eff_up + t_v * (eff_lo - eff_up)
    elif slot == "teeth_upper":
        # Follow upper lip 1:1 and gently tuck higher when mouth is half-open or pout-O
        # so small mouths never fill with white teeth and wide smiles show a delicate slim tooth rim.
        if open_y <= 1e-4:
            y_closed = 0.5 * (y_up_t + y_lo_t)
            y_dst = y + (y_closed - y_up_ref) - 10.0
        else:
            tuck = 11.0 * (1.0 - open_y) + 6.5 * max(0.0, -form) + 1.5
            y_dst = y + (y_up_t - y_up_ref) - tuck
    elif slot == "tongue":
        # Ride smoothly with lower lip
        if open_y <= 1e-4:
            y_closed = 0.5 * (y_up_t + y_lo_t)
            y_dst = y + (y_closed - y_lo_ref) * 0.72
        else:
            y_dst = y + (y_lo_t - y_lo_ref) * 0.72
    else:
        raise ValueError(f"Unknown slot: {slot}")

    return np.stack([x_dst, y_dst], axis=1)


def enhance_mouth_3d_turn(doc: ModelDocument, mouth_parent_guid) -> dict | None:
    """Apply true 3D cylindrical/spherical mouth perspective to the mouth's XY WarpDeformer.

    Cubism AutoFace's default mouth WarpDeformer (typically e.g. Warp34) mostly translates the mouth
    without realistic horizontal foreshortening (~cos 30 deg), far-side asymmetric compression, or
    pitch lip-arch curvature — making an open mouth look flat/pasted-on during +-30 deg head turns.

    This refines the 9-key (ParamAngleX x ParamAngleY) WarpDeformer in-place while keeping (0, 0)
    bit-exact identical and preserving AutoFace's overall mouth anchor trajectory.
    """
    parent_src = None
    target_uuid = mouth_parent_guid.get("uuid")
    for s in doc.sources:
        g = doc.source_guid(s)
        if g is not None and g.get("uuid") == target_uuid:
            parent_src = s
            break
    if parent_src is None or parent_src.tag != "CWarpDeformerSource":
        return None

    parent_id = doc.source_id(parent_src)
    forms = doc.forms(parent_src)
    if len(forms) < 4:
        return None
    axis_keys = {}
    for pmap, _ in forms:
        for k, v in pmap.items():
            axis_keys.setdefault(k, set()).add(float(v))
    if "ParamAngleX" not in axis_keys or "ParamAngleY" not in axis_keys:
        return None

    # Determine Y-axis orientation in parent_local space: compare ParamAngleY < 0 (look down) vs 0
    cy_by_y = {}
    pts_by_key = {}
    for pmap, form in forms:
        pos_el = next((n for n in form.iter() if n.get("xs.n") == "positions" and n.text), None)
        if pos_el is None:
            continue
        pts = np.fromstring(pos_el.text, sep=" ").reshape(-1, 2)
        ax = float(pmap.get("ParamAngleX", 0.0))
        ay = float(pmap.get("ParamAngleY", 0.0))
        pts_by_key[(ax, ay)] = (pmap, pts)
        if abs(ax) < 1e-4:
            cy_by_y[ay] = float(pts[:, 1].mean())
    if (0.0, 0.0) not in pts_by_key:
        return None

    _, pts0 = pts_by_key[(0.0, 0.0)]
    w0 = float(pts0[:, 0].max() - pts0[:, 0].min())
    h0 = float(pts0[:, 1].max() - pts0[:, 1].min())
    if w0 < 1e-3 or h0 < 1e-3:
        return None

    # If looking down (ay < 0) increases Y, then +Y is DOWN (canvas pixel convention); else +Y is UP.
    y_down_sign = 1.0
    neg_ys = [k for k in cy_by_y if k < -1.0]
    if neg_ys and 0.0 in cy_by_y:
        y_down_sign = 1.0 if (cy_by_y[min(neg_ys)] >= cy_by_y[0.0]) else -1.0

    max_ax = max(abs(k) for k in axis_keys["ParamAngleX"]) or 30.0
    max_ay = max(abs(k) for k in axis_keys["ParamAngleY"]) or 30.0

    # Measure neutral normalized control coordinates (u, v) in [-1, 1]
    cx0 = 0.5 * (pts0[:, 0].min() + pts0[:, 0].max())
    cy0 = 0.5 * (pts0[:, 1].min() + pts0[:, 1].max())
    hw0 = 0.5 * w0
    hh0 = 0.5 * h0
    u0 = np.clip((pts0[:, 0] - cx0) / hw0, -1.0, 1.0)
    v0 = np.clip((pts0[:, 1] - cy0) / hh0, -1.0, 1.0)

    cells = []
    stats = {}
    for (ax, ay), (pmap, pts) in pts_by_key.items():
        if abs(ax) < 1e-4 and abs(ay) < 1e-4:
            new_pts = pts.copy()
        else:
            sx = ax / max_ax  # -1 = look left (left side is far), +1 = look right (right side is far)
            sy = ay / max_ay  # +1 = look up, -1 = look down
            # Preserve AutoFace's center translation (cx, cy), apply clean 3D cylindrical perspective around it
            cx = float(pts[:, 0].mean())
            cy = float(pts[:, 1].mean())
            cx_adj = cx

            # 1) 3D anatomical vertical depth parallax (nose protrudes more than recessed chin!):
            #    In 3D, upper mouth (near nose, larger Z) sweeps a larger horizontal arc than lower mouth
            #    (near recessed chin, smaller Z). `v_down` is -1 at top (near nose) and +1 at bottom (near chin).
            v_down = v0 * y_down_sign
            # Top (near nose) protrudes toward turn direction (+sx); bottom (near chin) recedes inward (-sx),
            # tuned to the sweet spot (-0.01) so the nose-to-chin line passes cleanly through the mouth center!
            shear_x = sx * hh0 * (-0.01 - 0.24 * v_down)

            # 2) Yaw horizontal foreshortening (~0.82x upper, ~0.77x lower tapering toward chin) +
            #    far-side asymmetric compression (far side u0*sx > 0 compresses tighter, near side fuller).
            yaw_w_scale = 1.0 - (0.17 + 0.05 * np.maximum(0.0, v_down)) * abs(sx)
            u_persp = (u0 + 0.145 * sx * (1.0 - u0 * u0)) * yaw_w_scale

            # 3) Subtle vertical perspective taper on the far side + pitch vertical foreshortening
            far_factor = np.maximum(0.0, u0 * sx)
            v_scale = (1.0 - 0.08 * abs(sx) * far_factor) * (1.0 - 0.08 * abs(sy))
            v_persp = v0 * v_scale

            # 4) Cylindrical arch curvature:
            #    - Yaw: far corner lifts slightly along curved jawline (up = -y_down_sign)
            #    - Pitch: look up (sy>0) arches center UP & corners DOWN; look down (sy<0) dips center DOWN & lifts corners UP
            dy_yaw = -y_down_sign * 0.065 * hh0 * (u0 * sx)
            dy_pitch = y_down_sign * 0.11 * hh0 * sy * (u0 * u0 - 0.35)

            new_x = cx_adj + u_persp * hw0 + shear_x
            new_y = cy + v_persp * hh0 + dy_yaw + dy_pitch
            new_pts = np.column_stack([new_x, new_y])

        stats[f"X={ax:+.0f},Y={ay:+.0f}"] = {
            "w_before": round(float(pts[:, 0].max() - pts[:, 0].min()), 2),
            "w_after": round(float(new_pts[:, 0].max() - new_pts[:, 0].min()), 2),
        }
        cells.append({
            "parameters": dict(pmap),
            "template_parameters": dict(pmap),
            "positions": new_pts.tolist(),
        })

    doc.apply({
        "op": "set_keyform_grid",
        "target": parent_id,
        "space": "parent_local",
        "keys": {k: sorted(v) for k, v in axis_keys.items()},
        "forms": cells,
    })
    return {"deformer": parent_id, "y_down_sign": y_down_sign, "widths": stats}


def _build_lip_corner_dense_topology(lo: np.ndarray, span: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build a structured non-uniform grid densely clustered at the left/right mouth corners
    (|nx| in [0.78, 1.04]) and around the closed lip seam (y ~ CANON_CY) so elliptical
    vertical-tangent corners render completely smooth and rounded without sharp < > polygon tips.
    """
    x_min, y_min = float(lo[0]), float(lo[1])
    x_max, y_max = float(lo[0] + span[0]), float(lo[1] + span[1])

    # Positive normalized-x stops (mirrored symmetrically for negative x)
    pos_nx = [
        0.0, 0.12, 0.24, 0.36, 0.48, 0.60, 0.70,
        0.78, 0.84, 0.89, 0.93, 0.958, 0.978, 0.991, 0.997, 1.000,
        1.018, 1.05, 1.14, 1.32, 1.56, 1.82,
    ]
    xs = [x_min, x_max]
    for v in pos_nx:
        for sgn in (-1.0, 1.0):
            xv = CANON_CX + sgn * v * CANON_HW
            if x_min + 0.5 < xv < x_max - 0.5:
                xs.append(xv)
    xs = sorted(set(round(v, 4) for v in xs))

    # Y rows clustered near the closed seam (CANON_CY = 256)
    rel_ys = [0.0, 2.5, 5.5, 10.0, 16.0, 24.0, 36.0, 52.0, 74.0, 102.0, 136.0, 174.0, 215.0]
    ys = [y_min, y_max]
    for dy in rel_ys:
        for sgn in (-1.0, 1.0):
            yv = CANON_CY + sgn * dy
            if y_min + 0.5 < yv < y_max - 0.5:
                ys.append(yv)
    ys = sorted(set(round(v, 4) for v in ys))

    nx_cnt = len(xs)
    ny_cnt = len(ys)
    pts = np.array([[x, y] for y in ys for x in xs], dtype=np.float64)
    tris = []
    for yi in range(ny_cnt - 1):
        for xi in range(nx_cnt - 1):
            a = yi * nx_cnt + xi
            b = a + 1
            c = a + nx_cnt + 1
            d = c - 1
            tris.append([a, b, c])
            tris.append([a, c, d])
    return pts, np.array(tris, dtype=int)


def bind_mouth(
    source_cmo3: Path,
    face_png: Path,
    mouth_png: Path,
    out_dir: Path,
    kind: str = "normal",
    width_scale: float = 1.25,
    render_verify: bool = True,
) -> dict:
    source_cmo3 = source_cmo3.resolve()
    face_png = face_png.resolve()
    mouth_png = mouth_png.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract character-native skinned upper & lower lips from face.png + mouth.png
    skinned = extract_character_skinned_lips(face_png, mouth_png, size=CANON_SIZE)
    meta = skinned["meta"]
    parts_dir = out_dir / "mouth_v2_parts"
    parts_dir.mkdir(exist_ok=True)
    skinned["lip_upper_skin"].save(parts_dir / "lip_upper_skin.png")
    skinned["lip_lower_skin"].save(parts_dir / "lip_lower_skin.png")

    # 2. Load redesigned v2 interior parts from assets/library/mouths/art_v2/<kind>/ (fallback to render if absent)
    lib_dir = ROOT / "assets/library/mouths/art_v2" / kind
    if (lib_dir / "mouth_inner.png").is_file():
        interiors = {
            slot: Image.open(lib_dir / f"{slot}.png").convert("RGBA")
            for slot in ("mouth_inner", "tongue", "teeth_upper")
        }
    else:
        interiors = render_v2_mouth_interiors(kind, size=CANON_SIZE)

    # Apply resolution-adaptive painterly softening matching the character's target canvas scale
    eff_px_per_canon = float(meta["px_per_canon"]) * float(width_scale)
    slot_images_raw = {**interiors, "lip_lower_skin": skinned["lip_lower_skin"], "lip_upper_skin": skinned["lip_upper_skin"]}
    slot_images = {}
    for slot, im in slot_images_raw.items():
        # Keep lip skin skirts' inner cut crisp while softly antialiasing RGB & interior edges
        blur_a = slot in ("mouth_inner", "tongue", "teeth_upper")
        soft_im = apply_resolution_adaptive_blur(im, eff_px_per_canon, blur_strength=0.28, blur_alpha=blur_a)
        slot_images[slot] = soft_im
        soft_im.save(parts_dir / f"{slot}.png")

    # 3. Build 5-layer 1280x1280 import PSD placing each 512x512 mouth asset at (0,0) so its native
    #    coords equal canonical [0..512] cleanly, then import into template CMO3 via cubism_bootstrap.py
    # Determine canvas size from face.png (usually 1280x1280)
    with Image.open(face_png) as fim:
        canvas_w, canvas_h = fim.size

    psd_layers = []
    for slot in SLOTS:
        canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        canvas.paste(slot_images[slot], (0, 0))
        psd_layers.append({"name": IDS[slot], "image": canvas, "visible": True})

    import_psd = out_dir / "mouth_v2_import.psd"
    build_psd(
        canvas_size=(canvas_w, canvas_h),
        layers=psd_layers,
        out_path=import_psd,
        crop_to_content=True,
        keep_channels=True,
        overwrite=True,
    )

    import_dir = out_dir / "import"
    if import_dir.exists():
        shutil.rmtree(import_dir)
    for log_name in ("import_driver.log", "save_driver.log", "export_driver.log"):
        lp = out_dir / log_name
        if lp.exists():
            lp.unlink()
    run_native(
        [
            ROOT / "tools/cubism_bootstrap.py",
            import_psd,
            "--template", source_cmo3,
            "--output-dir", import_dir,
            "--name", "MouthV2Imported",
            "--root-prefix", "MouthV2Import",
            "--atlas-size", "4096",
            "--no-auto-mesh",
            "--new-mesh-root-only",
            "--heap-gb", "8",
            "--timeout-seconds", "900",
        ],
        out_dir / "import_driver.log",
    )

    # 4. Author meshes, clipping masks, draw orders, parent deformer, and 3x3 keyform grid
    doc = ModelDocument(import_dir / "MouthV2Imported.cmo3")
    ensure_parameter(doc, "ParamMouthOpenY", "口 開閉", 0.0, 1.0, 0.0)
    ensure_parameter(doc, "ParamMouthForm", "口 変形", -1.0, 1.0, 0.0)

    native_mouth_src = doc.source("Native_mouth")
    mouth_parent_raw = doc.named(native_mouth_src, "targetDeformerGuid", "CDeformerGuid")
    if mouth_parent_raw is None:
        raise RuntimeError("Native_mouth has no targetDeformerGuid parent")
    mouth_parent_guid = doc.resolve(mouth_parent_raw)
    if mouth_parent_guid is None or not mouth_parent_guid.get("uuid"):
        raise RuntimeError("Could not resolve Native_mouth parent deformer GUID")

    # Compute exact affine map from PSD canvas pixels -> Native_mouth's parent_local space
    nm_form0 = default_form(doc, native_mouth_src)
    mouth_map, _ = affine(points(doc, native_mouth_src), points(doc, nm_form0), 1e-4)

    # Choose clean draw orders strictly above Native_face and below Native_hair_front
    face_do = read_draw_order(doc, "Native_face")
    mouth_do = read_draw_order(doc, "Native_mouth")
    try:
        front_hair_do = read_draw_order(doc, "Native_hair_front")
    except Exception:
        front_hair_do = mouth_do + 40
    base_do = min(max(face_do + 10, mouth_do), front_hair_do - 10)

    # Ensure part container exists
    part_id = "Part_MouthV2"
    try:
        doc.source(part_id)
    except Exception:
        doc.apply({"op": "create_part", "id": part_id, "name": "Mouth V2 (Skinned Lips)", "parent": "__RootPart__"})

    # Hide old Native_mouth and any legacy Generic_* mouth ArtMeshes cleanly
    legacy_ids = ["Native_mouth", "Generic_mouth_inner", "Generic_tongue", "Generic_teeth_upper", "Generic_lip_lower", "Generic_lip_upper"]
    for lid in legacy_ids:
        try:
            lsrc = doc.source(lid)
        except Exception:
            continue
        lform = default_form(doc, lsrc)
        install_single_form(doc, lsrc, lform)
        doc.refresh_index()
        doc.apply({"op": "set_key_opacity", "target": lid, "parameters": {}, "value": 0.0})

    mouth_center = np.array(meta["mouth_center"], dtype=np.float64)
    px_per_canon = float(meta["px_per_canon"]) * float(width_scale)

    # Measure natural face tilt angle from eye-white centroids so the mouth line & open lips
    # always align parallel to the character's eye line (just like bind_eyelids_gpt.py).
    face_tilt_rad = 0.0
    try:
        ew_r = points(doc, doc.source("Native_eye_white_RIGHT")).mean(axis=0)  # viewer-left
        ew_l = points(doc, doc.source("Native_eye_white_LEFT")).mean(axis=0)   # viewer-right
        p_vl, p_vr = (ew_r, ew_l) if ew_r[0] <= ew_l[0] else (ew_l, ew_r)
        eye_dx = float(p_vr[0] - p_vl[0])
        eye_dy = float(p_vr[1] - p_vl[1])
        if eye_dx > 10.0:
            raw_tilt = math.atan2(eye_dy, eye_dx)
            face_tilt_rad = max(-math.radians(18.0), min(math.radians(18.0), raw_tilt))
    except Exception:
        face_tilt_rad = 0.0
    cos_t, sin_t = math.cos(face_tilt_rad), math.sin(face_tilt_rad)
    # Row-vector rotation in canvas Y-down coordinates: [1,0] -> [cos_t, sin_t] parallel to eye line
    tilt_rot = np.array([[cos_t, sin_t], [-sin_t, cos_t]], dtype=np.float64)
    meta["measured_face_tilt_deg"] = round(math.degrees(face_tilt_rad), 3)

    for order_idx, slot in enumerate(SLOTS):
        art_id = IDS[slot]
        src = doc.source(art_id)
        # Compact dense mesh over the tight bounding box in canonical [0..512] coords
        # Use 64 columns on upper/lower skin lips so elliptical vertical-tangent corners stay smoothly rounded!
        pts0 = points(doc, src)
        lo = pts0.min(axis=0)
        span = np.ptp(pts0, axis=0)
        if slot in ("lip_lower_skin", "lip_upper_skin"):
            lip_topo = _build_lip_corner_dense_topology(lo, span)
            compact(
                doc,
                {"target": art_id, "rect": [float(lo[0]), float(lo[1]), float(span[0]), float(span[1])], "divisions": [32, 24]},
                parent_tolerance=1e-5,
                topology=lip_topo,
            )
        else:
            compact(
                doc,
                {"target": art_id, "rect": [float(lo[0]), float(lo[1]), float(span[0]), float(span[1])], "divisions": [28, 24]},
                parent_tolerance=1e-5,
            )
        doc.refresh_index()
        src = doc.source(art_id)
        pts_canon = points(doc, src)

        doc.apply({"op": "set_parent_part", "target": art_id, "parent": part_id})
        doc.set_ref(doc.named(src, "targetDeformerGuid", "CDeformerGuid"), mouth_parent_guid)

        if slot in ("mouth_inner", "tongue", "teeth_upper"):
            # Anatomical official Cubism design:
            # The oral cavity, upper teeth, and tongue are NOT bound to ParamMouthOpenY / ParamMouthForm!
            # They remain fixed inside the head's 3D turn/rotation deformer (Warp34 -> Rotation2) and are
            # cleanly masked/revealed by the opaque skin-colored upper & lower lips above them.
            # Size the static cavity generously larger than the widest/tallest open mouth (form=+1, openY=1)
            # so ZERO face skin ever leaks inside the open mouth or corners (including top arch of open_pout
            # and open_smile), while staying strictly inside the 100%-opaque skin mask of MouthV2_lip_upper /
            # MouthV2_lip_lower when closed.
            cx_arr = np.array([CANON_CX, CANON_CY], dtype=np.float64)
            static_canon = pts_canon.astype(np.float64).copy()
            if slot == "mouth_inner":
                static_canon[:, 0] = CANON_CX + (static_canon[:, 0] - CANON_CX) * 1.32
                static_canon[:, 1] = CANON_CY + (static_canon[:, 1] - CANON_CY) * 1.45 - 18.0
            elif slot == "teeth_upper":
                static_canon[:, 0] = CANON_CX + (static_canon[:, 0] - CANON_CX) * 1.22
                static_canon[:, 1] = CANON_CY + (static_canon[:, 1] - CANON_CY) * 1.05 - 16.0
            else:  # tongue
                static_canon[:, 0] = CANON_CX + (static_canon[:, 0] - CANON_CX) * 1.22
                static_canon[:, 1] = CANON_CY + (static_canon[:, 1] - CANON_CY) * 1.12 + 6.0
            canvas_xy = mouth_center + ((static_canon - cx_arr) * px_per_canon) @ tilt_rot
            local_xy = transform(canvas_xy, mouth_map)
            f0 = default_form(doc, src)
            sform = install_single_form(doc, src, f0)
            pos_node = doc.field(sform, "positions")
            flat = np.asarray(local_xy, dtype=np.float64).ravel()
            pos_node.set("count", str(len(flat)))
            pos_node.text = " ".join(f"{v:.10g}" for v in flat)
            for node in sform.iter():
                if node.get("xs.n") == "opacity":
                    node.text = "1.0"
                elif node.get("xs.n") == "drawOrder":
                    node.text = str(base_do + 1 + order_idx)
            doc.refresh_index()
        else:
            # ONLY upper & lower skin-colored lips bind to ParamMouthOpenY x ParamMouthForm,
            # sliding apart/together to reveal or mask the static oral interior behind them.
            cells = []
            for open_y, form in itertools.product(OPEN_KEYS, FORM_KEYS):
                def_canon = deform_vertices_canon(slot, pts_canon, open_y=open_y, form=form)
                # Map canonical [0..512] -> character PSD canvas pixels -> Native_mouth parent_local space
                canvas_xy = mouth_center + ((def_canon - np.array([CANON_CX, CANON_CY])) * px_per_canon) @ tilt_rot
                local_xy = transform(canvas_xy, mouth_map)
                cells.append({
                    "parameters": {"ParamMouthOpenY": open_y, "ParamMouthForm": form},
                    "template_parameters": {},
                    "positions": local_xy.tolist(),
                    "opacity": 1.0,
                    "draw_order": base_do + 1 + order_idx,
                })

            doc.apply({
                "op": "set_keyform_grid",
                "target": art_id,
                "space": "parent_local",
                "keys": {"ParamMouthOpenY": OPEN_KEYS, "ParamMouthForm": FORM_KEYS},
                "forms": cells,
            })

        # Official Cubism Clipping Masks:
        #   - tongue & teeth_upper clipped strictly inside mouth_inner
        #   - skinned upper/lower lips clipped to Native_face so skin skirt never overhangs jawline at ±30°
        if slot in ("tongue", "teeth_upper"):
            doc.apply({"op": "set_clipping", "target": art_id, "masks": [IDS["mouth_inner"]]})
        elif slot in ("lip_lower_skin", "lip_upper_skin"):
            try:
                doc.source("Native_face")
                doc.apply({"op": "set_clipping", "target": art_id, "masks": ["Native_face"]})
            except Exception:
                pass

    # Apply true 3D cylindrical/spherical perspective to the mouth's XY parent WarpDeformer
    turn3d_info = enhance_mouth_3d_turn(doc, mouth_parent_guid)

    authored = out_dir / "MouthV2_Authored.cmo3"
    doc.write_new(authored)
    save_spec = out_dir / "save_spec.json"
    save_spec.write_text(json.dumps({"operations": []}, indent=2), encoding="utf-8")
    final_cmo3 = out_dir / "MouthV2.cmo3"
    run_native(
        [
            ROOT / "tools/cubism_native_hierarchy.py",
            authored,
            "--spec", save_spec,
            "--output", final_cmo3,
            "--heap-gb", "8",
            "--timeout-seconds", "900",
        ],
        out_dir / "save_driver.log",
    )

    sdk_dir = out_dir / "sdk"
    if sdk_dir.exists():
        shutil.rmtree(sdk_dir)
    run_native(
        [
            ROOT / "tools/cubism_native_export.py",
            final_cmo3,
            "--output-dir", sdk_dir,
            "--pixels-per-unit", "1280",
            "--heap-gb", "8",
            "--timeout-seconds", "900",
        ],
        out_dir / "export_driver.log",
    )

    # Preserve LipSync group in model3.json
    model3_path = next(sdk_dir.glob("*.model3.json"))
    m3 = json.loads(model3_path.read_text(encoding="utf-8"))
    groups = m3.get("Groups", [])
    if not any(g.get("Name") == "LipSync" for g in groups):
        groups.append({"Target": "Parameter", "Name": "LipSync", "Ids": ["ParamMouthOpenY"]})
        m3["Groups"] = groups
        model3_path.write_text(json.dumps(m3, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    result = {
        "status": "completed",
        "kind": kind,
        "width_scale": width_scale,
        "source_cmo3": str(source_cmo3),
        "final_cmo3": str(final_cmo3),
        "model3": str(model3_path),
        "draw_orders": {IDS[s]: base_do + 1 + i for i, s in enumerate(SLOTS)},
        "turn3d_perspective": turn3d_info,
        "extraction_meta": meta,
    }

    if render_verify:
        verify_dir = out_dir / "sdk_verify"
        if verify_dir.exists():
            shutil.rmtree(verify_dir)
        # Render 3x3 mouth grid + 6 head-turn poses (closed & open) via official Cubism Web SDK probe!
        poses_list = []
        poses_dict = {}
        for op in OPEN_KEYS:
            for fm in FORM_KEYS:
                name = f"m_o{int(op*100):03d}_f{int((fm+1)*10):02d}"
                params = {"ParamMouthOpenY": op, "ParamMouthForm": fm, "ParamEyeLOpen": 1.0, "ParamEyeROpen": 1.0}
                poses_list.append((name, f"OpenY={op:.2f} Form={fm:+.1f}"))
                poses_dict[name] = params
        for tag, pdict in [
            ("turn_L_closed", {"ParamAngleX": -30.0, "ParamMouthOpenY": 0.0, "ParamMouthForm": 0.4}),
            ("turn_R_closed", {"ParamAngleX": 30.0, "ParamMouthOpenY": 0.0, "ParamMouthForm": 0.4}),
            ("turn_L_open", {"ParamAngleX": -30.0, "ParamMouthOpenY": 1.0, "ParamMouthForm": 0.8}),
            ("turn_R_open", {"ParamAngleX": 30.0, "ParamMouthOpenY": 1.0, "ParamMouthForm": 0.8}),
            ("turn_U_open", {"ParamAngleY": 20.0, "ParamMouthOpenY": 1.0, "ParamMouthForm": 0.5}),
            ("turn_D_open", {"ParamAngleY": -20.0, "ParamMouthOpenY": 1.0, "ParamMouthForm": 0.5}),
        ]:
            poses_list.append((tag, tag))
            poses_dict[tag] = {**pdict, "ParamEyeLOpen": 1.0, "ParamEyeROpen": 1.0}

        cx, cy = meta["mouth_center"]
        probe_spec = out_dir / "verify_probe_spec.json"
        probe_spec.write_text(
            json.dumps(
                {
                    "poses": poses_dict,
                    "capture_sliders": False,
                    "capture_idle": False,
                    "camera_canvas": [float(cx), float(cy - 28.0), 210.0],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        probe(model3_path, probe_spec, verify_dir)

        cols, rows = 3, 5
        cell = 300
        sheet = Image.new("RGB", (cols * cell, rows * (cell + 26)), (24, 24, 30))
        draw = ImageDraw.Draw(sheet)
        for idx, (name, label) in enumerate(poses_list):
            r, c = divmod(idx, cols)
            x0, y0 = c * cell, r * (cell + 26)
            draw.rectangle([x0, y0, x0 + cell - 1, y0 + 24], fill=(16, 16, 22))
            draw.text((x0 + 6, y0 + 6), label, fill=(240, 240, 245))
            fp = verify_dir / f"pose_{idx:03d}.png"
            if fp.exists():
                im = Image.open(fp).convert("RGBA")
                bg = Image.new("RGBA", im.size, (235, 238, 244, 255))
                bg.alpha_composite(im)
                rgb = bg.convert("RGB")
                side = min(rgb.width, rgb.height)
                ox, oy = (rgb.width - side) // 2, (rgb.height - side) // 2
                sheet.paste(rgb.crop((ox, oy, ox + side, oy + side)).resize((cell, cell), Image.Resampling.LANCZOS), (x0, y0 + 26))
        sheet_path = out_dir / "mouth_v2_sdk_verify.png"
        sheet.save(sheet_path)
        result["verify_sheet"] = str(sheet_path)

    (out_dir / "mouth_v2_receipt.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, type=Path, help="Input .cmo3 (after head/eyes/hair rigging)")
    ap.add_argument("--face", required=True, type=Path, help="Character's SeeThrough face.png")
    ap.add_argument("--mouth", required=True, type=Path, help="Character's SeeThrough mouth.png")
    ap.add_argument("--output", required=True, type=Path, help="Output directory for MouthV2.cmo3 & sdk/")
    ap.add_argument("--kind", choices=("normal", "canine", "shark", "vampire"), default="normal")
    ap.add_argument("--width-scale", type=float, default=1.25, help="Mouth width multiplier relative to raw closed mouth")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    res = bind_mouth(args.source, args.face, args.mouth, args.output, args.kind, args.width_scale, not args.no_verify)
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
