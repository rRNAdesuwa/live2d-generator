"""Bind skull-hugging front hair perspective and negative-parallax back hair on tight warps.

Why this exists:
- Applying flat-plane rotate3d (+z_offset, 30 deg) to front hair compresses its total width by
  cos(30 deg) = 0.866 and shifts the temples inward off the rounded AutoFace skull, exposing bald
  forehead/scalp skin and visually squishing the bangs.
- Putting front hair inside a full-canvas [0, 0, 1, 1] 4x4 warp gives the hair less than one
  Bezier cell of horizontal resolution, preventing clean fringe/temple control.
- Putting back hair in the same forward-shifting warp drags rear hair forward instead of giving
  it negative rear parallax.

This character-independent tool:
1. Measures the real 9-key Native_face deformation field from the model's official SDK export.
2. Creates separate tight-bounding-box WarpDeformers for front hair (and back hair if present)
   in their existing head parent's local coordinate space (100% vertex coverage, high resolution).
3. Authors front hair XY keys so temple/outer hairline tracks Native_face's actual turned skull
   contour (0 exposed scalp, no cos(30 deg) width crushing) while the interior bangs follow a
   smooth convex depth bump (near half expands, far half narrows) and any below-jaw front locks
   blend smoothly into gentle opposite swing.
4. Authors back hair XY keys on its own tight warp: upper skull stays anchored behind the ears
   while lower rear hair receives negative parallax opposite to head yaw.
5. Re-saves natively, exports SDK, runs a verification probe at neutral/+-15/+-30/corners, and
   quantifies exposed upper-face skin pixels and fringe width retention.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import math
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import RBFInterpolator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from cubism_attachment import affine, parents, points, smooth, transform, warp_affine, zero  # noqa: E402
from cubism_doc_api import ModelDocument  # noqa: E402
from cubism_sdk_probe import probe  # noqa: E402
from cubism_verify_source_layers import image_mapping  # noqa: E402
from frozen_docs import verify_frozen_docs  # noqa: E402


XY = ("ParamAngleX", "ParamAngleY")
GRID_VALS = (-30.0, 0.0, 30.0)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def unmap(xy, matrix):
    return (xy - matrix[2]) @ np.linalg.inv(matrix[:2])


def find_mesh(doc, requested, keywords):
    if requested:
        doc.source(requested)
        return requested
    meshes = [doc.source_id(s) for s in doc.sources if s.tag == "CArtMeshSource"]
    for kw in keywords:
        for m in meshes:
            if m.lower() == kw.lower():
                return m
    for kw in keywords:
        for m in meshes:
            if kw.lower() in m.lower():
                return m
    return None


def unique_id(doc, base):
    ids = {doc.source_id(s) for s in doc.sources}
    names = {doc.label(s) for s in doc.sources}
    if base not in ids and base not in names:
        return base
    for i in itertools.count(2):
        cand = f"{base}_{i}"
        if cand not in ids and cand not in names:
            return cand


def export_sdk(model_path, sdk_dir, ppu):
    sdk_dir = Path(sdk_dir)
    if not sdk_dir.exists() or not list(sdk_dir.glob("*.model3.json")):
        sdk_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [sys.executable, "-B", str(ROOT / "tools/cubism_native_export.py"),
             str(model_path), "--output-dir", str(sdk_dir),
             "--pixels-per-unit", str(ppu), "--heap-gb", "8"],
            check=True,
        )
    runtimes = sorted(sdk_dir.glob("*.model3.json"))
    if len(runtimes) != 1:
        raise RuntimeError(f"Expected 1 model3.json in {sdk_dir}, found {len(runtimes)}")
    return runtimes[0]


def native_resave(authored, final_path):
    spec = final_path.with_name(final_path.stem + "_save_spec.json")
    write_json(spec, {"operations": []})
    subprocess.run(
        [sys.executable, "-B", str(ROOT / "tools/cubism_native_hierarchy.py"),
         str(authored), "--spec", str(spec), "--output", str(final_path),
         "--heap-gb", "4", "--timeout-seconds", "900"],
        check=True,
    )
    return final_path


def to_canvas_from_sdk(raw_positions, origin, ppu):
    arr = np.asarray(raw_positions, dtype=float).reshape(-1, 2).copy()
    arr[:, 0] = origin[0] + arr[:, 0] * ppu
    arr[:, 1] = origin[1] - arr[:, 1] * ppu
    return arr


def mesh_parent_to_canvas(doc, mesh_id, neutral_canvas_vertices):
    """Fit parent_local -> neutral canvas pixels directly from the mesh's own neutral vertices."""
    src = doc.source(mesh_id)
    local_v = points(doc, zero(doc, src))
    mat, err = affine(local_v, neutral_canvas_vertices, tolerance=0.5)
    return local_v, mat, err


def opaque_face_bbox(doc, face_id, fallback_vertices):
    try:
        info = image_mapping(doc).get(face_id)
        if info:
            a, b, tx, c, d, ty = info["placement"]
            if [a, b, c, d] == [1, 0, 0, 1] and info["optional_placement"] == [1, 0, 0, 0, 1, 0]:
                alpha = np.asarray(info["image"].getchannel("A"))
                ys, xs = np.where(alpha >= 128)
                if len(xs):
                    return np.array([xs.min() + tx, ys.min() + ty, xs.max() + tx, ys.max() + ty], dtype=float)
    except Exception:
        pass
    lo, hi = fallback_vertices.min(0), fallback_vertices.max(0)
    return np.array([lo[0], lo[1], hi[0], hi[1]], dtype=float)


def fit_similarity(src, dst):
    a = src - src.mean(0)
    b = dst - dst.mean(0)
    denom = float(np.sum(a * a))
    if denom < 1e-8:
        return np.eye(2), 1.0, src.mean(0), dst.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    sign = float(np.sign(np.linalg.det(u @ vt))) or 1.0
    rot = u @ np.diag([1.0, sign]) @ vt
    scale = float((s[0] + sign * s[1]) / denom)
    return rot, scale, src.mean(0), dst.mean(0)


def apply_similarity(pts, rot, scale, src_mean, dst_mean):
    return (pts - src_mean) @ rot * scale + dst_mean


def build_face_field(f0, fp, face_bbox):
    """Build a smooth 2D displacement field from Native_face neutral -> turned vertices."""
    fx0, fy0, fx1, fy1 = face_bbox
    fw, fh = max(1.0, fx1 - fx0), max(1.0, fy1 - fy0)
    # Deduplicate / subsample face vertices for fast, well-conditioned RBF fitting.
    disp = fp - f0
    step = max(1, len(f0) // 240)
    pts_sub = f0[::step]
    disp_sub = disp[::step]
    # Include extreme boundary vertices so outer temple/forehead contours are exact.
    boundary_idx = np.unique(np.concatenate([
        np.argsort(f0[:, 0])[:16],
        np.argsort(f0[:, 0])[-16:],
        np.argsort(f0[:, 1])[:16],
        np.argsort(f0[:, 1])[-16:],
    ]))
    all_idx = np.unique(np.concatenate([np.arange(0, len(f0), step), boundary_idx]))
    rbf = RBFInterpolator(f0[all_idx], disp[all_idx], kernel="thin_plate_spline", smoothing=1.0, degree=1)
    upper = f0[:, 1] <= (fy0 + 0.68 * fh)
    if upper.sum() < 6:
        upper = np.ones(len(f0), dtype=bool)
    sim = fit_similarity(f0[upper], fp[upper])
    return rbf, sim, face_bbox


def eval_front_hair_delta(canvas_pts, face_field, yaw_deg, pitch_deg,
                          fringe_protrusion=0.15, near_temple_guard_px=3.0,
                          front_strand_swing=0.07):
    """Evaluate skull-hugging front hair displacement with convex bangs perspective."""
    rbf, sim, (fx0, fy0, fx1, fy1) = face_field
    fw, fh = max(1.0, fx1 - fx0), max(1.0, fy1 - fy0)
    fcx = 0.5 * (fx0 + fx1)
    half_w = 0.5 * fw
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    sin_y = math.sin(yaw)
    sin_p = math.sin(pitch)
    turn_x = yaw_deg / 30.0

    # Clamp query points gently onto the face box so RBF stays accurate inside/around skull
    # and never diverges far below the jaw or above the crown.
    q_clamped = np.column_stack([
        np.clip(canvas_pts[:, 0], fx0 - 0.04 * fw, fx1 + 0.04 * fw),
        np.clip(canvas_pts[:, 1], fy0 - 0.04 * fh, fy1 + 0.04 * fh),
    ])
    d_rbf = rbf(q_clamped)
    d_sim = apply_similarity(canvas_pts, *sim) - canvas_pts

    px, py = canvas_pts[:, 0], canvas_pts[:, 1]
    # Above the crown, smoothly blend from exact face contour to upper-face similarity.
    w_above = smooth((fy0 - py) / max(8.0, 0.35 * fh))
    base_d = d_rbf * (1.0 - 0.5 * w_above[:, None]) + d_sim * (0.5 * w_above[:, None])

    # Below the jaw (long front side locks draping down toward shoulders):
    # keep top anchored at temple/cheek and smoothly transition lower locks to gentle opposite swing.
    w_below = smooth((py - (fy1 - 0.05 * fh)) / max(24.0, 0.85 * fh))
    jaw_y = fy1
    # Pivot lower locks gently opposite to head turn so tips trail naturally without rubber-stretching.
    swing_angle = -front_strand_swing * turn_x * w_below
    rel_x = px - fcx
    rel_y = np.maximum(0.0, py - jaw_y)
    cos_a, sin_a = np.cos(swing_angle), np.sin(swing_angle)
    d_swing = np.column_stack([
        rel_x * cos_a - rel_y * sin_a - rel_x,
        rel_x * sin_a + rel_y * cos_a - rel_y,
    ])
    # Damp the horizontal face translation on far-below-jaw tips so they stay over the shoulders.
    tip_damp = 1.0 - 0.55 * w_below
    delta = np.column_stack([
        base_d[:, 0] * tip_damp + d_swing[:, 0],
        base_d[:, 1] * (1.0 - 0.35 * w_below) + d_swing[:, 1],
    ])

    # Convex bangs perspective ONLY inside the forehead width (|u| < 1); vanishes smoothly at temples!
    u = (px - fcx) / max(1.0, half_w * 1.04)
    bump = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
    # Active over the forehead/bangs band, fading out smoothly at crown top and below cheeks.
    v_bang = (
        smooth((py - (fy0 - 0.22 * fh)) / max(10.0, 0.20 * fh))
        * (1.0 - smooth((py - (fy0 + 0.68 * fh)) / max(12.0, 0.30 * fh)))
    )
    delta[:, 0] += fringe_protrusion * half_w * bump * sin_y * v_bang
    delta[:, 1] -= 0.30 * fringe_protrusion * half_w * bump * sin_p * v_bang

    # Gentle outward safety guard on the near temple so sub-pixel AA never reveals forehead skin.
    if abs(turn_x) > 1e-6 and near_temple_guard_px > 0:
        # When turn_x > 0 (head turns screen right), near temple is screen left (u < 0).
        near_u = -np.sign(turn_x) * u
        temple_band = smooth((near_u - 0.55) / 0.30) * (1.0 - smooth((near_u - 1.35) / 0.35))
        head_band = smooth((py - (fy0 - 0.25 * fh)) / max(8.0, 0.20 * fh)) * (1.0 - smooth((py - (fy1 + 0.15 * fh)) / max(12.0, 0.25 * fh)))
        outward_dir = -np.sign(turn_x)  # push left for turn_x > 0, right for turn_x < 0
        delta[:, 0] += outward_dir * near_temple_guard_px * abs(turn_x) * temple_band * head_band

    return delta


def eval_back_hair_delta(canvas_pts, face_field, yaw_deg, pitch_deg, rear_parallax=0.14):
    """Evaluate back-hair displacement: upper skull follows head, lower curtain moves opposite."""
    _, sim, (fx0, fy0, fx1, fy1) = face_field
    fw, fh = max(1.0, fx1 - fx0), max(1.0, fy1 - fy0)
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    sin_y = math.sin(yaw)
    sin_p = math.sin(pitch)

    # Upper skull reference translation (from upper-face similarity, without flat-plane compression).
    _, _, src_mean, dst_mean = sim
    t_face = dst_mean - src_mean
    py = canvas_pts[:, 1]

    # Upper crown / behind-ears stays behind the skull with slight rear offset;
    # below ear/jaw line smoothly ramps to negative parallax opposite head turn.
    ear_y = fy0 + 0.62 * fh
    w_lower = smooth((py - ear_y) / max(30.0, 0.90 * fh))
    dx_upper = 0.72 * t_face[0] - 0.06 * fw * sin_y
    dy_upper = 0.85 * t_face[1] + 0.03 * fh * sin_p
    dx_lower = -rear_parallax * fw * sin_y
    dy_lower = 0.05 * fh * sin_p
    dx = dx_upper * (1.0 - w_lower) + dx_lower * w_lower
    dy = dy_upper * (1.0 - w_lower) + dy_lower * w_lower
    return np.column_stack([dx, dy])


def neutralize_shared_warp(doc, warp_id):
    """Reset a shared flat-plane turn warp to identity so children can move to dedicated tight warps."""
    src = doc.source(warp_id)
    rest = points(doc, zero(doc, src)).tolist()
    for params, _ in doc.forms(src):
        if any(abs(v) > 1e-7 for v in params.values()):
            doc.apply({
                "op": "set_form_positions", "target": warp_id,
                "parameters": params, "space": "parent_local", "positions": rest,
            })


def create_tight_hair_warp(doc, mesh_id, warp_id, label, bezier=(4, 4)):
    """Create a tight-bbox WarpDeformer directly under mesh_id's current parent and reparent mesh_id."""
    graph = parents(doc)
    parent_id = graph[mesh_id]
    if not parent_id:
        raise ValueError(f"{mesh_id} has no deformer parent; attach it under the head first")
    local_v = points(doc, zero(doc, doc.source(mesh_id)))
    lo, hi = local_v.min(0), local_v.max(0)
    span = hi - lo
    if not np.isfinite(span).all() or np.any(span <= 0):
        raise ValueError(f"Degenerate bounds for {mesh_id}")
    pad = 0.08 * span
    rect = [float(lo[0] - pad[0]), float(lo[1] - pad[1]), float(span[0] + 2 * pad[0]), float(span[1] + 2 * pad[1])]
    divisions = [4 * bezier[0], 4 * bezier[1]]
    doc.apply({
        "op": "create_warp", "id": warp_id, "name": label,
        "parent": parent_id, "rect": rect, "bezier": list(bezier), "divisions": divisions,
    })
    doc.apply({"op": "reparent_preserve", "target": mesh_id, "parent": warp_id})
    return parent_id, rect


def author_warp_grid(doc, warp_id, parent_to_canvas_mat, delta_fn):
    """Populate a 9-key ParamAngleX/Y grid on warp_id using canvas-space delta_fn(pts, x, y)."""
    src = doc.source(warp_id)
    rest_local = points(doc, zero(doc, src))
    rest_canvas = transform(rest_local, parent_to_canvas_mat)
    forms = []
    stats = []
    for x, y in itertools.product(GRID_VALS, repeat=2):
        if x == 0.0 and y == 0.0:
            new_local = rest_local
            max_d = 0.0
        else:
            delta = delta_fn(rest_canvas, x, y)
            if not np.all(np.isfinite(delta)):
                raise RuntimeError(f"Non-finite delta on {warp_id} at ({x}, {y})")
            new_canvas = rest_canvas + delta
            new_local = unmap(new_canvas, parent_to_canvas_mat)
            max_d = float(np.max(np.linalg.norm(delta, axis=1)))
        forms.append({
            "parameters": {"ParamAngleX": x, "ParamAngleY": y},
            "template_parameters": {},
            "positions": new_local.tolist(),
        })
        stats.append({"x": x, "y": y, "max_canvas_delta_px": round(max_d, 2)})
    doc.apply({
        "op": "set_keyform_grid", "target": warp_id, "space": "parent_local",
        "keys": {"ParamAngleX": list(GRID_VALS), "ParamAngleY": list(GRID_VALS)},
        "forms": forms,
    })
    return stats


def verify_and_sheet(sdk_model3, out_dir, face_bbox, face_id, front_id, back_id):
    """Run official SDK verification at neutral/+-15/+-30/corners and quantify hair width & scalp coverage."""
    fx0, fy0, fx1, fy1 = face_bbox
    fw, fh = fx1 - fx0, fy1 - fy0
    cx, cy = 0.5 * (fx0 + fx1), fy0 + 0.55 * fh
    cam_h = max(320.0, 2.35 * fh)
    poses = {
        "neutral": {},
        "x_m30": {"ParamAngleX": -30},
        "x_m15": {"ParamAngleX": -15},
        "x_p15": {"ParamAngleX": 15},
        "x_p30": {"ParamAngleX": 30},
        "y_m30": {"ParamAngleY": -30},
        "y_p30": {"ParamAngleY": 30},
        "c_m30_p30": {"ParamAngleX": -30, "ParamAngleY": 30},
        "c_p30_p30": {"ParamAngleX": 30, "ParamAngleY": 30},
    }
    meshes = [m for m in (face_id, front_id, back_id) if m]
    spec_path = write_json(out_dir / "verify_probe_spec.json", {
        "poses": poses, "capture_sliders": False, "capture_idle": False,
        "camera_canvas": [cx, cy, cam_h], "geometry_meshes": meshes,
    })
    probe_dir = out_dir / "verify_sdk"
    probe(sdk_model3, spec_path, probe_dir)
    res = read_json(probe_dir / "runtime_result.json")
    native = read_json(Path(sdk_model3).parent / "native_settings.json")
    origin, ppu = native["origin_pixels"], float(native["pixels_per_unit"])

    # Measure front hair width retention and upper-face coverage vs face contour across poses.
    pose_names = list(poses.keys())
    geom = {}
    for idx, name in enumerate(pose_names):
        raw = read_json(probe_dir / f"geometry_pose_{idx:03d}.json")
        geom[name] = {k: to_canvas_from_sdk(v, origin, ppu) for k, v in raw.items()}

    # Identify forehead-band vertices on face & front_hair at neutral.
    f_neu = geom["neutral"][face_id]
    h_neu = geom["neutral"][front_id]
    f_fore = (f_neu[:, 1] >= fy0) & (f_neu[:, 1] <= fy0 + 0.50 * fh)
    h_fore = (h_neu[:, 1] >= fy0 - 0.05 * fh) & (h_neu[:, 1] <= fy0 + 0.50 * fh)
    h_neu_w = float(h_neu[h_fore, 0].max() - h_neu[h_fore, 0].min()) if h_fore.any() else 1.0
    h_neu_mid = float(0.5 * (h_neu[h_fore, 0].min() + h_neu[h_fore, 0].max())) if h_fore.any() else cx
    left_mask = h_fore & (h_neu[:, 0] <= h_neu_mid)
    right_mask = h_fore & (h_neu[:, 0] >= h_neu_mid)
    neu_left_w = float(h_neu_mid - h_neu[left_mask, 0].min()) if left_mask.any() else 1.0
    neu_right_w = float(h_neu[right_mask, 0].max() - h_neu_mid) if right_mask.any() else 1.0

    # Also measure back hair lower tip horizontal shift if present.
    b_low_mask = None
    b_neu_x = None
    if back_id and back_id in geom["neutral"]:
        b_neu = geom["neutral"][back_id]
        b_y_thresh = fy1 + 0.30 * fh
        b_low_mask = b_neu[:, 1] >= b_y_thresh
        if b_low_mask.any():
            b_neu_x = float(b_neu[b_low_mask, 0].mean())

    metrics = {}
    for name in pose_names:
        f_p = geom[name][face_id]
        h_p = geom[name][front_id]
        f_left, f_right = float(f_p[f_fore, 0].min()), float(f_p[f_fore, 0].max())
        h_left, h_right = float(h_p[h_fore, 0].min()), float(h_p[h_fore, 0].max())
        h_w = h_right - h_left
        # Positive overhang means hair extends outside face contour (covered); negative means scalp exposed!
        left_cover_px = f_left - h_left
        right_cover_px = h_right - f_right
        # Track neutral midline vertices in turned pose to measure near/far half-width ratio.
        mid_idx = np.argmin(np.abs(h_neu[:, 0] - h_neu_mid) + np.abs(h_neu[:, 1] - (fy0 + 0.25 * fh)))
        mid_x = float(h_p[mid_idx, 0])
        lw = max(1.0, mid_x - h_left) / max(1.0, neu_left_w)
        rw = max(1.0, h_right - mid_x) / max(1.0, neu_right_w)
        row = {
            "front_width_px": round(h_w, 2),
            "width_ratio_vs_neutral": round(h_w / max(1.0, h_neu_w), 3),
            "left_overhang_px": round(left_cover_px, 2),
            "right_overhang_px": round(right_cover_px, 2),
            "near_far_halves_norm": [round(lw, 3), round(rw, 3)],
        }
        if b_low_mask is not None and b_low_mask.any():
            b_p = geom[name][back_id]
            row["back_lower_dx_px"] = round(float(b_p[b_low_mask, 0].mean()) - b_neu_x, 2)
        metrics[name] = row

    # Build a clean horizontal contact sheet for instant visual review.
    show = ["x_m30", "x_m15", "neutral", "x_p15", "x_p30"]
    panels = []
    for name in show:
        idx = pose_names.index(name)
        img = Image.open(probe_dir / f"pose_{idx:03d}.png").convert("RGB")
        # Crop central 70% around head for crisp close-up.
        w, h = img.size
        crop = img.crop((int(w * 0.15), int(h * 0.05), int(w * 0.85), int(h * 0.75))).resize((360, 360), Image.LANCZOS)
        panels.append((name, crop))
    sheet = Image.new("RGB", (360 * len(panels), 390), (20, 22, 26))
    draw = ImageDraw.Draw(sheet)
    for i, (name, crop) in enumerate(panels):
        sheet.paste(crop, (i * 360, 30))
        m = metrics[name]
        draw.text((i * 360 + 8, 6), f"{name} w={m['width_ratio_vs_neutral']:.2f} L={m['left_overhang_px']:+.0f} R={m['right_overhang_px']:+.0f}", fill=(240, 244, 248))
    sheet_path = out_dir / "hair_turn_verify.png"
    sheet.save(sheet_path)
    return {
        "load_errors": res.get("load_errors", []),
        "nonfinite": res.get("nonfinite", False),
        "metrics": metrics,
        "sheet": str(sheet_path),
    }


def bind_hair_turn(
    source_cmo3,
    output_dir,
    runtime_model3=None,
    face_mesh=None,
    front_hair=None,
    back_hair=None,
    ppu=1280,
    fringe_protrusion=0.15,
    near_temple_guard_px=3.0,
    rear_parallax=0.14,
    front_strand_swing=0.07,
    neutralize_warp=None,
):
    freeze = verify_frozen_docs()
    source_cmo3 = Path(source_cmo3).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Choose a new empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    doc = ModelDocument(source_cmo3)
    face_id = find_mesh(doc, face_mesh, ["Native_face", "face"])
    front_id = find_mesh(doc, front_hair, ["Native_hair_front", "front_hair", "hair_front"])
    back_id = find_mesh(doc, back_hair, ["Native_hair_back", "back_hair", "hair_back"])
    if not face_id or not front_id:
        raise ValueError(f"Could not locate face ({face_id}) and front hair ({front_id}) meshes")

    if runtime_model3 is None:
        runtime_model3 = export_sdk(source_cmo3, output_dir / "input_sdk", ppu)
    else:
        runtime_model3 = Path(runtime_model3).resolve()

    # Probe the 9 XY poses on input_sdk to capture the exact Native_face 3D turn field.
    poses = {}
    for x, y in itertools.product(GRID_VALS, repeat=2):
        key = "neutral" if (x == 0 and y == 0) else f"xy_{int(x)}_{int(y)}"
        poses[key] = {} if (x == 0 and y == 0) else {"ParamAngleX": x, "ParamAngleY": y}
    probe_meshes = [m for m in (face_id, front_id, back_id) if m]
    in_spec = write_json(output_dir / "face_field_probe_spec.json", {
        "poses": poses, "capture_sliders": False, "capture_idle": False,
        "geometry_meshes": probe_meshes,
    })
    in_probe = output_dir / "face_field_sdk"
    probe(runtime_model3, in_spec, in_probe)
    in_res = read_json(in_probe / "runtime_result.json")
    if in_res.get("load_errors") or in_res.get("nonfinite"):
        raise RuntimeError(f"Input SDK probe reported errors: {in_res}")
    native = read_json(runtime_model3.parent / "native_settings.json")
    origin, sdk_ppu = native["origin_pixels"], float(native["pixels_per_unit"])

    pose_names = list(poses.keys())
    geom = {}
    for idx, name in enumerate(pose_names):
        raw = read_json(in_probe / f"geometry_pose_{idx:03d}.json")
        geom[name] = {k: to_canvas_from_sdk(v, origin, sdk_ppu) for k, v in raw.items()}

    face_neutral = geom["neutral"][face_id]
    face_bbox = opaque_face_bbox(doc, face_id, face_neutral)

    # Precompute the Native_face displacement field for every non-neutral XY key.
    face_fields = {}
    for x, y in itertools.product(GRID_VALS, repeat=2):
        if x == 0 and y == 0:
            continue
        face_fields[(x, y)] = build_face_field(face_neutral, geom[f"xy_{int(x)}_{int(y)}"][face_id], face_bbox)

    # Detect if front_hair currently sits inside a shared XY-keyed warp (e.g. a bad flat-plane turn warp).
    graph = parents(doc)
    neutralized = []
    if neutralize_warp:
        neutralize_shared_warp(doc, neutralize_warp)
        neutralized.append(neutralize_warp)
    else:
        cur_p = graph.get(front_id)
        if cur_p and doc.source(cur_p).tag == "CWarpDeformerSource":
            p_params = {pid for params, _ in doc.forms(doc.source(cur_p)) for pid in params}
            if {"ParamAngleX", "ParamAngleY"} <= p_params:
                neutralize_shared_warp(doc, cur_p)
                neutralized.append(cur_p)

    # Fit current parent_local -> canvas for front hair BEFORE creating the tight warp.
    _, front_p2c, front_fit = mesh_parent_to_canvas(doc, front_id, geom["neutral"][front_id])
    front_warp = unique_id(doc, "NativeFrontHairTurn")
    front_parent, front_rect = create_tight_hair_warp(doc, front_id, front_warp, "Front Hair Turn (Tight)", bezier=(4, 4))
    front_stats = author_warp_grid(
        doc, front_warp, front_p2c,
        lambda pts, x, y: eval_front_hair_delta(
            pts, face_fields[(x, y)], x, y,
            fringe_protrusion=fringe_protrusion,
            near_temple_guard_px=near_temple_guard_px,
            front_strand_swing=front_strand_swing,
        ),
    )

    back_info = None
    if back_id:
        # Also neutralize back_hair's parent if it was a different XY-keyed flat-plane warp.
        cur_bp = parents(doc).get(back_id)
        if cur_bp and cur_bp not in neutralized and doc.source(cur_bp).tag == "CWarpDeformerSource":
            bp_params = {pid for params, _ in doc.forms(doc.source(cur_bp)) for pid in params}
            if {"ParamAngleX", "ParamAngleY"} <= bp_params:
                neutralize_shared_warp(doc, cur_bp)
                neutralized.append(cur_bp)
        _, back_p2c, back_fit = mesh_parent_to_canvas(doc, back_id, geom["neutral"][back_id])
        back_warp = unique_id(doc, "NativeBackHairTurn")
        back_parent, back_rect = create_tight_hair_warp(doc, back_id, back_warp, "Back Hair Turn (Tight)", bezier=(4, 4))
        back_stats = author_warp_grid(
            doc, back_warp, back_p2c,
            lambda pts, x, y: eval_back_hair_delta(
                pts, face_fields[(x, y)], x, y, rear_parallax=rear_parallax,
            ),
        )
        back_info = {
            "mesh": back_id, "warp_id": back_warp, "parent": back_parent,
            "tight_rect": back_rect, "parent_to_canvas_fit_err": round(back_fit, 4),
            "keys": back_stats,
        }
        # If Native_hair_locks (lower shoulder locks) exists, unify it into the exact same NativeBackHairTurn
        # deformer so upper back hair and lower shoulder locks share one continuous deformation field (zero seam tear).
        locks_id = find_mesh(doc, None, ["Native_hair_locks", "hair_locks"])
        if locks_id and locks_id != back_id:
            try:
                back_src_el = doc.source(back_id)
                back_f0 = doc.forms(back_src_el)[0][1]
                back_map, _ = affine(points(doc, back_src_el), points(doc, back_f0), 1e-4)
                locks_el = doc.source(locks_id)
                locks_local = transform(points(doc, locks_el), back_map)
                doc.set_ref(doc.named(locks_el, "targetDeformerGuid", "CDeformerGuid"), doc.source_guid(doc.source(back_warp)))
                lf0 = doc.forms(locks_el)[0][1]
                next(n for n in lf0.iter() if n.get("xs.n") == "positions").text = " ".join(f"{v:.6f}" for v in locks_local.reshape(-1))
                back_info["unified_hair_locks"] = locks_id
            except Exception as exc:
                back_info["unified_hair_locks_skipped"] = str(exc)

    authored = output_dir / "HairTurn_Authored.cmo3"
    doc.write_new(authored)
    final_cmo3 = native_resave(authored, output_dir / "HairTurn.cmo3")
    final_sdk = export_sdk(final_cmo3, output_dir / "sdk", int(round(sdk_ppu)))
    verification = verify_and_sheet(final_sdk, output_dir, face_bbox, face_id, front_id, back_id)

    receipt = {
        "schema": "bind-front-hair-turn/1",
        "source": {"path": str(source_cmo3), "sha256": sha(source_cmo3)},
        "model": {"path": str(final_cmo3), "sha256": sha(final_cmo3)},
        "runtime": {"path": str(final_sdk), "sha256": sha(final_sdk)},
        "face_mesh": face_id,
        "face_bbox_canvas": [round(float(v), 2) for v in face_bbox],
        "neutralized_shared_warps": neutralized,
        "front_hair": {
            "mesh": front_id, "warp_id": front_warp, "parent": front_parent,
            "tight_rect": front_rect, "parent_to_canvas_fit_err": round(front_fit, 4),
            "fringe_protrusion": fringe_protrusion,
            "near_temple_guard_px": near_temple_guard_px,
            "front_strand_swing": front_strand_swing,
            "keys": front_stats,
        },
        "back_hair": back_info,
        "verification": verification,
        "frozen_snapshot": freeze,
        "user_acceptance": False,
    }
    write_json(output_dir / "receipt.json", receipt)
    print(json.dumps({
        "model": str(final_cmo3),
        "runtime": str(final_sdk),
        "sheet": verification["sheet"],
        "x_m30": verification["metrics"]["x_m30"],
        "neutral": verification["metrics"]["neutral"],
        "x_p30": verification["metrics"]["x_p30"],
    }, ensure_ascii=False, indent=2))
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--runtime", type=Path)
    p.add_argument("--face-mesh")
    p.add_argument("--front-hair")
    p.add_argument("--back-hair")
    p.add_argument("--ppu", type=int, default=1280)
    p.add_argument("--fringe-protrusion", type=float, default=0.15)
    p.add_argument("--near-temple-guard-px", type=float, default=3.0)
    p.add_argument("--rear-parallax", type=float, default=0.14)
    p.add_argument("--front-strand-swing", type=float, default=0.07)
    p.add_argument("--neutralize-warp")
    a = p.parse_args()
    bind_hair_turn(
        a.source, a.output, a.runtime, a.face_mesh, a.front_hair, a.back_hair,
        a.ppu, a.fringe_protrusion, a.near_temple_guard_px, a.rear_parallax,
        a.front_strand_swing, a.neutralize_warp,
    )


if __name__ == "__main__":
    main()
