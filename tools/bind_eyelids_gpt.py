"""Bind GPT-style thick upward-opening-arc (U) eye blink and fix full-range ParamAngleZ.

Fixes two common Cubism native-front defects on any character model:
1. Blink quality:
   - Measures the real per-column upper/lower eye opening directly from each eye_white
     ArtMesh texture and the real main lash stroke from each lash ArtMesh texture.
   - Re-meshes eye_white and lash to a smooth dense grid (32x24) when safe/possible.
   - Translates the upper lash stroke DOWN at high thickness retention (default 0.88) and
     brings the lower lid UP to meet it seamlessly on a smooth upward-opening shallow U-arc
     (and an inverted smiling crescent arc when ParamEye*Smile = 1), compressing ONLY the
     open eye aperture between upper and lower boundaries so triangles stay monotonic.
   - Sets eye_white and iris opacity to 0 at ParamEye*Open = 0 (and 1 at >= 0.06) while
     preserving existing iris gaze keyforms (ParamEyeBallX/Y).
2. ParamAngleZ head-disappearance bug:
   - In Cubism Core, if a RotationDeformer (e.g. Rotation2) is keyed only on a sub-range
     like [-15, 0, +15] while ParamAngleZ has minValue=-30, maxValue=+30, dragging
     ParamAngleZ past +-15 causes Cubism to drop its dynamic visibility to 0 and hide the
     entire head!
   - This tool audits every deformer keyed on ParamAngleZ (and ParamBodyAngleX/Y/Z) and
     extends outer keys to match each parameter's exact [minValue, maxValue] while keeping
     safe bounded rotation angles (default +-12 deg at +-30).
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
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from cubism_attachment import affine, points, transform, zero  # noqa: E402
from cubism_compact_mesh import apply as compact  # noqa: E402
from cubism_doc_api import ModelDocument  # noqa: E402
from cubism_sdk_probe import probe  # noqa: E402
from cubism_verify_source_layers import image_mapping  # noqa: E402
from frozen_docs import verify_frozen_docs  # noqa: E402


OPEN_KEYS = (0.0, 0.06, 1.0 / 3.0, 2.0 / 3.0, 1.0)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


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


def default_param_form(doc, source):
    """Return the form matching every bound parameter's defaultValue (e.g. EyeOpen=1, Smile=0)."""
    forms = doc.forms(source)
    if len(forms) == 1:
        return forms[0][1]
    for params, form in forms:
        if all(math.isclose(v, float(doc.field(doc.parameters[pid], "defaultValue").text), abs_tol=1e-5)
               for pid, v in params.items()):
            return form
    return zero(doc, source)


def reset_to_single_neutral_form(doc, target_id):
    """Collapse an ArtMesh back to its default-open neutral form so compact_mesh can upgrade density."""
    from cubism_authoring_ops import install_single_form
    src = doc.source(target_id)
    neutral = default_param_form(doc, src)
    install_single_form(doc, src, neutral)
    doc.refresh_index()


def mesh_rgba_in_canvas(doc, images, mesh_id):
    """Return opaque pixel (x, y) coordinates and RGBA values inside mesh_id's native bbox."""
    info = images[mesh_id]
    a, b, tx, c, d, ty = info["placement"]
    if [a, b, c, d] != [1, 0, 0, 1] or info["optional_placement"] != [1, 0, 0, 0, 1, 0]:
        raise ValueError(f"{mesh_id} does not have unit registered placement")
    rgba = np.asarray(info["image"].convert("RGBA"))
    src = doc.source(mesh_id)
    v = points(doc, src)
    x0, y0 = np.floor(v.min(0)).astype(int)
    x1, y1 = np.ceil(v.max(0)).astype(int)
    # Clip image slice to this side's mesh bounding box (crucial when LEFT/RIGHT share a texture).
    lx0 = max(0, int(x0 - tx))
    ly0 = max(0, int(y0 - ty))
    lx1 = min(rgba.shape[1], int(x1 - tx) + 1)
    ly1 = min(rgba.shape[0], int(y1 - ty) + 1)
    crop = rgba[ly0:ly1, lx0:lx1]
    yy, xx = np.where(crop[:, :, 3] >= 64)
    if len(xx) == 0:
        raise ValueError(f"No opaque pixels found in {mesh_id} mesh bounds")
    cx = xx.astype(float) + lx0 + tx + 0.5
    cy = yy.astype(float) + ly0 + ty + 0.5
    return np.column_stack([cx, cy]), crop[yy, xx], [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]


def measure_eye(doc, images, side):
    white_id = f"Native_eye_white_{side}"
    lash_id = f"Native_lash_{side}"
    w_xy, w_rgba, w_rect = mesh_rgba_in_canvas(doc, images, white_id)
    l_xy, l_rgba, l_rect = mesh_rgba_in_canvas(doc, images, lash_id)

    # Per-column upper & lower aperture boundary from eye_white alpha.
    w_mask = w_rgba[:, 3] >= 96
    w_pts = w_xy[w_mask] if w_mask.sum() >= 10 else w_xy
    bins = np.rint(w_pts[:, 0]).astype(int)
    xs, tops, bots = [], [], []
    for col in np.unique(bins):
        ys = np.sort(w_pts[bins == col, 1])
        if len(ys) >= 2:
            xs.append(float(col))
            tops.append(float(ys[0]))
            bots.append(float(ys[-1]))
    if len(xs) < 4:
        raise ValueError(f"Eye white {white_id} too narrow to measure profile")
    xs = np.array(xs)
    tops = gaussian_filter1d(np.array(tops), sigma=1.2, mode="nearest")
    bots = gaussian_filter1d(np.array(bots), sigma=1.2, mode="nearest")

    # Measure main upper lash stroke center & thickness from dark lash pixels.
    lum = l_rgba[:, :3].astype(float) @ np.array([0.2126, 0.7152, 0.0722])
    dark = (l_rgba[:, 3] >= 96) & (lum < 155)
    l_pts = l_xy[dark] if dark.sum() >= 10 else l_xy
    # Upper lash sits near/above the eye_white upper boundary.
    w_mid_y = float(np.median(0.5 * (tops + bots)))
    upper_lash_pts = l_pts[l_pts[:, 1] <= w_mid_y + 2.0]
    lbins = np.rint(upper_lash_pts[:, 0]).astype(int)
    lxs, ltop_edge, lbot_edge = [], [], []
    for col in np.unique(lbins):
        ys = np.sort(upper_lash_pts[lbins == col, 1])
        if len(ys) >= 2:
            # Take longest contiguous dark run (the main upper eyelash stroke).
            runs = np.split(ys, np.where(np.diff(ys) > 2.5)[0] + 1)
            main_run = max(runs, key=len)
            lxs.append(float(col))
            ltop_edge.append(float(main_run[0]))
            lbot_edge.append(float(main_run[-1]))
    if len(lxs) >= 4:
        stroke_thickness = float(np.median(np.array(lbot_edge) - np.array(ltop_edge)))
    else:
        stroke_thickness = max(3.0, 0.18 * float(np.max(bots - tops)))

    # Corner anchors: use leftmost & rightmost eye_white columns (or upper lash ends).
    span = float(xs[-1] - xs[0])
    cx = float(0.5 * (xs[0] + xs[-1]))
    max_open = float(np.max(bots - tops))
    # Corner vertical level: near lower-middle of eye so closed lid sits naturally at lower rim.
    left_corner_y = float(0.35 * tops[0] + 0.65 * bots[0])
    right_corner_y = float(0.35 * tops[-1] + 0.65 * bots[-1])
    return {
        "white_id": white_id,
        "lash_id": lash_id,
        "white_rect": w_rect,
        "lash_rect": l_rect,
        "columns": xs,
        "top": tops,
        "bottom": bots,
        "cx": cx,
        "x0": float(xs[0]),
        "x1": float(xs[-1]),
        "span": span,
        "max_open": max_open,
        "left_corner_y": left_corner_y,
        "right_corner_y": right_corner_y,
        "stroke_thickness_px": round(stroke_thickness, 2),
    }


def bind_eyelids(doc, images, arc_sag_ratio=0.115, lash_thickness=0.88, smile_arch_ratio=0.095, remesh=True):
    """Apply GPT-style thick upward-opening U-arc blink aligned to measured neutral face tilt."""
    # 1) Measure both eyes first so we can compute the true neutral face roll angle (tilt)
    #    from left-to-right eye-white centroids instead of relying on noisy per-eye corner slopes.
    recs = {}
    eye_centroids = {}
    for side in ("LEFT", "RIGHT"):
        recs[side] = measure_eye(doc, images, side)
        w_xy, _, _ = mesh_rgba_in_canvas(doc, images, f"Native_eye_white_{side}")
        eye_centroids[side] = w_xy.mean(axis=0)

    cL, cR = eye_centroids["LEFT"], eye_centroids["RIGHT"]
    p_left, p_right = (cL, cR) if cL[0] < cR[0] else (cR, cL)
    face_tilt_rad = math.atan2(float(p_right[1] - p_left[1]), float(p_right[0] - p_left[0]))
    # Clamp tilt to a sensible face-roll range (+-18 deg) as safety guard
    face_tilt_rad = max(-math.radians(18.0), min(math.radians(18.0), face_tilt_rad))
    tilt_slope = math.tan(face_tilt_rad)

    eye_records = {}
    for side, short in (("LEFT", "L"), ("RIGHT", "R")):
        rec = recs[side]
        opening = f"ParamEye{short}Open"
        smile = f"ParamEye{short}Smile"
        for pid, default in ((opening, 1.0), (smile, 0.0)):
            if pid in doc.parameters:
                doc.apply({"op": "set_parameter", "parameter": pid,
                           "values": {"minValue": 0.0, "maxValue": 1.0, "defaultValue": default}})

        xs, tops, bots = rec["columns"], rec["top"], rec["bottom"]
        x0, x1, span = rec["x0"], rec["x1"], max(4.0, rec["span"])
        cx = rec["cx"]
        # Anchor closed eye vertical center from this eye's corner midpoint, then orient the
        # closed-lid baseline along the measured whole-face tilt angle so both eyes stay parallel
        # to the character's actual face plane!
        eye_mid_y = 0.5 * (rec["left_corner_y"] + rec["right_corner_y"])
        # Sag downward (+y in image coords) at center => upward-opening U-arc!
        sag_px = max(2.2, arc_sag_ratio * span)
        smile_arch_px = max(2.0, smile_arch_ratio * span)

        for kind, mesh_id, rect in (
            ("eye_white", rec["white_id"], rec["white_rect"]),
            ("lash", rec["lash_id"], rec["lash_rect"]),
        ):
            src = doc.source(mesh_id)
            if remesh:
                # Safely upgrade mesh density to 32x24 for silky smooth U-arc curves.
                if len(doc.forms(src)) > 1:
                    # Only reset if solely keyed on eye open/smile (never destroy unrelated keys).
                    pids = {k for p, _ in doc.forms(src) for k in p}
                    if pids <= {opening, smile}:
                        reset_to_single_neutral_form(doc, mesh_id)
                if len(doc.forms(doc.source(mesh_id))) == 1:
                    compact(doc, {"target": mesh_id, "rect": rect, "divisions": [32, 24]}, parent_tolerance=1e-5)

            src = doc.source(mesh_id)
            native = points(doc, src)
            local = points(doc, default_param_form(doc, src))
            a_mat, fit_err = affine(native, local, tolerance=5e-4)

            px, py = native[:, 0], native[:, 1]
            top = np.interp(px, xs, tops)
            bottom = np.interp(px, xs, bots)
            height = np.maximum(bottom - top, 2.0)

            # Smooth normalized horizontal coordinate u in [0, 1] across the eye span,
            # with bounded soft continuation past the corners (prevents outer corner hooks/frames).
            t_raw = (px - x0) / span
            t_clamped = np.clip(t_raw, 0.0, 1.0)
            t_ext = np.tanh((t_raw - t_clamped) * 1.4) / 1.4
            dx_from_cx = (t_clamped + t_ext - 0.5) * span
            baseline = eye_mid_y + tilt_slope * dx_from_cx
            parabola = 4.0 * t_clamped * (1.0 - t_clamped) + 4.0 * (1.0 - 2.0 * t_clamped) * t_ext
            # Normal closed eye: upward-opening shallow U-arc (center dips DOWN, +sag_px).
            closed_neutral = baseline + sag_px * parabola
            # Smile closed eye: downward-opening happy crescent (center lifts UP, -smile_arch_px).
            closed_smile = (baseline - 0.25 * rec["max_open"]) - smile_arch_px * parabola

            # Band boundaries separating:
            #   1) Crease / upper-lid skin above main lash stroke -> folds softly (~28%) onto lash top
            #   2) Main upper lash stroke (`crease_hinge .. top_hinge`) -> keeps bold stroke (~86%)
            #      NOTE: `top_hinge` sits slightly INSIDE the solid upper lash bottom (`top - 0.06*height`)
            #      so zero transparent skin gap ever separates upper lash from the closed seam!
            #   3) Eye aperture (`top_hinge .. bot_hinge`) -> collapses to 1% (strictly monotonic)
            #   4) Lower eyelid rim (`py > bot_hinge`) -> compresses tightly to 4% directly into the
            #      solid upper-lash bottom edge so NO second ghost line remains below the closed lid!
            top_hinge = top - 0.06 * height
            bot_hinge = bottom + 0.04 * height
            aperture = np.maximum(bot_hinge - top_hinge, 1.5)
            lash_band = max(3.0, min(rec["stroke_thickness_px"] * 1.15, 0.30 * rec["max_open"]))
            crease_hinge = top_hinge - lash_band

            cells = []
            for smiling, opened in itertools.product((0.0, 1.0), OPEN_KEYS):
                closed_curve = (1.0 - smiling) * closed_neutral + smiling * closed_smile
                # As eye closes: lower lid rises smoothly to meet the closed U-arc; upper lid descends to meet it!
                smile_lower_lift = smiling * (0.20 * height + 0.14 * rec["max_open"] * np.maximum(0.0, 4.0 * t_clamped * (1.0 - t_clamped)))
                lower_target = opened * (bot_hinge - smile_lower_lift) + (1.0 - opened) * closed_curve
                # At opened=0, aperture shrinks to 1% (monotonic, non-inverting) so upper & lower rims fuse!
                ratio = max(opened, 0.01) * (1.0 - 0.35 * smiling)
                upper_target = lower_target - ratio * aperture
                # Main upper lash keeps bold stroke (~86%); crease folds (~28%); lower rim tucks completely (~4%)!
                upper_thick = 1.0 - (1.0 - min(0.86, lash_thickness)) * (1.0 - opened)
                crease_thick = 1.0 - 0.72 * (1.0 - opened)
                lower_thick = 1.0 - 0.96 * (1.0 - opened)

                crease_target = upper_target - lash_band * upper_thick
                mapped_y = np.where(
                    py < crease_hinge,
                    crease_target + (py - crease_hinge) * crease_thick,
                    np.where(
                        py < top_hinge,
                        upper_target + (py - top_hinge) * upper_thick,
                        np.where(
                            py > bot_hinge,
                            lower_target + (py - bot_hinge) * lower_thick,
                            upper_target + (py - top_hinge) * ratio,
                        ),
                    ),
                )
                moved = native.copy()
                moved[:, 1] = mapped_y
                pos = local if (opened == 1.0 and smiling == 0.0) else transform(moved, a_mat)
                cell = {
                    "parameters": {opening: opened, smile: smiling},
                    "template_parameters": {},
                    "positions": pos.tolist(),
                }
                if kind == "eye_white":
                    cell["opacity"] = 0.0 if opened == 0.0 else 1.0
                cells.append(cell)

            doc.apply({
                "op": "set_keyform_grid",
                "target": mesh_id,
                "space": "parent_local",
                "keys": {opening: list(OPEN_KEYS), smile: [0.0, 1.0]},
                "forms": cells,
            })

        # Ensure iris opacity drops cleanly to 0 at opened == 0 while PRESERVING any existing gaze keys!
        iris_id = f"Native_iris_{side}"
        if any(doc.source_id(s) == iris_id for s in doc.sources):
            iris_src = doc.source(iris_id)
            existing_forms = doc.forms(iris_src)
            existing_axes = {}
            for p, _ in existing_forms:
                for k, v in p.items():
                    if k != opening:
                        existing_axes.setdefault(k, set()).add(v)
            ordered_other = {k: sorted(v) for k, v in existing_axes.items()}
            # Map existing positions by non-opening parameter tuple.
            pos_by_other = {}
            for p, f in existing_forms:
                if p.get(opening, 1.0) >= 0.5 or not pos_by_other:
                    key = tuple(p[k] for k in ordered_other)
                    pos_by_other[key] = points(doc, f).tolist()
            iris_open = [0.0, 0.06, 1.0]
            new_axes = {**ordered_other, opening: iris_open}
            template_params = dict(existing_forms[0][0])
            iris_cells = []
            other_combos = list(itertools.product(*ordered_other.values())) if ordered_other else [()]
            for other_vals in other_combos:
                base_pos = pos_by_other[other_vals]
                other_dict = dict(zip(ordered_other.keys(), other_vals))
                for o in iris_open:
                    iris_cells.append({
                        "parameters": {**other_dict, opening: o},
                        "template_parameters": template_params,
                        "positions": base_pos,
                        "opacity": 0.0 if o == 0.0 else 1.0,
                    })
            doc.apply({
                "op": "set_keyform_grid",
                "target": iris_id,
                "space": "parent_local",
                "keys": new_axes,
                "forms": iris_cells,
            })
            doc.apply({"op": "set_clipping", "target": iris_id, "masks": [rec["white_id"]]})

        eye_records[side] = {
            "span_px": round(span, 2),
            "max_open_px": round(rec["max_open"], 2),
            "closed_sag_px": round(sag_px, 2),
            "measured_lash_thickness_px": rec["stroke_thickness_px"],
            "lash_thickness_retention": lash_thickness,
            "measured_face_tilt_deg": round(math.degrees(face_tilt_rad), 3),
        }
    return eye_records


def fix_full_range_rotations(doc, head_roll_max_deg=12.0):
    """Ensure every RotationDeformer covers its driving parameter's full [minValue, maxValue].

    Prevents Cubism Core from hiding the head (or any child branch) when a slider like
    ParamAngleZ (+-30) is pulled beyond a sub-range keyform like +-15.
    """
    fixed = []
    for s in doc.sources:
        if s.tag != "CRotationDeformerSource":
            continue
        sid = doc.source_id(s)
        forms = doc.forms(s)
        if len(forms) <= 1:
            continue
        pkeys = {}
        for p, _ in forms:
            for k, v in p.items():
                pkeys.setdefault(k, set()).add(v)
        if len(pkeys) != 1:
            continue
        pid, vals = next(iter(pkeys.items()))
        vals = sorted(vals)
        pnode = doc.parameters[pid]
        pmin = float(doc.field(pnode, "minValue").text)
        pmax = float(doc.field(pnode, "maxValue").text)
        if math.isclose(vals[0], pmin, abs_tol=1e-5) and math.isclose(vals[-1], pmax, abs_tol=1e-5):
            continue
        # Rebuild keys to span [pmin, 0, pmax] (preserving native origin & safe bounded angle).
        zero_form = zero(doc, s)
        ox, oy = float(zero_form.get("originX")), float(zero_form.get("originY"))
        base_angle = float(zero_form.get("angle"))
        # Preserve existing angle direction & scale safely into head_roll_max_deg for ParamAngleZ.
        pos_form = next((f for p, f in forms if p[pid] > 0), None)
        neg_form = next((f for p, f in forms if p[pid] < 0), None)
        if pid == "ParamAngleZ":
            sign = 1.0
            if pos_form is not None and float(pos_form.get("angle")) < base_angle:
                sign = -1.0
            ang_min = base_angle - sign * head_roll_max_deg
            ang_max = base_angle + sign * head_roll_max_deg
        else:
            ang_min = float(neg_form.get("angle")) if neg_form is not None else base_angle
            ang_max = float(pos_form.get("angle")) if pos_form is not None else base_angle
        new_keys = [pmin, 0.0, pmax] if pmin < 0.0 < pmax else [pmin, pmax]
        new_angles = [ang_min, base_angle, ang_max] if len(new_keys) == 3 else [ang_min, ang_max]
        rot_template = dict(forms[0][0])
        cells = [
            {
                "parameters": {pid: k},
                "template_parameters": rot_template,
                "values": {
                    "angle": ang, "originX": ox, "originY": oy,
                    "scale": 1.0, "isReflectX": False, "isReflectY": False,
                },
            }
            for k, ang in zip(new_keys, new_angles)
        ]
        doc.apply({
            "op": "set_keyform_grid",
            "target": sid,
            "space": "parent_local",
            "keys": {pid: new_keys},
            "forms": cells,
        })
        fixed.append({
            "deformer": sid,
            "parameter": pid,
            "old_keys": vals,
            "new_keys": new_keys,
            "new_angles_deg": new_angles,
        })
    return fixed


def verify_and_render(sdk_model3, out_dir, eye_center_xy):
    cx, cy = eye_center_xy
    poses = {
        "open_100": {},
        "open_67": {"ParamEyeLOpen": 2.0 / 3.0, "ParamEyeROpen": 2.0 / 3.0},
        "open_33": {"ParamEyeLOpen": 1.0 / 3.0, "ParamEyeROpen": 1.0 / 3.0},
        "closed_0": {"ParamEyeLOpen": 0.0, "ParamEyeROpen": 0.0},
        "smile_closed": {"ParamEyeLOpen": 0.0, "ParamEyeROpen": 0.0, "ParamEyeLSmile": 1.0, "ParamEyeRSmile": 1.0},
        "wink_L": {"ParamEyeLOpen": 0.0, "ParamEyeROpen": 1.0},
        "wink_R": {"ParamEyeLOpen": 1.0, "ParamEyeROpen": 0.0},
        "turn_L_closed": {"ParamAngleX": -30.0, "ParamEyeLOpen": 0.0, "ParamEyeROpen": 0.0},
        "turn_R_closed": {"ParamAngleX": 30.0, "ParamEyeLOpen": 0.0, "ParamEyeROpen": 0.0},
        "z_m30": {"ParamAngleZ": -30.0},
        "z_m15": {"ParamAngleZ": -15.0},
        "z_p15": {"ParamAngleZ": 15.0},
        "z_p30": {"ParamAngleZ": 30.0},
    }
    # 1) Close-up sheet for blink/eyes
    eye_poses = {k: poses[k] for k in ("open_100", "open_67", "open_33", "closed_0", "smile_closed", "wink_L", "wink_R", "turn_L_closed", "turn_R_closed")}
    spec_eye = write_json(out_dir / "verify_eye_spec.json", {
        "poses": eye_poses, "capture_sliders": False, "capture_idle": False,
        "camera_canvas": [cx, cy, 240.0],
    })
    eye_dir = out_dir / "verify_eye_sdk"
    probe(sdk_model3, spec_eye, eye_dir)

    # 2) Full-head sheet for ParamAngleZ -30..+30 verification
    z_poses = {k: poses[k] for k in ("z_m30", "z_m15", "open_100", "z_p15", "z_p30")}
    spec_z = write_json(out_dir / "verify_z_spec.json", {
        "poses": z_poses, "capture_sliders": False, "capture_idle": False,
        "camera_canvas": [cx, cy + 40.0, 520.0],
    })
    z_dir = out_dir / "verify_z_sdk"
    probe(sdk_model3, spec_z, z_dir)

    def make_sheet(folder, names, out_png, cols=5, tile=320):
        rows_n = math.ceil(len(names) / cols)
        sheet = Image.new("RGB", (cols * tile, rows_n * (tile + 28)), (22, 24, 28))
        draw = ImageDraw.Draw(sheet)
        stats = {}
        for i, name in enumerate(names):
            img = Image.open(folder / f"pose_{i:03d}.png").convert("RGBA")
            arr = np.asarray(img)
            nonempty = int((arr[:, :, 3] > 16).sum())
            stats[name] = nonempty
            rgb = Image.new("RGB", img.size, (240, 242, 246))
            rgb.paste(img, mask=img.getchannel("A"))
            w, h = rgb.size
            crop = rgb.crop((int(w * 0.12), int(h * 0.12), int(w * 0.88), int(h * 0.88))).resize((tile, tile), Image.LANCZOS)
            r, c = divmod(i, cols)
            sheet.paste(crop, (c * tile, r * (tile + 28) + 28))
            draw.text((c * tile + 8, r * (tile + 28) + 6), f"{name} ({nonempty:,}px)", fill=(240, 244, 248))
        sheet.save(out_png)
        return stats

    eye_stats = make_sheet(eye_dir, list(eye_poses.keys()), out_dir / "blink_verify.png", cols=5, tile=300)
    z_stats = make_sheet(z_dir, list(z_poses.keys()), out_dir / "angle_z_verify.png", cols=5, tile=300)
    # Fail loudly if head disappeared at z_m30 or z_p30 (< 70% of neutral head pixels)!
    neu_px = max(1, z_stats["open_100"])
    z_ratio = {k: round(z_stats[k] / neu_px, 3) for k in ("z_m30", "z_m15", "z_p15", "z_p30")}
    if min(z_ratio.values()) < 0.75:
        raise RuntimeError(f"Head disappeared or clipped on ParamAngleZ sweep: {z_ratio}")
    return {
        "blink_sheet": str(out_dir / "blink_verify.png"),
        "angle_z_sheet": str(out_dir / "angle_z_verify.png"),
        "z_pixel_ratios_vs_neutral": z_ratio,
        "eye_pixels": eye_stats,
    }


def run(source_cmo3, output_dir, ppu=1280, arc_sag_ratio=0.115, lash_thickness=0.90,
        smile_arch_ratio=0.095, head_roll_max_deg=12.0, no_remesh=False):
    freeze = verify_frozen_docs()
    source_cmo3 = Path(source_cmo3).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Choose a new empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    doc = ModelDocument(source_cmo3)
    images = image_mapping(doc)
    eye_records = bind_eyelids(
        doc, images,
        arc_sag_ratio=arc_sag_ratio,
        lash_thickness=lash_thickness,
        smile_arch_ratio=smile_arch_ratio,
        remesh=not no_remesh,
    )
    rot_fixed = fix_full_range_rotations(doc, head_roll_max_deg=head_roll_max_deg)

    # Compute eye midpoint for verification camera framing.
    lw = points(doc, doc.source("Native_eye_white_LEFT"))
    rw = points(doc, doc.source("Native_eye_white_RIGHT"))
    eye_mid = 0.5 * (lw.mean(0) + rw.mean(0))

    authored = output_dir / "BlinkAndZ_Authored.cmo3"
    doc.write_new(authored)
    final_cmo3 = native_resave(authored, output_dir / "BlinkAndZ.cmo3")
    final_sdk = export_sdk(final_cmo3, output_dir / "sdk", ppu)
    verify = verify_and_render(final_sdk, output_dir, eye_mid)

    receipt = {
        "schema": "bind-eyelids-gpt/1",
        "source": {"path": str(source_cmo3), "sha256": sha(source_cmo3)},
        "model": {"path": str(final_cmo3), "sha256": sha(final_cmo3)},
        "runtime": {"path": str(final_sdk), "sha256": sha(final_sdk)},
        "eyes": eye_records,
        "rotations_fixed": rot_fixed,
        "verification": verify,
        "frozen_snapshot": freeze,
        "user_acceptance": False,
    }
    write_json(output_dir / "receipt.json", receipt)
    print(json.dumps({
        "model": str(final_cmo3),
        "runtime": str(final_sdk),
        "eyes": eye_records,
        "rotations_fixed": rot_fixed,
        "verification": verify,
    }, ensure_ascii=False, indent=2))
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ppu", type=int, default=1280)
    p.add_argument("--arc-sag-ratio", type=float, default=0.115)
    p.add_argument("--lash-thickness", type=float, default=0.90)
    p.add_argument("--smile-arch-ratio", type=float, default=0.095)
    p.add_argument("--head-roll-max-deg", type=float, default=12.0)
    p.add_argument("--no-remesh", action="store_true")
    a = p.parse_args()
    run(a.source, a.output, a.ppu, a.arc_sag_ratio, a.lash_thickness,
        a.smile_arch_ratio, a.head_roll_max_deg, a.no_remesh)


if __name__ == "__main__":
    main()
