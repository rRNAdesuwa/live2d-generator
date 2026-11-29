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
    y_up_0 = -2.0 * (1.0 - np.clip(ax, 0.0, 1.0) ** 2)  # neutral closed curve in lip textures
    y_up_ref, y_lo_ref = _eval_lip_curves_canon(nx, open_y=1.0, form=0.15)  # reference open curve in interior textures

    if slot == "lip_upper_skin":
        # Anchor outer skin edges gently to face while moving the lip edge cleanly to y_up_t
        corner_falloff = np.exp(-((np.maximum(0.0, ax - 1.0) / 0.55) ** 2))
        dist_above = np.maximum(0.0, (CANON_CY + y_up_0) - y)
        vert_falloff = np.exp(-((dist_above / 95.0) ** 2))
        y_dst = y + (y_up_t - y_up_0) * corner_falloff * vert_falloff
    elif slot == "lip_lower_skin":
        corner_falloff = np.exp(-((np.maximum(0.0, ax - 1.0) / 0.55) ** 2))
        dist_below = np.maximum(0.0, y - (CANON_CY + y_up_0))
        vert_falloff = np.exp(-((dist_below / 95.0) ** 2))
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
        # Follow upper lip smoothly; when closed, tuck right behind closed seam
        if open_y <= 1e-4:
            y_closed = 0.5 * (y_up_t + y_lo_t)
            y_dst = y + (y_closed - y_up_ref) * 0.92
        else:
            y_dst = y + (y_up_t - y_up_ref) * 0.92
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
    for slot, im in interiors.items():
        im.save(parts_dir / f"{slot}.png")

    # 3. Build 5-layer 1280x1280 import PSD placing each 512x512 mouth asset at (0,0) so its native
    #    coords equal canonical [0..512] cleanly, then import into template CMO3 via cubism_bootstrap.py
    slot_images = {**interiors, "lip_lower_skin": skinned["lip_lower_skin"], "lip_upper_skin": skinned["lip_upper_skin"]}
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

    for order_idx, slot in enumerate(SLOTS):
        art_id = IDS[slot]
        src = doc.source(art_id)
        # Compact dense mesh over the tight bounding box in canonical [0..512] coords
        pts0 = points(doc, src)
        lo = pts0.min(axis=0)
        span = np.ptp(pts0, axis=0)
        compact(doc, {"target": art_id, "rect": [float(lo[0]), float(lo[1]), float(span[0]), float(span[1])], "divisions": [28, 24]}, parent_tolerance=1e-5)
        doc.refresh_index()
        src = doc.source(art_id)
        pts_canon = points(doc, src)

        doc.apply({"op": "set_parent_part", "target": art_id, "parent": part_id})
        doc.set_ref(doc.named(src, "targetDeformerGuid", "CDeformerGuid"), mouth_parent_guid)

        cells = []
        for open_y, form in itertools.product(OPEN_KEYS, FORM_KEYS):
            def_canon = deform_vertices_canon(slot, pts_canon, open_y=open_y, form=form)
            # Map canonical [0..512] -> character PSD canvas pixels -> Native_mouth parent_local space
            canvas_xy = mouth_center + (def_canon - np.array([CANON_CX, CANON_CY])) * px_per_canon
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
