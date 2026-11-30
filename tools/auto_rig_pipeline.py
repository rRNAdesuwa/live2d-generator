"""Reusable end-to-end automated Live2D pipeline primitives for the Web Studio DeepSeek Agent.

Provides clean, character-agnostic tools invoked via function calling by tools/studio_agent.py:
  1. inspect_split_layers      : Measure SeeThrough PNGs, detect src_head headwear clipping & scalp overpaint
  2. run_fix_face_scalp        : Trim exposed scalp overpaint on face.png via tools/fix_face_scalp.py
  3. run_refine_head_hat       : Re-split clipped headwear/earmuffs/hat via tools/refine_head_hat.py (HF/local)
  4. build_psd_and_materials   : Build verified layered base_open.psd + auto_materials.json for Cubism
  5. run_cubism_native_rigging : Full Cubism 5.3.04 native pipeline (prepare -> body -> autoface -> hair ->
                                 eyelids_gpt -> mouth_v2 v9 -> body/breath/gaze -> native export + preview JSON)
  6. verify_runtime_sdk        : Real Cubism Web SDK verification (nonfinite/flipped/errors + review sheet)
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / ".local/psdkit"))

PYTHON_EXE = ROOT / ".local/see-through-env/Scripts/python.exe"
if not PYTHON_EXE.is_file():
    PYTHON_EXE = Path(sys.executable)

BRIDGE_PORT = 47849
BRIDGE_URL = f"http://127.0.0.1:{BRIDGE_PORT}/api"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stream_cmd(argv: list[str], env: dict | None = None, log_fn: Callable[[str], None] | None = None) -> tuple[int, str]:
    run_env = os.environ.copy()
    if env:
        run_env.update({k: str(v) for k, v in env.items() if v is not None})
    proc = subprocess.Popen(
        [str(x) for x in argv],
        cwd=ROOT,
        env=run_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    lines: list[str] = []
    for raw in proc.stdout:
        line = raw.rstrip("\r\n")
        lines.append(line)
        if log_fn and line:
            log_fn(line)
    rc = proc.wait()
    return rc, "\n".join(lines[-80:])


def _editor_api(payload: dict, timeout: float = 180.0) -> dict:
    req = urllib.request.Request(
        BRIDGE_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if isinstance(data, dict):
        if data.get("ok") is False or data.get("error"):
            raise RuntimeError(f"Cubism Editor API error: {data.get('error')}")
        if "result" in data:
            return data["result"]
    return data


def _open_and_wait(cmo3_path: Path, timeout: float = 60.0) -> None:
    target = cmo3_path.resolve()
    _editor_api({"op": "open", "file": str(target)}, timeout=30.0)
    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(1.0)
        st = _editor_api({"op": "status"}, timeout=15.0)
        cur = (st.get("current") or {}).get("file")
        if cur and Path(cur).resolve() == target:
            return
    raise RuntimeError(f"Timed out waiting for Cubism Editor to open {target}")


def ensure_editor_bridge(log_fn: Callable[[str], None] | None = None) -> dict:
    """Ensure local Cubism Live Editor bridge (127.0.0.1:47849/api) is running and responsive."""
    try:
        st = _editor_api({"op": "status"}, timeout=10.0)
        if isinstance(st, dict) and st.get("pid"):
            return st
    except Exception:
        pass

    bridge_dir = ROOT / ".local/cubism_bridge_auto"
    bridge_dir.mkdir(parents=True, exist_ok=True)
    if log_fn:
        log_fn("[Rig] 启动本机 Cubism 5.3.04 Live Editor 桥接服务 (port 47849)...")
    log_path = bridge_dir / "bridge_stdout.log"
    log_f = log_path.open("a", encoding="utf-8")
    subprocess.Popen(
        [
            str(PYTHON_EXE),
            "-B",
            str(ROOT / "tools/cubism_live_editor_api.py"),
            "--port",
            str(BRIDGE_PORT),
            "--output",
            str(bridge_dir),
        ],
        cwd=ROOT,
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    deadline = time.time() + 120.0
    last_err = ""
    while time.time() < deadline:
        time.sleep(3.0)
        try:
            st = _editor_api({"op": "status"}, timeout=10.0)
            if isinstance(st, dict) and st.get("pid"):
                if log_fn:
                    log_fn(f"[Rig] Cubism Live Editor 已就绪 (pid={st.get('pid')})")
                return st
        except Exception as exc:
            last_err = str(exc)
    raise RuntimeError(f"Timed out waiting for Cubism Live Editor bridge on port {BRIDGE_PORT}: {last_err}")


def _latest_hat_refine_dir(split_root: Path) -> Path | None:
    hr = split_root / "head_refine"
    if not hr.is_dir():
        return None
    dirs = sorted([p for p in hr.glob("hat_*") if p.is_dir()])
    return dirs[-1] if dirs else None


def _resolve_hat_file(hat_dir: Path | None, filename: str) -> Path | None:
    if hat_dir is None:
        return None
    for cand in (hat_dir / "qwen" / filename, hat_dir / filename):
        if cand.is_file():
            return cand
    return None


def _build_split_qa_sheet(split_root: Path, qwen_png: Path | None, hat_dir: Path | None) -> Path | None:
    """Build a compact 3x2 labeled visual contact sheet so multimodal DeepSeek can visually inspect splits."""
    qwen_dir = split_root / "qwen"
    hw_p = _resolve_hat_file(hat_dir, "headwear.png") or (qwen_dir / "headwear.png")
    panels = [
        ("1. Generated qwen.png", qwen_png),
        ("2. face.png", qwen_dir / "face.png"),
        ("3. front hair.png", qwen_dir / "front hair.png"),
        ("4. back hair.png", qwen_dir / "back hair.png"),
        ("5. headwear (refined)" if (hat_dir and _resolve_hat_file(hat_dir, "headwear.png")) else "5. headwear.png", hw_p),
        ("6. bottomwear.png", qwen_dir / "bottomwear.png"),
    ]
    cell = 340
    hdr = 26
    sheet = Image.new("RGB", (cell * 3, (cell + hdr) * 2), (24, 26, 32))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, path) in enumerate(panels):
        r, c = divmod(idx, 3)
        x0, y0 = c * cell, r * (cell + hdr)
        draw.rectangle([x0, y0, x0 + cell - 1, y0 + hdr - 1], fill=(16, 18, 24))
        draw.text((x0 + 8, y0 + 6), label, fill=(235, 240, 250))
        if path and path.is_file():
            im = Image.open(path).convert("RGBA")
            # Checkerboard-neutral light gray background so white earmuffs & dark outlines both pop!
            bg = Image.new("RGBA", im.size, (196, 204, 214, 255))
            bg.alpha_composite(im)
            rgb = bg.convert("RGB")
            rgb.thumbnail((cell, cell), Image.Resampling.LANCZOS)
            ox = x0 + (cell - rgb.width) // 2
            oy = y0 + hdr + (cell - rgb.height) // 2
            sheet.paste(rgb, (ox, oy))
        else:
            draw.text((x0 + 95, y0 + hdr + 150), "(empty / missing)", fill=(160, 165, 175))
    out_path = split_root / "split_qa_sheet.png"
    sheet.save(out_path)
    return out_path


def inspect_split_layers(project_dir: Path, attempt: int) -> dict:
    """Inspect SeeThrough output PNGs, headwear clipping risk, face center, and scalp exposure."""
    split_root = project_dir / "raw/splited/base_open" / f"a{attempt:02d}"
    qwen_dir = split_root / "qwen"
    if not qwen_dir.is_dir():
        return {"ok": False, "error": f"Split directory not found: {qwen_dir}"}

    tags = [
        "face", "front hair", "back hair", "headwear", "eyewhite", "irides",
        "eyelash", "eyebrow", "mouth", "nose", "neck", "neckwear", "ears", "earwear", "eyewear",
        "topwear", "handwear", "bottomwear", "legwear", "footwear", "body", "wings", "tail", "objects",
    ]
    essential = ["face", "front hair", "back hair", "eyewhite", "irides", "eyelash", "mouth", "topwear"]
    layers: dict[str, dict] = {}
    missing_essential: list[str] = []
    canvas_size = None

    for tag in tags:
        p = qwen_dir / f"{tag}.png"
        if not p.is_file():
            layers[tag] = {"present": False, "px": 0, "bbox": None}
            if tag in essential:
                missing_essential.append(tag)
            continue
        im = Image.open(p).convert("RGBA")
        canvas_size = list(im.size)
        a = np.asarray(im)[..., 3]
        ys, xs = np.where(a > 16)
        nz = int(len(xs))
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if nz else None
        layers[tag] = {"present": nz > 0, "px": nz, "bbox": bbox}
        if nz == 0 and tag in essential:
            missing_essential.append(tag)

    # Check whether default src_head.png might have clipped headwear/earmuffs/hat
    head_clip_hint = {"headwear_px": layers.get("headwear", {}).get("px", 0)}
    qwen_png = project_dir / "raw/generated/base_open" / f"a{attempt:02d}/qwen.png"
    if qwen_png.is_file():
        with Image.open(qwen_png) as qim:
            qw, qh = qim.size
            head_clip_hint["qwen_size"] = [qw, qh]
        # Suggest generous head crop box on qwen.png if face bbox is known
        fb = layers.get("face", {}).get("bbox")
        if fb and canvas_size:
            cw, ch = canvas_size
            # Compute non-empty foreground height/width on qwen.png vs 1280 canvas
            # Default SeeThrough pads qwen.png preserving aspect into 1280x1280 centered
            scale = min(cw / qw, ch / qh)
            ox = (cw - qw * scale) * 0.5
            oy = (ch - qh * scale) * 0.5
            fx0 = max(0, int((fb[0] - ox) / scale))
            fy0 = max(0, int((fb[1] - oy) / scale))
            fx1 = min(qw, int((fb[2] - ox) / scale))
            fy1 = min(qh, int((fb[3] - oy) / scale))
            fw = max(60, fx1 - fx0)
            fh = max(60, fy1 - fy0)
            # Generous head + hat/earmuff box
            cx0 = max(0, int(fx0 - fw * 1.15))
            cy0 = max(0, int(fy0 - fh * 1.15))
            cx1 = min(qw, int(fx1 + fw * 1.15))
            cy1 = min(qh, int(fy1 + fh * 0.55))
            head_clip_hint["suggested_head_crop_xyxy"] = [cx0, cy0, cx1, cy1]

    # Check scalp overpaint dry estimate using fix_face_scalp logic
    scalp_info = {"checked": False}
    if all((qwen_dir / f"{k}.png").is_file() for k in ("face", "front hair", "back hair")):
        try:
            from fix_face_scalp import trim_face_scalp
            tmp_out = split_root / "_scalp_probe_tmp.png"
            res = trim_face_scalp(
                face_png=qwen_dir / "face.png",
                front_hair_png=qwen_dir / "front hair.png",
                back_hair_png=qwen_dir / "back hair.png",
                eyebrow_png=qwen_dir / "eyebrow.png" if (qwen_dir / "eyebrow.png").is_file() else None,
                eyewhite_png=qwen_dir / "eyewhite.png" if (qwen_dir / "eyewhite.png").is_file() else None,
                output_png=tmp_out,
            )
            if tmp_out.exists():
                tmp_out.unlink()
            scalp_info = {
                "checked": True,
                "exposed_scalp_before_px": res.get("exposed_scalp_before_px", 0),
                "exposed_scalp_after_px": res.get("exposed_scalp_after_px", 0),
                "recommend_trim": int(res.get("exposed_scalp_before_px", 0)) >= 80,
            }
        except Exception as exc:
            scalp_info = {"checked": False, "error": str(exc)}

    # Check whether refined headwear already exists (refine_head_hat.py writes under hat_NN/qwen/headwear.png!)
    hat_dir = _latest_hat_refine_dir(split_root)
    hw_ref_p = _resolve_hat_file(hat_dir, "headwear.png")
    hf_ref_p = _resolve_hat_file(hat_dir, "hat_front.png")
    hl_ref_p = _resolve_hat_file(hat_dir, "hat_lining.png")
    hw_ref_px = int((np.asarray(Image.open(hw_ref_p).convert("RGBA"))[..., 3] > 16).sum()) if hw_ref_p else 0
    refined_hw = {
        "exists": hw_ref_p is not None and hw_ref_px > 0,
        "dir": str(hat_dir) if hat_dir else None,
        "headwear_px": hw_ref_px,
        "has_lining": hf_ref_p is not None and hl_ref_p is not None,
    }
    qa_sheet = _build_split_qa_sheet(split_root, qwen_png if qwen_png.is_file() else None, hat_dir)

    return {
        "ok": True,
        "attempt": attempt,
        "canvas_size": canvas_size,
        "missing_essential": missing_essential,
        "layers": layers,
        "scalp_check": scalp_info,
        "headwear_hint": head_clip_hint,
        "refined_headwear": refined_hw,
        "qa_sheet": str(qa_sheet) if qa_sheet else None,
    }


def run_fix_face_scalp(project_dir: Path, attempt: int, log_fn: Callable[[str], None] | None = None) -> dict:
    split_root = project_dir / "raw/splited/base_open" / f"a{attempt:02d}"
    qwen_dir = split_root / "qwen"
    out_face = split_root / "face_trimmed_auto.png"
    preview = split_root / "face_scalp_preview.png"
    cmd = [
        str(PYTHON_EXE), "-B", str(ROOT / "tools/fix_face_scalp.py"),
        "--face", str(qwen_dir / "face.png"),
        "--front-hair", str(qwen_dir / "front hair.png"),
        "--back-hair", str(qwen_dir / "back hair.png"),
        "--output", str(out_face),
        "--preview", str(preview),
    ]
    if (qwen_dir / "eyebrow.png").is_file():
        cmd += ["--eyebrow", str(qwen_dir / "eyebrow.png")]
    if (qwen_dir / "eyewhite.png").is_file():
        cmd += ["--eyewhite", str(qwen_dir / "eyewhite.png")]
    rc, tail = _stream_cmd(cmd, log_fn=log_fn)
    if rc != 0:
        return {"ok": False, "error": tail}
    try:
        parsed = json.loads(tail.splitlines()[-1])
    except Exception:
        parsed = {"raw": tail[-400:]}
    return {"ok": True, "output": str(out_face), "preview": str(preview), "result": parsed}


def _make_dot_nose(
    nose_path: Path | None,
    face_path: Path,
    eyewhite_path: Path | None,
    mouth_path: Path | None,
    out_path: Path,
) -> Path | None:
    """Replace SeeThrough's outlined-white-highlight nose blob with a single delicate,
    skin-matched soft anime dot (zero white highlight, zero dark outline ring).
    """
    if not face_path.is_file():
        return nose_path
    face_rgba = np.asarray(Image.open(face_path).convert("RGBA"))
    ch, cw = face_rgba.shape[:2]
    fa = face_rgba[..., 3] > 16
    fys, fxs = np.where(fa)
    if not fxs.size:
        return nose_path
    face_w = max(40.0, float(fxs.max() - fxs.min()))

    nx = ny = None
    if nose_path is not None and nose_path.is_file():
        na = np.asarray(Image.open(nose_path).convert("RGBA"))[..., 3]
        nys, nxs = np.where(na > 16)
        if nxs.size > 0:
            w_n = na[nys, nxs].astype(np.float64)
            nx = float((nxs * w_n).sum() / w_n.sum())
            ny = float((nys * w_n).sum() / w_n.sum())
    if nx is None or ny is None:
        nx = 0.5 * float(fxs.min() + fxs.max())
        ny = float(fys.min()) + 0.66 * float(fys.max() - fys.min())
        if eyewhite_path and eyewhite_path.is_file() and mouth_path and mouth_path.is_file():
            eys, _ = np.where(np.asarray(Image.open(eyewhite_path).convert("RGBA"))[..., 3] > 16)
            mys, _ = np.where(np.asarray(Image.open(mouth_path).convert("RGBA"))[..., 3] > 16)
            if eys.size and mys.size:
                ny = 0.45 * float(eys.max()) + 0.55 * float(mys.min())

    # Sample local skin RGB around (nx, ny) on face.png (avoiding outline edges)
    r_samp = max(6, int(round(face_w * 0.08)))
    y0, y1 = max(0, int(ny) - r_samp), min(ch, int(ny) + r_samp + 1)
    x0, x1 = max(0, int(nx) - r_samp), min(cw, int(nx) + r_samp + 1)
    patch = face_rgba[y0:y1, x0:x1]
    valid = (patch[..., 3] > 200) & (patch[..., 0] > 160) & (patch[..., 1] > 130)
    if valid.any():
        skin_rgb = np.median(patch[valid, :3], axis=0).astype(np.float64)
    else:
        skin_rgb = np.array([245.0, 222.0, 214.0], dtype=np.float64)

    # Subtle warm-brown anime dot nose color (no white highlight, no black ring)
    dot_rgb = np.clip(skin_rgb * np.array([0.56, 0.41, 0.37]), 30.0, 180.0)
    # Slightly vertically elongated micro-dot (rx ~ 1.45px, ry ~ 1.85px at face_w=150; scales linearly for 2560/3840 HD)
    scale_f = np.clip(face_w / 150.0, 0.75, 5.0)
    rx = 1.45 * scale_f
    ry = 1.85 * scale_f
    pad = int(math.ceil(max(rx, ry) * 3.0)) + 2
    out = np.zeros((ch, cw, 4), dtype=np.uint8)
    py0, py1 = max(0, int(round(ny)) - pad), min(ch, int(round(ny)) + pad + 1)
    px0, px1 = max(0, int(round(nx)) - pad), min(cw, int(round(nx)) + pad + 1)
    yy, xx = np.mgrid[py0:py1, px0:px1]
    d2 = ((xx - nx) / rx) ** 2 + ((yy - ny) / ry) ** 2
    alpha = np.exp(-0.95 * d2)
    alpha = np.where(alpha < 0.04, 0.0, alpha) * 0.86
    out[py0:py1, px0:px1, 0] = int(round(dot_rgb[0]))
    out[py0:py1, px0:px1, 1] = int(round(dot_rgb[1]))
    out[py0:py1, px0:px1, 2] = int(round(dot_rgb[2]))
    out[py0:py1, px0:px1, 3] = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(out, "RGBA").save(out_path)
    return out_path


def _split_neckwear_back_front(
    qwen_dir: Path,
    split_root: Path,
) -> tuple[Path | None, Path | None]:
    """Split a wrap-around scarf/collar (`neckwear.png`) into back rim (`neckwear_back`, behind neck)
    and front wrap (`neckwear_front`, in front of neck) using SeeThrough's native Marigold depth maps
    (`neckwear_depth.png` vs `neck_depth.png`). Returns (back_path, front_path), or (None, neckwear_path)
    if neckwear does not wrap behind the neck.
    """
    nw_p = qwen_dir / "neckwear.png"
    nwd_p = qwen_dir / "neckwear_depth.png"
    nk_p = qwen_dir / "neck.png"
    nkd_p = qwen_dir / "neck_depth.png"
    if not nw_p.is_file():
        return None, None
    if not (nwd_p.is_file() and nk_p.is_file() and nkd_p.is_file()):
        return None, nw_p

    nw_rgba = np.asarray(Image.open(nw_p).convert("RGBA"))
    nw_d = np.asarray(Image.open(nwd_p).convert("L")).astype(np.float32)
    nk_a = np.asarray(Image.open(nk_p).convert("RGBA"))[..., 3] > 16
    nk_d = np.asarray(Image.open(nkd_p).convert("L")).astype(np.float32)

    nw_a = nw_rgba[..., 3] > 16
    ov = nw_a & nk_a
    if int(ov.sum()) < 80:
        return None, nw_p

    # Smaller Marigold depth = closer to camera; larger depth = behind neck!
    diff = nw_d - nk_d
    back_ov = ov & (diff > 6.0)
    front_ov = ov & (diff <= 6.0)
    if int(back_ov.sum()) < 60 or int(front_ov.sum()) < 60:
        return None, nw_p

    back_med = float(np.median(nw_d[back_ov]))
    front_med = float(np.median(nw_d[front_ov]))
    if back_med - front_med < 10.0:
        return None, nw_p
    thresh = 0.5 * (back_med + front_med)
    # Restrict back rim vertically to the upper/rear opening band so lower scarf folds stay front
    bys, bxs = np.where(back_ov)
    y_cut = int(np.percentile(bys, 96)) + 6
    x_pad = max(14, int((bxs.max() - bxs.min()) * 0.35))
    x_lo, x_hi = max(0, int(bxs.min()) - x_pad), min(nw_rgba.shape[1], int(bxs.max()) + x_pad)

    yy, xx = np.indices(nw_a.shape)
    back_mask = (nw_rgba[..., 3] > 0) & (nw_d >= thresh) & (yy <= y_cut) & (xx >= x_lo) & (xx <= x_hi)
    if int(back_mask.sum()) < 60:
        return None, nw_p

    # Smooth feather only along the internal seam between back and front (never leaving ghost rim on outer top edge)
    from scipy.ndimage import binary_dilation, gaussian_filter
    front_raw = (nw_rgba[..., 3] > 0) & (~back_mask)
    seam_zone = binary_dilation(back_mask, iterations=2) & binary_dilation(front_raw, iterations=2)
    back_w = back_mask.astype(np.float32)
    blurred = np.clip(gaussian_filter(back_w, sigma=0.9), 0.0, 1.0)
    back_w = np.where(seam_zone, blurred, back_w)
    back_w = np.where(nw_rgba[..., 3] > 0, back_w, 0.0)
    front_w = np.where(nw_rgba[..., 3] > 0, 1.0 - back_w, 0.0)

    back_img = nw_rgba.copy()
    back_img[..., 3] = np.clip(np.round(nw_rgba[..., 3].astype(np.float32) * back_w), 0, 255).astype(np.uint8)
    front_img = nw_rgba.copy()
    front_img[..., 3] = np.clip(np.round(nw_rgba[..., 3].astype(np.float32) * front_w), 0, 255).astype(np.uint8)

    back_p = split_root / "neckwear_back_auto.png"
    front_p = split_root / "neckwear_front_auto.png"
    Image.fromarray(back_img, "RGBA").save(back_p)
    Image.fromarray(front_img, "RGBA").save(front_p)
    return back_p, front_p


def _clean_floating_bg_artifacts(layer_path: Path, qwen_png: Path) -> tuple[Path, int]:
    """Remove disconnected floating background hallucinations (e.g. SeeThrough Group 1 empty-bg blocks)
    whose connected components have < 15% overlap with the character's dilated foreground silhouette
    in qwen.png. Writes a clean sibling PNG without modifying the raw SeeThrough output.
    """
    if not layer_path.is_file() or not qwen_png.is_file():
        return layer_path, 0
    from scipy import ndimage

    hw = np.asarray(Image.open(layer_path).convert("RGBA")).copy()
    ch, cw = hw.shape[:2]
    qim = Image.open(qwen_png).convert("RGB")
    qw, qh = qim.size
    scale = min(cw / qw, ch / qh)
    nw, nh = int(round(qw * scale)), int(round(qh * scale))
    ox, oy = (cw - nw) // 2, (ch - nh) // 2
    q_arr = np.asarray(qim.resize((nw, nh), Image.Resampling.LANCZOS), dtype=np.int16)
    corners = np.concatenate([
        q_arr[:12, :12].reshape(-1, 3),
        q_arr[:12, -12:].reshape(-1, 3),
        q_arr[-12:, :12].reshape(-1, 3),
        q_arr[-12:, -12:].reshape(-1, 3),
    ], axis=0)
    bg = np.median(corners, axis=0)
    fg_small = np.max(np.abs(q_arr - bg[None, None, :]), axis=2) > 12
    fg_canvas = np.zeros((ch, cw), dtype=bool)
    fg_canvas[oy:oy + nh, ox:ox + nw] = fg_small
    fg_dilated = ndimage.binary_dilation(fg_canvas, iterations=12)

    mask = hw[..., 3] > 8
    lbl, n = ndimage.label(mask)
    removed_px = 0
    for idx in range(1, n + 1):
        comp = (lbl == idx)
        cnt = int(comp.sum())
        if cnt == 0:
            continue
        ov = float((comp & fg_dilated).sum()) / cnt
        if ov < 0.15:
            hw[comp] = 0
            removed_px += cnt
    if removed_px <= 0:
        return layer_path, 0
    clean_p = layer_path.with_name(layer_path.stem + "_clean.png")
    Image.fromarray(hw, "RGBA").save(clean_p)
    return clean_p, removed_px


def run_refine_head_hat(
    project_dir: Path,
    attempt: int,
    crop_xyxy: list[int],
    headwear_prompt: str,
    split_lining: bool = False,
    backend: str = "hf",
    log_fn: Callable[[str], None] | None = None,
) -> dict:
    qwen_png = project_dir / "raw/generated/base_open" / f"a{attempt:02d}/qwen.png"
    if not qwen_png.is_file():
        return {"ok": False, "error": f"Generated qwen.png not found: {qwen_png}"}
    hr_root = project_dir / "raw/splited/base_open" / f"a{attempt:02d}/head_refine"
    hr_root.mkdir(parents=True, exist_ok=True)
    next_num = len([p for p in hr_root.glob("hat_*") if p.is_dir()]) + 1
    out_dir = hr_root / f"hat_{next_num:02d}"
    crop_str = ",".join(str(int(v)) for v in crop_xyxy)
    if not headwear_prompt.lower().startswith("headwear"):
        headwear_prompt = "headwear, " + headwear_prompt
    cmd = [
        str(PYTHON_EXE), "-B", str(ROOT / "tools/refine_head_hat.py"),
        "--input", str(qwen_png),
        "--output", str(out_dir),
        "--crop", crop_str,
        "--headwear-prompt", headwear_prompt[:235],
        "--backend", backend,
    ]
    if split_lining:
        cmd.append("--split-lining")
    rc, tail = _stream_cmd(cmd, log_fn=log_fn)
    if rc != 0:
        return {"ok": False, "error": tail}
    stats = {}
    cleaned_removed = {}
    for name in ("headwear.png", "hat_front.png", "hat_lining.png"):
        p = _resolve_hat_file(out_dir, name)
        if p is not None:
            cp, rem = _clean_floating_bg_artifacts(p, qwen_png)
            if rem > 0:
                cleaned_removed[name] = rem
            a = np.asarray(Image.open(cp).convert("RGBA"))[..., 3]
            stats[name] = int((a > 16).sum())
    return {"ok": True, "output_dir": str(out_dir), "layer_px": stats, "cleaned_floating_bg_px": cleaned_removed}


def build_psd_and_materials(
    project_dir: Path,
    attempt: int,
    hair_layout: str = "rear_curtain",
    neckwear_kind: str = "none",
    use_trimmed_face: bool = True,
    use_refined_headwear: bool = False,
    split_hat_lining: bool = False,
    observation: str = "",
    log_fn: Callable[[str], None] | None = None,
) -> dict:
    """Build verified back-to-front layered PSD + rigging/auto_materials.json for Cubism auto-rigging."""
    from psd_builder import build_psd

    split_root = project_dir / "raw/splited/base_open" / f"a{attempt:02d}"
    qwen_dir = split_root / "qwen"
    hat_dir = _latest_hat_refine_dir(split_root)

    def pick_layer(filename: str, alt: Path | None = None) -> Path | None:
        if alt and alt.is_file():
            return alt
        p = qwen_dir / filename
        return p if p.is_file() else None

    face_src = pick_layer("face.png", split_root / "face_trimmed_auto.png" if use_trimmed_face else None)
    if face_src is None:
        return {"ok": False, "error": "face.png not found"}

    with Image.open(face_src) as fim:
        canvas_w, canvas_h = fim.size
        fa = np.asarray(fim.convert("RGBA"))[..., 3]
        _, fxs = np.where(fa > 16)
        face_center_x = int(round(float(fxs.mean()))) if len(fxs) else canvas_w // 2

    # Refine face_center_x from eyewhite midpoint if both eyes are visible
    ew_p = qwen_dir / "eyewhite.png"
    if ew_p.is_file():
        ewa = np.asarray(Image.open(ew_p).convert("RGBA"))[..., 3]
        _, exs = np.where(ewa > 16)
        if len(exs) > 10:
            face_center_x = int(round(0.5 * (float(exs.min()) + float(exs.max()))))

    # Dynamic Marigold depth check between overlapping layers (smaller depth = closer to camera)
    def _is_in_front(front_name: str, back_name: str, default: bool) -> bool:
        fp, bp = qwen_dir / front_name, qwen_dir / back_name
        fdp, bdp = qwen_dir / front_name.replace(".png", "_depth.png"), qwen_dir / back_name.replace(".png", "_depth.png")
        if not all(p.is_file() for p in (fp, bp, fdp, bdp)):
            return default
        fa_m = np.asarray(Image.open(fp).convert("RGBA"))[..., 3] > 16
        ba_m = np.asarray(Image.open(bp).convert("RGBA"))[..., 3] > 16
        ov = fa_m & ba_m
        if int(ov.sum()) < 30:
            return default
        fd = np.asarray(Image.open(fdp).convert("L"))[ov]
        bd = np.asarray(Image.open(bdp).convert("L"))[ov]
        return float(np.median(fd)) < float(np.median(bd))

    handwear_in_front = _is_in_front("handwear.png", "topwear.png", default=False)
    neck_in_front = _is_in_front("neck.png", "topwear.png", default=True)
    nw_back_p, nw_front_p = _split_neckwear_back_front(qwen_dir, split_root)
    if nw_back_p is not None:
        # When scarf wraps around neck, keep neck in front of rear collar/scarf back rim and behind scarf front fold!
        neck_in_front = True
        if log_fn:
            log_fn(f"[AutoAgent] 已按原生 Marigold 深度将围巾/颈饰拆分为后缘({nw_back_p.name})与前缘({nw_front_p.name})，脖子置于两者之间。")

    nose_dot_p = _make_dot_nose(
        pick_layer("nose.png"),
        face_src,
        pick_layer("eyewhite.png"),
        pick_layer("mouth.png"),
        split_root / "nose_dot_auto.png",
    )

    # Ordered back-to-front layer plan (slot, part, source_path, draw_order)
    # Include ALL non-empty SeeThrough V3 semantic layers so arms/sleeves (handwear),
    # scarves (neckwear_back/front), wings, tail, glasses (eyewear), earrings (earwear) are NEVER dropped!
    plan_specs: list[tuple[str, str, Path | None, int]] = []
    hl_p = _resolve_hat_file(hat_dir, "hat_lining.png")
    if use_refined_headwear and split_hat_lining and hl_p is not None:
        plan_specs.append(("hat_lining", "HAIR", hl_p, 100))

    plan_specs.extend([
        ("wings", "WINGS", pick_layer("wings.png"), 115),
        ("tail", "TAIL", pick_layer("tail.png"), 125),
        ("hair_back", "HAIR", pick_layer("back hair.png"), 140),
        ("body", "BODY", pick_layer("body.png"), 180),
        ("footwear", "LEG", pick_layer("footwear.png"), 200),
        ("legwear", "LEG", pick_layer("legwear.png"), 220),
        ("bottomwear", "SKIRT", pick_layer("bottomwear.png"), 250),
        ("handwear", "ARM", pick_layer("handwear.png"), 295 if handwear_in_front else 265),
        ("topwear", "BODY", pick_layer("topwear.png"), 280),
        ("neckwear_back", "NECK", nw_back_p, 298),
        ("neck", "NECK", pick_layer("neck.png"), 310 if neck_in_front else 272),
        ("neckwear", "NECK", nw_front_p, 325),
        ("ears", "EAR", pick_layer("ears.png"), 340),
        ("earwear", "EAR", pick_layer("earwear.png"), 350),
        ("face", "FACE", face_src, 400),
        ("eye_white", "EYE", pick_layer("eyewhite.png"), 440),
        ("iris", "EYE_BALL", pick_layer("irides.png"), 460),
        ("lash", "EYE", pick_layer("eyelash.png"), 490),
        ("brow", "BROW", pick_layer("eyebrow.png"), 520),
        ("nose", "NOSE", nose_dot_p, 540),
        ("mouth", "MOUTH", pick_layer("mouth.png"), 560),
        ("eyewear", "EYE", pick_layer("eyewear.png"), 590),
        ("hair_front", "HAIR", pick_layer("front hair.png"), 640),
    ])

    qwen_png = project_dir / "raw/generated/base_open" / f"a{attempt:02d}/qwen.png"
    if use_refined_headwear:
        hw_p = (_resolve_hat_file(hat_dir, "hat_front.png") if split_hat_lining else None) or _resolve_hat_file(hat_dir, "headwear.png")
        if hw_p is not None:
            hw_p, rem = _clean_floating_bg_artifacts(hw_p, qwen_png)
            if rem > 0 and log_fn:
                log_fn(f"[AutoAgent] 已自动清除头饰层漂浮背景幻觉杂块: {rem}px -> {hw_p.name}")
            plan_specs.append(("headwear", "HAIR", hw_p, 720))
    else:
        hw_p = pick_layer("headwear.png")
        if hw_p is not None:
            hw_p, rem = _clean_floating_bg_artifacts(hw_p, qwen_png)
            if rem > 0 and log_fn:
                log_fn(f"[AutoAgent] 已自动清除头饰层漂浮背景幻觉杂块: {rem}px -> {hw_p.name}")
            plan_specs.append(("headwear", "HAIR", hw_p, 720))
    plan_specs.append(("objects", "BODY", pick_layer("objects.png"), 750))
    # Sort strictly back-to-front by draw_order
    plan_specs.sort(key=lambda item: item[3])

    psd_layers = []
    materials_layers = []
    included_slots = []
    for slot, part, src_path, draw_order in plan_specs:
        if src_path is None or not src_path.is_file():
            continue
        im = Image.open(src_path).convert("RGBA")
        if im.size != (canvas_w, canvas_h):
            continue
        a = np.asarray(im)[..., 3]
        if int((a > 16).sum()) < 8:
            continue
        psd_layers.append({"name": slot, "image": im, "visible": True})
        mat_entry: dict = {
            "pose": "center_level",
            "slot": slot,
            "part": part,
            "source": str(src_path.resolve()),
            "image_sha256": _sha256(src_path),
            "draw_order": draw_order,
        }
        # Automatically split left/right arms if handwear has a fully transparent vertical column near face_center_x
        if slot == "handwear" and 0 < face_center_x < canvas_w:
            split_col = None
            for dx in range(0, 60):
                for cand in (face_center_x + dx, face_center_x - dx):
                    if 0 < cand < canvas_w and not (a[:, cand] > 0).any():
                        if (a[:, :cand] > 16).any() and (a[:, cand:] > 16).any():
                            split_col = cand
                            break
                if split_col is not None:
                    break
            if split_col is not None:
                mat_entry["split_x"] = int(split_col)
        materials_layers.append(mat_entry)
        included_slots.append(slot)

    # Export verified PSD under output/psd/<project>/export_NNN/base_open.psd
    psd_root = ROOT / "output/psd" / project_dir.name
    psd_root.mkdir(parents=True, exist_ok=True)
    existing = sorted(psd_root.glob("export_*"))
    next_idx = len(existing) + 1
    export_dir = psd_root / f"export_{next_idx:03d}"
    export_dir.mkdir(parents=True, exist_ok=True)
    psd_path = export_dir / "base_open.psd"
    build_psd(
        canvas_size=(canvas_w, canvas_h),
        layers=psd_layers,
        out_path=psd_path,
        crop_to_content=True,
        keep_channels=True,
        overwrite=True,
    )

    # Save materials.json for prepare_native_autoface.py
    rig_cfg_dir = project_dir / "rigging/config"
    rig_cfg_dir.mkdir(parents=True, exist_ok=True)
    materials_path = rig_cfg_dir / f"auto_materials_a{attempt:02d}.json"
    materials_data = {
        "schema": "auto-front-materials/1",
        "project": project_dir.name,
        "attempt": attempt,
        "canvas": [canvas_w, canvas_h],
        "face_center_x": face_center_x,
        "hair_layout": hair_layout,
        "neckwear_kind": neckwear_kind,
        "observation": observation,
        "psd": str(psd_path),
        "psd_sha256": _sha256(psd_path),
        "layers": materials_layers,
    }
    materials_path.write_text(json.dumps(materials_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Save export pointer under processed/
    proc_dir = project_dir / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    (proc_dir / "export_manifest.json").write_text(
        json.dumps({
            "project": project_dir.name,
            "output": str(export_dir),
            "psd": str(psd_path),
            "psd_sha256": _sha256(psd_path),
            "materials": str(materials_path),
            "layers": included_slots,
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if log_fn:
        log_fn(f"[AutoAgent] 已封装 PSD ({len(included_slots)} 层): {psd_path.name}, face_center_x={face_center_x}")
    return {
        "ok": True,
        "psd": str(psd_path),
        "materials": str(materials_path),
        "face_center_x": face_center_x,
        "layers": included_slots,
    }


def _reparent_static_head_tree(
    cmo3_path: Path,
    body_receipt: dict,
    face_receipt: dict,
    out_cmo3: Path,
    log_fn: Callable[[str], None] | None = None,
) -> dict:
    """Connect FACE, LEFT_EYE, RIGHT_EYE, hair, and headwear under FACE_ROT (head rotation) cleanly."""
    from cubism_doc_api import ModelDocument

    doc = ModelDocument(cmo3_path)
    cats = body_receipt.get("category_deformers") or {}
    head_rot = cats.get("FACE_ROT")
    if not head_rot:
        # Fallback: locate first rotation deformer
        rots = [doc.source_id(s) for s in doc.sources if s.tag == "CRotationDeformerSource"]
        head_rot = rots[0] if rots else None
    if not head_rot:
        shutil.copy2(cmo3_path, out_cmo3)
        return {"head_rot": None, "reparented": []}

    parts = face_receipt.get("parts") or {}
    face_warp = (parts.get("FACE") or [{}])[0].get("id")
    left_eye_warp = (parts.get("LEFT_EYE") or [{}])[0].get("id")
    right_eye_warp = (parts.get("RIGHT_EYE") or [{}])[0].get("id")
    left_brow_warp = (parts.get("LEFT_BROW") or [{}])[0].get("id")
    right_brow_warp = (parts.get("RIGHT_BROW") or [{}])[0].get("id")
    left_ear_warp = (parts.get("LEFT_EAR") or [{}])[0].get("id")
    right_ear_warp = (parts.get("RIGHT_EAR") or [{}])[0].get("id")
    mouth_warp = (parts.get("MOUTH") or [{}])[0].get("id")
    nose_warp = (parts.get("NOSE") or [{}])[0].get("id")

    # Determine which targets exist and do NOT already have head_rot in their ancestor chain
    existing_ids = {doc.source_id(s) for s in doc.sources}
    by_uuid = {doc.source_guid(s).get("uuid"): doc.source_id(s) for s in doc.sources}

    def ancestors_of(tid: str) -> set[str]:
        seen: set[str] = set()
        cur = tid
        while cur and cur not in seen:
            seen.add(cur)
            s = doc.source(cur)
            p_node = doc.named(s, "targetDeformerGuid", "CDeformerGuid")
            p_guid = doc.resolve(p_node) if p_node is not None else None
            cur = by_uuid.get(p_guid.get("uuid")) if p_guid is not None else None
        return seen

    # Step 0: If Cubism's classifier put a head/hair ArtMesh under a sibling body branch (e.g. Native_hair_back -> Warp4),
    # detach it cleanly back to ROOT (with exact canvas source positions) so reparent_preserve can insert it under head_rot!
    head_rot_ancestors = ancestors_of(head_rot)
    root_guid = None
    for s0 in doc.sources:
        pn0 = doc.named(s0, "targetDeformerGuid", "CDeformerGuid")
        pg0 = doc.resolve(pn0) if pn0 is not None else None
        if pg0 is not None and (pg0.get("note") == "ROOT" or by_uuid.get(pg0.get("uuid")) is None):
            root_guid = pg0
            break
    detached_any = False
    head_artmeshes = ("Native_hair_front", "Native_hair_back", "Native_headwear", "Native_hat_lining", "Native_earwear", "Native_eyewear")
    if root_guid is not None:
        from cubism_attachment import points as mesh_points
        for tid in head_artmeshes:
            if tid not in existing_ids:
                continue
            anc = ancestors_of(tid)
            if head_rot in anc:
                continue
            s = doc.source(tid)
            if s.tag != "CArtMeshSource":
                continue
            p_node = doc.named(s, "targetDeformerGuid", "CDeformerGuid")
            p_guid = doc.resolve(p_node) if p_node is not None else None
            parent_id = by_uuid.get(p_guid.get("uuid")) if p_guid is not None else None
            if parent_id is not None and parent_id not in head_rot_ancestors:
                # Re-attach to ROOT with exact canvas source positions (static 1-form mesh)
                forms = doc.forms(s)
                if len(forms) == 1:
                    canvas_xy = mesh_points(doc, s).ravel()
                    if p_node.get("xs.id"):
                        import copy as _copy
                        doc.root.find("shared").append(_copy.deepcopy(p_node))
                    if root_guid.get("xs.id"):
                        doc.set_ref(p_node, root_guid)
                    else:
                        xs_n = p_node.get("xs.n")
                        p_node.clear()
                        if xs_n is not None:
                            p_node.set("xs.n", xs_n)
                        for k, v in root_guid.attrib.items():
                            if not k.startswith("xs."):
                                p_node.set(k, v)
                    pos_node = doc.field(forms[0][1], "positions")
                    pos_node.set("count", str(len(canvas_xy)))
                    pos_node.text = " ".join(f"{v:.10g}" for v in canvas_xy)
                    detached_any = True
                    if log_fn:
                        log_fn(f"[Hierarchy] 将误归入躯干分支 {parent_id} 的 {tid} 剥离回根以便挂入 {head_rot}")

    input_for_hier = cmo3_path
    if detached_any:
        input_for_hier = out_cmo3.with_name(out_cmo3.stem + "_detached_src.cmo3")
        if input_for_hier.exists():
            input_for_hier.unlink()
        doc.write_new(input_for_hier)
        doc = ModelDocument(input_for_hier)
        by_uuid = {doc.source_guid(s).get("uuid"): doc.source_id(s) for s in doc.sources}
        head_rot_ancestors = ancestors_of(head_rot)

    ops = []
    # Step 1: Reparent ALL AutoFace XY roots (face, eyes, brows, ears, mouth, nose) + hair/headwear under head_rot!
    reparented_to_head: set[str] = set()
    for tid in (
        face_warp, left_eye_warp, right_eye_warp,
        left_brow_warp, right_brow_warp,
        left_ear_warp, right_ear_warp,
        mouth_warp, nose_warp,
        *head_artmeshes,
    ):
        if not tid or tid not in existing_ids:
            continue
        anc = ancestors_of(tid)
        if head_rot in anc:
            reparented_to_head.add(tid)
            continue  # Already under head_rot (directly or via a child deformer)
        s = doc.source(tid)
        p_node = doc.named(s, "targetDeformerGuid", "CDeformerGuid")
        p_guid = doc.resolve(p_node) if p_node is not None else None
        parent_id = by_uuid.get(p_guid.get("uuid")) if p_guid is not None else None
        if parent_id is None or parent_id in head_rot_ancestors:
            ops.append({"op": "reparent_preserve", "target": tid, "parent": head_rot})
            reparented_to_head.add(tid)

    # Step 2: Connect body-classifier brow sub-trees (LEFT_EYE_BROWS / RIGHT_EYE_BROWS) under
    # AutoFace's LEFT_BROW / RIGHT_BROW XY roots so brows follow BOTH head XY turn AND head Z/body/breath!
    for body_brow_key, af_brow_warp in (("LEFT_EYE_BROWS", left_brow_warp), ("RIGHT_EYE_BROWS", right_brow_warp)):
        body_brow_root = cats.get(body_brow_key)
        if not body_brow_root or not af_brow_warp:
            continue
        if body_brow_root not in existing_ids or af_brow_warp not in reparented_to_head:
            continue
        if af_brow_warp in ancestors_of(body_brow_root):
            continue
        # Only insert if body_brow_root's current parent is head_rot (or an ancestor of head_rot)
        s = doc.source(body_brow_root)
        p_node = doc.named(s, "targetDeformerGuid", "CDeformerGuid")
        p_guid = doc.resolve(p_node) if p_node is not None else None
        parent_id = by_uuid.get(p_guid.get("uuid")) if p_guid is not None else None
        if parent_id == head_rot or parent_id is None or parent_id in head_rot_ancestors:
            ops.append({"op": "reparent_preserve", "target": body_brow_root, "parent": af_brow_warp})

    spec_path = out_cmo3.parent / "reparent_head_spec.json"
    spec_path.write_text(json.dumps({"operations": ops}, indent=2), encoding="utf-8")
    rc, tail = _stream_cmd(
        [
            str(PYTHON_EXE), "-B", str(ROOT / "tools/cubism_native_hierarchy.py"),
            str(input_for_hier), "--spec", str(spec_path), "--output", str(out_cmo3),
            "--heap-gb", "8", "--timeout-seconds", "900",
        ],
        log_fn=log_fn,
    )
    if rc != 0:
        raise RuntimeError(f"cubism_native_hierarchy reparent failed: {tail}")
    return {"head_rot": head_rot, "reparented": [o["target"] for o in ops]}


def _add_headwear_body_gaze_controls(
    cmo3_path: Path,
    body_receipt: dict,
    face_receipt: dict,
    out_cmo3: Path,
    log_fn: Callable[[str], None] | None = None,
) -> dict:
    """Attach headwear/hat_lining to head XY turn + bind ParamEyeBallX/Y gaze, ParamBrowLY/RY,
    ParamAngleZ full-range roll, ParamBreath, and safe ParamBodyAngleX/Y/Z within LAYER bounds.
    """
    from bind_fresh_native_head_body import affine, points, transform
    from bind_mouth_v2 import default_form, ensure_parameter
    from cubism_doc_api import ModelDocument

    doc = ModelDocument(cmo3_path)
    existing = {doc.source_id(s) for s in doc.sources}
    changed = []

    # 1. Attach Native_headwear & Native_hat_lining to follow face XY turn cleanly (3D slight parallax)
    if "Native_face" in existing:
        face_src = doc.source("Native_face")
        face_p_node = doc.named(face_src, "targetDeformerGuid", "CDeformerGuid")
        face_p_guid = doc.resolve(face_p_node) if face_p_node is not None else None
        if face_p_guid is not None and "Native_hair_front" in existing:
            # Reuse NativeFrontHairTurn if present for headwear, and NativeBackHairTurn for hat_lining
            if "Native_headwear" in existing and "NativeFrontHairTurn" in existing:
                hw = doc.source("Native_headwear")
                fh = doc.source("Native_hair_front")
                fh_map, _ = affine(points(doc, fh), points(doc, default_form(doc, fh)), 1e-3)
                hw_local = transform(points(doc, hw), fh_map)
                fht_guid = doc.source_guid(doc.source("NativeFrontHairTurn"))
                doc.set_ref(doc.named(hw, "targetDeformerGuid", "CDeformerGuid"), fht_guid)
                f0 = default_form(doc, hw)
                pn = doc.field(f0, "positions")
                flat = hw_local.ravel()
                pn.set("count", str(len(flat)))
                pn.text = " ".join(f"{v:.10g}" for v in flat)
                changed.append("Native_headwear->NativeFrontHairTurn")
            if "Native_hat_lining" in existing and "NativeBackHairTurn" in existing:
                hl = doc.source("Native_hat_lining")
                bh = doc.source("Native_hair_back")
                bh_map, _ = affine(points(doc, bh), points(doc, default_form(doc, bh)), 1e-3)
                hl_local = transform(points(doc, hl), bh_map)
                bht_guid = doc.source_guid(doc.source("NativeBackHairTurn"))
                doc.set_ref(doc.named(hl, "targetDeformerGuid", "CDeformerGuid"), bht_guid)
                f0 = default_form(doc, hl)
                pn = doc.field(f0, "positions")
                flat = hl_local.ravel()
                pn.set("count", str(len(flat)))
                pn.text = " ".join(f"{v:.10g}" for v in flat)
                changed.append("Native_hat_lining->NativeBackHairTurn")

    # 2. Eye gaze (ParamEyeBallX / ParamEyeBallY) on AutoFace eye-ball warps
    ensure_parameter(doc, "ParamEyeBallX", "目玉 X", -1.0, 1.0, 0.0)
    ensure_parameter(doc, "ParamEyeBallY", "目玉 Y", -1.0, 1.0, 0.0)
    parts = face_receipt.get("parts") or {}
    for side in ("LEFT", "RIGHT"):
        eb_list = parts.get(f"{side}_EYE_BALL") or []
        ew_id = f"Native_eye_white_{side}"
        if eb_list and ew_id in existing:
            eb_id = eb_list[0]["id"]
            if eb_id in existing:
                eb_src = doc.source(eb_id)
                eb_f0 = default_form(doc, eb_src)
                base_pts = points(doc, eb_f0)
                span = np.ptp(base_pts, axis=0)
                gx = float(max(span[0] * 0.14, 1e-3))
                gy = float(max(span[1] * 0.12, 1e-3))
                cells = []
                for x, y in itertools.product([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]):
                    moved = base_pts.copy()
                    moved[:, 0] += x * gx
                    moved[:, 1] -= y * gy
                    cells.append({
                        "parameters": {"ParamEyeBallX": x, "ParamEyeBallY": y},
                        "template_parameters": {},
                        "positions": moved.tolist(),
                    })
                doc.apply({
                    "op": "set_keyform_grid",
                    "target": eb_id,
                    "space": "parent_local",
                    "keys": {"ParamEyeBallX": [-1.0, 0.0, 1.0], "ParamEyeBallY": [-1.0, 0.0, 1.0]},
                    "forms": cells,
                })
                changed.append(f"gaze:{eb_id}")

    # 3. Brow Y/Angle on Native_brow_LEFT / RIGHT
    for side, short in (("LEFT", "L"), ("RIGHT", "R")):
        brow_id = f"Native_brow_{side}"
        if brow_id in existing:
            py = f"ParamBrow{short}Y"
            pa = f"ParamBrow{short}Angle"
            ensure_parameter(doc, py, f"眉{short} 上下", -1.0, 1.0, 0.0)
            ensure_parameter(doc, pa, f"眉{short} 角度", -1.0, 1.0, 0.0)
            bsrc = doc.source(brow_id)
            bf0 = default_form(doc, bsrc)
            base_pts = points(doc, bf0)
            center = base_pts.mean(axis=0)
            bw = max(float(np.ptp(base_pts[:, 0])), 1e-3)
            bh = max(float(np.ptp(base_pts[:, 1])), 1e-3)
            cells = []
            for yv, av in itertools.product([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]):
                theta = math.radians(av * 8.0 * (1.0 if side == "LEFT" else -1.0))
                rot = np.array([[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]])
                moved = (base_pts - center) @ rot + center
                moved[:, 1] -= yv * max(bh * 0.45, bw * 0.10)
                cells.append({
                    "parameters": {py: yv, pa: av},
                    "template_parameters": {},
                    "positions": moved.tolist(),
                })
            doc.apply({
                "op": "set_keyform_grid",
                "target": brow_id,
                "space": "parent_local",
                "keys": {py: [-1.0, 0.0, 1.0], pa: [-1.0, 0.0, 1.0]},
                "forms": cells,
            })
            changed.append(f"brow:{brow_id}")

    # 4. Full-range ParamAngleZ on FACE_ROT + Body X/Y/Z + Breath + DSH-grade Hair/Cloth Sway + Native Physics
    from cubism_attachment import affine as attach_affine, smooth as attach_smooth, physics as build_hair_physics

    cats = body_receipt.get("category_deformers") or {}
    head_rot = cats.get("FACE_ROT")
    if head_rot and head_rot in existing:
        ensure_parameter(doc, "ParamAngleZ", "角度 Z", -30.0, 30.0, 0.0)
        rsrc = doc.source(head_rot)
        rf0 = default_form(doc, rsrc)
        ox = float(rf0.get("originX", "0"))
        oy = float(rf0.get("originY", "0"))
        base_a = float(rf0.get("angle", "0"))
        doc.apply({
            "op": "set_keyform_grid",
            "target": head_rot,
            "space": "parent_local",
            "keys": {"ParamAngleZ": [-30.0, 0.0, 30.0]},
            "forms": [
                {
                    "parameters": {"ParamAngleZ": z},
                    "template_parameters": {},
                    "values": {
                        "angle": base_a + z * (10.0 / 30.0),
                        "originX": ox,
                        "originY": oy,
                        "scale": 1.0,
                        "isReflectX": False,
                        "isReflectY": False,
                    },
                }
                for z in (-30.0, 0.0, 30.0)
            ],
        })
        changed.append(f"roll:{head_rot}")

    # 4a. Body X/Z on UPPER_BODY_Z (within LAYER ±3 deg policy, anchored at waist)
    ensure_parameter(doc, "ParamBreath", "呼吸", 0.0, 1.0, 0.0)
    ensure_parameter(doc, "ParamBodyAngleX", "体の回転 X", -10.0, 10.0, 0.0)
    ensure_parameter(doc, "ParamBodyAngleY", "体の回転 Y", -10.0, 10.0, 0.0)
    ensure_parameter(doc, "ParamBodyAngleZ", "体の回転 Z", -10.0, 10.0, 0.0)

    body_xz = cats.get("UPPER_BODY_Z") or cats.get("UPPER_BODY") or cats.get("BODY")
    if body_xz and body_xz in existing:
        bsrc = doc.source(body_xz)
        if bsrc.tag == "CWarpDeformerSource" and len(doc.forms(bsrc)) == 1:
            bf0 = default_form(doc, bsrc)
            base_pts = points(doc, bf0)
            x_min, x_max = float(base_pts[:, 0].min()), float(base_pts[:, 0].max())
            y_min, y_max = float(base_pts[:, 1].min()), float(base_pts[:, 1].max())
            cx = 0.5 * (x_min + x_max)
            span_x = max(x_max - x_min, 1e-3)
            span_y = max(y_max - y_min, 1e-3)
            w_top = np.clip((y_max - base_pts[:, 1]) / span_y, 0.0, 1.0)
            nx = (base_pts[:, 0] - cx) / (0.5 * span_x)
            cells = []
            for bx, bz in itertools.product([-10.0, 0.0, 10.0], [-10.0, 0.0, 10.0]):
                theta = math.radians(bz * 0.22)  # ±2.2 deg within LAYER ±3 deg policy
                pivot = np.array([cx, y_max])
                rot = np.array([[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]])
                rotated = (base_pts - pivot) @ rot + pivot
                moved = base_pts + (rotated - base_pts) * w_top[:, None]
                # Subtle yaw horizontal shift + near/far torso perspective (±3 deg)
                yaw = bx / 10.0
                moved[:, 0] += yaw * span_x * 0.032 * w_top
                moved[:, 1] += yaw * nx * span_y * 0.008 * w_top
                cells.append({
                    "parameters": {"ParamBodyAngleX": bx, "ParamBodyAngleZ": bz},
                    "template_parameters": {},
                    "positions": moved.tolist(),
                })
            doc.apply({
                "op": "set_keyform_grid",
                "target": body_xz,
                "space": "parent_local",
                "keys": {"ParamBodyAngleX": [-10.0, 0.0, 10.0], "ParamBodyAngleZ": [-10.0, 0.0, 10.0]},
                "forms": cells,
            })
            changed.append(f"body_xz:{body_xz}")

    # 4b. Body Y on UPPER_BODY_Y (within LAYER ±2 deg policy, anchored at waist)
    body_y = cats.get("UPPER_BODY_Y")
    if body_y and body_y in existing:
        ysrc = doc.source(body_y)
        if ysrc.tag == "CWarpDeformerSource" and len(doc.forms(ysrc)) == 1:
            yf0 = default_form(doc, ysrc)
            base_pts = points(doc, yf0)
            y_min, y_max = float(base_pts[:, 1].min()), float(base_pts[:, 1].max())
            span_y = max(y_max - y_min, 1e-3)
            w_top = np.clip((y_max - base_pts[:, 1]) / span_y, 0.0, 1.0)
            cells = []
            for by in (-10.0, 0.0, 10.0):
                moved = base_pts.copy()
                moved[:, 1] -= (by / 10.0) * span_y * 0.016 * w_top
                cells.append({
                    "parameters": {"ParamBodyAngleY": by},
                    "template_parameters": {},
                    "positions": moved.tolist(),
                })
            doc.apply({
                "op": "set_keyform_grid",
                "target": body_y,
                "space": "parent_local",
                "keys": {"ParamBodyAngleY": [-10.0, 0.0, 10.0]},
                "forms": cells,
            })
            changed.append(f"body_y:{body_y}")

    # 4c. Breathing on BREATH deformer (gentle chest rise & inhale expansion)
    breath_w = cats.get("BREATH")
    if breath_w and breath_w in existing:
        rsrc = doc.source(breath_w)
        if rsrc.tag == "CWarpDeformerSource" and len(doc.forms(rsrc)) == 1:
            rf0 = default_form(doc, rsrc)
            base_pts = points(doc, rf0)
            x_min, x_max = float(base_pts[:, 0].min()), float(base_pts[:, 0].max())
            y_min, y_max = float(base_pts[:, 1].min()), float(base_pts[:, 1].max())
            cx = 0.5 * (x_min + x_max)
            span_x = max(x_max - x_min, 1e-3)
            span_y = max(y_max - y_min, 1e-3)
            w_top = np.clip((y_max - base_pts[:, 1]) / span_y, 0.0, 1.0)
            w_chest = np.sin(np.pi * np.clip((base_pts[:, 1] - y_min) / span_y, 0.0, 1.0))
            cells = []
            for br in (0.0, 1.0):
                moved = base_pts.copy()
                moved[:, 1] -= br * span_y * 0.014 * w_top
                moved[:, 0] += br * (base_pts[:, 0] - cx) * 0.012 * w_chest
                cells.append({
                    "parameters": {"ParamBreath": br},
                    "template_parameters": {},
                    "positions": moved.tolist(),
                })
            doc.apply({
                "op": "set_keyform_grid",
                "target": breath_w,
                "space": "parent_local",
                "keys": {"ParamBreath": [0.0, 1.0]},
                "forms": cells,
            })
            changed.append(f"breath:{breath_w}")

    # 5. DSH-grade secondary hair & cloth sway keyforms (pinned roots, smooth tips) + native physics3.json
    ensure_parameter(doc, "ParamHairFront", "髪揺れ 前", -1.0, 1.0, 0.0)
    ensure_parameter(doc, "ParamHairSide", "髪揺れ 横", -1.0, 1.0, 0.0)
    ensure_parameter(doc, "ParamHairBack", "髪揺れ 後", -1.0, 1.0, 0.0)
    ensure_parameter(doc, "ParamClothSway", "服揺れ", -1.0, 1.0, 0.0)

    # Measure face center & eye height from Native_face / eyewhite canvas source coordinates
    face_cx, face_w, eye_y = 640.0, 120.0, 200.0
    if "Native_face" in existing:
        f_xy = points(doc, doc.source("Native_face"))
        face_cx = 0.5 * float(f_xy[:, 0].min() + f_xy[:, 0].max())
        face_w = max(float(f_xy[:, 0].max() - f_xy[:, 0].min()), 40.0)
        eye_y = float(f_xy[:, 1].min() + 0.42 * (f_xy[:, 1].max() - f_xy[:, 1].min()))
    for ew_id in ("Native_eyewhite_L", "Native_eyewhite_R"):
        if ew_id in existing:
            e_xy = points(doc, doc.source(ew_id))
            eye_y = float(0.5 * (e_xy[:, 1].min() + e_xy[:, 1].max()))
            break

    hair_bound = []
    for hid in ("Native_hair_front", "Native_hair_back"):
        if hid not in existing:
            continue
        hsrc = doc.source(hid)
        hforms = doc.forms(hsrc)
        if len(hforms) != 1:
            continue
        src_xy = points(doc, hsrc)
        rest_xy = points(doc, hforms[0][1])
        try:
            mapping, _ = attach_affine(src_xy, rest_xy, tolerance=5e-3)
        except Exception:
            continue
        x, y = src_xy[:, 0], src_xy[:, 1]
        y_top, y_bot = float(y.min()), float(y.max())
        x_span = max(float(x.max() - x.min()), 1.0)
        if hid == "Native_hair_front":
            root = y_top + 0.25 * max(eye_y - y_top, 10.0)
            front_w = attach_smooth((y - root) / max(eye_y - root, 10.0)) * (1.0 - attach_smooth((y - (eye_y + 0.08 * face_w)) / max(0.32 * face_w, 10.0))) * np.exp(-((x - face_cx) / max(0.42 * face_w, 10.0)) ** 4)
            side_w = attach_smooth((np.abs(x - face_cx) - 0.25 * face_w) / max(0.40 * face_w, 10.0)) * attach_smooth((y - eye_y) / max(0.85 * (y_bot - eye_y), 15.0))
            keys = {"ParamHairFront": [-1.0, 0.0, 1.0], "ParamHairSide": [-1.0, 0.0, 1.0]}
            cells = []
            for a, z in itertools.product([-1.0, 0.0, 1.0], repeat=2):
                dx = 3.5 * a * front_w + 9.0 * z * side_w
                dy = 0.12 * 3.5 * a * front_w + 0.12 * 9.0 * z * side_w * np.sign(x - face_cx)
                delta = np.c_[dx, dy]
                cells.append({
                    "parameters": {"ParamHairFront": a, "ParamHairSide": z},
                    "template_parameters": {},
                    "positions": (rest_xy + delta @ mapping[:2]).tolist(),
                })
        else:
            root = max(eye_y, y_top + 0.15 * max(y_bot - y_top, 10.0))
            back_w = attach_smooth((y - root) / max(y_bot - root, 15.0))
            side_w = attach_smooth((np.abs(x - face_cx) - 0.35 * face_w) / max(0.55 * x_span, 15.0)) * back_w
            keys = {"ParamHairBack": [-1.0, 0.0, 1.0], "ParamHairSide": [-1.0, 0.0, 1.0]}
            cells = []
            for a, z in itertools.product([-1.0, 0.0, 1.0], repeat=2):
                dx = 14.0 * a * back_w + 0.65 * 9.0 * z * side_w
                dy = 0.10 * 14.0 * a * back_w * np.sign(x - face_cx)
                delta = np.c_[dx, dy]
                cells.append({
                    "parameters": {"ParamHairBack": a, "ParamHairSide": z},
                    "template_parameters": {},
                    "positions": (rest_xy + delta @ mapping[:2]).tolist(),
                })
        doc.apply({
            "op": "set_keyform_grid",
            "target": hid,
            "space": "parent_local",
            "keys": keys,
            "forms": cells,
        })
        hair_bound.append(hid)
        changed.append(f"hair_sway:{hid}")

    # Subtle skirt/bottomwear sway on ParamClothSway (waist pinned, hem sways ±5.5px)
    cloth_bound = False
    for cid in ("Native_bottomwear", "Native_skirt_front", "Native_skirt_back"):
        if cid not in existing:
            continue
        csrc = doc.source(cid)
        cforms = doc.forms(csrc)
        if len(cforms) != 1:
            continue
        src_xy = points(doc, csrc)
        rest_xy = points(doc, cforms[0][1])
        try:
            mapping, _ = attach_affine(src_xy, rest_xy, tolerance=5e-3)
        except Exception:
            continue
        y = src_xy[:, 1]
        y_top, y_bot = float(y.min()), float(y.max())
        hem_w = attach_smooth((y - (y_top + 0.15 * max(y_bot - y_top, 10.0))) / max(0.85 * (y_bot - y_top), 10.0))
        cells = []
        for cs in (-1.0, 0.0, 1.0):
            dx = 5.5 * cs * hem_w
            dy = -0.8 * abs(cs) * hem_w
            delta = np.c_[dx, dy]
            cells.append({
                "parameters": {"ParamClothSway": cs},
                "template_parameters": {},
                "positions": (rest_xy + delta @ mapping[:2]).tolist(),
            })
        doc.apply({
            "op": "set_keyform_grid",
            "target": cid,
            "space": "parent_local",
            "keys": {"ParamClothSway": [-1.0, 0.0, 1.0]},
            "forms": cells,
        })
        cloth_bound = True
        changed.append(f"cloth_sway:{cid}")

    # Gentle planar arm sway (ParamArmL / ParamArmR, ±3.2 deg within LAYER ±5 deg policy, shoulder-pinned)
    ensure_parameter(doc, "ParamArmL", "左腕揺れ", -1.0, 1.0, 0.0)
    ensure_parameter(doc, "ParamArmR", "右腕揺れ", -1.0, 1.0, 0.0)
    for aid, pid, sign in (("Native_handwear_LEFT", "ParamArmL", -1.0), ("Native_handwear_RIGHT", "ParamArmR", 1.0)):
        if aid not in existing:
            continue
        asrc = doc.source(aid)
        aforms = doc.forms(asrc)
        if len(aforms) != 1:
            continue
        src_xy = points(doc, asrc)
        rest_xy = points(doc, aforms[0][1])
        try:
            mapping, _ = attach_affine(src_xy, rest_xy, tolerance=5e-3)
        except Exception:
            continue
        # Anchor pivot at the top-inner shoulder corner (closest to face_cx near y_min)
        y_top = float(src_xy[:, 1].min())
        y_bot = float(src_xy[:, 1].max())
        top_mask = src_xy[:, 1] <= y_top + 0.18 * max(y_bot - y_top, 10.0)
        if top_mask.any():
            top_pts = src_xy[top_mask]
            inner_idx = int(np.argmin(np.abs(top_pts[:, 0] - face_cx)))
            pivot = top_pts[inner_idx].copy()
        else:
            pivot = np.array([float(src_xy[:, 0].mean()), y_top])
        vecs = src_xy - pivot
        rad = np.linalg.norm(vecs, axis=1)
        max_r = max(float(rad.max()), 1.0)
        w_arm = attach_smooth((rad - 0.12 * max_r) / max(0.55 * max_r, 1.0))
        cells = []
        for av in (-1.0, 0.0, 1.0):
            theta = math.radians(3.2 * av * sign) * w_arm
            c_t, s_t = np.cos(theta), np.sin(theta)
            rot_xy = pivot + np.c_[vecs[:, 0] * c_t - vecs[:, 1] * s_t, vecs[:, 0] * s_t + vecs[:, 1] * c_t]
            delta = rot_xy - src_xy
            cells.append({
                "parameters": {pid: av},
                "template_parameters": {},
                "positions": (rest_xy + delta @ mapping[:2]).tolist(),
            })
        doc.apply({
            "op": "set_keyform_grid",
            "target": aid,
            "space": "parent_local",
            "keys": {pid: [-1.0, 0.0, 1.0]},
            "forms": cells,
        })
        changed.append(f"arm_sway:{aid}")

    # Hard head-tree hierarchy assertion: every facial & hair ArtMesh MUST inherit head_rot (FACE_ROT)!
    if head_rot and head_rot in existing:
        from cubism_attachment import parents as doc_parents
        pmap = doc_parents(doc)
        must_follow_head = [
            "Native_face", "Native_mouth", "Native_nose",
            "MouthV2_lip_upper", "MouthV2_lip_lower", "MouthV2_inner", "MouthV2_tongue", "MouthV2_teeth_upper",
            "Native_eye_white_LEFT", "Native_eye_white_RIGHT",
            "Native_iris_LEFT", "Native_iris_RIGHT",
            "Native_lash_LEFT", "Native_lash_RIGHT",
            "Native_brow_LEFT", "Native_brow_RIGHT",
            "Native_ears_LEFT", "Native_ears_RIGHT",
            "Native_hair_front", "Native_hair_back", "Native_headwear",
        ]
        detached = []
        for mid in must_follow_head:
            if mid not in existing:
                continue
            seen_anc = set()
            cur = pmap.get(mid)
            while cur and cur not in seen_anc:
                seen_anc.add(cur)
                cur = pmap.get(cur)
            if head_rot not in seen_anc:
                detached.append(f"{mid}(parent={pmap.get(mid)})")
        if detached:
            raise RuntimeError(f"Detached facial/head ArtMeshes not under {head_rot}: {', '.join(detached)}")

    authored = out_cmo3.with_name(out_cmo3.stem + "_authored.cmo3")
    saved_pre_phys = out_cmo3.with_name(out_cmo3.stem + "_prephys.cmo3")
    for p in (authored, saved_pre_phys, out_cmo3):
        if p.exists():
            p.unlink()
    doc.write_new(authored)
    save_spec = out_cmo3.parent / "controls_save_spec.json"
    save_spec.write_text(json.dumps({"operations": []}, indent=2), encoding="utf-8")
    rc, tail = _stream_cmd(
        [
            str(PYTHON_EXE), "-B", str(ROOT / "tools/cubism_native_hierarchy.py"),
            str(authored), "--spec", str(save_spec), "--output", str(saved_pre_phys),
            "--heap-gb", "8", "--timeout-seconds", "900",
        ],
        log_fn=log_fn,
    )
    if rc != 0:
        raise RuntimeError(f"Saving controls CMO3 failed: {tail}")

    # Import validated native Cubism physics3.json (hair pendulums + cloth breath sway)
    if hair_bound or cloth_bound:
        phys_data = build_hair_physics({"physics_scales": [1.8, 2.2, 2.6]})
        if cloth_bound:
            cloth_group = {
                "Id": "ClothSway1",
                "Input": [
                    {"Source": {"Target": "Parameter", "Id": "ParamBreath"}, "Weight": 55, "Type": "Y", "Reflect": False},
                    {"Source": {"Target": "Parameter", "Id": "ParamBodyAngleZ"}, "Weight": 45, "Type": "Angle", "Reflect": False},
                ],
                "Output": [
                    {"Destination": {"Target": "Parameter", "Id": "ParamClothSway"}, "VertexIndex": 1, "Scale": 2.0, "Weight": 100, "Type": "Angle", "Reflect": False},
                ],
                "Vertices": [
                    {"Position": {"X": 0, "Y": 0}, "Mobility": 0, "Delay": 0, "Acceleration": 0, "Radius": 0},
                    {"Position": {"X": 0, "Y": 12}, "Mobility": 0.9, "Delay": 0.95, "Acceleration": 0.85, "Radius": 12},
                ],
                "Normalization": {kind: {"Minimum": -10, "Default": 0, "Maximum": 10} for kind in ("Position", "Angle")},
            }
            phys_data["PhysicsSettings"].append(cloth_group)
            phys_data["Meta"]["PhysicsSettingCount"] = len(phys_data["PhysicsSettings"])
            phys_data["Meta"]["TotalInputCount"] = sum(len(g["Input"]) for g in phys_data["PhysicsSettings"])
            phys_data["Meta"]["TotalOutputCount"] = sum(len(g["Output"]) for g in phys_data["PhysicsSettings"])
            phys_data["Meta"]["VertexCount"] = sum(len(g["Vertices"]) for g in phys_data["PhysicsSettings"])
            phys_data["Meta"]["PhysicsDictionary"].append({"Id": "ClothSway1", "Name": "ParamClothSway"})

        phys_json = out_cmo3.parent / "auto_hair_cloth.physics3.json"
        phys_json.write_text(json.dumps(phys_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if log_fn:
            log_fn(f"[Controls] 导入原生 Cubism 物理模拟 ({len(phys_data['PhysicsSettings'])} 组: 头发+衣摆)...")
        rc_ph, tail_ph = _stream_cmd(
            [
                str(PYTHON_EXE), "-B", str(ROOT / "tools/cubism_physics_import.py"),
                str(saved_pre_phys), "--physics", str(phys_json), "--output", str(out_cmo3),
                "--replace-existing", "--heap-gb", "8", "--timeout-seconds", "300",
            ],
            log_fn=log_fn,
        )
        if rc_ph == 0 and out_cmo3.is_file():
            changed.append(f"physics:{len(phys_data['PhysicsSettings'])}groups")
        else:
            if log_fn:
                log_fn(f"[Controls] 警告: 物理导入失败，降级保留无物理版本: {tail_ph[-200:]}")
            shutil.copy2(saved_pre_phys, out_cmo3)
    else:
        shutil.copy2(saved_pre_phys, out_cmo3)

    return {"changed": changed, "cmo3": str(out_cmo3)}


def run_cubism_native_rigging(
    project_dir: Path,
    materials_path: Path,
    mouth_kind: str = "normal",
    motion_level: int = 10,
    log_fn: Callable[[str], None] | None = None,
) -> dict:
    """Execute the full Cubism 5.3.04 native rigging chain automatically and export final runtime + preview bundle."""
    from frozen_docs import verify_frozen_docs

    freeze = verify_frozen_docs()
    mats = json.loads(materials_path.read_text(encoding="utf-8-sig"))
    attempt = int(mats.get("attempt", 1))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    rig_dir = project_dir / "rigging" / f"native_autoface_ds_{stamp}"
    rig_cfg = project_dir / "rigging/config"
    rig_cfg.mkdir(parents=True, exist_ok=True)

    # 1. prepare_native_autoface.py
    if log_fn:
        log_fn("[Rig 1/7] 导入 PSD 分层并构建初始静态 CMO3 (prepare_native_autoface.py)...")
    rc, tail = _stream_cmd(
        [str(PYTHON_EXE), "-B", str(ROOT / "tools/prepare_native_autoface.py"), "--materials", str(materials_path), "--output", str(rig_dir)],
        log_fn=log_fn,
    )
    if rc != 0:
        return {"ok": False, "stage": "prepare_native_autoface", "error": tail}
    prepared_cmo3 = rig_dir / "NativeFrontPrepared.cmo3"

    # 2. Ensure Cubism Live Editor bridge & run native_body/auto_deformers + native_autoface/create
    ensure_editor_bridge(log_fn=log_fn)
    if log_fn:
        log_fn("[Rig 2/7] 调用 Cubism 原生全身分类变形器 (native_body/auto_deformers)...")
    _open_and_wait(prepared_cmo3)
    body_spec = rig_cfg / f"body_auto_{stamp}.json"
    body_spec.write_text(
        json.dumps({
            "phase": "auto_deformers",
            "source": str(prepared_cmo3),
            "source_sha256": _sha256(prepared_cmo3),
            "frozen_snapshot": freeze,
        }, indent=2),
        encoding="utf-8",
    )
    body_res = _editor_api({"op": "extension", "action": "native_body", "phase": "auto_deformers", "spec": str(body_spec)})
    body_cmo3 = Path(body_res["model"]["path"]) if isinstance(body_res.get("model"), dict) else (rig_dir / "NativeBodyDeformers.cmo3")
    body_receipt = json.loads((rig_dir / "native_body_deformer_receipt.json").read_text(encoding="utf-8-sig"))

    if log_fn:
        log_fn("[Rig 3/7] 创建 Cubism 原生面部变形器并连接头眼发父级层级 (native_autoface/create)...")
    _open_and_wait(body_cmo3)
    create_spec = rig_cfg / f"face_create_{stamp}.json"
    create_spec.write_text(
        json.dumps({
            "phase": "create",
            "source": str(body_cmo3),
            "source_sha256": _sha256(body_cmo3),
            "frozen_snapshot": freeze,
        }, indent=2),
        encoding="utf-8",
    )
    _editor_api({"op": "extension", "action": "native_autoface", "phase": "create", "spec": str(create_spec)})
    static_cmo3 = rig_dir / "NativeAutoFace_Static.cmo3"
    face_receipt = json.loads((rig_dir / "native_create_receipt.json").read_text(encoding="utf-8-sig"))

    connected_cmo3 = rig_dir / "NativeAutoFace_Connected.cmo3"
    _reparent_static_head_tree(static_cmo3, body_receipt, face_receipt, connected_cmo3, log_fn=log_fn)

    # 4. Run Cubism native ONNX AutoFace motion (X/Y cardinals + 4 corners)
    if log_fn:
        log_fn(f"[Rig 4/7] 调用 Cubism 原生 ONNX 面部转向引擎生成单轴与四角 (motion_level={motion_level})...")
    _open_and_wait(connected_cmo3)
    motion_spec = rig_cfg / f"face_motion_{stamp}.json"
    motion_spec.write_text(
        json.dumps({
            "phase": "motion",
            "source": str(connected_cmo3),
            "source_sha256": _sha256(connected_cmo3),
            "frozen_snapshot": freeze,
        }, indent=2),
        encoding="utf-8",
    )
    motion_res = _editor_api({
        "op": "extension",
        "action": "native_autoface",
        "phase": "motion",
        "motion_level": int(max(1, min(10, motion_level))),
        "spec": str(motion_spec),
    })
    bound_face_cmo3 = Path(motion_res["model"]["path"]) if isinstance(motion_res.get("model"), dict) else (rig_dir / "NativeAutoFace_Bound.cmo3")

    # Determine actual canvas PPU (supports 1280, 2560, 3840, etc.)
    ppu = int(max(mats.get("canvas") or [1280, 1280]))
    if ppu < 512:
        ppu = 1280

    # Export intermediate runtime for bind_front_hair_turn.py
    inter_sdk = rig_dir / "sdk_face"
    rc, tail = _stream_cmd(
        [str(PYTHON_EXE), "-B", str(ROOT / "tools/cubism_native_export.py"), str(bound_face_cmo3), "--output-dir", str(inter_sdk), "--pixels-per-unit", str(ppu)],
        log_fn=log_fn,
    )
    if rc != 0:
        return {"ok": False, "stage": "intermediate_export", "error": tail}
    inter_model3 = next(inter_sdk.glob("*.model3.json"))

    # 5. Bind tight-bbox front & back hair turn (bind_front_hair_turn.py)
    hair_dir = project_dir / "rigging" / f"hair_turn_ds_{stamp}"
    if log_fn:
        log_fn("[Rig 5/7] 绑定前发贴廓紧密包围盒与后发负视差 (bind_front_hair_turn.py)...")
    rc, tail = _stream_cmd(
        [
            str(PYTHON_EXE), "-B", str(ROOT / "tools/bind_front_hair_turn.py"),
            "--source", str(bound_face_cmo3),
            "--runtime", str(inter_model3),
            "--output", str(hair_dir),
        ],
        log_fn=log_fn,
    )
    cur_cmo3 = next(hair_dir.glob("*.cmo3"), bound_face_cmo3) if rc == 0 else bound_face_cmo3
    if rc != 0 and log_fn:
        log_fn(f"[Rig 5/7] 警告: bind_front_hair_turn 返回 {rc}，降级保留头部直连并继续: {tail[-200:]}")

    # 6. Bind GPT-style face-tilt aligned 4-band eyelids + full-range Z roll (bind_eyelids_gpt.py)
    eye_dir = project_dir / "rigging" / f"eyelids_ds_{stamp}"
    if log_fn:
        log_fn("[Rig 6/7] 绑定面部倾角对齐四带无残线眨眼与 Z 轴全量程修正 (bind_eyelids_gpt.py)...")
    rc, tail = _stream_cmd(
        [
            str(PYTHON_EXE), "-B", str(ROOT / "tools/bind_eyelids_gpt.py"),
            "--source", str(cur_cmo3),
            "--output", str(eye_dir),
            "--ppu", str(ppu),
        ],
        log_fn=log_fn,
    )
    if rc == 0:
        eye_cmo3s = [p for p in eye_dir.glob("*.cmo3") if "authored" not in p.name.lower()]
        if eye_cmo3s:
            cur_cmo3 = eye_cmo3s[0]
    elif log_fn:
        log_fn(f"[Rig 6/7] 警告: bind_eyelids_gpt 返回 {rc}: {tail[-200:]}")

    # 7. Bind Mouth V2 (v9 corner-dense rounded mouth + static oral cavity + 3D turn)
    qwen_dir = project_dir / "raw/splited/base_open" / f"a{attempt:02d}/qwen"
    slot_src = {str(r.get("slot")): Path(str(r.get("source"))) for r in (mats.get("layers") or []) if r.get("source")}
    face_for_mouth = slot_src.get("face")
    if not (face_for_mouth and face_for_mouth.is_file()):
        face_for_mouth = project_dir / "raw/splited/base_open" / f"a{attempt:02d}/face_trimmed_auto.png"
        if not face_for_mouth.is_file():
            face_for_mouth = qwen_dir / "face.png"
    mouth_png = slot_src.get("mouth")
    if not (mouth_png and mouth_png.is_file()):
        mouth_png = qwen_dir / "mouth.png"
    mouth_dir = project_dir / "rigging" / f"mouth_v2_ds_{stamp}"
    if log_fn:
        log_fn(f"[Rig 7/7] 绑定 v9 角部加密同色皮肤嘴唇与静态口腔 (bind_mouth_v2.py, kind={mouth_kind})...")
    rc, tail = _stream_cmd(
        [
            str(PYTHON_EXE), "-B", str(ROOT / "tools/bind_mouth_v2.py"),
            "--source", str(cur_cmo3),
            "--face", str(face_for_mouth),
            "--mouth", str(mouth_png),
            "--output", str(mouth_dir),
            "--kind", mouth_kind,
            "--no-verify",
        ],
        log_fn=log_fn,
    )
    if rc != 0:
        return {"ok": False, "stage": "bind_mouth_v2", "error": tail}
    mouth_cmo3 = mouth_dir / "MouthV2.cmo3"

    # 8. Attach headwear/earmuffs + gaze + brows + full-range Z roll + breathing/body sway & final export
    final_dir = project_dir / "rigging" / f"final_ds_{stamp}"
    final_dir.mkdir(parents=True, exist_ok=True)
    final_cmo3 = final_dir / f"{project_dir.name}.cmo3"
    ctrl_info = _add_headwear_body_gaze_controls(mouth_cmo3, body_receipt, face_receipt, final_cmo3, log_fn=log_fn)

    runtime_dir = final_dir / "runtime"
    rc, tail = _stream_cmd(
        [
            str(PYTHON_EXE), "-B", str(ROOT / "tools/cubism_native_export.py"),
            str(final_cmo3), "--output-dir", str(runtime_dir), "--pixels-per-unit", str(ppu),
        ],
        log_fn=log_fn,
    )
    if rc != 0:
        return {"ok": False, "stage": "final_export", "error": tail}
    model3 = next(runtime_dir.glob("*.model3.json"))

    # Ensure EyeBlink & LipSync groups exist in model3.json
    m3 = json.loads(model3.read_text(encoding="utf-8-sig"))
    groups = m3.get("Groups", [])
    if not any(g.get("Name") == "EyeBlink" for g in groups):
        groups.append({"Target": "Parameter", "Name": "EyeBlink", "Ids": ["ParamEyeLOpen", "ParamEyeROpen"]})
    if not any(g.get("Name") == "LipSync" for g in groups):
        groups.append({"Target": "Parameter", "Name": "LipSync", "Ids": ["ParamMouthOpenY"]})
    m3["Groups"] = groups
    model3.write_text(json.dumps(m3, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "ok": True,
        "final_cmo3": str(final_cmo3),
        "model3": str(model3),
        "controls_added": ctrl_info["changed"],
        "preview_motion": str(next(runtime_dir.glob("*.preview.motion3.json"), "")),
        "preview_presets": str(next(runtime_dir.glob("*.preview_presets.json"), "")),
    }


def verify_runtime_sdk(model3_path: Path, out_dir: Path, log_fn: Callable[[str], None] | None = None) -> dict:
    """Verify exported .model3.json in official Cubism WebGL2 SDK across key poses."""
    from cubism_sdk_probe import probe

    # cubism_sdk_probe.probe() strictly enforces out.mkdir(exist_ok=False).
    # Pick a fresh non-existent output folder and keep the spec file outside it.
    target_dir = out_dir
    if target_dir.exists():
        idx = 1
        while (out_dir.parent / f"{out_dir.name}_{idx:02d}").exists():
            idx += 1
        target_dir = out_dir.parent / f"{out_dir.name}_{idx:02d}"
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    poses = {
        "neutral": {"ParamEyeLOpen": 1.0, "ParamEyeROpen": 1.0},
        "turn_L": {"ParamAngleX": -30.0, "ParamEyeLOpen": 1.0, "ParamEyeROpen": 1.0},
        "turn_R": {"ParamAngleX": 30.0, "ParamEyeLOpen": 1.0, "ParamEyeROpen": 1.0},
        "turn_U": {"ParamAngleY": 20.0, "ParamEyeLOpen": 1.0, "ParamEyeROpen": 1.0},
        "turn_D": {"ParamAngleY": -20.0, "ParamEyeLOpen": 1.0, "ParamEyeROpen": 1.0},
        "blink_closed": {"ParamEyeLOpen": 0.0, "ParamEyeROpen": 0.0},
        "mouth_open_smile": {"ParamMouthOpenY": 1.0, "ParamMouthForm": 1.0, "ParamEyeLOpen": 1.0, "ParamEyeROpen": 1.0},
        "head_roll_Z": {"ParamAngleZ": 28.0, "ParamBodyAngleZ": 8.0, "ParamBreath": 1.0, "ParamMouthOpenY": 0.7, "ParamMouthForm": 0.5, "ParamEyeLOpen": 1.0, "ParamEyeROpen": 1.0},
    }
    spec_path = target_dir.parent / f"{target_dir.name}_spec.json"
    spec_path.write_text(json.dumps({"poses": poses, "capture_sliders": False, "capture_idle": False}, indent=2), encoding="utf-8")
    if log_fn:
        log_fn(f"[Verify] 启动官方 Cubism WebGL2 SDK 实播核验 (8 组核心姿态 -> {target_dir.name})...")
    res = probe(model3_path, spec_path, target_dir)

    # Determine a clean head/upper-body crop box from neutral pose so DS can inspect face, eyes, mouth & hair clearly.
    crop_box = None
    neutral_fp = target_dir / "pose_000.png"
    if neutral_fp.is_file():
        n_arr = np.array(Image.open(neutral_fp).convert("RGBA"))
        ys, xs = np.where(n_arr[..., 3] > 16)
        if xs.size > 0:
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            h_char = max(1, y1 - y0)
            cx = (x0 + x1) // 2
            side = max(256, int(h_char * 0.44))
            cy = y0 + int(h_char * 0.19)
            cx0 = max(0, min(n_arr.shape[1] - side, cx - side // 2))
            cy0 = max(0, min(n_arr.shape[0] - side, cy - side // 2))
            crop_box = (cx0, cy0, min(n_arr.shape[1], cx0 + side), min(n_arr.shape[0], cy0 + side))

    # Build 4x2 contact sheet (neutral shows full body in panel 0? Better: 4x2 head closeups + 1 full-body panel on left!)
    # Use 5 cols x 2 rows? Keep clean 4x2 head closeups + bottom-right or full-body strip:
    # Panel layout: Left full-body neutral panel (360 x 732) + Right 4x2 head-closeup grid (4*340 x 2*366).
    cell = 340
    hdr = 26
    full_w = 360
    grid_w = 4 * cell
    total_h = 2 * (cell + hdr)
    sheet = Image.new("RGB", (full_w + grid_w, total_h), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)

    # Left column: full-body neutral render
    draw.rectangle([0, 0, full_w - 1, hdr - 1], fill=(12, 14, 18))
    draw.text((8, 6), "full_body_neutral", fill=(236, 240, 248))
    if neutral_fp.is_file():
        im = Image.open(neutral_fp).convert("RGBA")
        bg = Image.new("RGBA", im.size, (238, 240, 244, 255))
        bg.alpha_composite(im)
        rgb = bg.convert("RGB")
        # Crop around full character bbox with padding
        n_arr = np.array(im)
        ys, xs = np.where(n_arr[..., 3] > 16)
        if xs.size > 0:
            pad = 24
            rgb = rgb.crop((max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
                            min(im.width, int(xs.max()) + pad), min(im.height, int(ys.max()) + pad)))
        rgb.thumbnail((full_w - 16, total_h - hdr - 16), Image.Resampling.LANCZOS)
        sheet.paste(rgb, ((full_w - rgb.width) // 2, hdr + (total_h - hdr - rgb.height) // 2))

    # Right 4x2 grid: head/face closeups across all 8 poses
    for idx, name in enumerate(poses.keys()):
        r, c = divmod(idx, 4)
        x0, y0 = full_w + c * cell, r * (cell + hdr)
        draw.rectangle([x0, y0, x0 + cell - 1, y0 + hdr - 1], fill=(12, 14, 18))
        draw.text((x0 + 8, y0 + 6), name, fill=(236, 240, 248))
        fp = target_dir / f"pose_{idx:03d}.png"
        if fp.is_file():
            im = Image.open(fp).convert("RGBA")
            bg = Image.new("RGBA", im.size, (238, 240, 244, 255))
            bg.alpha_composite(im)
            rgb = bg.convert("RGB")
            if crop_box is not None:
                rgb = rgb.crop(crop_box)
            sheet.paste(rgb.resize((cell, cell), Image.Resampling.LANCZOS), (x0, y0 + hdr))
    sheet_path = target_dir / "sdk_verify_sheet.png"
    sheet.save(sheet_path)

    errors = res.get("load_errors") or res.get("errors") or []
    nonfinite = int(res.get("nonfinite", res.get("nonfinite_vertices", 0)) or 0)
    flipped = int(res.get("flipped_triangles", 0) or 0)
    return {
        "ok": len(errors) == 0 and nonfinite == 0,
        "output_dir": str(target_dir),
        "nonfinite_vertices": nonfinite,
        "flipped_triangles": flipped,
        "load_errors": errors,
        "responsive_parameters": len(res.get("responsive_parameters") or []),
        "verify_sheet": str(sheet_path),
    }
