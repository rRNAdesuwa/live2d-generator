"""Native SeeThrough Group 1 head/hat refinement (local GPU or HF ZeroGPU).

Solves SeeThrough's default head-crop blind spot where wide-brim hats or tall
crowns (straw hats, witch hats, top hats, etc.) are cropped out of src_head.png
before Group 1 runs, causing empty or truncated headwear.png.

Works with either:
  --backend local : Runs pinned vendor/see-through + models/see-through locally
  --backend hf    : Calls tools/hf_zerogpu.py refine_head on the HF Space

Also supports --split-lining to optionally partition the refined headwear.png
into hat_front (in front of front hair) and hat_lining (behind back hair) using
the companion native Marigold depth map.
"""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HEAD_TAGS = [
    "headwear", "face", "irides", "eyebrow", "eyewhite",
    "eyelash", "eyewear", "ears", "earwear", "nose", "mouth",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_crop(text: str, width: int, height: int) -> list[int]:
    raw = text.strip()
    if raw.startswith("["):
        vals = json.loads(raw)
    else:
        vals = [int(float(p.strip())) for p in raw.split(",") if p.strip()]
    if len(vals) != 4:
        raise ValueError("crop must be 4 integers: x0,y0,x1,y1")
    x0, y0, x1, y1 = [int(v) for v in vals]
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"crop {[x0, y0, x1, y1]} out of image bounds {width}x{height}")
    return [x0, y0, x1, y1]


def normalize_prompt(prompt: str) -> str:
    p = (prompt or "").strip()
    if not p:
        return ""
    if not p.lower().startswith("headwear,"):
        p = "headwear, " + p
    if len(p) > 240:
        raise ValueError(f"headwear_prompt too long ({len(p)} > 240 chars)")
    return p


def run_local(source: Path, out: Path, box: list[int], prompt: str,
              canvas_resolution: int, infer_resolution: int, steps: int, seed: int, run_depth: bool) -> dict:
    st_root = ROOT / "vendor/see-through"
    layer_dir = ROOT / "models/see-through/layerdiff"
    depth_dir = ROOT / "models/see-through/depth"
    if not st_root.is_dir() or not layer_dir.is_dir():
        raise FileNotFoundError("Local SeeThrough source/weights missing; see README.md")

    os.environ.update(
        HF_HOME=str(ROOT / ".local/cache/see-through-hf"),
        TORCH_HOME=str(ROOT / ".local/cache/see-through-torch"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="4",
    )
    sys.path[:0] = [str(st_root / "common"), str(st_root)]
    import torch
    from utils import inference_utils as native
    from utils.cv import center_square_pad_resize
    from utils.torch_utils import seed_everything

    if not torch.cuda.is_available():
        raise RuntimeError("Local backend requires CUDA GPU; use --backend hf for CPU machines")

    native_source = st_root / "common/utils/inference_utils.py"
    tree = ast.parse(native_source.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "apply_layerdiff")
    stop = next(
        i for i, n in enumerate(fn.body)
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "saved" for t in n.targets)
    )
    fn.name = "load_single_pipeline"
    fn.body = fn.body[:stop] + [ast.Return(value=ast.Name(id="pipeline", ctx=ast.Load()))]
    module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    exec(compile(module, "<native loader>", "exec"), native.__dict__)

    qwen_dir = out / "qwen"
    raw_head_dir = out / "raw_head"
    qwen_dir.mkdir(parents=True, exist_ok=True)
    raw_head_dir.mkdir(parents=True, exist_ok=True)

    orig_img = Image.open(source).convert("RGBA")
    full_cond, body_canvas, body_pad = center_square_pad_resize(
        np.asarray(orig_img), canvas_resolution, return_pad_info=True
    )
    Image.fromarray(full_cond).save(qwen_dir / "src_img.png")
    body_scale = canvas_resolution / body_canvas[0]
    body_trans = [float(o * body_scale) for o in body_pad]

    x0, y0, x1, y1 = box
    head_cond, head_canvas, head_pad = center_square_pad_resize(
        np.asarray(orig_img.crop((x0, y0, x1, y1))), infer_resolution, return_pad_info=True
    )
    Image.fromarray(head_cond).save(raw_head_dir / "conditioning_only.png")
    head_scale = infer_resolution / head_canvas[0]
    head_trans = [(head_pad[0] - x0) * head_scale, (head_pad[1] - y0) * head_scale]

    start = time.monotonic()
    pipe = native.load_single_pipeline(
        str(source), str(layer_dir), group_offload=True, cache_tag_embeds=not bool(prompt)
    )
    if prompt:
        pipe.cache_tag_embeds(unload_textencoders=False)
        embedded, pooled = pipe.encode_cropped_prompt_77tokens([prompt])
        pipe._cached_prompt_embeds[prompt] = [embedded.cpu(), pooled.cpu()]
        pipe.text_encoder.cpu()
        pipe.text_encoder_2.cpu()
        pipe.text_encoder = pipe.text_encoder_2 = torch.nn.Identity()
        del embedded, pooled
        gc.collect()
        torch.cuda.empty_cache()

    prompts = [prompt if (prompt and t == "headwear") else t for t in HEAD_TAGS]
    seed_everything(seed)
    rng = torch.Generator(device=pipe.unet.device).manual_seed(seed)
    print(f"[refine_head_hat] Running local Group 1 (infer={infer_resolution}px -> canvas={canvas_resolution}px, {steps} steps, crop={box})...", flush=True)
    arrays = pipe(
        strength=1.0,
        num_inference_steps=steps,
        batch_size=1,
        generator=rng,
        guidance_scale=1.0,
        prompt=prompts,
        negative_prompt="",
        fullpage=head_cond,
        group_index=1,
    ).images

    factor = body_scale / head_scale
    offset = [body_trans[i] - factor * head_trans[i] for i in range(2)]
    parts_meta = []
    for tag, arr in zip(HEAD_TAGS, arrays):
        part = Image.fromarray(arr).convert("RGBA")
        raw_p = raw_head_dir / f"{tag}.png"
        part.save(raw_p)
        aligned = part.transform(
            (canvas_resolution, canvas_resolution),
            Image.Transform.AFFINE,
            (1 / factor, 0, -offset[0] / factor, 0, 1 / factor, -offset[1] / factor),
            resample=Image.Resampling.BICUBIC,
        )
        dest_p = qwen_dir / f"{tag}.png"
        aligned.save(dest_p)
        alpha = np.asarray(aligned)[:, :, 3]
        parts_meta.append({
            "tag": tag,
            "native_path": str(raw_p),
            "aligned_path": str(dest_p),
            "aligned_sha256": sha256_file(dest_p),
            "visible_px": int((alpha > 16).sum()),
        })

    native.layerdiff_pipeline = None
    pipe = None
    del arrays
    gc.collect()
    torch.cuda.empty_cache()

    depth_pairs = 0
    if run_depth and depth_dir.is_dir():
        print("[refine_head_hat] Computing native Marigold depth for refined head parts...", flush=True)
        # apply_marigold reads out/<source.stem>/src_img.png; ensure symlink/folder matches
        stem_dir = out / source.stem
        if stem_dir != qwen_dir:
            if not stem_dir.exists():
                import shutil
                shutil.copytree(qwen_dir, stem_dir)
            native.apply_marigold(
                str(source), str(depth_dir), save_dir=str(out), seed=seed,
                resolution=768, num_inference_steps=30, group_offload=True,
            )
            for dp in stem_dir.glob("*_depth.png"):
                dp.replace(qwen_dir / dp.name)
            import shutil
            shutil.rmtree(stem_dir, ignore_errors=True)
        else:
            native.apply_marigold(
                str(source), str(depth_dir), save_dir=str(out), seed=seed,
                resolution=768, num_inference_steps=30, group_offload=True,
            )
        native.marigold_pipeline = None
        gc.collect()
        torch.cuda.empty_cache()
        depth_pairs = len(list(qwen_dir.glob("*_depth.png")))

    receipt = {
        "schema": "seethrough-head-refine/1",
        "status": "completed",
        "backend": "local",
        "device": torch.cuda.get_device_name(0),
        "input": str(source),
        "input_sha256": sha256_file(source),
        "crop_xyxy": box,
        "headwear_prompt": prompt or "headwear",
        "resolution": canvas_resolution,
        "infer_resolution": infer_resolution,
        "steps": steps,
        "seed": seed,
        "source_to_group": {"scale": head_scale, "translation": head_trans},
        "group_to_body": {"scale": factor, "translation": offset},
        "parts": parts_meta,
        "layer_depth_pairs": depth_pairs,
        "elapsed_seconds": round(time.monotonic() - start, 2),
    }
    (out / "execution-receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


def run_hf(source: Path, out: Path, box: list[int], prompt: str,
           resolution: int, steps: int, seed: int, retry: bool) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "refine_head.hf-native.zip"
    cmd = [
        sys.executable, "-B", str(ROOT / "tools/hf_zerogpu.py"), "refine_head",
        "--input", str(source),
        "--crop", ",".join(str(v) for v in box),
        "--headwear-prompt", prompt,
        "--resolution", str(resolution),
        "--steps", str(steps),
        "--seed", str(seed),
        "--output", str(archive),
    ]
    if retry:
        cmd.append("--retry")
    sys.path.insert(0, str(ROOT / "tools"))
    from hf_l40s_manager import SEETHROUGH_SPACE_ID, hf_l40s_session
    keep_warm = os.environ.get("LIVE2D_HF_KEEP_WARM", "").strip().lower() in ("1", "true", "yes")
    with hf_l40s_session(SEETHROUGH_SPACE_ID, auto_pause=not keep_warm, log_fn=lambda m: print(m, flush=True)):
        proc = subprocess.run(cmd, cwd=ROOT)
    if proc.returncode != 0:
        raise SystemExit(f"HF refine_head failed with exit code {proc.returncode}")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(out)
    return json.loads((out / "execution-receipt.json").read_text(encoding="utf-8"))


def split_hat_front_lining(qwen_dir: Path, out_dir: Path, near_depth: int = 128, max_depth: int = 247,
                           min_component_px: int = 150) -> dict:
    """Optional depth-plane split of headwear.png into hat_front and hat_lining."""
    import cv2

    hw_p = qwen_dir / "headwear.png"
    dp_p = qwen_dir / "headwear_depth.png"
    if not hw_p.is_file() or not dp_p.is_file():
        raise FileNotFoundError("Need both qwen/headwear.png and qwen/headwear_depth.png for --split-lining")
    rgba = np.asarray(Image.open(hw_p).convert("RGBA")).copy()
    depth = np.asarray(Image.open(dp_p).convert("L"))
    alpha = rgba[:, :, 3]
    valid = (alpha > 16) & (depth <= max_depth)
    front_mask = valid & (depth <= near_depth)
    lining_mask = valid & (depth > near_depth)

    # Drop 1-2px anti-aliased fringe artifacts along the outer silhouette of hat_front
    if min_component_px > 0 and lining_mask.any():
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(lining_mask.astype(np.uint8), connectivity=8)
        cleaned = np.zeros_like(lining_mask)
        for lbl in range(1, n_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_component_px:
                cleaned |= (labels == lbl)
        lining_mask = cleaned

    out_dir.mkdir(parents=True, exist_ok=True)
    front = np.zeros_like(rgba)
    lining = np.zeros_like(rgba)
    front[front_mask] = rgba[front_mask]
    lining[lining_mask] = rgba[lining_mask]
    fp = out_dir / "hat_front.png"
    lp = out_dir / "hat_lining.png"
    Image.fromarray(front).save(fp)
    Image.fromarray(lining).save(lp)
    info = {
        "hat_front": str(fp),
        "hat_front_px": int(front_mask.sum()),
        "hat_lining": str(lp),
        "hat_lining_px": int(lining_mask.sum()),
        "near_depth": near_depth,
        "max_depth": max_depth,
        "min_component_px": min_component_px,
        "depth_percentiles_visible": [
            int(v) for v in np.percentile(depth[alpha > 16], [5, 25, 50, 75, 95])
        ] if (alpha > 16).any() else [],
    }
    (out_dir / "hat_split_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, type=Path, help="Approved front base qwen.png")
    ap.add_argument("--output", required=True, type=Path, help="New output directory (e.g. .../head_refine/hat_01)")
    ap.add_argument("--crop", required=True, help="Head+hat crop box 'x0,y0,x1,y1' in original PNG coordinates")
    ap.add_argument("--headwear-prompt", default="", help="English headwear description (auto-prefixed with 'headwear, ')")
    ap.add_argument("--backend", choices=("local", "hf", "kaggle"), default="local")
    ap.add_argument("--resolution", type=int, choices=(512, 768, 1024, 1280), default=1280,
                    help="Target full-body canvas resolution to align outputs onto (default 1280)")
    ap.add_argument("--infer-resolution", type=int, choices=(512, 768, 1024, 1280), default=None,
                    help="Group 1 inference resolution (default 768 on local GPU to stay inside 16GB VRAM; 1280 on HF)")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-depth", action="store_true", help="Skip companion Marigold depth pass (local only)")
    ap.add_argument("--split-lining", action="store_true", help="Also split headwear into hat_front + hat_lining by depth")
    ap.add_argument("--near-depth", type=int, default=128)
    ap.add_argument("--max-depth", type=int, default=247)
    ap.add_argument("--retry", action="store_true")
    args = ap.parse_args()

    source = args.input.resolve()
    out = args.output.resolve()
    with Image.open(source) as im:
        box = parse_crop(args.crop, im.width, im.height)
    prompt = normalize_prompt(args.headwear_prompt)

    if args.backend == "local":
        infer_res = args.infer_resolution or 768
        receipt = run_local(source, out, box, prompt, args.resolution, infer_res, args.steps, args.seed, not args.no_depth)
    elif args.backend == "kaggle":
        sys.path.insert(0, str(ROOT / "tools"))
        from kaggle_gpu_backend import kaggle_refine_head
        receipt = kaggle_refine_head(source, out, crop_xyxy=box, headwear_prompt=prompt, resolution=args.resolution, steps=args.steps, seed=args.seed)
    else:
        receipt = run_hf(source, out, box, prompt, args.resolution, args.steps, args.seed, args.retry)

    summary = {
        "status": receipt["status"],
        "backend": args.backend,
        "output": str(out),
        "headwear_px": next((p["visible_px"] for p in receipt.get("parts", []) if p.get("tag") == "headwear"), None),
        "layer_depth_pairs": receipt.get("layer_depth_pairs"),
        "elapsed_seconds": receipt.get("elapsed_seconds"),
    }
    if args.split_lining:
        summary["hat_split"] = split_hat_front_lining(out / "qwen", out / "hat_split", args.near_depth, args.max_depth)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
