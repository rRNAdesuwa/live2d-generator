# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 live2d-generator Contributors (rRNAdesuwa / rrnadesu)
#
# Loader for the See-through V3 Neck-Torso LoRA (V4).
# Upstream See-through code (https://github.com/shitagaki-lab/see-through) is Apache-2.0.
# Derivative LoRA weights used with See-through LayerDiff 3D inherit the CreativeML Open RAIL++-M
# and CreativeML Open RAIL-M use-based restrictions (see LICENSE and NOTICE in the model repo).
"""See-through V3 Neck-Torso Merge LoRA loader & inference runner (11-frame / 12-frame).

Trained specifically to weld `neck + topwear` into the single `topwear` slot (`'neck, topwear'`),
leaving all other Group-0 slots and the entire Group-1 head model anchored to frozen See-through V3.

At inference time:
  - 11-frame default (`merge_leg_prompt=True`): drops `neck` (slot 3) and `footwear` (slot 9);
    outputs welded `topwear` (torso + neck via LoRA) AND merged `legwear` (legwear + footwear
    via joint prompt `'legwear, footwear'`) in a single 11-frame pass.
  - 12-frame option (`merge_leg_prompt=False`): drops `neck` only; outputs welded `topwear`
    while keeping `legwear` and `footwear` separate.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import safetensors.torch as sf
import torch
import torch.nn as nn

DEFAULT_HF_LORA_REPO = "rrnadesu/seethrough-v3-neck-torso-lora"
DEFAULT_HF_LORA_FILE = "seethrough_v4_neck_body_final.safetensors"
DEFAULT_HF_BASE_REPO = "layerdifforg/seethroughv0.0.2_layerdiff3d"
DEFAULT_HF_DEPTH_REPO = "layerdifforg/seethroughv0.0.1_marigold"


def resolve_lora_path(lora_spec: str | Path, filename: str = DEFAULT_HF_LORA_FILE) -> Path:
    """Accept either a local `.safetensors` path or a Hugging Face Hub repo id."""
    p = Path(lora_spec)
    if p.is_file():
        return p.resolve()
    spec_s = str(lora_spec).strip()
    if "/" in spec_s and not spec_s.endswith(".safetensors"):
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(repo_id=spec_s, filename=filename)).resolve()
    raise FileNotFoundError(f"LoRA weights not found locally and not a Hub repo id: {lora_spec}")

# Original 13 Group-0 slots:
# 0:'front hair', 1:'back hair', 2:'head', 3:'neck', 4:'neckwear', 5:'topwear',
# 6:'handwear', 7:'bottomwear', 8:'legwear', 9:'footwear', 10:'tail', 11:'wings', 12:'objects'
KEEP_IDX_12: list[int] = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12]
SLOT_NAMES_12: list[str] = [
    "front hair",
    "back hair",
    "head",
    "neckwear",
    "topwear",
    "handwear",
    "bottomwear",
    "legwear",
    "footwear",
    "tail",
    "wings",
    "objects",
]
SLOT_PROMPTS_12: list[str] = [
    "front hair",
    "back hair",
    "head",
    "neckwear",
    "neck, topwear",
    "handwear",
    "bottomwear",
    "legwear",
    "footwear",
    "tail",
    "wings",
    "objects",
]
TOPWEAR_SLOT_IDX: int = 4
LEGWEAR_SLOT_IDX: int = 7
FOOTWEAR_SLOT_IDX_12: int = 8

# Optional 11-frame inference view (drops slot 8 'footwear' from the 12-slot table)
KEEP_FROM_12_TO_11: list[int] = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11]
SLOT_NAMES_11: list[str] = [SLOT_NAMES_12[i] for i in KEEP_FROM_12_TO_11]
SLOT_PROMPTS_11: list[str] = [
    "legwear, footwear" if SLOT_NAMES_12[i] == "legwear" else SLOT_PROMPTS_12[i]
    for i in KEEP_FROM_12_TO_11
]

TARGET_LINEAR_SUFFIXES: tuple[str, ...] = ("to_q", "to_k", "to_v", "to_out.0")


class LoRALinear(nn.Module):
    """Lightweight drop-in LoRA wrapper around a frozen nn.Linear."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / max(1, self.rank)
        in_f = base.in_features
        out_f = base.out_features
        self.lora_A = nn.Parameter(torch.empty((self.rank, in_f), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, self.rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        a = self.lora_A.to(device=x.device, dtype=x.dtype)
        b = self.lora_B.to(device=x.device, dtype=x.dtype)
        delta = torch.nn.functional.linear(torch.nn.functional.linear(x, a), b) * self.scale
        return out + delta


def slice_group_embeddings(unet: nn.Module, keep_idx: Iterable[int] = KEEP_IDX_12, trainable: bool = False) -> None:
    """Slice Group 0 GroupEmbedding tables from 13 slots -> len(keep_idx) slots."""
    idx = list(keep_idx)
    for attr in ("group_embeds", "group_embeds2"):
        ge = getattr(unet, attr)[0]
        if ge.params.shape[0] != len(idx):
            new_p = ge.params.detach()[idx].clone().to(dtype=torch.float32 if trainable else ge.params.dtype)
            ge.params = nn.Parameter(new_p, requires_grad=trainable)
        else:
            ge.params.requires_grad_(trainable)
        if trainable:
            ge.linear.to(dtype=torch.float32)
            for p in ge.linear.parameters():
                p.requires_grad_(True)


def inject_unet_lora(
    unet: nn.Module,
    rank: int = 16,
    alpha: float = 16.0,
    suffixes: tuple[str, ...] = TARGET_LINEAR_SUFFIXES,
) -> dict[str, LoRALinear]:
    """Wrap matching nn.Linear layers in UNet with LoRALinear adapters."""
    unet.requires_grad_(False)
    injected: dict[str, LoRALinear] = {}
    targets: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, mod in unet.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if not any(full_name.endswith("." + s) or full_name == s for s in suffixes):
            continue
        parent_name, _, attr_name = full_name.rpartition(".")
        parent = unet.get_submodule(parent_name) if parent_name else unet
        targets.append((parent, attr_name, full_name, mod))

    for parent, attr_name, full_name, mod in targets:
        wrapper = LoRALinear(mod, rank=rank, alpha=alpha)
        setattr(parent, attr_name, wrapper)
        injected[full_name] = wrapper
    return injected


def save_merge_lora(
    unet: nn.Module,
    injected: dict[str, LoRALinear],
    out_path: Path,
    *,
    rank: int,
    alpha: float,
    save_ge: bool = False,
    extra_meta: dict | None = None,
) -> Path:
    """Save Neck+Body LoRA weights (and optionally GroupEmbedding[0]) into a single .safetensors file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for name, mod in injected.items():
        tensors[f"lora.{name}.lora_A"] = mod.lora_A.detach().cpu().to(torch.bfloat16).contiguous()
        tensors[f"lora.{name}.lora_B"] = mod.lora_B.detach().cpu().to(torch.bfloat16).contiguous()
    if save_ge:
        for attr in ("group_embeds", "group_embeds2"):
            ge = getattr(unet, attr)[0]
            tensors[f"{attr}.0.params"] = ge.params.detach().cpu().to(torch.bfloat16).contiguous()
            tensors[f"{attr}.0.linear.weight"] = ge.linear.weight.detach().cpu().to(torch.bfloat16).contiguous()
            if ge.linear.bias is not None:
                tensors[f"{attr}.0.linear.bias"] = ge.linear.bias.detach().cpu().to(torch.bfloat16).contiguous()

    meta = {
        "schema": "seethrough-v3-neck-body-lora/1",
        "scope": "neck_topwear_only",
        "rank": str(rank),
        "alpha": str(alpha),
        "keep_idx": json.dumps(KEEP_IDX_12),
        "slot_names": json.dumps(SLOT_NAMES_12),
        "slot_prompts": json.dumps(SLOT_PROMPTS_12),
    }
    if extra_meta:
        for k, v in extra_meta.items():
            meta[str(k)] = json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else str(v)
    sf.save_file(tensors, str(out_path), metadata=meta)
    return out_path


def load_merge_lora(
    unet: nn.Module,
    lora_path: Path,
    *,
    lora_scale: float = 1.0,
    merge_leg_prompt: bool = False,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> dict:
    """Load saved Neck+Body LoRA + GroupEmbedding[0] onto a SeeThrough UNet.

    If `merge_leg_prompt=True`, additionally slices out the `footwear` slot (12 -> 11 frames)
    and replaces the `legwear` prompt with `'legwear, footwear'` so both neck+topwear (LoRA)
    and legwear+footwear (prompt) are produced in a single 11-frame Group-0 pass.
    """
    lora_path = Path(lora_path)
    with sf.safe_open(str(lora_path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        tensors = {k: f.get_tensor(k) for k in f.keys()}

    import ast
    def _parse_meta_list(raw_s: str | None, default_val):
        if not raw_s:
            return list(default_val)
        try:
            return json.loads(raw_s)
        except Exception:
            return list(ast.literal_eval(raw_s))

    rank = int(meta.get("rank", "16"))
    base_alpha = float(meta.get("alpha", str(rank)))
    eff_scale = (base_alpha / max(1, rank)) * float(lora_scale)
    keep_idx = _parse_meta_list(meta.get("keep_idx"), KEEP_IDX_12)
    slot_names = _parse_meta_list(meta.get("slot_names"), SLOT_NAMES_12)
    slot_prompts = _parse_meta_list(meta.get("slot_prompts"), SLOT_PROMPTS_12)

    # Slice frozen base GroupEmbedding[0] (12 -> 11 directly when merge_leg_prompt=True and no custom GE saved)
    eff_keep_idx = [keep_idx[i] for i in KEEP_FROM_12_TO_11] if (merge_leg_prompt and len(keep_idx) == 12) else keep_idx
    if getattr(unet, "group_embeds")[0].params.shape[0] != len(eff_keep_idx):
        slice_group_embeddings(unet, keep_idx=eff_keep_idx, trainable=False)
    for attr in ("group_embeds", "group_embeds2"):
        ge = getattr(unet, attr)[0]
        if f"{attr}.0.params" in tensors:
            p_t = tensors[f"{attr}.0.params"].to(device=device, dtype=dtype)
            if merge_leg_prompt and p_t.shape[0] == 12:
                p_t = p_t[KEEP_FROM_12_TO_11].contiguous()
            ge.params = nn.Parameter(p_t, requires_grad=False)
        if f"{attr}.0.linear.weight" in tensors:
            ge.linear.weight.data.copy_(tensors[f"{attr}.0.linear.weight"].to(device=ge.linear.weight.device, dtype=ge.linear.weight.dtype))
        if f"{attr}.0.linear.bias" in tensors and ge.linear.bias is not None:
            ge.linear.bias.data.copy_(tensors[f"{attr}.0.linear.bias"].to(device=ge.linear.bias.device, dtype=ge.linear.bias.dtype))

    if merge_leg_prompt and len(slot_names) == 12:
        slot_names = list(SLOT_NAMES_11)
        slot_prompts = list(SLOT_PROMPTS_11)

    # Reuse existing LoRALinear wrappers if already injected (allows swapping checkpoints cleanly)
    existing = {name: mod for name, mod in unet.named_modules() if isinstance(mod, LoRALinear)}
    if existing:
        injected = existing
        for mod in injected.values():
            mod.alpha = base_alpha
            mod.scale = eff_scale
    else:
        injected = inject_unet_lora(unet, rank=rank, alpha=base_alpha)
        for mod in injected.values():
            mod.scale = eff_scale

    loaded_count = 0
    for name, mod in injected.items():
        ka = f"lora.{name}.lora_A"
        kb = f"lora.{name}.lora_B"
        if ka in tensors and kb in tensors:
            mod.lora_A = nn.Parameter(tensors[ka].to(device=device, dtype=dtype), requires_grad=False)
            mod.lora_B = nn.Parameter(tensors[kb].to(device=device, dtype=dtype), requires_grad=False)
            loaded_count += 1

    return {
        "lora_path": str(lora_path),
        "rank": rank,
        "alpha": base_alpha,
        "lora_scale": float(lora_scale),
        "effective_scale": eff_scale,
        "loaded_layers": loaded_count,
        "merge_leg_prompt": merge_leg_prompt,
        "slot_names": slot_names,
        "slot_prompts": slot_prompts,
    }


def clean_lora_alpha_haze(rgba: "np.ndarray", solid_thresh: int = 110, keep_r: int = 4, fade_r: int = 10, min_solid_area: int = 12) -> "np.ndarray":
    """Remove detached low-alpha diffusion background haze (common at 1280px with LoRA)
    while keeping 100% of real opaque surfaces and their smooth anti-aliased silhouettes untouched.
    Uses the C++20/OpenMP kernel when compiled, falling back transparently to OpenCV.
    """
    try:
        import native_fast as _nf
        fast_out = _nf.clean_alpha_haze_rgba(rgba, solid_thresh=solid_thresh, keep_r=float(keep_r), fade_r=float(fade_r), min_solid_area=min_solid_area)
        if fast_out is not None:
            return fast_out
    except Exception:
        pass
    import cv2
    import numpy as np

    out = rgba.copy()
    a = out[..., 3]
    if not (a > 0).any():
        return out
    solid = (a >= solid_thresh).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    clean_solid = np.zeros_like(solid)
    for idx in range(1, num):
        if stats[idx, cv2.CC_STAT_AREA] >= min_solid_area:
            clean_solid[labels == idx] = 1
    if not clean_solid.any():
        out[...] = 0
        return out
    dist = cv2.distanceTransform(1 - clean_solid, cv2.DIST_L2, 5)
    w = np.clip((fade_r - dist) / max(1.0, float(fade_r - keep_r)), 0.0, 1.0)
    new_a = np.where(a >= 140, a, np.round(a.astype(np.float32) * w)).astype(np.uint8)
    new_a[new_a < 4] = 0
    out[..., 3] = new_a
    out[new_a == 0, :3] = 0
    return out


def drop_bg_hallucination_slot(arr: "np.ndarray", fullpage_rgba: "np.ndarray", slot_name: str) -> "np.ndarray":
    """Zero out unused auxiliary slots (`wings`, `tail`, `objects`, `neckwear`) when LoRA
    produces a full-frame studio-background fog sheet rather than a real character part.
    A real wing/tail/object overlaps actual drawn pixels in `fullpage_rgba` (not pure white studio bg).
    """
    import numpy as np

    if slot_name not in ("objects", "tail", "wings", "neckwear"):
        return arr
    solid = arr[..., 3] > 110
    n_solid = int(solid.sum())
    if n_solid < 80:
        out = arr.copy()
        out[...] = 0
        return out
    # Estimate pure studio background pixels in fullpage_rgba (near-white/near-uniform border tone or alpha==0)
    rgb = fullpage_rgba[..., :3].astype(np.int16)
    fa = fullpage_rgba[..., 3]
    is_bg = (fa < 24) | ((rgb.min(axis=-1) > 235) & ((rgb.max(axis=-1) - rgb.min(axis=-1)) < 16))
    bg_frac = float(is_bg[solid].mean())
    area_frac = n_solid / float(arr.shape[0] * arr.shape[1])
    if bg_frac > 0.62 or (area_frac > 0.35 and bg_frac > 0.45):
        out = arr.copy()
        out[...] = 0
        return out
    return arr


def run_merged_group0_inference(
    input_png: Path,
    output_dir: Path,
    lora_path: Path,
    *,
    pretrained: str | Path | None = None,
    resolution: int = 1280,
    steps: int = 30,
    seed: int = 42,
    lora_scale: float = 1.0,
    merge_leg_prompt: bool = True,
    group_offload: bool = True,
) -> dict:
    """Run Group-0 SeeThrough V3 inference with Neck+Body LoRA (and optional prompt-merged legwear+footwear)."""
    import gc
    import os
    import sys
    import time
    import numpy as np
    from PIL import Image

    root = Path(__file__).resolve().parents[1]
    local_layer = root / "models/see-through/layerdiff"
    if pretrained is None and local_layer.is_dir():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    for p in (root / "vendor/see-through/common", root / "vendor/see-through"):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))

    from modules.layerdiffuse.diffusers_kdiffusion_sdxl import KDiffusionStableDiffusionXLPipeline
    from modules.layerdiffuse.layerdiff3d import UNetFrameConditionModel
    from modules.layerdiffuse.vae import TransparentVAE
    from utils.cv import center_square_pad_resize
    from utils.torch_utils import seed_everything

    pretrained_str = str(pretrained or (local_layer if local_layer.is_dir() else DEFAULT_HF_BASE_REPO))
    lora_resolved = resolve_lora_path(lora_path)
    trans_vae = TransparentVAE.from_pretrained(pretrained_str, subfolder="trans_vae")
    unet = UNetFrameConditionModel.from_pretrained(pretrained_str, subfolder="unet")
    pipe = KDiffusionStableDiffusionXLPipeline.from_pretrained(pretrained_str, trans_vae=trans_vae, unet=unet, scheduler=None)
    unet_dev = "cpu" if group_offload else "cuda"
    pipe.unet.to(dtype=torch.bfloat16, device=unet_dev)
    pipe.vae.to(dtype=torch.bfloat16, device="cuda")
    pipe.trans_vae.to(dtype=torch.bfloat16, device="cuda")
    pipe.text_encoder.to(dtype=torch.bfloat16, device="cuda")
    pipe.text_encoder_2.to(dtype=torch.bfloat16, device="cuda")
    pipe.vae.enable_slicing()

    info = load_merge_lora(pipe.unet, lora_resolved, lora_scale=lora_scale, merge_leg_prompt=merge_leg_prompt, device=unet_dev, dtype=torch.bfloat16)
    with torch.inference_mode():
        pes, ppes = [], []
        for p_str in info["slot_prompts"]:
            pe, ppe = pipe.encode_cropped_prompt_77tokens(p_str)
            pes.append(pe.cpu())
            ppes.append(ppe.cpu())
        pe_all = torch.cat(pes, dim=0).to(torch.bfloat16)
        ppe_all = torch.cat(ppes, dim=0).to(torch.bfloat16)

    del pipe.text_encoder, pipe.text_encoder_2
    pipe.text_encoder = torch.nn.Identity()
    pipe.text_encoder_2 = torch.nn.Identity()
    gc.collect()
    torch.cuda.empty_cache()
    if group_offload:
        pipe.enable_group_offload(
            onload_device=torch.device("cuda"),
            offload_device=torch.device("cpu"),
            offload_type="leaf_level",
            use_stream=False,
            exclude_modules=["text_encoder", "text_encoder_2", "vae", "trans_vae"],
        )
    pipe.set_progress_bar_config(disable=True)

    t0 = time.time()
    raw = np.array(Image.open(input_png).convert("RGBA"))
    fullpage, _, _ = center_square_pad_resize(raw, resolution, return_pad_info=True)
    seed_everything(seed)
    out_v = pipe(
        strength=1.0,
        num_inference_steps=steps,
        batch_size=1,
        generator=torch.Generator("cuda").manual_seed(seed),
        guidance_scale=1.0,
        prompt_embeds=pe_all,
        pooled_prompt_embeds=ppe_all,
        negative_prompt=None,
        fullpage=fullpage,
        group_index=0,
    )
    imgs = out_v.images if hasattr(out_v, "images") else out_v

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(fullpage, "RGBA").save(output_dir / "src_img.png")
    saved = {}
    for i, nm in enumerate(info["slot_names"]):
        arr = clean_lora_alpha_haze(np.asarray(imgs[i], dtype=np.uint8))
        arr = drop_bg_hallucination_slot(arr, fullpage, nm)
        Image.fromarray(arr, "RGBA").save(output_dir / f"{nm}.png")
        saved[nm] = int((arr[..., 3] > 16).sum())

    receipt = {
        "input": str(input_png),
        "output": str(output_dir),
        "lora": str(lora_path),
        "lora_scale": lora_scale,
        "merge_leg_prompt": merge_leg_prompt,
        "frames": len(info["slot_names"]),
        "resolution": resolution,
        "steps": steps,
        "seed": seed,
        "elapsed_seconds": round(time.time() - t0, 2),
        "layer_pixels": saved,
    }
    (output_dir / "merge_lora_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    return receipt


def run_full_seethrough_merged(
    input_png: Path,
    split_root: Path,
    lora_path: Path,
    *,
    pretrained: str | Path | None = None,
    depth_pretrained: str | Path | None = None,
    resolution: int = 1280,
    steps: int = 30,
    seed: int = 42,
    lora_scale: float = 1.0,
    merge_leg_prompt: bool = True,
    head_pad_x: float = 0.55,
    head_pad_top: float = 0.65,
    head_pad_bot: float = 0.25,
    run_depth: bool = True,
    group_offload: bool = True,
) -> dict:
    """Full drop-in SeeThrough V3 split using our 11-frame Neck+Body LoRA + Leg+Shoe prompt for Group 0,
    unmodified frozen base weights for Group 1 (saving BOTH aligned qwen/*.png AND native 1280x1280
    raw_head/*.png for Ultra-4K!), plus Marigold depth maps.
    """
    import gc
    import hashlib
    import os
    import sys
    import time
    import cv2
    import numpy as np
    from PIL import Image

    root = Path(__file__).resolve().parents[1]
    local_layer = root / "models/see-through/layerdiff"
    local_depth = root / "models/see-through/depth"
    if pretrained is None and local_layer.is_dir():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    for p in (root / "vendor/see-through/common", root / "vendor/see-through"):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))

    from modules.layerdiffuse.diffusers_kdiffusion_sdxl import KDiffusionStableDiffusionXLPipeline
    from modules.layerdiffuse.layerdiff3d import UNetFrameConditionModel
    from modules.layerdiffuse.vae import TransparentVAE
    from utils.cv import center_square_pad_resize, smart_resize
    from utils.inference_utils import apply_marigold
    from utils.torch_utils import seed_everything

    t_total = time.time()
    input_png = Path(input_png).resolve()
    split_root = Path(split_root).resolve()
    qwen_dir = split_root / input_png.stem
    hat_dir = split_root / "head_refine/hat_01"
    raw_head_dir = hat_dir / "raw_head"
    qwen_dir.mkdir(parents=True, exist_ok=True)
    raw_head_dir.mkdir(parents=True, exist_ok=True)

    pretrained_str = str(pretrained or (local_layer if local_layer.is_dir() else DEFAULT_HF_BASE_REPO))
    depth_str = str(depth_pretrained or (local_depth if local_depth.is_dir() else DEFAULT_HF_DEPTH_REPO))
    lora_resolved = resolve_lora_path(lora_path)

    head_tag_list = ["headwear", "face", "irides", "eyebrow", "eyewhite", "eyelash", "eyewear", "ears", "earwear", "nose", "mouth"]

    trans_vae = TransparentVAE.from_pretrained(pretrained_str, subfolder="trans_vae")
    unet = UNetFrameConditionModel.from_pretrained(pretrained_str, subfolder="unet")
    pipe = KDiffusionStableDiffusionXLPipeline.from_pretrained(pretrained_str, trans_vae=trans_vae, unet=unet, scheduler=None)
    # Keep UNet on CPU before leaf_level offload so peak CUDA VRAM stays ~4.4 GB even at 1280x1280 on 16GB Windows GPUs!
    unet_dev = "cpu" if group_offload else "cuda"
    pipe.unet.to(dtype=torch.bfloat16, device=unet_dev)
    pipe.vae.to(dtype=torch.bfloat16, device="cuda")
    pipe.trans_vae.to(dtype=torch.bfloat16, device="cuda")
    pipe.text_encoder.to(dtype=torch.bfloat16, device="cuda")
    pipe.text_encoder_2.to(dtype=torch.bfloat16, device="cuda")
    pipe.vae.enable_slicing()

    info = load_merge_lora(pipe.unet, lora_resolved, lora_scale=lora_scale, merge_leg_prompt=merge_leg_prompt, device=unet_dev, dtype=torch.bfloat16)

    with torch.inference_mode():
        # Pre-encode BOTH Group-0 prompts (11 frames) and Group-1 head prompts (11 frames), then free text encoders!
        pes0, ppes0, pes1, ppes1 = [], [], [], []
        for p_str in info["slot_prompts"]:
            pe, ppe = pipe.encode_cropped_prompt_77tokens(p_str)
            pes0.append(pe.cpu()); ppes0.append(ppe.cpu())
        for p_str in head_tag_list:
            pe, ppe = pipe.encode_cropped_prompt_77tokens(p_str)
            pes1.append(pe.cpu()); ppes1.append(ppe.cpu())
        pe_g0 = torch.cat(pes0, dim=0).to(torch.bfloat16)
        ppe_g0 = torch.cat(ppes0, dim=0).to(torch.bfloat16)
        pe_g1 = torch.cat(pes1, dim=0).to(torch.bfloat16)
        ppe_g1 = torch.cat(ppes1, dim=0).to(torch.bfloat16)

    del pipe.text_encoder, pipe.text_encoder_2
    pipe.text_encoder = torch.nn.Identity()
    pipe.text_encoder_2 = torch.nn.Identity()
    gc.collect()
    torch.cuda.empty_cache()
    if group_offload:
        pipe.enable_group_offload(
            onload_device=torch.device("cuda"),
            offload_device=torch.device("cpu"),
            offload_type="leaf_level",
            use_stream=False,
            exclude_modules=["text_encoder", "text_encoder_2", "vae", "trans_vae"],
        )
    pipe.set_progress_bar_config(disable=True)

    # ---- PASS 1: GROUP 0 (11-frame Neck+Body LoRA + Leg+Shoe prompt) ----
    t_g0 = time.time()
    input_img = np.array(Image.open(input_png).convert("RGBA"))
    ih_orig, iw_orig = input_img.shape[:2]
    fullpage, pad_size0, pad_pos0 = center_square_pad_resize(input_img, resolution, return_pad_info=True)
    scale0 = pad_size0[0] / resolution
    Image.fromarray(fullpage, "RGBA").save(qwen_dir / "src_img.png")

    seed_everything(seed)
    out_g0 = pipe(
        strength=1.0,
        num_inference_steps=steps,
        batch_size=1,
        generator=torch.Generator("cuda").manual_seed(seed),
        guidance_scale=1.0,
        prompt_embeds=pe_g0,
        pooled_prompt_embeds=ppe_g0,
        negative_prompt=None,
        fullpage=fullpage,
        group_index=0,
    )
    imgs_g0 = out_g0.images if hasattr(out_g0, "images") else out_g0
    saved_g0 = {}
    head_img = None
    g0_arrs = {}
    for i, nm in enumerate(info["slot_names"]):
        arr = clean_lora_alpha_haze(np.asarray(imgs_g0[i], dtype=np.uint8))
        arr = drop_bg_hallucination_slot(arr, fullpage, nm)
        g0_arrs[nm] = arr
        if nm == "head":
            head_img = arr
    # Guard: strip any detached floating cap/hat bleed in `topwear` strictly above eye level (never touches neck/collar)
    if head_img is not None and "topwear" in g0_arrs:
        hnz = cv2.findNonZero((head_img[..., -1] > 15).astype(np.uint8))
        if hnz is not None:
            _hx0, _hy0, _hw0, _hh0 = cv2.boundingRect(hnz)
            eye_cut_y = _hy0 + int(_hh0 * 0.55)
            tw = g0_arrs["topwear"].copy()
            num_l, lbls, stats, _ = cv2.connectedComponentsWithStats((tw[..., 3] > 16).astype(np.uint8), connectivity=8)
            for li in range(1, num_l):
                if stats[li, cv2.CC_STAT_TOP] + stats[li, cv2.CC_STAT_HEIGHT] < eye_cut_y:
                    tw[lbls == li] = 0
            g0_arrs["topwear"] = tw
    for nm, arr in g0_arrs.items():
        Image.fromarray(arr, "RGBA").save(qwen_dir / f"{nm}.png")
        saved_g0[nm] = int((arr[..., 3] > 16).sum())
    print(f"[MergedSplit] Group 0 ({len(info['slot_names'])} frames) done in {time.time()-t_g0:.1f}s", flush=True)

    # ---- PASS 2: GROUP 1 (100% frozen unmodified base weights, generous hat/head crop + native 1280 raw_head!) ----
    t_g1 = time.time()
    for mod in pipe.unet.modules():
        if isinstance(mod, LoRALinear):
            mod.scale = 0.0

    nz = cv2.findNonZero((head_img[..., -1] > 15).astype(np.uint8))
    hx0, hy0, hw0, hh0 = cv2.boundingRect(nz)
    hx = int(hx0 * scale0) - pad_pos0[0]
    hy = int(hy0 * scale0) - pad_pos0[1]
    hw = int(hw0 * scale0)
    hh = int(hh0 * scale0)
    px = int(hw * head_pad_x)
    py_t = int(hh * head_pad_top)
    py_b = int(hh * head_pad_bot)
    cx1 = max(0, hx - px)
    cx2 = min(iw_orig, hx + hw + px)
    cy1 = max(0, hy - py_t)
    cy2 = min(ih_orig, hy + hh + py_b)
    crop_rgba = input_img[cy1:cy2, cx1:cx2]
    ch_crop, cw_crop = crop_rgba.shape[:2]

    input_head, pad_size1, pad_pos1 = center_square_pad_resize(crop_rgba, resolution, return_pad_info=True)
    Image.fromarray(input_head, "RGBA").save(qwen_dir / "src_head.png")
    Image.fromarray(input_head, "RGBA").save(raw_head_dir / "src_head.png")

    seed_everything(seed)
    out_g1 = pipe(
        strength=1.0,
        num_inference_steps=steps,
        batch_size=1,
        generator=torch.Generator("cuda").manual_seed(seed),
        guidance_scale=1.0,
        prompt_embeds=pe_g1,
        pooled_prompt_embeds=ppe_g1,
        negative_prompt=None,
        fullpage=input_head,
        group_index=1,
    )
    imgs_g1 = out_g1.images if hasattr(out_g1, "images") else out_g1

    # Exact sub-pixel affine transform matching refine_head_hat.py & upgrade_seethrough_hires.py!
    body_scale = resolution / pad_size0[0]
    body_trans = [float(o * body_scale) for o in pad_pos0]
    head_scale = resolution / pad_size1[0]
    head_trans = [(pad_pos1[0] - cx1) * head_scale, (pad_pos1[1] - cy1) * head_scale]
    factor = body_scale / head_scale
    offset = [body_trans[i] - factor * head_trans[i] for i in range(2)]

    saved_g1 = {}
    for rst_im, tag in zip(imgs_g1, head_tag_list):
        part = rst_im.convert("RGBA") if hasattr(rst_im, "convert") else Image.fromarray(np.asarray(rst_im, dtype=np.uint8), "RGBA")
        part.save(raw_head_dir / f"{tag}.png")
        aligned = part.transform(
            (resolution, resolution),
            Image.Transform.AFFINE,
            (1.0 / factor, 0, -offset[0] / factor, 0, 1.0 / factor, -offset[1] / factor),
            resample=Image.Resampling.BICUBIC,
        )
        aligned.save(qwen_dir / f"{tag}.png")
        saved_g1[tag] = int((np.asarray(aligned)[..., 3] > 16).sum())

    # Write 100%-compatible head_refine receipt so upgrade_seethrough_hires.py directly uses raw_head/ for Ultra-4K!
    hat_rcpt = {
        "status": "completed",
        "backend": "local_merged_lora",
        "input": str(input_png),
        "input_size": [iw_orig, ih_orig],
        "resolution": resolution,
        "crop_xyxy": [cx1, cy1, cx2, cy2],
        "head_resolution": resolution,
        "full_resolution": resolution,
        "group_to_body": {
            "scale": factor,
            "translation": offset,
        },
        "pad_size0": list(pad_size0),
        "pad_pos0": list(pad_pos0),
        "pad_size1": list(pad_size1),
        "pad_pos1": list(pad_pos1),
        "raw_head_dir": str(raw_head_dir),
    }
    (hat_dir / "execution-receipt.json").write_text(json.dumps(hat_rcpt, ensure_ascii=False, indent=2), encoding="utf-8")
    # Save standard back-to-front reconstruction.png so auto_rig_pipeline QA diff heatmap works seamlessly!
    recon = Image.new("RGBA", (resolution, resolution), (0, 0, 0, 0))
    for nm in ("wings", "tail", "back hair", "legwear", "footwear", "bottomwear", "topwear", "neckwear", "handwear", "ears", "earwear", "face", "eyewhite", "irides", "eyelash", "eyebrow", "nose", "mouth", "eyewear", "front hair", "headwear", "objects"):
        lp = qwen_dir / f"{nm}.png"
        if lp.is_file():
            recon.alpha_composite(Image.open(lp).convert("RGBA"))
    recon.save(qwen_dir / "reconstruction.png")
    info_json_path = qwen_dir / "info.json"
    info_json_payload = {
        "resolution": int(resolution),
        "pad_size0": list(pad_size0),
        "pad_pos0": list(pad_pos0),
        "head_crop_xyxy": [cx1, cy1, cx2, cy2],
        "lora": {
            "source": str(lora_path),
            "scale": float(lora_scale),
            "merge_leg_prompt": bool(merge_leg_prompt),
            "frames_g0": len(info["slot_names"]),
        },
        "parts": {},
    }
    info_json_path.write_text(json.dumps(info_json_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[MergedSplit] Group 1 + raw_head ({resolution}px) done in {time.time()-t_g1:.1f}s", flush=True)

    # Free LayerDiff pipeline before running Marigold depth!
    del pipe, unet, trans_vae
    gc.collect()
    torch.cuda.empty_cache()

    if run_depth:
        t_d = time.time()
        apply_marigold(
            str(input_png), depth_str, save_dir=str(split_root), seed=seed,
            resolution=768, num_inference_steps=-1, group_offload=group_offload, disable_progressbar=True,
        )
        print(f"[MergedSplit] Marigold depth done in {time.time()-t_d:.1f}s", flush=True)

    receipt = {
        "status": "completed",
        "input": str(input_png),
        "input_sha256": hashlib.sha256(input_png.read_bytes()).hexdigest(),
        "output_dir": str(qwen_dir),
        "head_refine_dir": str(hat_dir),
        "lora": str(lora_path),
        "lora_scale": lora_scale,
        "merge_leg_prompt": merge_leg_prompt,
        "frames_g0": len(info["slot_names"]),
        "resolution": resolution,
        "steps": steps,
        "seed": seed,
        "elapsed_seconds": round(time.time() - t_total, 2),
        "layer_pixels_g0": saved_g0,
        "layer_pixels_g1": saved_g1,
    }
    (qwen_dir / "merge_lora_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    (split_root / "execution-receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    return receipt


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Run See-through V3 with Neck-Torso LoRA (+ optional leg+shoe prompt merge)")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    _default_local_lora = Path(__file__).resolve().parents[1] / "models/see-through/loras/seethrough_v4_neck_body_final.safetensors"
    ap.add_argument("--lora", type=str, default=str(_default_local_lora) if _default_local_lora.is_file() else DEFAULT_HF_LORA_REPO)
    ap.add_argument("--pretrained", type=str, default=None, help="Base LayerDiff 3D local path or HF repo id")
    ap.add_argument("--depth-model", type=str, default=None, help="Marigold depth local path or HF repo id")
    ap.add_argument("--resolution", type=int, default=1280)
    ap.add_argument("--steps", "--inference_steps", dest="steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lora-scale", type=float, default=1.0)
    ap.add_argument("--keep-separate-footwear", action="store_true", help="Use 12-frame mode (neck+body LoRA only, separate footwear)")
    ap.add_argument("--full", action="store_true", help="Run full Group 0 + Group 1 (raw_head) + Marigold depth")
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--no-offload", action="store_true")
    a = ap.parse_args()
    if a.full:
        res = run_full_seethrough_merged(
            a.input, a.output, a.lora,
            pretrained=a.pretrained, depth_pretrained=a.depth_model,
            resolution=a.resolution, steps=a.steps, seed=a.seed, lora_scale=a.lora_scale,
            merge_leg_prompt=not a.keep_separate_footwear, run_depth=not a.no_depth, group_offload=not a.no_offload,
        )
    else:
        res = run_merged_group0_inference(
            a.input, a.output, resolve_lora_path(a.lora),
            pretrained=a.pretrained,
            resolution=a.resolution, steps=a.steps, seed=a.seed, lora_scale=a.lora_scale,
            merge_leg_prompt=not a.keep_separate_footwear, group_offload=not a.no_offload,
        )
    print(json.dumps(res, ensure_ascii=False, indent=2))
