"""Gradio entry point for the project's pinned single-reference Qwen workflow."""
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import spaces

import hashlib
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import gradio as gr
import numpy as np
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps

COMFY_REVISION = "8f04fd6ecf4a548937971e840af2a985529fab76"
MODEL_ID = "Comfy-Org/Qwen-Image-2.1"
MODEL_REVISION = "aacf31a6d48e707f352ecba714cee0680da3479b"
WEIGHTS = {
    "diffusion_models/qwen_image_2.1_int8_convrot.safetensors": "cb74113cb03faecd79611b01fd7fd642f0aa60d6f0b95086abee214d75eaa57d",
    "text_encoders/qwen3vl_8b_w4a8.safetensors": "7754425e55e7bea2bfde4dde59a4cc236cb44e5ee9c215ea66ef8d47012824eb",
    "vae/qwen_image_2.1_vae_bf16.safetensors": "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9",
}


def prepare_runtime():
    # Fetch only upstream public code and the three revision-pinned checkpoints.
    checkout = Path(tempfile.mkdtemp(prefix="comfy-qwen21-"))
    for args in (["init", "-q"], ["fetch", "-q", "--depth=1", "https://github.com/Comfy-Org/ComfyUI.git", COMFY_REVISION],
                 ["checkout", "-q", "--detach", "FETCH_HEAD"]):
        subprocess.run(["git", *args], cwd=checkout, check=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    if head != COMFY_REVISION:
        raise RuntimeError("ComfyUI revision mismatch")
    weights = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=list(WEIGHTS), max_workers=1))
    for name, expected in WEIGHTS.items():
        with (weights / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise RuntimeError(f"Weight hash mismatch for {name}")
    sys.path.insert(0, str(checkout))
    print("ComfyUI and all three Qwen weight hashes verified", flush=True)
    return weights


def model_info() -> dict:
    """Return the pinned inference implementation, weights and production defaults."""
    return {"service": "live2d-qwen-zerogpu-v1", "model": MODEL_ID, "revision": MODEL_REVISION,
            "comfy_revision": COMFY_REVISION, "weights": WEIGHTS, "steps": 28, "seed": 42,
            "cfg": 1, "sampler": "euler", "scheduler": "simple", "reference_resolution": 0}


def duration(reference, prompt, steps, seed, guide=None):
    pixels = reference.width * reference.height if reference is not None else 0
    return min(300, 75 + math.ceil(int(steps) * pixels / 1_000_000 * 2.5) + (25 if guide is not None else 0))


@spaces.GPU(duration=duration)
def generate(reference: Image.Image, prompt: str, steps: int = 28, seed: int = 42,
             guide: Image.Image | None = None) -> tuple[Image.Image, dict]:
    """Generate one PNG from the reference and prompt using Qwen Image 2.1 INT8. Return the image and its inference receipt."""
    if reference is None or not prompt or not prompt.strip():
        raise gr.Error("请上传参考图并填写提示词。")
    if not 1 <= int(steps) <= 50 or not 0 <= int(seed) <= 2**31-1:
        raise gr.Error("步数应为 1～50，种子应为 0～2147483647。")
    sources = [ImageOps.exif_transpose(image) for image in (reference, guide) if image is not None]
    if any(im.width * im.height > 2_097_152 for im in sources):
        raise gr.Error("请将每张参考图缩到 2097152 像素以内；项目阶段脚本会准备参考画布。")
    # Comfy enumerates a physical CUDA device on import. Do this inside the
    # ZeroGPU allocation, in the same process as the actual sampler.
    import torch
    import folder_paths
    from comfy.cli_args import args
    args.disable_dynamic_vram = True
    import nodes
    from comfy_extras.nodes_qwen import QwenImage21Cache, TextEncodeQwenImage21

    start = time.monotonic()
    for folder in ("diffusion_models", "text_encoders", "vae"):
        folder_paths.add_model_folder_path(folder, str(WEIGHT_ROOT / folder), is_default=True)
    with torch.inference_mode():
        model, = nodes.UNETLoader().load_unet("qwen_image_2.1_int8_convrot.safetensors", "default")
        model = QwenImage21Cache.execute(model, device="auto", dtype="int8")[0]
        clip, = nodes.CLIPLoader().load_clip("qwen3vl_8b_w4a8.safetensors", type="qwen_image")
        vae, = nodes.VAELoader().load_vae("qwen_image_2.1_vae_bf16.safetensors")
        images = {}
        for index, image in enumerate(sources, 1):
            rgba = np.array(image.convert("RGBA"), dtype=np.float32) / 255.0
            images[f"image_{index}"] = torch.from_numpy(rgba).unsqueeze(0)
        encoded = TextEncodeQwenImage21.execute(clip, prompt, "", vae=vae, resolution=0, images=images)
        latent, = nodes.common_ksampler(model, int(seed), int(steps), 1.0, "euler", "simple",
                                        encoded[0], encoded[1], encoded[2], denoise=1.0)
        decoded, = nodes.VAEDecode().decode(vae, latent)
        pixels = (decoded[0].float().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        result = Image.fromarray(pixels)
        device = torch.cuda.get_device_name()
    receipt = {**model_info(), "steps": int(steps), "seed": int(seed), "device": device,
               "width": result.width, "height": result.height, "gpu_work_seconds": round(time.monotonic()-start, 2)}
    print(f"Generated {result.size} on {device} in {receipt['gpu_work_seconds']}s", flush=True)
    return result, receipt


WEIGHT_ROOT = prepare_runtime()
with gr.Blocks(title="Live2D · Qwen Image 2.1") as demo:
    gr.Markdown("# Qwen Image 2.1 · 角色立绘")
    with gr.Row():
        with gr.Column():
            ref = gr.Image(label="参考图", type="pil", image_mode="RGBA", format="png", sources=["upload"])
            prompt_box = gr.Textbox(label="生图提示词", lines=4,
                                    placeholder="描述角色的朝向、姿势、表情和希望保留的细节")
            with gr.Accordion("采样设置与姿势参考", open=False):
                step_box = gr.Slider(1, 50, value=28, step=1, label="步数")
                seed_box = gr.Number(value=42, minimum=0, maximum=2**31-1, precision=0, label="种子")
                guide_box = gr.Image(label="第二参考图（可选）", type="pil", image_mode="RGBA", format="png", sources=["upload"])
            submit = gr.Button("生成 PNG", variant="primary")
        with gr.Column():
            output = gr.Image(label="生成结果", format="png")
            with gr.Accordion("本次推理参数", open=False):
                report = gr.JSON()
    submit.click(generate, [ref, prompt_box, step_box, seed_box, guide_box], [output, report], api_name="generate", concurrency_limit=1)
    gr.api(model_info, api_name="model_info")

if __name__ == "__main__":
    demo.queue().launch(mcp_server=True)
