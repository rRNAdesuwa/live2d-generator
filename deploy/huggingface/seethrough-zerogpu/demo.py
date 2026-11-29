"""Run the pinned native SeeThrough CLI inside an allocated ZeroGPU worker."""
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import spaces

import contextlib
import hashlib
import json
import math
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import gradio as gr
from gradio.processing_utils import save_file_to_cache
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

COMMIT = "df019de5129d6c4b406587a14c3501669441a783"
LAYER = "layerdifforg/seethroughv0.0.2_layerdiff3d"
DEPTH = "layerdifforg/seethroughv0.0.1_marigold"
LAMA = "dreMaz/AnimeMangaInpainting"
REVISIONS = {LAYER: "4477e6ce529bc6a141732e1a55a4932176db3b89",
             DEPTH: "4f4ffc46050b6feb764b628859968a26e76e6b6a",
             LAMA: "ff1a30bac3d13d942ebac7532ccecfba784207a3"}
OUTPUT_CACHE = os.environ.setdefault("GRADIO_TEMP_DIR", str(Path(tempfile.gettempdir()) / "gradio"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_runtime():
    checkout = Path(tempfile.mkdtemp(prefix="seethrough-"))
    for args in (["init", "-q"], ["fetch", "-q", "--depth=1", "https://github.com/shitagaki-lab/see-through.git", COMMIT],
                 ["checkout", "-q", "--detach", "FETCH_HEAD"]):
        subprocess.run(["git", *args], cwd=checkout, check=True)
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip() != COMMIT:
        raise RuntimeError("SeeThrough source revision mismatch")
    if not (checkout / "assets").exists():
        (checkout / "assets").symlink_to(checkout / "common" / "assets", target_is_directory=True)
    sys.path[:0] = [str(checkout / "common"), str(checkout)]
    # The previous Docker builder ran out of RAM during parallel weight transfer.
    # Download separate pinned snapshots serially, before requesting any GPU.
    layer = snapshot_download(LAYER, revision=REVISIONS[LAYER], max_workers=1)
    depth = snapshot_download(DEPTH, revision=REVISIONS[DEPTH], max_workers=1)
    lama_name = "lama_large_512px.ckpt"
    lama = Path(hf_hub_download(LAMA, lama_name, revision=REVISIONS[LAMA]))
    if digest(lama) != "11d30fbb3000fb2eceae318b75d9ced9229d99ae990a7f8b3ac35c8d31f2c935":
        raise RuntimeError("LaMa hash mismatch")
    torch_cache = Path(tempfile.mkdtemp(prefix="seethrough-torch-"))
    os.environ["TORCH_HOME"] = str(torch_cache)
    checkpoints = torch_cache / "hub/checkpoints"
    checkpoints.mkdir(parents=True)
    (checkpoints / lama_name).symlink_to(lama)
    print("SeeThrough source and weight snapshots are ready", flush=True)
    return checkout, layer, depth


def model_info() -> dict:
    """Return the native source revision, weight revisions and production defaults."""
    return {"service": "live2d-seethrough-zerogpu-v1", "source_commit": COMMIT,
            "weight_revisions": REVISIONS, "resolution": 1280, "steps": 30, "seed": 42,
            "endpoints": ["split", "refine_head", "model_info"]}


def duration(image, resolution, steps, seed):
    return min(300, 75 + math.ceil((int(resolution) / 768)**2 * int(steps) * 2.3))


def refine_duration(image, crop_xyxy, headwear_prompt, resolution, steps, seed):
    return min(300, 65 + math.ceil((int(resolution) / 768)**2 * int(steps) * 1.8))


def _parse_crop_xyxy(crop_xyxy: str, width: int, height: int) -> list[int]:
    text = (crop_xyxy or "").strip()
    if text.startswith("["):
        coords = json.loads(text)
    else:
        coords = [int(float(part.strip())) for part in text.split(",") if part.strip()]
    if len(coords) != 4:
        raise gr.Error("crop_xyxy 必须是 4 个整数坐标 x0,y0,x1,y1（例如 160,10,806,434）。")
    x0, y0, x1, y1 = [int(v) for v in coords]
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise gr.Error(f"crop_xyxy={[x0, y0, x1, y1]} 超出原图范围 {width}x{height}。")
    return [x0, y0, x1, y1]


@spaces.GPU(duration=refine_duration)
def refine_head(image: str, crop_xyxy: str, headwear_prompt: str = "", resolution: int = 1280,
                steps: int = 30, seed: int = 42) -> tuple:
    """Run native SeeThrough Group 1 (head) on an explicit crop box with optional headwear text conditioning."""
    import ast
    import gc
    import numpy as np
    import torch

    resolution, steps, seed = int(resolution), int(steps), int(seed)
    if not image or resolution not in (512, 768, 1024, 1280) or not 1 <= steps <= 50 or not 0 <= seed <= 2**31 - 1:
        raise gr.Error("请上传 PNG 并选择有效的分辨率、步数和种子。")
    with Image.open(image) as source:
        if source.format != "PNG" or source.width * source.height > 16_777_216:
            raise gr.Error("请上传不超过 1600 万像素的 PNG。")
        source.verify()
    orig_img = Image.open(image).convert("RGBA")
    box = _parse_crop_xyxy(crop_xyxy, orig_img.width, orig_img.height)
    prompt_text = (headwear_prompt or "").strip()
    if prompt_text:
        if not prompt_text.lower().startswith("headwear,"):
            prompt_text = "headwear, " + prompt_text
        if len(prompt_text) > 240:
            raise gr.Error("headwear_prompt 长度不得超过 240 字符。")
    sha = digest(image)
    job_id = hashlib.sha256(
        f"refine_head:{sha}:{box}:{prompt_text}:{resolution}:{steps}:{seed}:{COMMIT}".encode()
    ).hexdigest()

    head_tags = ["headwear", "face", "irides", "eyebrow", "eyewhite", "eyelash",
                 "eyewear", "ears", "earwear", "nose", "mouth"]
    with tempfile.TemporaryDirectory(prefix="refine-head-") as tmp:
        folder = Path(tmp)
        reference = folder / "qwen.png"
        shutil.copyfile(image, reference)
        out = folder / "raw"
        qwen_dir = out / "qwen"
        raw_head_dir = out / "raw_head"
        qwen_dir.mkdir(parents=True)
        raw_head_dir.mkdir(parents=True)
        start = time.monotonic()

        with contextlib.chdir(CHECKOUT):
            from utils import inference_utils as native
            from utils.cv import center_square_pad_resize
            from utils.torch_utils import seed_everything

            native_source = CHECKOUT / "common/utils/inference_utils.py"
            tree = ast.parse(native_source.read_text(encoding="utf-8"))
            fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "apply_layerdiff")
            stop = next(i for i, n in enumerate(fn.body)
                        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "saved" for t in n.targets))
            fn.name = "load_single_pipeline"
            fn.body = fn.body[:stop] + [ast.Return(value=ast.Name(id="pipeline", ctx=ast.Load()))]
            module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
            exec(compile(module, "<native loader>", "exec"), native.__dict__)

            full_cond, body_canvas, body_pad = center_square_pad_resize(
                np.asarray(orig_img), resolution, return_pad_info=True
            )
            Image.fromarray(full_cond).save(qwen_dir / "src_img.png")
            body_scale = resolution / body_canvas[0]
            body_trans = [float(offset * body_scale) for offset in body_pad]

            x0, y0, x1, y1 = box
            head_cond, head_canvas, head_pad = center_square_pad_resize(
                np.asarray(orig_img.crop((x0, y0, x1, y1))), resolution, return_pad_info=True
            )
            Image.fromarray(head_cond).save(raw_head_dir / "conditioning_only.png")
            head_scale = resolution / head_canvas[0]
            head_trans = [(head_pad[0] - x0) * head_scale, (head_pad[1] - y0) * head_scale]

            pipe = native.load_single_pipeline(
                str(reference), LAYER_DIR, group_offload=True, cache_tag_embeds=not bool(prompt_text)
            )
            if prompt_text:
                pipe.cache_tag_embeds(unload_textencoders=False)
                embedded, pooled = pipe.encode_cropped_prompt_77tokens([prompt_text])
                pipe._cached_prompt_embeds[prompt_text] = [embedded.cpu(), pooled.cpu()]
                pipe.text_encoder.cpu()
                pipe.text_encoder_2.cpu()
                pipe.text_encoder = pipe.text_encoder_2 = torch.nn.Identity()
                del embedded, pooled
                gc.collect()
                torch.cuda.empty_cache()

            prompts = [prompt_text if (prompt_text and t == "headwear") else t for t in head_tags]
            seed_everything(seed)
            rng = torch.Generator(device=pipe.unet.device).manual_seed(seed)
            arrays = pipe(
                strength=1.0, num_inference_steps=steps, batch_size=1, generator=rng,
                guidance_scale=1.0, prompt=prompts, negative_prompt="",
                fullpage=head_cond, group_index=1
            ).images

            factor = body_scale / head_scale
            offset = [body_trans[i] - factor * head_trans[i] for i in range(2)]
            thumbnails = []
            parts_meta = []
            for tag, arr in zip(head_tags, arrays):
                part = Image.fromarray(arr).convert("RGBA")
                raw_path = raw_head_dir / f"{tag}.png"
                part.save(raw_path)
                aligned = part.transform(
                    (resolution, resolution), Image.Transform.AFFINE,
                    (1 / factor, 0, -offset[0] / factor, 0, 1 / factor, -offset[1] / factor),
                    resample=Image.Resampling.BICUBIC,
                )
                dest_path = qwen_dir / f"{tag}.png"
                aligned.save(dest_path)
                parts_meta.append({
                    "tag": tag,
                    "native_sha256": digest(raw_path),
                    "aligned_sha256": digest(dest_path),
                    "visible_px": int((np.asarray(aligned)[:, :, 3] > 16).sum()),
                })
                if tag in ("headwear", "face", "eyelash", "irides") and aligned.getchannel("A").getextrema()[1]:
                    preview = aligned.copy()
                    preview.thumbnail((192, 192))
                    thumbnails.append((preview, tag))

            native.layerdiff_pipeline = None
            pipe = None
            del arrays
            gc.collect()
            torch.cuda.empty_cache()

            # Compute companion native Marigold depth for the refined head parts (enables front/back hat-lining split)
            native.apply_marigold(
                str(reference), DEPTH_DIR, save_dir=str(out), seed=seed,
                resolution=768, num_inference_steps=30, group_offload=True
            )
            native.marigold_pipeline = None
            gc.collect()
            torch.cuda.empty_cache()

        depth_files = sorted(qwen_dir.glob("*_depth.png"))
        receipt = {
            "schema": "seethrough-head-refine/1",
            "status": "completed",
            "returncode": 0,
            "job_id": job_id,
            "input_sha256": sha,
            "crop_xyxy": box,
            "headwear_prompt": prompt_text or "headwear",
            "resolution": resolution,
            "steps": steps,
            "seed": seed,
            "source_to_group": {"scale": head_scale, "translation": head_trans},
            "group_to_body": {"scale": factor, "translation": offset},
            "parts": parts_meta,
            "layer_depth_pairs": len(depth_files),
            "source_commit": COMMIT,
            "weight_revisions": REVISIONS,
            "device": torch.cuda.get_device_name(),
            "elapsed_seconds": round(time.monotonic() - start, 2),
        }
        (out / "execution-receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        archive = folder / "refine_head.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as zip_out:
            for path in sorted(out.rglob("*")):
                if path.is_file():
                    zip_out.write(path, path.relative_to(out).as_posix())
        receipt["archive_sha256"] = digest(archive)
        cached = save_file_to_cache(str(archive), cache_dir=OUTPUT_CACHE)
        print(f"SeeThrough refine_head completed {job_id} crop={box} pairs={len(depth_files)}", flush=True)
        return cached, thumbnails, receipt


@spaces.GPU(duration=duration)
def split(image: str, resolution: int = 1280, steps: int = 30, seed: int = 42) -> tuple:
    """Split an original PNG into raw RGBA layers and depth maps. Return a ZIP, thumbnails and a provenance receipt."""
    import torch
    resolution, steps, seed = int(resolution), int(steps), int(seed)
    if not image or resolution not in (512, 768, 1024, 1280) or not 1 <= steps <= 50 or not 0 <= seed <= 2**31-1:
        raise gr.Error("请上传 PNG 并选择有效的分辨率、步数和种子。")
    with Image.open(image) as source:
        if source.format != "PNG" or source.width * source.height > 16_777_216:
            raise gr.Error("请上传不超过 1600 万像素的 PNG。")
        source.verify()
    sha = digest(image)
    job_id = hashlib.sha256(f"{sha}:{resolution}:{steps}:{seed}:{COMMIT}".encode()).hexdigest()
    with tempfile.TemporaryDirectory(prefix="split-request-") as tmp:
        folder = Path(tmp)
        reference = folder / "qwen.png"
        shutil.copyfile(image, reference)
        raw = folder / "raw"
        raw.mkdir()
        script = CHECKOUT / "inference/scripts/inference_psd.py"
        args = [str(script), "--srcp", str(reference), "--save_dir", str(raw),
                "--repo_id_layerdiff", LAYER_DIR, "--repo_id_depth", DEPTH_DIR,
                "--tblr_split", "--group_offload", "--resolution", str(resolution),
                "--inference_steps", str(steps), "--seed", str(seed)]
        log_file = folder / "inference.log"
        start = time.monotonic()
        original_args = sys.argv
        try:
            sys.argv = args
            with (contextlib.chdir(CHECKOUT), log_file.open("w", encoding="utf-8") as log,
                  contextlib.redirect_stdout(log), contextlib.redirect_stderr(log)):
                runpy.run_path(str(script), run_name="__main__")
        finally:
            sys.argv = original_args
        layers = raw / "qwen"
        depth_files = sorted(layers.glob("*_depth.png"))
        if not (layers / "info.json").is_file() or not depth_files:
            raise RuntimeError("Native inference returned incomplete layers")
        thumbnails = []
        for depth_file in depth_files:
            name = depth_file.name.removesuffix("_depth.png")
            with Image.open(layers / (name + ".png")) as part, Image.open(depth_file) as depth_image:
                if part.mode != "RGBA" or depth_image.mode != "L" or part.size != depth_image.size:
                    raise RuntimeError("Invalid raw layer/depth pair: " + name)
                if len(thumbnails) < 8 and part.getchannel("A").getextrema()[1]:
                    preview = part.copy()
                    preview.thumbnail((192, 192))
                    thumbnails.append((preview, name))
        receipt = {"status": "completed", "returncode": 0, "job_id": job_id, "input_sha256": sha,
                   "argv": [sys.executable, *args], "source_commit": COMMIT, "weight_revisions": REVISIONS,
                   "device": torch.cuda.get_device_name(), "layer_depth_pairs": len(depth_files),
                   "elapsed_seconds": round(time.monotonic()-start, 2)}
        (raw / "execution-receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        archive = folder / "native.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as zip_out:
            zip_out.write(log_file, "inference.log")
            for path in sorted(raw.rglob("*")):
                if path.is_file():
                    zip_out.write(path, path.relative_to(raw).as_posix())
        receipt["archive_sha256"] = digest(archive)
        cached = save_file_to_cache(str(archive), cache_dir=OUTPUT_CACHE)
        print(f"SeeThrough completed {job_id} with {len(depth_files)} pairs on {receipt['device']}", flush=True)
        return cached, thumbnails, receipt


CHECKOUT, LAYER_DIR, DEPTH_DIR = prepare_runtime()
with gr.Blocks(title="Live2D · SeeThrough", delete_cache=(3600, 3600)) as demo:
    gr.Markdown("# SeeThrough · 角色拆层与头饰/帽子补拆")
    with gr.Tab("常规全身拆层"):
        with gr.Row():
            with gr.Column():
                source_file = gr.File(label="正面立绘 PNG", type="filepath", file_types=[".png"])
                with gr.Accordion("拆层参数", open=False):
                    resolution_box = gr.Dropdown([512, 768, 1024, 1280], value=1280, label="分辨率")
                    steps_box = gr.Slider(1, 50, value=30, step=1, label="步数")
                    seed_box = gr.Number(value=42, minimum=0, maximum=2**31-1, precision=0, label="种子")
                submit = gr.Button("拆分图层", variant="primary")
            with gr.Column():
                archive_box = gr.File(label="原生图层与深度图 ZIP")
                gallery = gr.Gallery(label="原生图层预览", columns=4, format="png")
                with gr.Accordion("执行回执", open=False):
                    report = gr.JSON()
        submit.click(split, [source_file, resolution_box, steps_box, seed_box], [archive_box, gallery, report], api_name="split", concurrency_limit=1)
    with gr.Tab("帽子 / 大头饰头框补拆 (Group 1)"):
        with gr.Row():
            with gr.Column():
                rh_source = gr.File(label="同一张正面立绘 PNG", type="filepath", file_types=[".png"])
                rh_crop = gr.Textbox(label="自定义头框 crop_xyxy (x0,y0,x1,y1)", placeholder="160,10,806,434")
                rh_prompt = gr.Textbox(label="头饰英文描述 headwear_prompt（可选，以 headwear, 开头）",
                                       placeholder="headwear, wide-brim straw hat with blue ribbon, entire hat isolated")
                with gr.Accordion("补拆参数", open=False):
                    rh_res = gr.Dropdown([512, 768, 1024, 1280], value=1280, label="分辨率")
                    rh_steps = gr.Slider(1, 50, value=30, step=1, label="步数")
                    rh_seed = gr.Number(value=42, minimum=0, maximum=2**31-1, precision=0, label="种子")
                rh_submit = gr.Button("头框补拆帽子/头饰", variant="primary")
            with gr.Column():
                rh_archive = gr.File(label="对齐原画布的头组与深度图 ZIP")
                rh_gallery = gr.Gallery(label="补拆图层预览", columns=4, format="png")
                with gr.Accordion("补拆回执", open=False):
                    rh_report = gr.JSON()
        rh_submit.click(refine_head, [rh_source, rh_crop, rh_prompt, rh_res, rh_steps, rh_seed],
                        [rh_archive, rh_gallery, rh_report], api_name="refine_head", concurrency_limit=1)
    gr.api(model_info, api_name="model_info")

if __name__ == "__main__":
    demo.queue().launch(mcp_server=True)
