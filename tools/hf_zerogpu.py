"""Call the two private Live2D Gradio Spaces from a CPU-only machine."""
import argparse
import hashlib
import json
import mimetypes
import os
import re
import sys
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path
from urllib.parse import quote

import requests
from filelock import FileLock, Timeout
from huggingface_hub import get_token
from PIL import Image


SPACES = {
    "qwen": "https://rrnadesu-live2d-qwen-zerogpu.hf.space",
    "seethrough": "https://rrnadesu-live2d-seethrough-zerogpu.hf.space",
}
SPACE_ENV = {
    "qwen": ("LIVE2D_HF_QWEN_SPACE", "LIVE2D_QWEN_SPACE"),
    "seethrough": ("LIVE2D_HF_SEETHROUGH_SPACE", "LIVE2D_SEETHROUGH_SPACE"),
}
TIMEOUT = (45, 180)


def space_url(stage):
    for key in SPACE_ENV[stage]:
        value = os.environ.get(key, "").strip().rstrip("/")
        if value:
            return value
    return SPACES[stage]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        json.dump(value, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
    os.replace(tmp.name, path)


def checked(response):
    if response.status_code != 200:
        raise RuntimeError(f"HF HTTP {response.status_code} ({response.request.method} {response.request.path_url.split('?')[0]}): {response.text[:500]}")
    return response


def upload(session, base, path):
    with path.open("rb") as stream:
        files = {"files": (path.name, stream, mimetypes.guess_type(path.name)[0] or "application/octet-stream")}
        remote = checked(session.post(base + "/upload", files=files, timeout=TIMEOUT)).json()[0]
    return {"path": remote, "orig_name": path.name, "meta": {"_type": "gradio.FileData"}}


def submit(session, base, endpoint, data):
    reply = checked(session.post(f"{base}/call/{endpoint}", json={"data": data}, timeout=TIMEOUT))
    return reply.json()["event_id"]


class InferenceError(RuntimeError):
    pass


def wait_result(session, base, endpoint, event_id):
    url = f"{base}/call/{endpoint}/{quote(event_id, safe='')}"
    with session.get(url, timeout=TIMEOUT, stream=True) as response:
        checked(response)
        event = ""
        for line in response.iter_lines(chunk_size=1, decode_unicode=True):
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:") and event in ("complete", "error"):
                data = json.loads(line[5:])
                if event == "error":
                    raise InferenceError(f"HF inference failed (event {event_id}): {data}. See the Space runtime logs.")
                return data
    raise RuntimeError(f"HF closed the stream for event {event_id} before returning a result")


def info(session, stage):
    base = space_url(stage) + "/gradio_api"
    return wait_result(session, base, "model_info", submit(session, base, "model_info", []))[0]


def check_image(path, *, png=False):
    with Image.open(path) as image:
        maximum = 16_777_216 if png else 4_500_000
        if png and image.format != "PNG":
            raise ValueError(f"SeeThrough requires a PNG: {path}")
        if image.width * image.height > maximum:
            raise ValueError(f"Image exceeds {maximum} pixels: {path}")
        image.verify()


def download_file(session, url, path):
    # Fetch the usual ZIP or PNG in one request when the connection is healthy.
    try:
        with session.get(url, stream=True, timeout=(25, 15)) as response:
            checked(response)
            with path.open("wb") as stream:
                for chunk in response.iter_content(64 * 1024):
                    stream.write(chunk)
        return
    except (requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError):
        pass
    # Some proxies stall on a whole file. The same cached Gradio result supports byte ranges.
    chunk_size = 192 * 1024
    headers = {"Range": f"bytes=0-{chunk_size - 1}"}
    with session.get(url, headers=headers, stream=True, timeout=TIMEOUT) as first:
        if first.status_code == 200:
            with path.open("wb") as stream:
                for chunk in first.iter_content(64 * 1024):
                    stream.write(chunk)
            return
        if first.status_code != 206:
            checked(first)
        match = re.fullmatch(r"bytes 0-(\d+)/(\d+)", first.headers.get("Content-Range", ""))
        if not match:
            raise ValueError("Missing Gradio file range")
        end, total = map(int, match.groups())
        initial = first.content
        if end != min(chunk_size, total) - 1 or len(initial) != end + 1:
            raise ValueError("Incomplete first Gradio file range")

    def read_range(start):
        last = min(start + chunk_size, total) - 1
        headers = {**session.headers, "Range": f"bytes={start}-{last}"}
        for attempt in range(3):
            try:
                with requests.get(url, headers=headers, timeout=(25, 35)) as response:
                    if response.status_code in (502, 503, 504):
                        response.raise_for_status()
                    if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{last}/{total}":
                        raise ValueError("Unexpected Gradio file range")
                    if len(response.content) != last - start + 1:
                        raise ValueError("Incomplete Gradio file range")
                    return response.content
            except requests.RequestException:
                if attempt == 2:
                    raise

    with path.open("wb") as stream, ThreadPoolExecutor(max_workers=4) as pool:
        stream.write(initial)
        for batch in batched(range(end + 1, total, chunk_size), 4):
            for chunk in pool.map(read_range, batch):
                stream.write(chunk)


def validate_result(path, endpoint, receipt, request):
    if endpoint == "generate":
        with Image.open(path) as image:
            if image.format != "PNG" or image.size != (receipt["width"], receipt["height"]):
                raise ValueError("Downloaded PNG does not match the inference receipt")
            image.verify()
        if (request["steps"], request["seed"]) != (receipt["steps"], receipt["seed"]):
            raise ValueError("Qwen parameters differ from the request")
        return
    if receipt["input_sha256"] != request["input_sha256"] or receipt["archive_sha256"] != digest(path):
        raise ValueError("SeeThrough input or ZIP SHA-256 mismatch")
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        if endpoint == "refine_head":
            if (archive.testzip() or "qwen/headwear.png" not in names or "execution-receipt.json" not in names):
                raise ValueError("Incomplete refine_head ZIP or failed CRC")
            if json.loads(archive.read("execution-receipt.json"))["job_id"] != receipt["job_id"]:
                raise ValueError("ZIP execution receipt belongs to a different job")
            return
        depths = [name for name in names if name.startswith("qwen/") and name.endswith("_depth.png") and name.count("/") == 1]
        if (not depths or len(depths) != receipt["layer_depth_pairs"] or archive.testzip()
                or any(name.removesuffix("_depth.png") + ".png" not in names for name in depths)
                or not {"qwen/info.json", "execution-receipt.json", "inference.log"} <= names):
            raise ValueError("Incomplete native ZIP or failed CRC")
        if json.loads(archive.read("execution-receipt.json"))["job_id"] != receipt["job_id"]:
            raise ValueError("ZIP execution receipt belongs to a different job")


def run(session, options):
    endpoint = options.command
    generating = endpoint == "generate"
    refining = endpoint == "refine_head"
    # Hard safety guard: strictly refuse ZeroGPU (zero-a10g) on our private Spaces.
    if os.environ.get("LIVE2D_ALLOW_ZEROGPU", "").strip() != "1":
        from hf_l40s_manager import QWEN_SPACE_ID, SEETHROUGH_SPACE_ID, assert_not_zerogpu
        assert_not_zerogpu(QWEN_SPACE_ID if generating else SEETHROUGH_SPACE_ID)
    base = space_url("qwen" if generating else "seethrough") + "/gradio_api"
    source = options.reference if generating else options.input
    check_image(source, png=not generating)
    request = {"endpoint": base + "/call/" + endpoint, "input_sha256": digest(source),
               "steps": options.steps, "seed": options.seed}
    if generating:
        prompt = options.prompt if options.prompt is not None else options.prompt_file.read_text(encoding="utf-8-sig")
        if not prompt.strip():
            raise ValueError("A nonempty prompt is required")
        if options.guide:
            check_image(options.guide)
        request.update(prompt=prompt, guide_sha256=digest(options.guide) if options.guide else None)
    elif refining:
        request.update(crop_xyxy=options.crop, headwear_prompt=options.headwear_prompt or "", resolution=options.resolution)
    else:
        request["resolution"] = options.resolution
    output = options.output.resolve()
    suffix = ".png" if generating else ".zip"
    if output.suffix.lower() != suffix or output in (source.resolve(), options.guide.resolve() if generating and options.guide else None):
        raise ValueError(f"Choose a separate output path ending in {suffix}")
    output.parent.mkdir(parents=True, exist_ok=True)
    state_path = output.with_name(output.name + ".request.json")
    receipt_path = output.with_name(output.name + ".receipt.json")
    with FileLock(str(state_path) + ".lock", timeout=0):
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
        if state and state["request"] != request:
            raise ValueError("Output name already belongs to another request. Choose a new --output.")
        if output.exists():
            if receipt_path.exists() and state and json.loads(receipt_path.read_text(encoding="utf-8"))["output_sha256"] == digest(output):
                print(output)
                return
            if not state.get("result") or receipt_path.exists():
                raise ValueError("Output already exists without a matching receipt. Choose a new --output.")
        if state.get("error") and not options.retry:
            raise ValueError(f"Previous inference failed. Use --retry for a new GPU request. {state['error']}")
        if not state or state.get("error"):
            source_file = upload(session, base, source)
            if generating:
                data = [source_file, prompt, options.steps, options.seed, upload(session, base, options.guide) if options.guide else None]
            elif refining:
                data = [source_file, options.crop, options.headwear_prompt or "", options.resolution, options.steps, options.seed]
            else:
                data = [source_file, options.resolution, options.steps, options.seed]
                try:
                    ginfo = checked(session.get(base + "/info", timeout=TIMEOUT)).json()
                    ep_params = ((ginfo.get("named_endpoints") or {}).get(f"/{endpoint}") or {}).get("parameters") or []
                    mode_override = os.environ.get("LIVE2D_HF_SPLIT_MODE", "Original See-through V3 (13-frame Vanilla)").strip()
                    for p in ep_params[len(data):]:
                        if p.get("parameter_name") == "mode" and mode_override:
                            data.append(mode_override)
                        else:
                            data.append(p.get("parameter_default"))
                except Exception:
                    pass
            state = {"request": request, "event_id": submit(session, base, endpoint, data)}
            save_json(state_path, state)
        print("HF event", state["event_id"], flush=True)
        if "result" not in state:
            try:
                result = wait_result(session, base, endpoint, state["event_id"])
            except InferenceError as exc:
                state["error"] = str(exc)
                save_json(state_path, state)
                raise
            state["result"] = {"file": result[0]["path"], "receipt": result[-1]}
            save_json(state_path, state)
        file_data = state["result"]
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            downloaded = Path(tmp) / output.name
            remote = base + "/file=" + quote(file_data["file"], safe="/")
            download_file(session, remote, downloaded)
            validate_result(downloaded, endpoint, file_data["receipt"], request)
            receipt = {**file_data["receipt"], "event_id": state["event_id"], "request": request, "output_sha256": digest(downloaded)}
            if output.exists() and digest(output) != receipt["output_sha256"]:
                raise ValueError("A different output file already exists. Choose a new --output.")
            downloaded.replace(output)
            save_json(receipt_path, receipt)
        print(output)
        print(receipt_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    metadata = commands.add_parser("info", help="Read model versions and defaults without using a GPU")
    metadata.add_argument("stage", choices=[*SPACES, "both"], nargs="?", default="both")
    generate = commands.add_parser("generate", help="Generate one PNG from a reference")
    generate.add_argument("--reference", type=Path, required=True)
    prompts = generate.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt")
    prompts.add_argument("--prompt-file", type=Path)
    generate.add_argument("--guide", type=Path)
    split = commands.add_parser("split", help="Split one PNG into a native ZIP")
    split.add_argument("--input", type=Path, required=True)
    split.add_argument("--resolution", type=int, choices=(512, 768, 1024, 1280), default=1280)
    refine_head = commands.add_parser("refine_head", help="Run Group 1 head/hat split with custom crop_xyxy and headwear_prompt")
    refine_head.add_argument("--input", type=Path, required=True)
    refine_head.add_argument("--crop", required=True, help="Explicit head+hat crop box 'x0,y0,x1,y1' in original PNG coordinates")
    refine_head.add_argument("--headwear-prompt", default="", help="Optional English headwear conditioning starting with 'headwear, '")
    refine_head.add_argument("--resolution", type=int, choices=(512, 768, 1024, 1280), default=1280)
    for command, steps in ((generate, 28), (split, 30), (refine_head, 30)):
        command.add_argument("--steps", type=int, default=steps, metavar="1..50")
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--retry", action="store_true", help="Resubmit a request after an explicit remote inference error")
    options = parser.parse_args()
    if options.command != "info" and not (1 <= options.steps <= 50 and 0 <= options.seed <= 2**31 - 1):
        parser.error("steps must be 1..50 and seed 0..2147483647")
    token = get_token()
    if not token:
        parser.exit(1, "Sign in with hf auth login, or set HF_TOKEN for these private Spaces.\n")
    with requests.Session() as session:
        session.headers["Authorization"] = f"Bearer {token}"
        if options.command == "info":
            for stage in SPACES if options.stage == "both" else (options.stage,):
                print(json.dumps(info(session, stage), ensure_ascii=False, indent=2))
        else:
            run(session, options)


if __name__ == "__main__":
    try:
        main()
    except (requests.RequestException, RuntimeError, OSError, ValueError, Timeout, zipfile.BadZipFile) as exc:
        sys.exit(str(exc))
