"""Free Kaggle Dual-T4 GPU (30 hrs/week) backend client & project stage driver.

Connects Live2D Generator Studio to a running Kaggle Notebook worker
(deploy/kaggle_live2d_worker.ipynb exposed via free Cloudflared Quick Tunnel)
so users without a local 16GB+ CUDA GPU or paid Hugging Face Space can run:
  - Portrait generation (cuda:0 T4 16GB)
  - Pinned SeeThrough V3 full-body split (cuda:1 T4 16GB, commit df019de5...)
  - Native Group 1 /refine_head with raw_head/*.png preservation (cuda:1 T4 16GB)

Configure via .env or Web Studio UI:
  LIVE2D_KAGGLE_URL=https://<random>.trycloudflare.com
  LIVE2D_KAGGLE_TOKEN=<optional-bearer-token-printed-by-notebook>
  LIVE2D_HF_BACKEND=kaggle
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

ST_COMMIT = "df019de5129d6c4b406587a14c3501669441a783"


def get_kaggle_config() -> tuple[str, str]:
    url = (os.environ.get("LIVE2D_KAGGLE_URL") or "").strip().rstrip("/")
    token = (os.environ.get("LIVE2D_KAGGLE_TOKEN") or "").strip()
    if not url:
        env_file = ROOT / ".env"
        if env_file.is_file():
            for raw in env_file.read_text(encoding="utf-8-sig").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k == "LIVE2D_KAGGLE_URL" and not url:
                    url = v.rstrip("/")
                elif k == "LIVE2D_KAGGLE_TOKEN" and not token:
                    token = v
    return url, token


def _headers(token: str = "", content_type: str = "application/json") -> dict[str, str]:
    h = {"User-Agent": "Live2D-Generator-KaggleClient/1.0"}
    if content_type:
        h["Content-Type"] = content_type
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def _post_json(endpoint: str, payload: dict, *, url: str = "", token: str = "", timeout: int = 900) -> tuple[bytes, dict]:
    base_url, tok = get_kaggle_config()
    base_url = (url or base_url).rstrip("/")
    tok = token or tok
    if not base_url:
        raise RuntimeError(
            "未配置 LIVE2D_KAGGLE_URL：请先在 Kaggle 运行 deploy/kaggle_live2d_worker.ipynb "
            "（选择 GPU T4 x2 + Internet ON），将输出的 trycloudflare.com 地址填入 Web Studio 环境配置。"
        )
    req = urllib.request.Request(
        f"{base_url}{endpoint}",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=_headers(tok, "application/json"),
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read(), dict(resp.headers.items())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:600]
        raise RuntimeError(f"Kaggle Worker HTTP {exc.code} on {endpoint}: {body}") from exc
    except Exception as exc:
        raise RuntimeError(f"Kaggle Worker 请求失败 ({base_url}{endpoint}): {exc}") from exc


def check_kaggle_worker(url: str = "", token: str = "", timeout: int = 12) -> dict:
    base_url, tok = get_kaggle_config()
    base_url = (url or base_url).rstrip("/")
    tok = token or tok
    if not base_url:
        return {
            "ok": False,
            "configured": False,
            "error": "未配置 LIVE2D_KAGGLE_URL（请先运行 deploy/kaggle_live2d_worker.ipynb 获取隧道地址）",
        }
    t0 = time.time()
    req = urllib.request.Request(f"{base_url}/health", headers=_headers(tok, ""), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {
            "ok": bool(data.get("ok", True)),
            "configured": True,
            "url": base_url,
            "latency_ms": int((time.time() - t0) * 1000),
            **data,
        }
    except Exception as exc:
        return {
            "ok": False,
            "configured": True,
            "url": base_url,
            "error": str(exc),
        }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def kaggle_generate_base(
    reference: Path,
    prompt: str,
    output: Path,
    *,
    width: int = 1376,
    height: int = 2368,
    steps: int = 28,
    seed: int = 42,
    url: str = "",
    token: str = "",
) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    ref_b64 = base64.b64encode(reference.read_bytes()).decode("ascii")
    t0 = time.time()
    raw, hdrs = _post_json(
        "/generate_base",
        {
            "reference_png_b64": ref_b64,
            "prompt": prompt,
            "width": int(width),
            "height": int(height),
            "steps": int(steps),
            "seed": int(seed),
        },
        url=url,
        token=token,
        timeout=900,
    )
    ctype = (hdrs.get("Content-Type") or hdrs.get("content-type") or "").lower()
    if "application/json" in ctype:
        data = json.loads(raw.decode("utf-8"))
        if not data.get("ok"):
            raise RuntimeError(data.get("error") or "Kaggle generate_base failed")
        img_bytes = base64.b64decode(data["image_png_b64"])
        meta = data.get("meta") or {}
    else:
        img_bytes = raw
        meta = {}
    output.write_bytes(img_bytes)
    with Image.open(output) as im:
        out_w, out_h = im.size
    receipt = {
        "status": "completed",
        "backend": "kaggle-t4x2",
        "output": str(output),
        "output_sha256": _sha256_file(output),
        "canvas": [out_w, out_h],
        "steps": int(steps),
        "seed": int(seed),
        "elapsed_seconds": round(time.time() - t0, 2),
        "worker_meta": meta,
    }
    output.with_name(output.name + ".receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def kaggle_split_layers(
    image: Path,
    dest: Path,
    *,
    resolution: int = 1280,
    steps: int = 30,
    seed: int = 42,
    url: str = "",
    token: str = "",
) -> dict:
    from hf_spaces import unpack_split

    dest.mkdir(parents=True, exist_ok=True)
    img_b64 = base64.b64encode(image.read_bytes()).decode("ascii")
    t0 = time.time()
    raw, hdrs = _post_json(
        "/split_layers",
        {
            "image_png_b64": img_b64,
            "resolution": int(resolution),
            "steps": int(steps),
            "seed": int(seed),
        },
        url=url,
        token=token,
        timeout=1200,
    )
    ctype = (hdrs.get("Content-Type") or hdrs.get("content-type") or "").lower()
    if "application/json" in ctype:
        data = json.loads(raw.decode("utf-8"))
        if not data.get("ok"):
            raise RuntimeError(data.get("error") or "Kaggle split_layers failed")
        zip_bytes = base64.b64decode(data["zip_b64"])
    else:
        zip_bytes = raw

    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tf:
        tf.write(zip_bytes)
        zp = Path(tf.name)
    try:
        unpack_split(zp, dest)
    finally:
        zp.unlink(missing_ok=True)
    return {
        "status": "completed",
        "backend": "kaggle-t4x2",
        "dest": str(dest),
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def kaggle_refine_head(
    image: Path,
    out_dir: Path,
    *,
    crop_xyxy: list[int],
    headwear_prompt: str = "",
    resolution: int = 1280,
    steps: int = 30,
    seed: int = 42,
    url: str = "",
    token: str = "",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    img_b64 = base64.b64encode(image.read_bytes()).decode("ascii")
    t0 = time.time()
    raw, hdrs = _post_json(
        "/refine_head",
        {
            "image_png_b64": img_b64,
            "crop_xyxy": [int(v) for v in crop_xyxy],
            "headwear_prompt": headwear_prompt or "",
            "resolution": int(resolution),
            "steps": int(steps),
            "seed": int(seed),
        },
        url=url,
        token=token,
        timeout=900,
    )
    ctype = (hdrs.get("Content-Type") or hdrs.get("content-type") or "").lower()
    if "application/json" in ctype:
        data = json.loads(raw.decode("utf-8"))
        if not data.get("ok"):
            raise RuntimeError(data.get("error") or "Kaggle refine_head failed")
        zip_bytes = base64.b64decode(data["zip_b64"])
    else:
        zip_bytes = raw

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        for member in zf.namelist():
            norm = Path(member)
            if norm.is_absolute() or ".." in norm.parts:
                continue
            target = out_dir / norm
            if member.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(member))

    receipt_p = out_dir / "execution-receipt.json"
    if receipt_p.is_file():
        receipt = json.loads(receipt_p.read_text(encoding="utf-8-sig"))
    else:
        receipt = {
            "status": "completed",
            "backend": "kaggle-t4x2",
            "crop_xyxy": crop_xyxy,
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        receipt_p.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


def run_project_base(project: Path) -> int:
    from psd_workflow import job_dir, load_run, read, sha, write

    run, plan = load_run(project)
    jobs = [item for item in plan["jobs"] if item["kind"] == "base"]
    if len(jobs) != 1:
        raise SystemExit("This native-front plan must contain exactly one base job")
    item = jobs[0]
    d = job_dir(run, item)
    d.mkdir(parents=True, exist_ok=True)
    rp = d / "qwen.json"
    if rp.exists():
        rec = read(rp)
        if rec.get("status") == "completed" and (d / "qwen.png").is_file() and sha(d / "qwen.png") == rec.get("output_sha256"):
            print(item["id"] + ": reused verified Kaggle result", flush=True)
            return 0
    ref = run / "raw/config/qwen_reference.png"
    cond = ref
    steps = int(plan["qwen_steps"])
    seed = plan["seed"] + (item["attempt"] - 1) * 10000
    if item.get("edit_source"):
        cand = (run / item["edit_source"]).resolve()
        if cand.is_file():
            cond = cand
            steps = int(item.get("edit_steps") or 20)
            seed = int(item.get("edit_seed", plan["seed"]))
    cw, ch = plan.get("generation_canvas") or [1376, 2368]
    (d / "prompt.txt").write_text(item["prompt"], encoding="utf-8")
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    receipt = kaggle_generate_base(cond, item["prompt"], d / "qwen.png", width=cw, height=ch, steps=steps, seed=seed)
    write(rp, {
        "schema": "live2d-qwen-attempt/1",
        "id": item["id"],
        "attempt": item["attempt"],
        "status": "completed",
        "backend": "kaggle-t4x2",
        "started_utc": started,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reference": str(cond),
        "reference_sha256": sha(cond),
        "output": str(d / "qwen.png"),
        "output_sha256": receipt["output_sha256"],
        "canvas": receipt["canvas"],
        "steps": steps,
        "seed": seed,
    })
    print(f"{item['id']}: Kaggle T4x2 generation complete canvas={receipt['canvas']} sha={receipt['output_sha256'][:12]}", flush=True)
    return 0


def run_project_split(project: Path) -> int:
    from psd_workflow import RAW_TAGS, approved, load_run, read, sha, split_dir, validate_st, write

    run, plan = load_run(project)
    for item in plan["jobs"]:
        d, q = approved(run, item)
        dest = split_dir(run, item)
        receipt = dest / "execution-receipt.json"
        if receipt.exists():
            rec = read(receipt)
            if rec.get("status") == "completed" and rec.get("input_sha256") == q["output_sha256"]:
                print(item["id"] + ": reused verified Kaggle SeeThrough split", flush=True)
                continue
        started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        kaggle_split_layers(
            d / "qwen.png",
            dest,
            resolution=int(plan["st_resolution"]),
            steps=int(plan["st_steps"]),
            seed=int(plan["seed"]),
        )
        validate_st(dest, RAW_TAGS)
        write(receipt, {
            "schema": "live2d-seethrough-receipt/1",
            "status": "completed",
            "backend": "kaggle-t4x2",
            "seethrough_commit": ST_COMMIT,
            "input": str(d / "qwen.png"),
            "input_sha256": q["output_sha256"],
            "resolution": int(plan["st_resolution"]),
            "steps": int(plan["st_steps"]),
            "seed": int(plan["seed"]),
            "started_utc": started,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        print(item["id"] + ": Kaggle T4x2 SeeThrough split complete", flush=True)
    return 0


def init_kaggle_metadata(username: str, slug: str = "live2d-generator-worker", out_dir: Path | None = None) -> Path:
    target_dir = (out_dir or (ROOT / "deploy")).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": f"{username}/{slug}",
        "title": "Live2D Generator Dual-T4 GPU Worker",
        "code_file": "kaggle_live2d_worker.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "accelerator": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    meta_path = target_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_h = sub.add_parser("health")
    p_h.add_argument("--url", default="")
    p_h.add_argument("--token", default="")

    p_b = sub.add_parser("base")
    p_b.add_argument("--project", required=True, type=Path)

    p_s = sub.add_parser("split")
    p_s.add_argument("--project", required=True, type=Path)

    p_m = sub.add_parser("init-metadata")
    p_m.add_argument("--username", required=True)
    p_m.add_argument("--slug", default="live2d-generator-worker")

    args = ap.parse_args()
    if args.cmd == "health":
        res = check_kaggle_worker(args.url, args.token)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1
    if args.cmd == "base":
        return run_project_base(args.project)
    if args.cmd == "split":
        return run_project_split(args.project)
    if args.cmd == "init-metadata":
        mp = init_kaggle_metadata(args.username, args.slug)
        print(json.dumps({"ok": True, "metadata": str(mp), "next": f"kaggle kernels push -p \"{mp.parent}\""}, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
