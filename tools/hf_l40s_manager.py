"""Hugging Face GPU Space lifecycle manager & ZeroGPU quota checker.

Supports user-selectable compute backends via `LIVE2D_HF_BACKEND`:
  - `hf_l40s`    : Dedicated 1x NVIDIA L40S (`l40sx1`, default recommended; auto-fallback to `a10g-large` on capacity)
  - `hf_a10g`    : Dedicated 1x NVIDIA A10G Large (`a10g-large`)
  - `hf_a100`    : Dedicated 1x NVIDIA A100 Large (`a100-large`)
  - `hf_zerogpu` : Shared ZeroGPU (`zero-a10g`, explicit opt-in only; displays live quota before running)
  - `local`      : Local GPU (never touches HF Spaces)

For all dedicated GPU modes (`l40sx1`, `a10g-large`, `a100-large`), `hf_l40s_session` / `hf_gpu_session`
ALWAYS pauses the Space in `finally:` as soon as inference completes so idle billing is $0.
"""
from __future__ import annotations

import contextlib
import json
import os
import time
import urllib.error
import urllib.request
from typing import Callable

from huggingface_hub import HfApi, get_token

QWEN_SPACE_ID = "rrnadesu/live2d-qwen-zerogpu"
SEETHROUGH_SPACE_ID = "rrnadesu/live2d-seethrough-zerogpu"
DEDICATED_HARDWARE = "l40sx1"

BACKEND_TO_HARDWARE = {
    "hf_l40s": "l40sx1",
    "l40s": "l40sx1",
    "l40sx1": "l40sx1",
    "hf": "l40sx1",
    "gradio": "l40sx1",
    "hf-space": "l40sx1",
    "hf_a10g": "a10g-large",
    "a10g": "a10g-large",
    "a10g-large": "a10g-large",
    "hf_a100": "a100-large",
    "a100": "a100-large",
    "a100-large": "a100-large",
    "hf_zerogpu": "zero-a10g",
    "zerogpu": "zero-a10g",
    "zero-a10g": "zero-a10g",
}


def get_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN") or get_token()
    if not tok:
        raise RuntimeError("HF_TOKEN is missing; configure HF_TOKEN or login via huggingface-cli")
    return tok


def resolve_target_hardware(backend: str | None = None) -> str:
    mode = (backend or os.environ.get("LIVE2D_HF_BACKEND") or "hf_l40s").strip().lower()
    return BACKEND_TO_HARDWARE.get(mode, DEDICATED_HARDWARE)


def get_zerogpu_quota(token: str | None = None) -> dict:
    """Query Hugging Face's authenticated ZeroGPU remaining quota endpoint."""
    tok = (token or os.environ.get("HF_TOKEN") or get_token() or "").strip()
    if not tok:
        return {"ok": False, "error": "未配置 HF_TOKEN，无法查询 ZeroGPU 剩余额度"}
    url = "https://huggingface.co/api/spaces/zero-gpu/quota"
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {tok}", "User-Agent": "live2d-generator/1.0"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:200]
        return {"ok": False, "error": f"HF API HTTP {exc.code}: {body}"}
    except Exception as exc:
        return {"ok": False, "error": f"查询失败: {exc}"}

    base = float(raw.get("base") or 0)
    current = float(raw.get("current") or 0)
    over = float(raw.get("overquotaUsed") or 0)
    pct = round((current / base * 100.0), 1) if base > 0 else 0.0
    return {
        "ok": True,
        "base_seconds": round(base, 1),
        "current_seconds": round(current, 1),
        "base_minutes": round(base / 60.0, 1),
        "current_minutes": round(current / 60.0, 1),
        "remaining_pct": pct,
        "overquota_used_seconds": round(over, 1),
        "overquota_used_minutes": round(over / 60.0, 1),
        "resets_at": raw.get("resetsAt"),
        "is_exhausted": current <= 0.0,
        "runs": raw.get("runs"),
    }


def ensure_space_hardware(
    space_id: str,
    hardware: str | None = None,
    sleep_time: int = 600,
    timeout_s: int = 900,
    log_fn: Callable[[str], None] | None = None,
) -> dict:
    """Switch a Space to the requested HF GPU hardware and wait until RUNNING."""
    target_hw = hardware or resolve_target_hardware()
    api = HfApi(token=get_hf_token())
    rt = api.get_space_runtime(space_id)
    if rt.stage == "RUNNING" and rt.hardware == target_hw:
        if log_fn:
            log_fn(f"[HF-GPU] {space_id} 已运行在 {target_hw}")
        return {"space_id": space_id, "stage": rt.stage, "hardware": rt.hardware}

    if target_hw == "zero-a10g":
        q = get_zerogpu_quota()
        if log_fn and q.get("ok"):
            log_fn(
                f"[HF-ZeroGPU] 当前剩余额度: {q['current_minutes']}/{q['base_minutes']} 分钟 "
                f"(已超额 {q['overquota_used_minutes']} 分钟, 重置时间 {q.get('resets_at')})"
            )
        if rt.requested_hardware != target_hw or rt.hardware not in (None, target_hw):
            if log_fn:
                log_fn(f"[HF-GPU] 正在将 {space_id} 切换为 {target_hw}...")
            api.request_space_hardware(space_id, hardware=target_hw)
        elif log_fn:
            log_fn(f"[HF-GPU] {space_id} 已配置为 {target_hw} (stage={rt.stage})，直接唤醒...")
        if rt.stage in ("PAUSED", "SLEEPING", "STOPPED", "RUNTIME_ERROR"):
            api.restart_space(space_id)
    else:
        if log_fn:
            log_fn(f"[HF-GPU] 正在将 {space_id} 切换为 {target_hw} (sleep_time={sleep_time}s)...")
        api.request_space_hardware(space_id, hardware=target_hw, sleep_time=sleep_time)
        if rt.stage in ("PAUSED", "SLEEPING", "STOPPED", "RUNTIME_ERROR"):
            api.restart_space(space_id)

    t0 = time.time()
    sched_retries = 0
    fallback_triggered = False
    while True:
        try:
            cur = api.get_space_runtime(space_id)
            elapsed = int(time.time() - t0)
            if log_fn:
                log_fn(f"[HF-GPU] {space_id} +{elapsed}s stage={cur.stage} hw={cur.hardware} req={cur.requested_hardware}")
            if cur.stage == "RUNNING" and cur.hardware == target_hw:
                return {"space_id": space_id, "stage": cur.stage, "hardware": cur.hardware}
            # If dedicated l40sx1 is stuck in APP_STARTING with hardware=None for > 240s, auto-fallback to a10g-large
            if (
                target_hw == "l40sx1"
                and not fallback_triggered
                and cur.stage == "APP_STARTING"
                and cur.hardware is None
                and elapsed >= 240
            ):
                fallback_triggered = True
                target_hw = "a10g-large"
                if log_fn:
                    log_fn(f"[HF-GPU] l40sx1 排队已超过 240s 仍未分卡，自动回退至专享卡 a10g-large...")
                api.request_space_hardware(space_id, hardware=target_hw, sleep_time=sleep_time)
                api.restart_space(space_id)
                t0 = time.time()
                continue
            if cur.stage == "RUNTIME_ERROR":
                err_msg = str((cur.raw or {}).get("errorMessage") or "")
                if "capacity" in err_msg.lower() and target_hw != "zero-a10g" and sched_retries < 2:
                    sched_retries += 1
                    if sched_retries == 2 and target_hw == "l40sx1":
                        target_hw = "a10g-large"
                    if log_fn:
                        log_fn(f"[HF-GPU] 遇到 HF 算力临时满载 ({err_msg})，重试专享卡 {target_hw} (第 {sched_retries} 次)...")
                    time.sleep(10)
                    api.request_space_hardware(space_id, hardware=target_hw, sleep_time=sleep_time)
                    api.restart_space(space_id)
                    continue
                raise RuntimeError(f"HF Space {space_id} failed on {target_hw}: {cur.stage} ({err_msg})")
            if cur.stage in ("BUILD_ERROR", "CONFIG_ERROR"):
                raise RuntimeError(f"HF Space {space_id} failed on {target_hw}: {cur.stage}")
        except RuntimeError:
            raise
        except Exception as net_exc:
            if log_fn:
                log_fn(f"[HF-GPU] 瞬时网络波动，继续重试: {net_exc}")
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"Timed out waiting for {space_id} on {target_hw}")
        time.sleep(12)


# Backward-compatible alias
ensure_space_l40s = ensure_space_hardware


def pause_space_now(space_id: str, log_fn: Callable[[str], None] | None = None) -> dict:
    """Immediately pause the Space so dedicated GPU billing stops."""
    api = HfApi(token=get_hf_token())
    for attempt in range(3):
        try:
            api.pause_space(space_id)
            rt = api.get_space_runtime(space_id)
            if log_fn:
                log_fn(f"[HF-GPU] 已立即暂停 {space_id} (stage={rt.stage}, hw={rt.hardware})，停止计费")
            return {"space_id": space_id, "stage": rt.stage, "hardware": rt.hardware}
        except Exception as exc:
            if attempt == 2:
                if log_fn:
                    log_fn(f"[HF-GPU] 暂停警告 ({space_id}): {exc}")
                return {"space_id": space_id, "error": str(exc)}
            time.sleep(3)
    return {"space_id": space_id}


def assert_not_zerogpu(space_id: str) -> None:
    """Guard refusing accidental ZeroGPU (`zero-a10g`) when user selected a dedicated GPU."""
    api = HfApi(token=get_hf_token())
    rt = api.get_space_runtime(space_id)
    if rt.hardware == "zero-a10g":
        raise RuntimeError(
            f"Refusing accidental ZeroGPU inference ({space_id} hardware=zero-a10g). "
            f"Select 'hf_zerogpu' explicitly or run via hf_gpu_session() on dedicated hardware."
        )


@contextlib.contextmanager
def hf_gpu_session(
    space_id: str,
    hardware: str | None = None,
    sleep_time: int = 600,
    auto_pause: bool = True,
    log_fn: Callable[[str], None] | None = None,
):
    """Context manager: start Space on selected HF GPU, guard against accidental ZeroGPU, pause on exit."""
    target_hw = hardware or resolve_target_hardware()
    prev_allow = os.environ.get("LIVE2D_ALLOW_ZEROGPU")
    try:
        info = ensure_space_hardware(space_id, hardware=target_hw, sleep_time=sleep_time, log_fn=log_fn)
        actual_hw = info.get("hardware") or target_hw
        if actual_hw == "zero-a10g":
            os.environ["LIVE2D_ALLOW_ZEROGPU"] = "1"
        else:
            assert_not_zerogpu(space_id)
        yield space_id
    finally:
        if target_hw == "zero-a10g":
            if prev_allow is None:
                os.environ.pop("LIVE2D_ALLOW_ZEROGPU", None)
            else:
                os.environ["LIVE2D_ALLOW_ZEROGPU"] = prev_allow
        if auto_pause and target_hw != "zero-a10g":
            pause_space_now(space_id, log_fn=log_fn)


# Backward-compatible alias
hf_l40s_session = hf_gpu_session
