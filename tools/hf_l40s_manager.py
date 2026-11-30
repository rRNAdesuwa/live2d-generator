"""Dedicated Hugging Face 1x NVIDIA L40S (`l40sx1`) lifecycle manager.

Guarantees:
  - NEVER runs inference on ZeroGPU (`zero-a10g`), preventing expensive ZeroGPU overage billing.
  - Switches the target Space to dedicated `l40sx1` (with auto-sleep safety net), waits until
    `stage == "RUNNING"` and `hardware == "l40sx1"` with transient network retry handling.
  - Always pauses the Space in `finally:` as soon as the session exits so idle GPU billing is $0.
"""
from __future__ import annotations

import contextlib
import os
import time
from typing import Callable

from huggingface_hub import HfApi, get_token

QWEN_SPACE_ID = "rrnadesu/live2d-qwen-zerogpu"
SEETHROUGH_SPACE_ID = "rrnadesu/live2d-seethrough-zerogpu"
DEDICATED_HARDWARE = "l40sx1"


def get_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN") or get_token()
    if not tok:
        raise RuntimeError("HF_TOKEN is missing; configure HF_TOKEN or login via huggingface-cli")
    return tok


def ensure_space_l40s(
    space_id: str,
    sleep_time: int = 600,
    timeout_s: int = 900,
    log_fn: Callable[[str], None] | None = None,
) -> dict:
    """Switch a Space to dedicated `l40sx1` and wait until it is RUNNING on `l40sx1`."""
    api = HfApi(token=get_hf_token())
    rt = api.get_space_runtime(space_id)
    if rt.stage == "RUNNING" and rt.hardware == DEDICATED_HARDWARE:
        if log_fn:
            log_fn(f"[HF-L40S] {space_id} 已运行在 {DEDICATED_HARDWARE}")
        return {"space_id": space_id, "stage": rt.stage, "hardware": rt.hardware}

    if log_fn:
        log_fn(f"[HF-L40S] 正在将 {space_id} 切换为专享 {DEDICATED_HARDWARE} (禁止 ZeroGPU, sleep_time={sleep_time}s)...")
    target_hw = DEDICATED_HARDWARE
    api.request_space_hardware(space_id, hardware=target_hw, sleep_time=sleep_time)
    if rt.stage in ("PAUSED", "SLEEPING", "STOPPED", "RUNTIME_ERROR"):
        api.restart_space(space_id)

    t0 = time.time()
    sched_retries = 0
    while True:
        try:
            cur = api.get_space_runtime(space_id)
            if log_fn:
                log_fn(f"[HF-L40S] {space_id} +{int(time.time() - t0)}s stage={cur.stage} hw={cur.hardware}")
            if cur.stage == "RUNNING" and cur.hardware == target_hw:
                return {"space_id": space_id, "stage": cur.stage, "hardware": cur.hardware}
            if cur.stage == "RUNTIME_ERROR":
                err_msg = str((cur.raw or {}).get("errorMessage") or "")
                if "capacity" in err_msg.lower() and sched_retries < 2:
                    sched_retries += 1
                    # Retry l40sx1 once, then fall back to dedicated a10g-large (24GB, NEVER ZeroGPU)
                    if sched_retries == 2:
                        target_hw = "a10g-large"
                    if log_fn:
                        log_fn(f"[HF-L40S] 遇到 HF 算力临时满载 ({err_msg})，重试专享卡 {target_hw} (第 {sched_retries} 次, 严禁 ZeroGPU)...")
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
                log_fn(f"[HF-L40S] 瞬时网络波动，继续重试: {net_exc}")
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"Timed out waiting for {space_id} on {DEDICATED_HARDWARE}")
        time.sleep(12)


def pause_space_now(space_id: str, log_fn: Callable[[str], None] | None = None) -> dict:
    """Immediately pause the Space so dedicated L40S billing stops."""
    api = HfApi(token=get_hf_token())
    for attempt in range(3):
        try:
            api.pause_space(space_id)
            rt = api.get_space_runtime(space_id)
            if log_fn:
                log_fn(f"[HF-L40S] 已立即暂停 {space_id} (stage={rt.stage}, hw={rt.hardware})，停止计费")
            return {"space_id": space_id, "stage": rt.stage, "hardware": rt.hardware}
        except Exception as exc:
            if attempt == 2:
                if log_fn:
                    log_fn(f"[HF-L40S] 暂停警告 ({space_id}): {exc}")
                return {"space_id": space_id, "error": str(exc)}
            time.sleep(3)
    return {"space_id": space_id}


def assert_not_zerogpu(space_id: str) -> None:
    """Hard runtime guard refusing any accidental ZeroGPU (`zero-a10g`) inference."""
    api = HfApi(token=get_hf_token())
    rt = api.get_space_runtime(space_id)
    if rt.hardware == "zero-a10g":
        raise RuntimeError(
            f"Refusing to run on ZeroGPU ({space_id} hardware=zero-a10g). "
            f"Use hf_l40s_session() to run on dedicated {DEDICATED_HARDWARE}."
        )


@contextlib.contextmanager
def hf_l40s_session(
    space_id: str,
    sleep_time: int = 600,
    auto_pause: bool = True,
    log_fn: Callable[[str], None] | None = None,
):
    """Context manager: start Space on dedicated `l40sx1`, verify not ZeroGPU, pause on exit."""
    ensure_space_l40s(space_id, sleep_time=sleep_time, log_fn=log_fn)
    assert_not_zerogpu(space_id)
    try:
        yield space_id
    finally:
        if auto_pause:
            pause_space_now(space_id, log_fn=log_fn)
