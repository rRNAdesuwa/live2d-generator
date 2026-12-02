# SPDX-License-Identifier: Apache-2.0
"""Transparent ctypes bridge to modular C++20 + OpenMP native kernels (`native/image_ops.cpp`, `native/rig_ik.cpp`).

Loads the compiled shared library when present (`live2d_fast.dll` / `.so` / `.dylib`)
and falls back cleanly to exact NumPy/OpenCV/Python implementations when unavailable.
"""
from __future__ import annotations

import ctypes
import platform
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_NATIVE_DIR = _ROOT / "native"

_LIB: ctypes.CDLL | None = None
_TRIED = False


def _load_lib() -> ctypes.CDLL | None:
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    sys_name = platform.system()
    if sys_name == "Windows":
        cand = _NATIVE_DIR / "live2d_fast.dll"
    elif sys_name == "Darwin":
        cand = _NATIVE_DIR / "liblive2d_fast.dylib"
    else:
        cand = _NATIVE_DIR / "liblive2d_fast.so"
    if not cand.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(cand))
        u8p = ctypes.POINTER(ctypes.c_uint8)
        f64p = ctypes.POINTER(ctypes.c_double)
        i64p = ctypes.POINTER(ctypes.c_int64)

        lib.live2d_native_version.argtypes = []
        lib.live2d_native_version.restype = ctypes.c_int

        # --- image_ops.cpp ---
        lib.live2d_voronoi_bleed_rgba.argtypes = [
            u8p, ctypes.c_int, ctypes.c_int, ctypes.c_uint8, ctypes.c_uint8, u8p,
        ]
        lib.live2d_voronoi_bleed_rgba.restype = ctypes.c_int

        lib.live2d_clean_alpha_haze_rgba.argtypes = [
            u8p, ctypes.c_int, ctypes.c_int, ctypes.c_uint8,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, u8p,
        ]
        lib.live2d_clean_alpha_haze_rgba.restype = ctypes.c_int

        lib.live2d_premul_gaussian_blur_rgba.argtypes = [
            u8p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, u8p,
        ]
        lib.live2d_premul_gaussian_blur_rgba.restype = ctypes.c_int

        lib.live2d_rgba_alpha_over_inplace.argtypes = [
            u8p, u8p, ctypes.c_int, ctypes.c_int,
        ]
        lib.live2d_rgba_alpha_over_inplace.restype = ctypes.c_int

        lib.live2d_trim_face_scalp_rgba.argtypes = [
            u8p, u8p, u8p, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, ctypes.c_float,
            u8p, i64p,
        ]
        lib.live2d_trim_face_scalp_rgba.restype = ctypes.c_int

        lib.live2d_complete_iris_oval_blend.argtypes = [
            u8p, u8p, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            u8p,
        ]
        lib.live2d_complete_iris_oval_blend.restype = ctypes.c_int

        # --- rig_ik.cpp ---
        lib.live2d_eval_upper_body_xy_batch.argtypes = [
            f64p, f64p, ctypes.c_int,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
            f64p, f64p,
        ]
        lib.live2d_eval_upper_body_xy_batch.restype = ctypes.c_int

        lib.live2d_eval_upper_body_z_batch.argtypes = [
            f64p, f64p, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
            f64p, f64p,
        ]
        lib.live2d_eval_upper_body_z_batch.restype = ctypes.c_int

        lib.live2d_eval_breath_batch.argtypes = [
            f64p, f64p, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
            f64p, f64p,
        ]
        lib.live2d_eval_breath_batch.restype = ctypes.c_int

        lib.live2d_eval_lower_body_ik_batch.argtypes = [
            f64p, f64p, ctypes.c_int,
            f64p, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
            f64p, f64p,
        ]
        lib.live2d_eval_lower_body_ik_batch.restype = ctypes.c_int

        if lib.live2d_native_version() >= 200:
            _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


def is_native_available() -> bool:
    return _load_lib() is not None


def voronoi_bleed_rgba(rgba: np.ndarray, alpha_thresh: int = 12, semi_thresh: int = 40) -> np.ndarray | None:
    lib = _load_lib()
    if lib is None:
        return None
    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    h, w = arr.shape[:2]
    out = np.empty((h, w, 3), dtype=np.uint8)
    rc = lib.live2d_voronoi_bleed_rgba(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        h, w, alpha_thresh, semi_thresh,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return out if rc == 0 else None


def clean_alpha_haze_rgba(
    rgba: np.ndarray,
    solid_thresh: int = 110,
    keep_r: float = 4.0,
    fade_r: float = 10.0,
    min_solid_area: int = 12,
) -> np.ndarray | None:
    lib = _load_lib()
    if lib is None:
        return None
    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    h, w = arr.shape[:2]
    out = np.empty((h, w, 4), dtype=np.uint8)
    rc = lib.live2d_clean_alpha_haze_rgba(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        h, w, int(solid_thresh), float(keep_r), float(fade_r), int(min_solid_area),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return out if rc == 0 else None


def premul_gaussian_blur_rgba(
    rgba: np.ndarray,
    sigma: float,
    blur_alpha: bool = True,
) -> np.ndarray | None:
    lib = _load_lib()
    if lib is None:
        return None
    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    h, w = arr.shape[:2]
    out = np.empty((h, w, 4), dtype=np.uint8)
    rc = lib.live2d_premul_gaussian_blur_rgba(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        h, w, float(sigma), 1 if blur_alpha else 0,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return out if rc == 0 else None


def rgba_alpha_over_inplace(dst_rgba: np.ndarray, over_rgba: np.ndarray) -> bool:
    lib = _load_lib()
    if lib is None or not dst_rgba.flags["C_CONTIGUOUS"]:
        return False
    ov = np.ascontiguousarray(over_rgba, dtype=np.uint8)
    h, w = dst_rgba.shape[:2]
    rc = lib.live2d_rgba_alpha_over_inplace(
        dst_rgba.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ov.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        h, w,
    )
    return rc == 0


def trim_face_scalp_rgba(
    face_rgba: np.ndarray,
    hf_safe_mask: np.ndarray,
    hb_cov_mask: np.ndarray,
    *,
    face_cx: float,
    face_hw: float,
    y_crown_limit: float,
    arch_drop: float,
    y_brow_bot: int,
    y_ew_top: int,
    feather_px: float,
) -> tuple[np.ndarray, int] | None:
    lib = _load_lib()
    if lib is None:
        return None
    f_arr = np.ascontiguousarray(face_rgba, dtype=np.uint8)
    hf_arr = np.ascontiguousarray(hf_safe_mask, dtype=np.uint8)
    hb_arr = np.ascontiguousarray(hb_cov_mask, dtype=np.uint8)
    h, w = f_arr.shape[:2]
    out = np.empty((h, w, 4), dtype=np.uint8)
    trimmed = ctypes.c_int64(0)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    rc = lib.live2d_trim_face_scalp_rgba(
        f_arr.ctypes.data_as(u8p), hf_arr.ctypes.data_as(u8p), hb_arr.ctypes.data_as(u8p),
        h, w,
        float(face_cx), float(face_hw), float(y_crown_limit), float(arch_drop),
        int(y_brow_bot), int(y_ew_top), float(feather_px),
        out.ctypes.data_as(u8p), ctypes.byref(trimmed),
    )
    return (out, int(trimmed.value)) if rc == 0 else None


def complete_iris_oval_blend(
    crop_rgba: np.ndarray,
    interior_mask: np.ndarray,
    *,
    cx: float,
    cy_fit: float,
    rx: float,
    ry_fit: float,
    y0: float,
    y1: float,
    cur_h: float,
    top_clipped: bool,
    bot_clipped: bool,
    rim_rgb: np.ndarray,
) -> np.ndarray | None:
    lib = _load_lib()
    if lib is None:
        return None
    c_arr = np.ascontiguousarray(crop_rgba, dtype=np.uint8)
    m_arr = np.ascontiguousarray(interior_mask, dtype=np.uint8)
    h, w = c_arr.shape[:2]
    out = np.empty((h, w, 4), dtype=np.uint8)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    rc = lib.live2d_complete_iris_oval_blend(
        c_arr.ctypes.data_as(u8p), m_arr.ctypes.data_as(u8p), h, w,
        float(cx), float(cy_fit), float(rx), float(ry_fit),
        float(y0), float(y1), float(cur_h),
        1 if top_clipped else 0, 1 if bot_clipped else 0,
        float(rim_rgb[0]), float(rim_rgb[1]), float(rim_rgb[2]),
        out.ctypes.data_as(u8p),
    )
    return out if rc == 0 else None


def eval_upper_body_xy_batch(
    pts: np.ndarray,
    body_x: float,
    body_y: float,
    *,
    center_x: float,
    shoulder_y: float,
    waist_y: float,
    half_width: float,
    turn_degrees: float,
    turn_fade: float,
    torso_depth: float,
    neck_depth: float,
    turn_camera: float,
    yaw_radius: float,
    camera_height: float,
    waist_band: float,
    open_shorten: float,
    open_widen: float,
    stand_stretch: float,
    stand_narrow: float,
    pelvis: tuple[float, float, float, float, float, float] | None = None,
) -> np.ndarray | None:
    lib = _load_lib()
    if lib is None:
        return None
    xs = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
    ys = np.ascontiguousarray(pts[:, 1], dtype=np.float64)
    n = int(xs.shape[0])
    out_x = np.empty(n, dtype=np.float64)
    out_y = np.empty(n, dtype=np.float64)
    has_p = 1 if pelvis is not None else 0
    ox, oy, dx, dy, c, s = pelvis if pelvis is not None else (0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    f64p = ctypes.POINTER(ctypes.c_double)
    rc = lib.live2d_eval_upper_body_xy_batch(
        xs.ctypes.data_as(f64p), ys.ctypes.data_as(f64p), n,
        float(body_x), float(body_y),
        float(center_x), float(shoulder_y), float(waist_y), float(half_width),
        float(turn_degrees), float(turn_fade), float(torso_depth), float(neck_depth),
        float(turn_camera), float(yaw_radius), float(camera_height), float(waist_band),
        float(open_shorten), float(open_widen), float(stand_stretch), float(stand_narrow),
        has_p, float(ox), float(oy), float(dx), float(dy), float(c), float(s),
        out_x.ctypes.data_as(f64p), out_y.ctypes.data_as(f64p),
    )
    return np.column_stack((out_x, out_y)) if rc == 0 else None


def eval_upper_body_z_batch(
    xs: np.ndarray,
    ys: np.ndarray,
    body_z: float,
    *,
    shoulder_y: float,
    waist_y: float,
    waist_band: float,
    body_z_degrees: float,
    pelvis: tuple[float, float, float, float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    lib = _load_lib()
    if lib is None:
        return None
    xa = np.ascontiguousarray(xs, dtype=np.float64)
    ya = np.ascontiguousarray(ys, dtype=np.float64)
    n = int(xa.shape[0])
    out_dx = np.empty(n, dtype=np.float64)
    out_dy = np.empty(n, dtype=np.float64)
    has_p = 1 if pelvis is not None else 0
    ox, oy, dx, dy, c, s = pelvis if pelvis is not None else (0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    f64p = ctypes.POINTER(ctypes.c_double)
    rc = lib.live2d_eval_upper_body_z_batch(
        xa.ctypes.data_as(f64p), ya.ctypes.data_as(f64p), n,
        float(body_z), float(shoulder_y), float(waist_y), float(waist_band), float(body_z_degrees),
        has_p, float(ox), float(oy), float(dx), float(dy), float(c), float(s),
        out_dx.ctypes.data_as(f64p), out_dy.ctypes.data_as(f64p),
    )
    return (out_dx, out_dy) if rc == 0 else None


def eval_breath_batch(
    xs: np.ndarray,
    ys: np.ndarray,
    breath: float,
    *,
    center_x: float,
    shoulder_y: float,
    waist_y: float,
    half_width: float,
    breath_lift: float,
    breath_widen: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    lib = _load_lib()
    if lib is None:
        return None
    xa = np.ascontiguousarray(xs, dtype=np.float64)
    ya = np.ascontiguousarray(ys, dtype=np.float64)
    n = int(xa.shape[0])
    out_dx = np.empty(n, dtype=np.float64)
    out_dy = np.empty(n, dtype=np.float64)
    f64p = ctypes.POINTER(ctypes.c_double)
    rc = lib.live2d_eval_breath_batch(
        xa.ctypes.data_as(f64p), ya.ctypes.data_as(f64p), n,
        float(breath), float(center_x), float(shoulder_y), float(waist_y), float(half_width),
        float(breath_lift), float(breath_widen),
        out_dx.ctypes.data_as(f64p), out_dy.ctypes.data_as(f64p),
    )
    return (out_dx, out_dy) if rc == 0 else None


def eval_lower_body_ik_batch(
    pts: np.ndarray,
    leg_data: np.ndarray,
    *,
    leg_length: float,
    hip_attach_y: float,
    hip_band: float,
    knee_band: float,
    ankle_band: float,
    leg_seam: float,
    pelvis: tuple[float, float, float, float, float, float],
) -> np.ndarray | None:
    lib = _load_lib()
    if lib is None:
        return None
    xs = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
    ys = np.ascontiguousarray(pts[:, 1], dtype=np.float64)
    ld = np.ascontiguousarray(leg_data, dtype=np.float64)
    n = int(xs.shape[0])
    n_legs = int(ld.shape[0])
    out_x = np.empty(n, dtype=np.float64)
    out_y = np.empty(n, dtype=np.float64)
    ox, oy, dx, dy, c, s = pelvis
    f64p = ctypes.POINTER(ctypes.c_double)
    rc = lib.live2d_eval_lower_body_ik_batch(
        xs.ctypes.data_as(f64p), ys.ctypes.data_as(f64p), n,
        ld.ctypes.data_as(f64p), n_legs,
        float(leg_length), float(hip_attach_y),
        float(hip_band), float(knee_band), float(ankle_band), float(leg_seam),
        float(ox), float(oy), float(dx), float(dy), float(c), float(s),
        out_x.ctypes.data_as(f64p), out_y.ctypes.data_as(f64p),
    )
    return np.column_stack((out_x, out_y)) if rc == 0 else None
