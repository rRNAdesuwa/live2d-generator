# SPDX-License-Identifier: Apache-2.0
"""Transparent ctypes bridge to native C++20 + OpenMP kernels (`native/live2d_fast.cpp`).

Automatically loads the compiled shared library when present (`live2d_fast.dll` / `.so` / `.dylib`)
and falls back cleanly to exact NumPy/OpenCV implementations when unavailable.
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

        lib.live2d_native_version.argtypes = []
        lib.live2d_native_version.restype = ctypes.c_int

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

        if lib.live2d_native_version() >= 100:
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
    if rc != 0:
        return None
    return np.column_stack((out_x, out_y))
