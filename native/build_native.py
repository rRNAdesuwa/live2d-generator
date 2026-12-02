# SPDX-License-Identifier: Apache-2.0
"""Cross-platform zero-dependency builder for native C++20 + OpenMP + AVX2 kernels."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

NATIVE_DIR = Path(__file__).resolve().parent
SOURCES = [NATIVE_DIR / "image_ops.cpp", NATIVE_DIR / "rig_ik.cpp"]


def _find_vcvars64() -> Path | None:
    candidates = [
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def build() -> Path:
    sys_name = platform.system()
    src_args = " ".join(f'"{s}"' for s in SOURCES)
    if sys_name == "Windows":
        out = NATIVE_DIR / "live2d_fast.dll"
        vcvars = _find_vcvars64()
        if vcvars is not None:
            bat = NATIVE_DIR / "_build_msvc.bat"
            bat.write_text(
                f'@echo off\r\ncall "{vcvars}" >nul\r\n'
                f'cl /nologo /O2 /Oi /Ot /GL /arch:AVX2 /openmp /std:c++20 /EHsc /LD '
                f'{src_args} /Fe:"{out}" /link /LTCG\r\n',
                encoding="utf-8",
            )
            try:
                res = subprocess.run([str(bat)], cwd=NATIVE_DIR, capture_output=True, text=True)
            finally:
                if bat.is_file():
                    bat.unlink()
            if res.returncode != 0:
                print(res.stdout)
                print(res.stderr, file=sys.stderr)
                raise SystemExit(res.returncode)
            for p in list(NATIVE_DIR.glob("*.obj")) + list(NATIVE_DIR.glob("*.exp")) + list(NATIVE_DIR.glob("*.lib")):
                p.unlink(missing_ok=True)
            print(f"[native] Built {out} from {[s.name for s in SOURCES]} via MSVC 2022 (/O2 /openmp /arch:AVX2 /LTCG)")
            return out
        gpp = shutil.which("g++") or shutil.which("clang++")
        if gpp:
            subprocess.run([gpp, "-O3", "-std=c++20", "-fopenmp", "-march=native", "-shared", *[str(s) for s in SOURCES], "-o", str(out)], check=True)
            print(f"[native] Built {out} via {gpp}")
            return out
        raise SystemExit("No C++ compiler found (MSVC vcvars64.bat / g++ / clang++).")

    ext = ".dylib" if sys_name == "Darwin" else ".so"
    out = NATIVE_DIR / f"liblive2d_fast{ext}"
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise SystemExit("No C++ compiler found (g++ / clang++).")
    flags = ["-O3", "-std=c++20", "-shared", "-fPIC"]
    if sys_name != "Darwin":
        flags.extend(["-fopenmp", "-march=native"])
    subprocess.run([cxx, *flags, *[str(s) for s in SOURCES], "-o", str(out)], check=True)
    print(f"[native] Built {out} via {cxx}")
    return out


if __name__ == "__main__":
    build()
