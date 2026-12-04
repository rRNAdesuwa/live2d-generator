#!/usr/bin/env python3
"""One-click launcher for Live2D Generator Web Studio & Preview.

Usage:
    python start.py                  # Launch Web Studio (auto-opens browser on http://127.0.0.1:8765)
    python start.py --preview        # Open directly in the Live2D Preview tab
    python start.py --model <path>   # Preload a specific *.model3.json
    python start.py --port 8766      # Specify port
    python start.py --no-open        # Start server without opening the browser
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _project_venv_python() -> Path | None:
    candidates = [
        ROOT / ".local/see-through-env/Scripts/python.exe",
        ROOT / ".local/see-through-env/bin/python",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def _ensure_project_python() -> None:
    """If launched via global Python, seamlessly re-exec inside the project's local venv."""
    if os.environ.get("LIVE2D_START_REEXEC") == "1":
        return
    venv_py = _project_venv_python()
    if venv_py is None:
        return
    try:
        cur_py = Path(sys.executable).resolve()
    except Exception:
        cur_py = Path(sys.executable)
    if cur_py == venv_py:
        return
    env = os.environ.copy()
    env["LIVE2D_START_REEXEC"] = "1"
    proc = subprocess.run([str(venv_py), "-B", str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT, env=env)
    raise SystemExit(proc.returncode)


def _is_live2d_studio_running(host: str, port: int) -> bool:
    url = f"http://{host}:{port}/api/studio/env"
    try:
        with urllib.request.urlopen(url, timeout=1.5) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                return isinstance(data, dict) and "agent_model" in data
    except Exception:
        return False
    return False


def _is_port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def _pick_port(host: str, preferred: int) -> int:
    if preferred == 0:
        return 0
    if _is_port_free(host, preferred):
        return preferred
    for p in range(preferred + 1, preferred + 20):
        if _is_port_free(host, p):
            return p
    return 0


def main() -> int:
    _ensure_project_python()

    parser = argparse.ArgumentParser(description="One-click Live2D Generator Web Studio & Preview launcher")
    parser.add_argument("--model", type=Path, default=None, help="Optional *.model3.json to preload")
    parser.add_argument("--tab", choices=["studio", "preview"], default="studio", help="Initial UI tab (default: studio)")
    parser.add_argument("--preview", action="store_true", help="Shortcut for --tab preview")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Preferred port (default: 8765)")
    parser.add_argument("--no-open", action="store_true", help="Do not automatically open the web browser")
    parser.add_argument("--readonly", action="store_true", help="Do not write preset files into model directory")
    args = parser.parse_args()

    tab = "preview" if args.preview else args.tab

    # Reuse an already-running Web Studio instance on the requested port instead of failing
    if args.port != 0 and not _is_port_free(args.host, args.port) and _is_live2d_studio_running(args.host, args.port):
        url = f"http://{args.host}:{args.port}/"
        if args.model is not None and args.model.is_file():
            try:
                req = urllib.request.Request(
                    f"http://{args.host}:{args.port}/api/studio/select_model",
                    data=json.dumps({"path": str(args.model.resolve())}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    resp.read()
                print(f"[Live2D] 已切换运行中的预览模型 -> {args.model.name}", flush=True)
            except Exception as exc:
                print(f"[Live2D] 切换模型提示: {exc}", flush=True)
        print(f"[Live2D] Web Studio 已在 {url} 运行，直接打开网页。", flush=True)
        if not args.no_open:
            webbrowser.open(url)
        return 0

    chosen_port = _pick_port(args.host, args.port)
    if args.port != 0 and chosen_port != args.port:
        print(f"[Live2D] 端口 {args.port} 已被其他程序占用，自动切换到端口 {chosen_port}。", flush=True)

    sys.path.insert(0, str(ROOT / "tools"))
    from studio_agent import describe_compute_backend, get_env_status
    from web_preview import start_server

    server, url, meta = start_server(
        args.model,
        host=args.host,
        port=chosen_port,
        readonly=args.readonly,
        default_tab=tab,
    )
    env_st = get_env_status()
    binfo = describe_compute_backend(env_st.get('hf_backend', 'local'))

    print("=" * 62, flush=True)
    print("  Live2D Generator Web Studio 已启动", flush=True)
    print(f"  访问地址 : {url}", flush=True)
    print(f"  默认页面 : {tab}", flush=True)
    print(f"  推理后端 : {binfo['mode']} ({binfo['display_label']} · Ultra-4K)", flush=True)
    if meta.get("model"):
        print(f"  预载模型 : {Path(meta['model']).name}", flush=True)
    print("  按 Ctrl+C 停止服务", flush=True)
    print("=" * 62, flush=True)

    if not args.no_open:
        def _open_soon() -> None:
            time.sleep(0.35)
            webbrowser.open(url)

        threading.Thread(target=_open_soon, daemon=True).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Live2D] 正在停止 Web Studio...", flush=True)
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
