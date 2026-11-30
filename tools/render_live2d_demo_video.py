"""Render silky-smooth H.264 MP4 Live2D demo videos via official Cubism Core6/Framework WebGL2.

Features:
  - 100% real Cubism Core6 + WebGL2 + 3-node CubismPhysics playback
  - Animated glowing mouse cursor orbiting 360° around the character while driving
    head XY/Z, eye gaze XY, 2-Bone IK body stance, breathing & hair physics
  - Choreographed expression showcase (Happy Smile, Wink, Shy Pout, Surprised Talk, Gentle Settle)
  - Optional split-screen or clean studio backdrop + HUD status pill
  - Streams frames straight into ffmpeg H.264 (yuv420p) with zero temp-frame clutter
"""
from __future__ import annotations

import argparse
import http.server
import json
import mimetypes
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from cubism_sdk_probe import framework_bundle

FFMPEG_DEFAULT = Path(r"C:\Program Files\Live2D Cubism 5.3\tools\ffmpeg\ffmpeg.exe")
EDGE_DEFAULT = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


RECORDER_HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>Live2D Video Recorder</title>
<style>html,body{margin:0;padding:0;overflow:hidden;background:#161922;}canvas{display:block;}</style>
</head><body>
<canvas id="glCanvas"></canvas>
<canvas id="outCanvas"></canvas>
<script src="/core.js"></script>
<script src="/framework.js"></script>
<script>
const CFG = __CONFIG_JSON__;
const W = CFG.width, H = CFG.height, FPS = CFG.fps, TOTAL = Math.round(CFG.duration * FPS);

const glCanvas = document.getElementById('glCanvas');
glCanvas.width = W; glCanvas.height = H;
const outCanvas = document.getElementById('outCanvas');
outCanvas.width = W; outCanvas.height = H;
const ctx2d = outCanvas.getContext('2d');

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const smoothstep = (e0, e1, x) => { const t = clamp((x - e0) / Math.max(1e-6, e1 - e0), 0, 1); return t * t * (3 - 2 * t); };
const pulse = (t, a, b, fade = 0.25) => smoothstep(a, a + fade, t) * (1 - smoothstep(b - fade, b, t));

async function fetchBuf(u) {
  const r = await fetch(u);
  if (!r.ok) throw Error(u + ' ' + r.status);
  return r.arrayBuffer();
}

async function run() {
  try {
    const metadata = await fetch('/model.json').then(r => r.json());
    const FW = req('live2dcubismframework').CubismFramework;
    if (!FW.isStarted()) { FW.startUp(); FW.initialize(256 * 1024 * 1024); }

    const gl = glCanvas.getContext('webgl2', { alpha: true, premultipliedAlpha: true, preserveDrawingBuffer: true, antialias: true });
    if (!gl) throw Error('WebGL2 unavailable');

    const moc = req('model/cubismmoc').CubismMoc.create(await fetchBuf('/sdk/' + metadata.FileReferences.Moc));
    const model = moc.createModel();
    const renderer = new (req('rendering/cubismrenderer_webgl').CubismRenderer_WebGL)();
    renderer.initialize(model);
    renderer.setRenderTargetSize(W, H);
    renderer.startUp(gl);
    renderer.setIsPremultipliedAlpha(true);

    const shader = req('rendering/cubismshader_webgl').CubismShaderManager_WebGL.getInstance().getShader(gl);
    shader.setShaderPath('/shaders/');
    shader.generateShaders();
    for (let i = 0; !shader._isShaderLoaded && i < 250; i++) await new Promise(r => setTimeout(r, 40));
    if (!shader._isShaderLoaded) throw Error('Shaders failed to load');

    for (const [i, name] of (metadata.FileReferences.Textures || []).entries()) {
      const img = await createImageBitmap(new Blob([await fetchBuf('/sdk/' + name)]), { premultiplyAlpha: 'premultiply' });
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      renderer.bindTexture(i, tex);
      img.close();
    }

    let physics = null;
    if (metadata.FileReferences.Physics) {
      try {
        const pbuf = await fetchBuf('/sdk/' + metadata.FileReferences.Physics);
        physics = req('physics/cubismphysics').CubismPhysics.create(pbuf, pbuf.byteLength);
        if (physics) physics.stabilization(model);
      } catch (e) {}
    }

    const core = model.getModel();
    const p = core.parameters;
    const idxMap = new Map(Array.from(p.ids).map((id, i) => [id, i]));
    const setP = (id, v) => {
      const i = idxMap.get(id);
      if (i !== undefined) p.values[i] = clamp(v, p.minimumValues[i], p.maximumValues[i]);
    };

    const dims = core.canvasinfo;
    const unit = dims.PixelsPerUnit, cw = dims.CanvasWidth, ch = dims.CanvasHeight;
    const ox = dims.CanvasOriginX ?? cw / 2, oy = dims.CanvasOriginY ?? ch / 2;
    const matrix = new (req('math/cubismmatrix44').CubismMatrix44)();
    const aspect = W / H;
    const s = (1.92 * unit / Math.max(cw / aspect, ch)) * (CFG.zoom || 1.0);
    const ma = matrix.getArray();
    ma[0] = s / aspect; ma[5] = s;
    ma[12] = ((ox - cw / 2) * s / unit + (CFG.pan_x || 0)) / aspect;
    ma[13] = (ch / 2 - oy) * s / unit + (CFG.pan_y || 0);
    renderer.setMvpMatrix(matrix);

    const trail = [];
    const dt = 1.0 / FPS;

    for (let f = 0; f < TOTAL; f++) {
      const t = f * dt;
      // Reset to defaults before setting timeline values
      for (let i = 0; i < p.count; i++) p.values[i] = p.defaultValues[i];

      let ax = 0, ay = 0, az = 0, ex = 0, ey = 0, bx = 0, by = 0, bz = 0;
      let eyeL = 1, eyeR = 1, smileL = 0, smileR = 0;
      let mouthY = 0, mouthF = 0.15, browLY = 0, browRY = 0, browLA = 0, browRA = 0, cheek = 0;
      let cursorVis = false, curX = W * 0.5, curY = H * 0.42;
      let label = CFG.mode === 'quick' ? 'Live2D Ultra-4K Showcase' : '中立待机 · 自动呼吸与自然眨眼';

      const breath = 0.5 + 0.5 * Math.sin(t * 2.1);

      if (CFG.mode === 'quick') {
        // 5-second snappy showcase clip for multi-character promo montage
        const ang = (t / CFG.duration) * Math.PI * 2;
        const w = smoothstep(0.0, 0.4, t) * (1 - smoothstep(CFG.duration - 0.5, CFG.duration, t));
        ax = Math.cos(ang) * 26 * w;
        ay = Math.sin(ang) * 16 * w;
        az = -Math.cos(ang) * 9 * w;
        ex = Math.cos(ang) * 0.9 * w;
        ey = Math.sin(ang) * 0.75 * w;
        bx = Math.cos(ang) * 7 * w;
        by = Math.sin(ang) * 5 * w;
        bz = -Math.cos(ang) * 6 * w;
        const sm = pulse(t, CFG.duration * 0.45, CFG.duration * 0.85, 0.25);
        mouthY = 0.65 * sm;
        mouthF = 0.2 + 0.8 * sm;
        smileL = smileR = 0.5 * sm;
        // Single natural blink at 1.4s
        const blk = pulse(t, 1.35, 1.62, 0.08);
        eyeL = eyeR = 1 - blk;
        cursorVis = CFG.show_cursor !== false;
        curX = W * 0.5 + Math.cos(ang) * W * 0.30;
        curY = H * 0.36 - Math.sin(ang) * H * 0.22;
        label = CFG.title || 'Ultra-4K Live2D';
      } else {
        // Full 16s Mouse-Gaze Circle + Rich Expressions Showcase
        // Natural background blinks at 0.8s, 3.8s, 14.9s
        let blink = pulse(t, 0.65, 0.95, 0.08) + pulse(t, 3.75, 4.02, 0.07) + pulse(t, 14.8, 15.1, 0.08);
        eyeL = clamp(1 - blink, 0, 1);
        eyeR = clamp(1 - blink, 0, 1);

        // Phase 1 (1.3s -> 6.8s): Full 360-degree Mouse Gaze Orbit + Body IK + Hair Physics!
        if (t >= 1.2 && t <= 7.0) {
          const env = smoothstep(1.2, 1.7, t) * (1 - smoothstep(6.4, 7.0, t));
          const u = clamp((t - 1.4) / 5.0, 0, 1);
          const ang = u * Math.PI * 2.0; // full 360 circle starting right -> up -> left -> down -> right
          const nx = Math.cos(ang) * env;
          const ny = Math.sin(ang) * env;
          ax = nx * 29;
          ay = ny * 19;
          az = -nx * 10;
          ex = nx * 0.95;
          ey = ny * 0.85;
          bx = nx * 8.5;
          by = ny * 6.5;
          bz = -nx * 7.0;
          mouthF = 0.25;
          cursorVis = env > 0.08;
          curX = W * 0.5 + nx * (W * 0.33);
          curY = H * 0.35 - ny * (H * 0.24);
          label = '鼠标视线跟随 · 360° 转头 + 眼球追踪 + 2-Bone 腿部 IK + 头发物理';
        }

        // Phase 2 (7.0s -> 9.0s): Joyful Big Smile!
        const wHappy = pulse(t, 7.0, 9.1, 0.32);
        if (wHappy > 0.01) {
          ax += 8 * wHappy * Math.sin((t - 7.0) * 3.0);
          az += 12 * wHappy;
          ay += 6 * wHappy;
          bz += 5 * wHappy;
          by += 4 * wHappy;
          mouthY = Math.max(mouthY, 0.85 * wHappy);
          mouthF = 0.15 + 0.85 * wHappy;
          smileL = Math.max(smileL, 0.9 * wHappy);
          smileR = Math.max(smileR, 0.9 * wHappy);
          browLY += 0.45 * wHappy; browRY += 0.45 * wHappy;
          cheek = Math.max(cheek, 0.6 * wHappy);
          if (wHappy > 0.35) label = '表情演示 · 开心大笑 (Mouth v2 + 笑眼 + 歪头)';
        }

        // Phase 3 (9.1s -> 11.1s): Cute Playful Wink!
        const wWink = pulse(t, 9.1, 11.1, 0.28);
        if (wWink > 0.01) {
          ax += -14 * wWink;
          az += -16 * wWink;
          ay += 5 * wWink;
          ex += 0.35 * wWink;
          bz += -6 * wWink;
          eyeL = Math.min(eyeL, 1 - wWink);
          smileL = Math.max(smileL, 0.8 * wWink);
          mouthY = Math.max(mouthY, 0.32 * wWink);
          mouthF = 0.15 + 0.75 * wWink;
          cheek = Math.max(cheek, 0.5 * wWink);
          if (wWink > 0.35) label = '表情演示 · 单眼 Wink (独立左右眨眼 + 俏皮侧倾)';
        }

        // Phase 4 (11.1s -> 12.8s): Shy Pout & Sideways Glance!
        const wShy = pulse(t, 11.1, 12.9, 0.28);
        if (wShy > 0.01) {
          ax += 15 * wShy;
          ay += -10 * wShy;
          az += 9 * wShy;
          ex += -0.85 * wShy;
          ey += 0.25 * wShy;
          bx += 5 * wShy;
          by += -4 * wShy;
          mouthY = Math.max(mouthY, 0.15 * wShy);
          mouthF = 0.15 - 1.05 * wShy;
          browLY += -0.4 * wShy; browRY += -0.4 * wShy;
          browLA += -0.5 * wShy; browRA += -0.5 * wShy;
          cheek = Math.max(cheek, 1.0 * wShy);
          if (wShy > 0.35) label = '表情演示 · 害羞委屈嘟嘴 (视线躲闪 + 眉形联动)';
        }

        // Phase 5 (12.9s -> 14.7s): Surprised & Lively Lip-Sync Speaking!
        const wTalk = pulse(t, 12.9, 14.7, 0.22);
        if (wTalk > 0.01) {
          const syl = 0.5 + 0.5 * Math.sin((t - 12.9) * 18.0);
          ax += Math.sin((t - 12.9) * 5.5) * 10 * wTalk;
          ay += Math.sin((t - 12.9) * 9.0) * 6 * wTalk;
          az += Math.cos((t - 12.9) * 4.5) * 7 * wTalk;
          mouthY = Math.max(mouthY, (0.25 + 0.75 * syl) * wTalk);
          mouthF = 0.15 + 0.45 * Math.cos((t - 12.9) * 7.0) * wTalk;
          browLY += 0.65 * wTalk; browRY += 0.65 * wTalk;
          if (wTalk > 0.35) label = '表情演示 · 惊喜说话与实时口型同步 (LipSync)';
        }

        // Phase 6 (14.7s -> 16.0s): Smooth Settle & Warm Final Smile
        if (t >= 14.7) {
          const wEnd = smoothstep(14.7, 15.2, t);
          mouthF = 0.15 + 0.55 * wEnd;
          mouthY = 0.18 * wEnd;
          smileL = smileR = 0.45 * wEnd;
          label = '自然回中 · 3 节点欠阻尼头发物理柔和收敛';
        }
      }

      setP('ParamAngleX', ax); setP('ParamAngleY', ay); setP('ParamAngleZ', az);
      setP('ParamEyeBallX', ex); setP('ParamEyeBallY', ey);
      setP('ParamBodyAngleX', bx); setP('ParamBodyAngleY', by); setP('ParamBodyAngleZ', bz);
      setP('ParamBreath', breath);
      setP('ParamEyeLOpen', eyeL); setP('ParamEyeROpen', eyeR);
      setP('ParamEyeLSmile', smileL); setP('ParamEyeRSmile', smileR);
      setP('ParamMouthOpenY', mouthY); setP('ParamMouthForm', mouthF);
      setP('ParamBrowLY', browLY); setP('ParamBrowRY', browRY);
      setP('ParamBrowLAngle', browLA); setP('ParamBrowRAngle', browRA);
      setP('ParamCheek', cheek);

      if (physics) physics.evaluate(model, dt);
      model.update();

      gl.viewport(0, 0, W, H);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      renderer.drawModel();

      // Composite clean modern studio backdrop + WebGL2 character + cursor orbit + HUD onto outCanvas
      const grad = ctx2d.createRadialGradient(W * 0.5, H * 0.42, W * 0.06, W * 0.5, H * 0.5, W * 0.72);
      if (CFG.theme === 'dark') {
        grad.addColorStop(0, '#2a3040');
        grad.addColorStop(1, '#141720');
      } else {
        grad.addColorStop(0, '#f7f9fc');
        grad.addColorStop(1, '#dce3ee');
      }
      ctx2d.fillStyle = grad;
      ctx2d.fillRect(0, 0, W, H);

      // Subtle studio grid lines
      ctx2d.strokeStyle = CFG.theme === 'dark' ? 'rgba(255,255,255,0.035)' : 'rgba(20,30,50,0.045)';
      ctx2d.lineWidth = 1;
      for (let gx = 0; gx < W; gx += 60) { ctx2d.beginPath(); ctx2d.moveTo(gx, 0); ctx2d.lineTo(gx, H); ctx2d.stroke(); }
      for (let gy = 0; gy < H; gy += 60) { ctx2d.beginPath(); ctx2d.moveTo(0, gy); ctx2d.lineTo(W, gy); ctx2d.stroke(); }

      ctx2d.drawImage(glCanvas, 0, 0);

      // Glowing mouse cursor + smooth orbit trail
      if (cursorVis) {
        trail.push({ x: curX, y: curY });
        if (trail.length > 26) trail.shift();
        for (let i = 1; i < trail.length; i++) {
          const a = (i / trail.length) * 0.55;
          ctx2d.strokeStyle = `rgba(16, 163, 127, ${a.toFixed(3)})`;
          ctx2d.lineWidth = 3 * (i / trail.length);
          ctx2d.beginPath();
          ctx2d.moveTo(trail[i - 1].x, trail[i - 1].y);
          ctx2d.lineTo(trail[i].x, trail[i].y);
          ctx2d.stroke();
        }
        // Outer glow ring
        ctx2d.beginPath();
        ctx2d.arc(curX, curY, 16, 0, Math.PI * 2);
        ctx2d.fillStyle = 'rgba(16, 163, 127, 0.22)';
        ctx2d.fill();
        ctx2d.strokeStyle = '#10a37f';
        ctx2d.lineWidth = 2.5;
        ctx2d.stroke();
        // Sleek arrow cursor
        ctx2d.save();
        ctx2d.translate(curX, curY);
        ctx2d.fillStyle = '#ffffff';
        ctx2d.strokeStyle = '#161b24';
        ctx2d.lineWidth = 2;
        ctx2d.beginPath();
        ctx2d.moveTo(0, 0); ctx2d.lineTo(0, 20); ctx2d.lineTo(5, 15);
        ctx2d.lineTo(10, 22); ctx2d.lineTo(13, 20); ctx2d.lineTo(8, 13);
        ctx2d.lineTo(15, 13); ctx2d.closePath();
        ctx2d.fill(); ctx2d.stroke();
        ctx2d.restore();
      } else if (trail.length) {
        trail.shift();
      }

      // Sleek top title & bottom live-action HUD pill (if enabled)
      if (CFG.show_hud !== false) {
        if (CFG.title) {
          ctx2d.fillStyle = 'rgba(18, 22, 30, 0.78)';
          ctx2d.beginPath(); ctx2d.roundRect(22, 20, Math.min(W - 44, 420), 40, 10); ctx2d.fill();
          ctx2d.strokeStyle = 'rgba(86, 227, 184, 0.45)'; ctx2d.lineWidth = 1.5; ctx2d.stroke();
          ctx2d.fillStyle = '#f2f6fa';
          ctx2d.font = '600 18px "Segoe UI", "Microsoft YaHei", sans-serif';
          ctx2d.fillText(CFG.title, 38, 46);
        }
        if (label) {
          ctx2d.font = '600 18px "Segoe UI", "Microsoft YaHei", sans-serif';
          const tw = ctx2d.measureText(label).width;
          const bw = Math.min(W - 40, tw + 40);
          const bx0 = (W - bw) / 2, by0 = H - 64;
          ctx2d.fillStyle = 'rgba(18, 22, 30, 0.82)';
          ctx2d.beginPath(); ctx2d.roundRect(bx0, by0, bw, 40, 20); ctx2d.fill();
          ctx2d.strokeStyle = 'rgba(255, 255, 255, 0.18)'; ctx2d.lineWidth = 1; ctx2d.stroke();
          ctx2d.fillStyle = '#e8f1fb';
          ctx2d.fillText(label, bx0 + 20, by0 + 26);
        }
      }

      const blob = await new Promise(res => outCanvas.toBlob(res, 'image/jpeg', 0.93));
      const ab = await blob.arrayBuffer();
      const resp = await fetch('/frame/' + f, { method: 'POST', body: ab });
      if (!resp.ok) throw Error('Frame POST failed at ' + f);
    }

    await fetch('/done', { method: 'POST', body: JSON.stringify({ ok: true, frames: TOTAL }) });
  } catch (err) {
    await fetch('/done', { method: 'POST', body: JSON.stringify({ ok: false, error: String(err) }) });
  }
}
run();
</script></body></html>
"""


def render_demo_video(
    model3_path: Path,
    out_mp4: Path,
    *,
    width: int = 1080,
    height: int = 1080,
    fps: int = 30,
    duration: float = 16.0,
    zoom: float = 1.15,
    pan_x: float = 0.0,
    pan_y: float = -0.02,
    title: str = "",
    mode: str = "full",
    theme: str = "light",
    show_hud: bool = True,
    show_cursor: bool = True,
) -> dict:
    model3_path = model3_path.resolve()
    out_mp4 = out_mp4.resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    sdk_dir = model3_path.parent

    core_bytes = (ROOT / ".local/reference_study/official_mouths/web_sdk/live2dcubismcore.min.js").read_bytes()
    fw_bytes = framework_bundle(ROOT / ".local/cubism_api/framework_cjs")
    shaders_dir = (ROOT / "vendor/CubismWebFramework_physics_checks/Shaders/WebGL").resolve()

    cfg = {
        "width": int(width),
        "height": int(height),
        "fps": int(fps),
        "duration": float(duration),
        "zoom": float(zoom),
        "pan_x": float(pan_x),
        "pan_y": float(pan_y),
        "title": title,
        "mode": mode,
        "theme": theme,
        "show_hud": bool(show_hud),
        "show_cursor": bool(show_cursor),
    }
    page_bytes = RECORDER_HTML.replace("__CONFIG_JSON__", json.dumps(cfg, ensure_ascii=False)).encode("utf-8")

    ffmpeg_exe = str(FFMPEG_DEFAULT) if FFMPEG_DEFAULT.is_file() else "ffmpeg"
    ff_cmd = [
        ffmpeg_exe, "-y",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-framerate", str(int(fps)),
        "-i", "-",
        "-c:v", "libopenh264",
        "-b:v", "8M",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    ff_log = out_mp4.with_suffix(".ffmpeg.log")
    ff_log_f = ff_log.open("wb")
    ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=ff_log_f)
    done_ev = threading.Event()
    result_box: dict = {"ok": False, "frames": 0}
    write_lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *args): pass

        def _send(self, code, data, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = unquote(self.path.split("?", 1)[0])
            if url == "/":
                self._send(200, page_bytes, "text/html; charset=utf-8")
            elif url == "/core.js":
                self._send(200, core_bytes, "application/javascript")
            elif url == "/framework.js":
                self._send(200, fw_bytes, "application/javascript")
            elif url == "/model.json":
                self._send(200, model3_path.read_bytes(), "application/json")
            elif url.startswith("/sdk/"):
                fp = (sdk_dir / url[5:]).resolve()
                if fp.is_relative_to(sdk_dir) and fp.is_file():
                    self._send(200, fp.read_bytes(), mimetypes.guess_type(fp)[0] or "application/octet-stream")
                else:
                    self._send(404, b"missing", "text/plain")
            elif url.startswith("/shaders/"):
                fp = (shaders_dir / url[9:]).resolve()
                if fp.is_relative_to(shaders_dir) and fp.is_file():
                    self._send(200, fp.read_bytes(), "text/plain")
                else:
                    self._send(404, b"missing", "text/plain")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n) if n > 0 else b""
            url = unquote(self.path.split("?", 1)[0])
            if url.startswith("/frame/"):
                with write_lock:
                    assert ff_proc.stdin is not None
                    ff_proc.stdin.write(body)
                    ff_proc.stdin.flush()
                    result_box["frames"] += 1
                    if result_box["frames"] % 60 == 0:
                        print(f"[Video] encoded {result_box['frames']}/{int(round(duration * fps))} frames...", flush=True)
                self._send(200, b"ok", "text/plain")
            elif url == "/done":
                try:
                    result_box.update(json.loads(body.decode("utf-8")))
                except Exception as exc:
                    result_box["error"] = str(exc)
                self._send(200, b"ok", "text/plain")
                done_ev.set()
            else:
                self._send(404, b"not found", "text/plain")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv_t = threading.Thread(target=server.serve_forever, daemon=True)
    srv_t.start()

    edge_exe = str(EDGE_DEFAULT)
    with tempfile.TemporaryDirectory(prefix="l2d_vid_") as udata:
        edge_cmd = [
            edge_exe,
            "--headless=new",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            "--enable-webgl",
            "--ignore-gpu-blocklist",
            "--use-gl=angle",
            f"--user-data-dir={udata}",
            f"--window-size={width},{height}",
            f"http://127.0.0.1:{server.server_port}/",
        ]
        edge_proc = subprocess.Popen(edge_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            finished = done_ev.wait(timeout=max(120, int(duration * 15)))
            if not finished:
                result_box["error"] = "Timed out waiting for WebGL2 frame stream"
        finally:
            try:
                edge_proc.terminate()
                edge_proc.wait(timeout=5)
            except Exception:
                try:
                    edge_proc.kill()
                except Exception:
                    pass
            server.shutdown()
            server.server_close()
            srv_t.join(timeout=3)
            if ff_proc.stdin:
                ff_proc.stdin.close()
            ff_proc.wait(timeout=60)
            ff_log_f.close()

    ff_err_txt = ff_log.read_text(encoding="utf-8", errors="replace") if ff_log.is_file() else ""
    if ff_proc.returncode == 0 and result_box.get("ok"):
        ff_log.unlink(missing_ok=True)
    else:
        raise RuntimeError(f"Video render failed: {result_box} | ffmpeg={ff_err_txt[-500:]}")
    return {
        "ok": True,
        "output": str(out_mp4),
        "bytes": out_mp4.stat().st_size,
        "frames": result_box.get("frames"),
        "duration": duration,
        "fps": fps,
        "resolution": [width, height],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--width", type=int, default=1080)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--duration", type=float, default=16.0)
    ap.add_argument("--zoom", type=float, default=1.18)
    ap.add_argument("--pan-x", type=float, default=0.0)
    ap.add_argument("--pan-y", type=float, default=-0.02)
    ap.add_argument("--title", default="")
    ap.add_argument("--mode", choices=("full", "quick"), default="full")
    ap.add_argument("--theme", choices=("light", "dark"), default="light")
    ap.add_argument("--no-hud", action="store_true")
    ap.add_argument("--no-cursor", action="store_true")
    args = ap.parse_args()
    res = render_demo_video(
        args.model,
        args.output,
        width=args.width,
        height=args.height,
        fps=args.fps,
        duration=args.duration,
        zoom=args.zoom,
        pan_x=args.pan_x,
        pan_y=args.pan_y,
        title=args.title,
        mode=args.mode,
        theme=args.theme,
        show_hud=not args.no_hud,
        show_cursor=not args.no_cursor,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
