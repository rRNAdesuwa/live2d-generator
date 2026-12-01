"""Build a crisp, upbeat 1080p promotional showcase video for Live2D Generator Studio.

Combines:
  - Synthesized 128 BPM upbeat synthwave/chiptune BGM + CMD typing SFX + wheelchair smash SFX
  - Act 1: Kinetic Hook Intro (1 Image -> Ultra-4K Live2D)
  - Act 2: Authentic Windows CMD (`./live2D generator`) showing git clone,
           Local GPU / HuggingFace L40S / Kaggle Free T4x2 deployment choices, and `python start.py`
  - Act 3: Real Web Studio UI + Portrait Conversion + LIVE Animated GPT Dragon Girl Wheelchair Mode
           smashing stretched ERRORs + SeeThrough 8-panel QA & Ultra-4K upgrade
  - Act 4: Real WebGL2 Cubism Core6/Framework Animated Multi-Character Showcase (Duo + 6-Char Live Grid)
  - Act 5: Sleek Open-Source CTA Outro

Encodes directly to H.264 MP4 + AAC stereo via Cubism's bundled ffmpeg.exe (`libopenh264`).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FFMPEG = Path(r"C:\Program Files\Live2D Cubism 5.3\tools\ffmpeg\ffmpeg.exe")
FONT_CN_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_CN_REG = r"C:\Windows\Fonts\msyh.ttc"
FONT_MONO = r"C:\Windows\Fonts\consola.ttf"
FONT_MONO_BOLD = r"C:\Windows\Fonts\consolab.ttf"

W, H, FPS = 1920, 1080, 30
TOTAL_DURATION = 56.0
TOTAL_FRAMES = int(round(TOTAL_DURATION * FPS))

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def get_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, size)
    return _FONT_CACHE[key]


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(t: float) -> float:
    t = clamp(t)
    return t * t * (3.0 - 2.0 * t)


# ─────────────────────────────────────────────────────────────────────────────
# Audio Synthesizer (128 BPM Uplifting Anime-Tech Synthwave + SFX)
# ─────────────────────────────────────────────────────────────────────────────
def synthesize_promo_audio(out_wav: Path, duration: float = TOTAL_DURATION, sr: int = 48000) -> Path:
    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float64) / sr
    L = np.zeros(n, dtype=np.float64)
    R = np.zeros(n, dtype=np.float64)

    bpm = 128.0
    beat = 60.0 / bpm
    step = beat / 4.0  # 16th note

    # Uplifting J-pop / anime-tech chord progression (Fmaj7 -> G6 -> Em7 -> Am9)
    chords = [
        [53, 57, 60, 64],  # Fmaj7
        [55, 59, 62, 64],  # G6
        [52, 55, 59, 62],  # Em7
        [57, 60, 64, 67],  # Am7
    ]
    bass_roots = [41, 43, 40, 45]  # F2, G2, E2, A2

    def midi_hz(m: float) -> float:
        return 440.0 * (2.0 ** ((m - 69.0) / 12.0))

    # 1. Warm sidechained synth pad (whole duration, softer during CMD act)
    n_bars = int(math.ceil(duration / (4.0 * beat)))
    for bar in range(n_bars):
        b0 = bar * 4.0 * beat
        b1 = min(duration, (bar + 1) * 4.0 * beat)
        i0, i1 = int(b0 * sr), int(b1 * sr)
        if i1 <= i0:
            continue
        seg_t = t[i0:i1]
        env = np.minimum(1.0, (seg_t - b0) / 0.08) * np.minimum(1.0, (b1 - seg_t) / 0.12)
        # Subtle sidechain pump on every quarter note
        beat_phase = ((seg_t % beat) / beat)
        duck = 0.55 + 0.45 * np.clip(beat_phase / 0.35, 0.0, 1.0)
        pad_l = np.zeros_like(seg_t)
        pad_r = np.zeros_like(seg_t)
        for m in chords[bar % 4]:
            hz = midi_hz(m)
            pad_l += 0.35 * np.sin(2 * np.pi * hz * seg_t) + 0.12 * np.sin(2 * np.pi * (hz * 2.003) * seg_t)
            pad_r += 0.35 * np.sin(2 * np.pi * (hz * 0.998) * seg_t) + 0.12 * np.sin(2 * np.pi * (hz * 1.997) * seg_t)
        L[i0:i1] += 0.11 * env * duck * pad_l
        R[i0:i1] += 0.11 * env * duck * pad_r

    # 2. Driving synth bass (8th notes) + sparkling 16th-note chiptune arpeggio
    n_steps = int(math.floor(duration / step))
    for s_idx in range(n_steps):
        st = s_idx * step
        bar = (s_idx // 16) % 4
        # Determine section energy
        in_cmd = 6.5 <= st < 18.0
        in_outro = st >= 51.5
        energy = 0.48 if in_cmd else (0.55 if in_outro else 1.0)

        # Bass on 8th notes
        if s_idx % 2 == 0:
            dur_n = step * 1.75
            i0, i1 = int(st * sr), min(n, int((st + dur_n) * sr))
            if i1 > i0:
                lt = np.arange(i1 - i0) / sr
                root = bass_roots[bar] + (12 if (s_idx % 4 == 2 and not in_cmd) else 0)
                hz = midi_hz(root)
                # Saw-ish warm bass
                sig = (0.65 * np.sin(2 * np.pi * hz * lt) + 0.28 * np.sin(4 * np.pi * hz * lt) + 0.12 * np.sin(6 * np.pi * hz * lt))
                env = np.exp(-lt * 6.5) * np.minimum(1.0, lt / 0.008)
                v = 0.17 * energy * env * sig
                L[i0:i1] += v
                R[i0:i1] += v

        # Sparkling arpeggio (bright square/triangle blend)
        if not in_outro and (s_idx % 2 == 0 or (st >= 19.0 and s_idx % 1 == 0)):
            chord = chords[bar]
            note = chord[(s_idx + (s_idx // 4)) % len(chord)] + 12
            if st >= 31.0 and s_idx % 8 == 6:
                note += 12
            dur_n = step * 0.85
            i0, i1 = int(st * sr), min(n, int((st + dur_n) * sr))
            if i1 > i0:
                lt = np.arange(i1 - i0) / sr
                hz = midi_hz(note)
                # Soft chiptune pulse + sine sparkle
                sq = np.sign(np.sin(2 * np.pi * hz * lt)) * 0.25 + np.sin(2 * np.pi * hz * lt) * 0.75
                env = np.exp(-lt * 11.0) * np.minimum(1.0, lt / 0.005)
                pan = 0.5 + 0.28 * math.sin(s_idx * 0.7)
                amp = (0.045 if in_cmd else 0.085) * env * sq
                L[i0:i1] += amp * (1.0 - pan) * 1.4
                R[i0:i1] += amp * pan * 1.4

        # Kick on every beat (0, 4, 8, 12)
        if s_idx % 4 == 0 and not in_outro:
            i0, i1 = int(st * sr), min(n, int((st + 0.18) * sr))
            if i1 > i0:
                lt = np.arange(i1 - i0) / sr
                freq = 145.0 * np.exp(-lt * 26.0) + 46.0
                phase = 2.0 * np.pi * np.cumsum(freq) / sr
                env = np.exp(-lt * 16.0)
                k = 0.30 * (0.55 if in_cmd else 1.0) * env * np.sin(phase)
                L[i0:i1] += k
                R[i0:i1] += k

        # Crisp snare/clap on beats 2 and 4 (4, 12)
        if s_idx % 8 == 4 and not in_cmd and not in_outro:
            i0, i1 = int(st * sr), min(n, int((st + 0.14) * sr))
            if i1 > i0:
                lt = np.arange(i1 - i0) / sr
                rng = np.random.default_rng(1000 + s_idx)
                noise = rng.standard_normal(i1 - i0)
                env = np.exp(-lt * 24.0)
                body = np.sin(2 * np.pi * 200.0 * lt) * np.exp(-lt * 32.0)
                sn = 0.14 * (noise * env * 0.75 + body * 0.5)
                L[i0:i1] += sn
                R[i0:i1] += sn

        # Hi-hat on off-beats
        if s_idx % 2 == 1 and not in_outro:
            i0, i1 = int(st * sr), min(n, int((st + 0.045) * sr))
            if i1 > i0:
                lt = np.arange(i1 - i0) / sr
                rng = np.random.default_rng(5000 + s_idx)
                noise = rng.standard_normal(i1 - i0)
                # simple high-pass via diff
                hp = np.diff(noise, prepend=0.0)
                env = np.exp(-lt * 65.0)
                hh = (0.028 if in_cmd else 0.045) * env * hp
                L[i0:i1] += hh
                R[i0:i1] += hh

    # 3. Mechanical keyboard typing SFX during CMD Act 2 (t=7.0..10.2, t=11.0..12.2, t=15.0..16.2)
    rng_sfx = np.random.default_rng(42)
    for t_start, t_end, interval in [(7.0, 10.0, 0.065), (10.8, 11.9, 0.07), (15.0, 16.0, 0.07)]:
        cur = t_start
        while cur < t_end:
            i0, i1 = int(cur * sr), min(n, int((cur + 0.025) * sr))
            if i1 > i0:
                lt = np.arange(i1 - i0) / sr
                click = (
                    0.5 * np.sin(2 * np.pi * (1800 + rng_sfx.uniform(-300, 300)) * lt)
                    + 0.5 * rng_sfx.standard_normal(i1 - i0)
                ) * np.exp(-lt * 160.0)
                L[i0:i1] += 0.16 * click
                R[i0:i1] += 0.16 * click
            cur += interval + rng_sfx.uniform(-0.012, 0.018)

    # 4. Arcade Wheelchair SMASH SFX during mini-game segment (t=24.2, 25.3, 26.4)
    for smash_t in [24.0, 25.1, 26.2]:
        i0, i1 = int(smash_t * sr), min(n, int((smash_t + 0.22) * sr))
        if i1 > i0:
            lt = np.arange(i1 - i0) / sr
            sweep = np.sin(2 * np.pi * (620.0 + 980.0 * lt * 4.0) * lt) * np.exp(-lt * 14.0)
            crunch = rng_sfx.standard_normal(i1 - i0) * np.exp(-lt * 35.0) * 0.35
            L[i0:i1] += 0.22 * (sweep + crunch)
            R[i0:i1] += 0.22 * (sweep + crunch)

    # Smooth fade-in and fade-out + soft limiter
    fade_in = np.minimum(1.0, t / 0.6)
    fade_out = np.minimum(1.0, np.maximum(0.0, (duration - t) / 1.8))
    L = np.tanh(L * fade_in * fade_out * 1.15) * 0.88
    R = np.tanh(R * fade_in * fade_out * 1.15) * 0.88

    stereo = np.stack([L, R], axis=-1)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return out_wav


# ─────────────────────────────────────────────────────────────────────────────
# Background & Drawing Helpers
# ─────────────────────────────────────────────────────────────────────────────
def make_cyber_bg() -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx, ny = xx / W, yy / H
    # Deep studio slate + subtle cyan & violet ambient radial glows
    r = 14.0 + 18.0 * np.exp(-((nx - 0.82) ** 2 + (ny - 0.22) ** 2) / 0.16) + 12.0 * np.exp(-((nx - 0.18) ** 2 + (ny - 0.78) ** 2) / 0.18)
    g = 17.0 + 24.0 * np.exp(-((nx - 0.18) ** 2 + (ny - 0.78) ** 2) / 0.18) + 10.0 * np.exp(-((nx - 0.82) ** 2 + (ny - 0.22) ** 2) / 0.16)
    b = 26.0 + 40.0 * np.exp(-((nx - 0.82) ** 2 + (ny - 0.22) ** 2) / 0.16) + 36.0 * np.exp(-((nx - 0.18) ** 2 + (ny - 0.78) ** 2) / 0.18)
    bg = np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)
    # Subtle dot grid every 48px
    bg[24::48, 24::48] = np.minimum(255, bg[24::48, 24::48].astype(np.int16) + 18).astype(np.uint8)
    return bg


def draw_rounded_panel(draw: ImageDraw.ImageDraw, xy, radius: int, fill, outline=None, width: int = 2):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def paste_fit(dst: Image.Image, src: Image.Image, box: tuple[int, int, int, int], pad: int = 0, radius: int = 0):
    x0, y0, x1, y1 = box
    bw, bh = max(1, x1 - x0 - 2 * pad), max(1, y1 - y0 - 2 * pad)
    im = src.copy()
    im.thumbnail((bw, bh), Image.Resampling.LANCZOS)
    ox = x0 + pad + (bw - im.width) // 2
    oy = y0 + pad + (bh - im.height) // 2
    if im.mode == "RGBA":
        dst.paste(im, (ox, oy), im)
    else:
        dst.paste(im, (ox, oy))
    return (ox, oy, ox + im.width, oy + im.height)


def load_rgba_clean(path: Path, bg_rgb=(235, 240, 248)) -> Image.Image:
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (*bg_rgb, 255))
    bg.alpha_composite(im)
    return bg.convert("RGB")


# ─────────────────────────────────────────────────────────────────────────────
# Pixel-Art GPT Dragon Girl Wheelchair Mode Renderer (Act 3 Mini-Game!)
# ─────────────────────────────────────────────────────────────────────────────
DRAGON_WC_ROWS = [
    "....OO...OO......",
    "...OYYO.OYYO.....",
    "..OYYYYYYYYYO....",
    "..OYBYYYYYBYO....",
    "..OYYPYYYPYYO....",
    "...OYYYYYYYO.....",
    "..OCCCCCCCCCO....",
    ".OCCWWWWWWWCCO...",
    ".OC.OCCCCCO.O....",
    ".OO.OGGGGGO.OO...",
    "....OSSSSSO..O...",
    "...O.OOOOO.O.O...",
    "..O..O.W.O..O....",
    "...OO.....OO.....",
]
PALETTE = {
    "O": (20, 24, 34),
    "Y": (255, 214, 102),   # Dragon blonde/gold hair & horns
    "B": (42, 48, 72),      # Eyes
    "P": (255, 138, 165),   # Blush
    "C": (94, 234, 212),    # Cyan GPT dragon hoodie
    "W": (244, 248, 255),   # White trim/wheel spokes
    "G": (148, 163, 184),   # Wheelchair metal
    "S": (56, 189, 248),    # Turbo booster
}


def draw_pixel_minigame(canvas: Image.Image, box: tuple[int, int, int, int], local_t: float):
    x0, y0, x1, y1 = box
    draw = ImageDraw.Draw(canvas)
    draw_rounded_panel(draw, box, 20, fill=(14, 18, 28), outline=(56, 189, 248), width=3)

    # Top bar inside mini-game
    f_hdr = get_font(FONT_CN_BOLD, 24)
    f_mono = get_font(FONT_MONO_BOLD, 22)
    draw.text((x0 + 26, y0 + 18), "[MINI-GAME] 龙娘像素小游戏 · 等待拆层不无聊！", font=f_hdr, fill=(240, 246, 255))
    draw_rounded_panel(draw, (x1 - 335, y0 + 12, x1 - 22, y0 + 52), 12, fill=(245, 158, 11), outline=(254, 243, 199), width=2)
    draw.text((x1 - 318, y0 + 20), "★ 轮椅模式 ON · 全创飞!", font=get_font(FONT_CN_BOLD, 20), fill=(18, 20, 28))

    # Ground line
    gy = y1 - 82
    draw.line([(x0 + 24, gy), (x1 - 24, gy)], fill=(71, 85, 105), width=4)
    # Scrolling pixel dashes on ground
    offset = int(local_t * 520) % 48
    for gx in range(x0 + 36 - offset, x1 - 36, 48):
        if gx > x0 + 24:
            draw.rectangle([gx, gy + 10, min(gx + 18, x1 - 30), gy + 15], fill=(51, 65, 85))

    # Screen shake near smash times (local_t around 0.8, 1.9, 3.0)
    smash_times = [0.8, 1.9, 3.0]
    shake_x, shake_y = 0, 0
    score = 120
    for st in smash_times:
        if local_t >= st:
            score += 50
            dt = local_t - st
            if dt < 0.22:
                mag = int((1.0 - dt / 0.22) * 10)
                shake_x += int(math.sin(dt * 95) * mag)
                shake_y += int(math.cos(dt * 80) * mag)

    draw.text((x0 + 28, y0 + 62), f"SCORE {score:05d}   COMBO x{1 + sum(1 for st in smash_times if local_t >= st)}", font=f_mono, fill=(94, 234, 212))

    # Dragon girl in wheelchair (scaled 7x crisp pixel art!)
    px = 7
    dx = x0 + 145 + shake_x
    dy = gy - len(DRAGON_WC_ROWS) * px + int(math.sin(local_t * 24) * 2) + shake_y
    # Speed flame trail behind wheelchair
    for k in range(5):
        fl_w = 24 + k * 14 + int(math.sin(local_t * 40 + k) * 8)
        draw.rectangle([dx - fl_w - 8, dy + 56 + k * 7, dx - 6, dy + 61 + k * 7],
                       fill=(251, 146, 60) if k % 2 == 0 else (56, 189, 248))
    for r_i, row in enumerate(DRAGON_WC_ROWS):
        for c_i, ch in enumerate(row):
            if ch in PALETTE:
                draw.rectangle([dx + c_i * px, dy + r_i * px, dx + (c_i + 1) * px - 1, dy + (r_i + 1) * px - 1], fill=PALETTE[ch])

    # Stretched ERROR obstacles — approaching before smash_t, then tumbling off-screen after smash_t!
    f_err = get_font(FONT_MONO_BOLD, 34)
    for idx, st in enumerate(smash_times):
        dt = local_t - st
        if -1.4 <= dt < 0.0:
            ex = int(dx + 120 + (-dt) * 560)
            ey = gy - (125 if idx % 2 == 0 else 155)
            ew = 62 if idx % 2 == 0 else 175
            eh = 125 if idx % 2 == 0 else 54
            if x0 + 30 < ex < x1 - ew - 20:
                draw.rectangle([ex, ey, ex + ew, ey + eh], fill=(220, 38, 38), outline=(254, 202, 202), width=3)
                if idx % 2 == 0:
                    for ci, ch in enumerate("ERROR"):
                        draw.text((ex + 18, ey + 6 + ci * 22), ch, font=get_font(FONT_MONO_BOLD, 22), fill=(255, 255, 255))
                else:
                    draw.text((ex + 14, ey + 10), "E R R O R", font=get_font(FONT_MONO_BOLD, 28), fill=(255, 255, 255))
        elif 0.0 <= dt < 0.85:
            # Launched tumbling upward & right!
            ex = int(dx + 120 + dt * 980)
            ey = int(gy - 110 - dt * 520 + 680 * dt * dt)
            if x0 + 20 < ex < x1 - 40 and y0 + 50 < ey < y1 - 30:
                draw.rectangle([ex, ey, ex + 115, ey + 44], fill=(239, 68, 68), outline=(254, 240, 138), width=3)
                draw.text((ex + 10, ey + 8), "ERROR!", font=get_font(FONT_MONO_BOLD, 24), fill=(255, 255, 255))
                # Sparks + "+50"
                draw.text((dx + 135, dy - 26 - int(dt * 80)), "+50 SMASH!", font=get_font(FONT_MONO_BOLD, 26), fill=(250, 204, 21))
                for sp in range(7):
                    ang = sp * 0.9 + dt * 8
                    sx = int(dx + 125 + math.cos(ang) * dt * 220)
                    sy = int(dy + 40 + math.sin(ang) * dt * 180)
                    draw.rectangle([sx, sy, sx + 9, sy + 9], fill=(253, 224, 71) if sp % 2 == 0 else (56, 189, 248))


# ─────────────────────────────────────────────────────────────────────────────
# Video Reader Helper (Loops smoothly if needed)
# ─────────────────────────────────────────────────────────────────────────────
class ClipReader:
    def __init__(self, path: Path):
        self.path = path
        self.frames: list[Image.Image] = []
        if path.is_file():
            cap = cv2.VideoCapture(str(path))
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                self.frames.append(Image.fromarray(rgb))
            cap.release()

    def get(self, idx: int) -> Image.Image | None:
        if not self.frames:
            return None
        return self.frames[idx % len(self.frames)]


# ─────────────────────────────────────────────────────────────────────────────
# Main Promo Builder
# ─────────────────────────────────────────────────────────────────────────────
def build_promo(out_mp4: Path, clips_dir: Path, ui_dir: Path) -> None:
    print("[Promo] Preloading assets & synthesizing 128 BPM synthwave BGM + SFX...", flush=True)
    bg_arr = make_cyber_bg()
    bg_img = Image.fromarray(bg_arr)

    wav_path = out_mp4.with_suffix(".bgm.wav")
    synthesize_promo_audio(wav_path, duration=TOTAL_DURATION)

    # Load real workspace assets
    ws = ROOT / "workspace"
    char_defs = [
        ("char_1201_001519", "可乐鸡 · Ultra-4K"),
        ("promo_01_uniform", "学院制服少女"),
        ("promo_02_cape", "紫发披风战靴"),
        ("promo_03_gothic", "哥特背带裙"),
        ("promo_04_silver_maid", "银发蕾丝女仆"),
        ("promo_05_blonde_maid", "金发双马尾女仆"),
    ]
    portraits: dict[str, Image.Image] = {}
    qa_sheets: dict[str, Image.Image] = {}
    clips: dict[str, ClipReader] = {}

    for cid, _ in char_defs + [("witch_anime_20261201", "白发魔女帽·精绘版"), ("witch_reset_20261201", "白发魔女帽")]:
        q_p = ws / cid / "raw/generated/base_open/a02/qwen.png"
        if not q_p.is_file():
            q_p = ws / cid / "raw/generated/base_open/a01/qwen.png"
        if q_p.is_file():
            portraits[cid] = load_rgba_clean(q_p, bg_rgb=(236, 240, 248))
        qa_p = ws / cid / "raw/splited/base_open/a02/split_qa_sheet.png"
        if not qa_p.is_file():
            qa_p = ws / cid / "raw/splited/base_open/a01/split_qa_sheet.png"
        if qa_p.is_file():
            qa_sheets[cid] = Image.open(qa_p).convert("RGB")
        clip_p = clips_dir / f"{cid}_clip.mp4"
        if clip_p.is_file():
            print(f"  Loading WebGL2 clip: {clip_p.name}", flush=True)
            clips[cid] = ClipReader(clip_p)

    # Also load full demo clip for char_1201_001519 if clip not separate
    full_cola = ROOT / "output/videos/char_1201_001519_mouse_expressions_demo.mp4"
    if "char_1201_001519" not in clips and full_cola.is_file():
        print(f"  Loading full demo clip: {full_cola.name}", flush=True)
        clips["char_1201_001519"] = ClipReader(full_cola)

    ui_studio = Image.open(ui_dir / "ui_studio_main.png").convert("RGB") if (ui_dir / "ui_studio_main.png").is_file() else None
    ui_backends = Image.open(ui_dir / "ui_setup_backends.png").convert("RGB") if (ui_dir / "ui_setup_backends.png").is_file() else None

    # Preload input reference images (from workspace raw/config/qwen_reference.png)
    ref_imgs: dict[str, Image.Image] = {}
    for cid in ["promo_03_gothic", "promo_04_silver_maid"]:
        for rel in ["raw/config/qwen_reference.png", "raw/config/reference.jpg", "raw/config/reference.png"]:
            rp = ws / cid / rel
            if rp.is_file():
                ref_imgs[cid] = load_rgba_clean(rp, bg_rgb=(245, 247, 252))
                break

    # Start FFmpeg muxing rawvideo + synthesized WAV directly into H.264 + AAC MP4
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ff_log = out_mp4.with_suffix(".ffmpeg.log").open("wb")
    cmd = [
        str(FFMPEG), "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libopenh264", "-b:v", "11M", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    print(f"[Promo] Launching FFmpeg -> {out_mp4} ({TOTAL_FRAMES} frames @ {FPS}fps)...", flush=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=ff_log)
    assert proc.stdin is not None

    # Pre-fetch fonts
    f_title = get_font(FONT_CN_BOLD, 74)
    f_sub = get_font(FONT_CN_REG, 34)
    f_h2 = get_font(FONT_CN_BOLD, 46)
    f_h3 = get_font(FONT_CN_BOLD, 30)
    f_body = get_font(FONT_CN_REG, 24)
    f_pill = get_font(FONT_CN_BOLD, 22)
    f_cmd = get_font(FONT_MONO, 26)
    f_cmd_b = get_font(FONT_MONO_BOLD, 26)
    f_cmd_sm = get_font(FONT_MONO, 22)

    def draw_top_badge(draw, text: str, accent=(56, 189, 248)):
        draw_rounded_panel(draw, (64, 38, 64 + max(340, len(text) * 26), 88), 24, fill=(18, 24, 38), outline=accent, width=2)
        draw.ellipse([82, 56, 96, 70], fill=accent)
        draw.text((108, 49), text, font=f_pill, fill=(238, 244, 255))

    def draw_progress_bar(draw, frame_idx: int):
        pct = frame_idx / max(1, TOTAL_FRAMES - 1)
        draw.rectangle([0, H - 6, W, H], fill=(22, 28, 42))
        draw.rectangle([0, H - 6, int(W * pct), H], fill=(56, 189, 248))

    for f in range(TOTAL_FRAMES):
        t = f / FPS
        frame = bg_img.copy()
        draw = ImageDraw.Draw(frame)

        # Animated neon corner accent lines
        pulse_a = int(120 + 60 * math.sin(t * 3.0))
        draw.line([(0, 0), (W, 0)], fill=(56, 189, 248), width=4)

        # ═══════════════════════════════════════════════════════════════════
        # ACT 1 (0.0s - 6.5s): Kinetic Hook Intro
        # ═══════════════════════════════════════════════════════════════════
        if t < 6.5:
            p = ease_out_cubic(t / 0.9)
            # Left kinetic headline
            ox = int((1.0 - p) * -90)
            draw_rounded_panel(draw, (90 + ox, 150, 490 + ox, 200), 25, fill=(22, 34, 52), outline=(56, 189, 248), width=2)
            draw.text((116 + ox, 161), "OPEN-SOURCE · LIVE2D AI PIPELINE", font=get_font(FONT_MONO_BOLD, 19), fill=(94, 234, 212))

            draw.text((90 + ox, 232), "1 张角色原画", font=f_title, fill=(248, 250, 252))
            draw.text((90 + ox, 326), "一键自动生成", font=f_title, fill=(56, 189, 248))
            draw.text((90 + ox, 420), "Ultra-4K 可动 Live2D", font=f_title, fill=(192, 132, 252))

            draw.text((92 + ox, 535), "原生正交重绘 · SeeThrough V3 拆层 · 方案 1 4K 升清", font=f_sub, fill=(195, 208, 228))
            draw.text((92 + ox, 585), "Cubism 5.3 原生绑定 · 2-Bone 腿部 IK · 3 节点物理 · LLM 驱动", font=f_sub, fill=(156, 174, 200))

            # 3 feature chips
            chips = [
                ("本机 GPU 免费", (52, 211, 153)),
                ("HF L40S 推完即停", (251, 191, 36)),
                ("Kaggle 免费双 T4", (56, 189, 248)),
            ]
            cx = 92 + ox
            for idx_c, (label, col) in enumerate(chips):
                cp = ease_out_cubic((t - 0.5 - idx_c * 0.18) / 0.45)
                if cp > 0.02:
                    cy = int(680 + (1.0 - cp) * 40)
                    w_c = 255
                    draw_rounded_panel(draw, (cx, cy, cx + w_c, cy + 56), 16, fill=(20, 28, 44), outline=col, width=2)
                    draw.text((cx + 22, cy + 14), label, font=get_font(FONT_CN_BOLD, 22), fill=col)
                    cx += w_c + 18

            # Right live animated preview card (char_1201_001519 moving live!)
            rp = ease_out_cubic((t - 0.25) / 0.8)
            rx0 = int(1120 + (1.0 - rp) * 160)
            card_box = (rx0, 110, rx0 + 710, 950)
            draw_rounded_panel(draw, card_box, 28, fill=(24, 30, 44), outline=(56, 189, 248), width=3)
            c_im = clips.get("char_1201_001519").get(f + 60) if "char_1201_001519" in clips else portraits.get("char_1201_001519")
            if c_im is not None:
                paste_fit(frame, c_im, card_box, pad=18)
            draw_rounded_panel(draw, (rx0 + 24, 886, rx0 + 440, 932), 16, fill=(14, 20, 32), outline=(94, 234, 212), width=2)
            draw.text((rx0 + 42, 896), "LIVE · Cubism Core6 实时物理渲染", font=get_font(FONT_CN_BOLD, 20), fill=(94, 234, 212))

        # ═══════════════════════════════════════════════════════════════════
        # ACT 2 (6.5s - 19.0s): Realistic Windows CMD + 3 Deployment Paths
        # ═══════════════════════════════════════════════════════════════════
        elif t < 19.0:
            lt = t - 6.5
            draw_top_badge(draw, "STEP 01 · 极速部署 · 本机 / HuggingFace / Kaggle 自由切换", accent=(52, 211, 153))

            # Authentic Windows 11 CMD window!
            cmd_x0, cmd_y0, cmd_x1, cmd_y1 = 80, 118, 1260, 990
            # Drop shadow
            draw_rounded_panel(draw, (cmd_x0 + 10, cmd_y0 + 12, cmd_x1 + 10, cmd_y1 + 12), 14, fill=(6, 8, 14))
            # Outer window frame
            draw_rounded_panel(draw, (cmd_x0, cmd_y0, cmd_x1, cmd_y1), 14, fill=(12, 12, 14), outline=(72, 82, 102), width=2)
            # Titlebar
            draw.rounded_rectangle((cmd_x0, cmd_y0, cmd_x1, cmd_y0 + 46), radius=14, fill=(32, 34, 42))
            draw.rectangle((cmd_x0, cmd_y0 + 28, cmd_x1, cmd_y0 + 46), fill=(32, 34, 42))
            # CMD icon + title
            draw.rectangle((cmd_x0 + 16, cmd_y0 + 12, cmd_x0 + 38, cmd_y0 + 34), fill=(12, 12, 14), outline=(200, 210, 225), width=2)
            draw.text((cmd_x0 + 19, cmd_y0 + 13), ">_", font=get_font(FONT_MONO_BOLD, 14), fill=(240, 244, 255))
            draw.text((cmd_x0 + 50, cmd_y0 + 12), r"命令提示符 - C:\Windows\system32\cmd.exe  [./live2D generator]", font=get_font(FONT_CN_REG, 19), fill=(226, 232, 240))
            # Window controls (min / max / close)
            draw.line([(cmd_x1 - 118, cmd_y0 + 24), (cmd_x1 - 104, cmd_y0 + 24)], fill=(200, 206, 218), width=2)
            draw.rectangle([(cmd_x1 - 78, cmd_y0 + 16), (cmd_x1 - 64, cmd_y0 + 30)], outline=(200, 206, 218), width=2)
            draw.line([(cmd_x1 - 36, cmd_y0 + 16), (cmd_x1 - 22, cmd_y0 + 30)], fill=(239, 68, 68), width=2)
            draw.line([(cmd_x1 - 22, cmd_y0 + 16), (cmd_x1 - 36, cmd_y0 + 30)], fill=(239, 68, 68), width=2)

            # Terminal content lines with realistic typing animation
            cy = cmd_y0 + 66
            cx = cmd_x0 + 26
            line_h = 34
            draw.text((cx, cy), "Microsoft Windows [Version 10.0.26100.3476]", font=f_cmd_sm, fill=(180, 186, 198)); cy += 28
            draw.text((cx, cy), "(c) Microsoft Corporation. All rights reserved.", font=f_cmd_sm, fill=(150, 158, 172)); cy += 38

            # Command 1: git clone (lt = 0.4 .. 3.4)
            cmd1 = 'git clone https://github.com/rRNAdesuwa/live2d-generator.git "live2D generator"'
            n1 = int(clamp((lt - 0.4) / 2.6) * len(cmd1))
            draw.text((cx, cy), r"E:\work> ", font=f_cmd_b, fill=(94, 234, 212))
            draw.text((cx + 132, cy), cmd1[:n1] + ("█" if 0.3 <= lt < 3.1 and int(lt * 8) % 2 == 0 else ""), font=f_cmd_sm, fill=(248, 250, 252))
            cy += line_h

            if lt >= 3.1:
                draw.text((cx, cy), "Cloning into 'live2D generator'...", font=f_cmd_sm, fill=(195, 205, 220)); cy += 28
            if lt >= 3.5:
                pct_clone = int(clamp((lt - 3.5) / 0.8) * 100)
                draw.text((cx, cy), f"Receiving objects: {pct_clone:3d}% (1842/1842), 14.82 MiB | 18.6 MiB/s, done.", font=f_cmd_sm, fill=(134, 239, 172)); cy += 34

            # Command 2: cd "./live2D generator" (lt = 4.3 .. 5.5)
            if lt >= 4.2:
                cmd2 = 'cd "./live2D generator"'
                n2 = int(clamp((lt - 4.3) / 1.0) * len(cmd2))
                draw.text((cx, cy), r"E:\work> ", font=f_cmd_b, fill=(94, 234, 212))
                draw.text((cx + 132, cy), cmd2[:n2] + ("█" if 4.2 <= lt < 5.5 and int(lt * 8) % 2 == 0 else ""), font=f_cmd_sm, fill=(248, 250, 252))
                cy += 40

            # Deployment info readout in CMD (lt >= 5.6)
            if lt >= 5.6:
                draw.text((cx, cy), "# 三种算力部署方式 · 按需自由切换:", font=get_font(FONT_CN_BOLD, 21), fill=(251, 191, 36)); cy += 32
                draw.text((cx, cy), "  [1] Local GPU   : 本机 RTX 显卡免费直跑 ComfyUI + SeeThrough", font=get_font(FONT_CN_REG, 20), fill=(134, 239, 172)); cy += 30
                draw.text((cx, cy), "  [2] HuggingFace : 专享 1x L40S 48GB · 推完自动暂停计费归零", font=get_font(FONT_CN_REG, 20), fill=(253, 224, 71)); cy += 30
                draw.text((cx, cy), "  [3] Kaggle GPU  : 免费云端 T4 x2 (32GB) · 每周 30h 零显卡启动!", font=get_font(FONT_CN_REG, 20), fill=(56, 189, 248)); cy += 42

            # Command 3: python start.py (lt = 8.4 .. 9.6)
            if lt >= 8.3:
                cmd3 = "python start.py"
                n3 = int(clamp((lt - 8.4) / 1.0) * len(cmd3))
                draw.text((cx, cy), r"E:\work\live2D generator> ", font=f_cmd_b, fill=(94, 234, 212))
                draw.text((cx + 382, cy), cmd3[:n3] + ("█" if 8.3 <= lt < 9.7 and int(lt * 8) % 2 == 0 else ""), font=f_cmd_b, fill=(255, 255, 255))
                cy += 42

            # Live startup logs of python start.py (lt >= 9.7)
            startup_logs = [
                (9.7,  "[Start]  [OK] Frozen docs verified (AGENTS / TOOL / LAYER / RIGGING)", (134, 239, 172)),
                (10.0, "[Start]  [OK] Local ComfyUI + SeeThrough V3 + Cubism 5.3 Bridge READY", (134, 239, 172)),
                (10.3, "[Start]  [OK] Compute Backends: Local GPU | HF L40S | Kaggle T4x2", (56, 189, 248)),
                (10.6, "[Start]  [OK] Breakpoint Resume + Dragon Girl Mini-Game Loaded", (192, 132, 252)),
                (11.0, "[Studio] >>> Web Studio Live -> http://127.0.0.1:8765  (Opening Browser...)", (250, 204, 21)),
            ]
            for st_log, msg, col in startup_logs:
                if lt >= st_log:
                    draw.text((cx, cy), msg, font=f_cmd_sm, fill=col)
                    cy += 32

            # Right side: 3 Animated Deployment Cards sliding in!
            cards = [
                ("01 · 本机 GPU 免费部署", "RTX 12GB/16GB+ 一键直跑", "ComfyUI Qwen 2.1 + SeeThrough V3\n零云端费用 · 隐私完全本地", (52, 211, 153), 5.6),
                ("02 · Hugging Face L40S", "48GB 专享高速算力", "一键部署 Space · 严禁 ZeroGPU\n推理结束自动暂停 · 空闲计费 $0", (251, 191, 36), 6.4),
                ("03 · Kaggle 免费双 T4", "无显卡也能白嫖 32GB 显存!", "5 格 Notebook 一键拉起隧道\n每周 30 小时免费云端 GPU 拆层", (56, 189, 248), 7.2),
            ]
            for idx_c, (title_c, sub_c, desc_c, col, appear_t) in enumerate(cards):
                cp = ease_out_cubic((lt - appear_t) / 0.55)
                if cp > 0.01:
                    rx = int(1295 + (1.0 - cp) * 260)
                    ry = 128 + idx_c * 290
                    box_c = (rx, ry, rx + 555, ry + 262)
                    highlight = (lt >= 10.2 and idx_c == 2) or (7.2 <= lt < 8.4 and idx_c == 2)
                    draw_rounded_panel(draw, box_c, 22, fill=(22, 28, 44), outline=col, width=4 if highlight else 2)
                    draw.rectangle((rx + 24, ry + 22, rx + 32, ry + 64), fill=col)
                    draw.text((rx + 46, ry + 20), title_c, font=get_font(FONT_CN_BOLD, 29), fill=(248, 250, 252))
                    draw.text((rx + 46, ry + 62), sub_c, font=get_font(FONT_CN_BOLD, 22), fill=col)
                    for li, dl in enumerate(desc_c.split("\n")):
                        draw.text((rx + 46, ry + 114 + li * 38), dl, font=get_font(FONT_CN_REG, 22), fill=(195, 208, 228))
                    # Bottom badge
                    draw_rounded_panel(draw, (rx + 46, ry + 204, rx + 275, ry + 242), 12, fill=(14, 20, 32), outline=col, width=1)
                    draw.text((rx + 62, ry + 212), "★ Web 界面下拉即选", font=get_font(FONT_CN_BOLD, 18), fill=col)

        # ═══════════════════════════════════════════════════════════════════
        # ACT 3 (19.0s - 31.5s): Web Studio Workflow + Mini-Game + 8-Panel QA
        # ═══════════════════════════════════════════════════════════════════
        elif t < 31.5:
            lt = t - 19.0
            if lt < 4.2:
                # Sub-scene 3A: Real Web Studio UI + Input -> Orthographic Portrait
                draw_top_badge(draw, "STEP 02 · 拖入单图 · 自动生成 1792 档正交正面立绘 + 断点续跑", accent=(56, 189, 248))
                if ui_backends is not None:
                    # Show crisp Web Studio UI on left
                    ui_box = (64, 112, 1210, 815)
                    draw_rounded_panel(draw, ui_box, 20, fill=(16, 20, 30), outline=(56, 189, 248), width=3)
                    paste_fit(frame, ui_backends, ui_box, pad=10)
                    # Callout tag pointing to compute backend selector
                    draw_rounded_panel(draw, (86, 838, 1210, 995), 20, fill=(20, 26, 40), outline=(94, 234, 212), width=2)
                    draw.text((114, 858), "★ 全自动深色 Web Studio 工作台", font=f_h3, fill=(248, 250, 252))
                    draw.text((114, 904), "• 支持刷新网页自动断点续跑，任务永不丢失   • 下拉一键切换 Local / HF L40S / Kaggle 免费双 T4", font=f_body, fill=(190, 206, 228))
                    draw.text((114, 944), "• 角色生图后自动 4 格特写质检（左右手严格五指、双脚齐平），用户满意即放行", font=f_body, fill=(156, 174, 200))

                # Right side: Reference -> Frontal Portrait before/after card!
                rp = ease_out_cubic(lt / 0.6)
                rx0 = int(1242 + (1.0 - rp) * 80)
                draw_rounded_panel(draw, (rx0, 112, rx0 + 615, 995), 24, fill=(22, 28, 42), outline=(192, 132, 252), width=3)
                draw.text((rx0 + 26, 134), "原画参考  →  正交全身立绘", font=get_font(FONT_CN_BOLD, 28), fill=(248, 250, 252))
                if "promo_03_gothic" in ref_imgs:
                    paste_fit(frame, ref_imgs["promo_03_gothic"], (rx0 + 20, 190, rx0 + 300, 620), pad=6)
                if "promo_03_gothic" in portraits:
                    paste_fit(frame, portraits["promo_03_gothic"], (rx0 + 312, 190, rx0 + 595, 620), pad=6)
                if "promo_04_silver_maid" in ref_imgs:
                    paste_fit(frame, ref_imgs["promo_04_silver_maid"], (rx0 + 20, 635, rx0 + 300, 975), pad=6)
                if "promo_04_silver_maid" in portraits:
                    paste_fit(frame, portraits["promo_04_silver_maid"], (rx0 + 312, 635, rx0 + 595, 975), pad=6)
                # Arrow badges
                for ay in [385, 790]:
                    draw_rounded_panel(draw, (rx0 + 282, ay, rx0 + 332, ay + 44), 12, fill=(56, 189, 248))
                    draw.text((rx0 + 294, ay + 5), "→", font=get_font(FONT_CN_BOLD, 28), fill=(12, 16, 26))

            elif lt < 8.4:
                # Sub-scene 3B: FUN BREAK — GPT Dragon Girl vs Stretched ERROR (Wheelchair Mode!)
                mlt = lt - 4.2
                draw_top_badge(draw, "彩蛋时间 · 拆层等待太无聊？内置像素 GPT 龙娘小游戏！", accent=(251, 191, 36))
                draw.text((88, 108), "打开「★ 轮椅模式」，把所有拉伸 ERROR 统统创飞！", font=f_h2, fill=(253, 224, 71))
                draw_pixel_minigame(frame, (86, 186, 1834, 888), mlt)
                draw_rounded_panel(draw, (86, 912, 1834, 1002), 18, fill=(20, 26, 40), outline=(251, 191, 36), width=2)
                draw.text((114, 938), "[PLAY] 日式 RPG 极简像素 GPT 龙娘 · 跳跃 / 下蹲 / 轮椅无敌冲撞 · 后台 GPU 拆层与玩游戏互不干扰！", font=get_font(FONT_CN_BOLD, 26), fill=(240, 246, 255))

            else:
                # Sub-scene 3C: SeeThrough V3 Split + 8-Panel QA Heatmap + Ultra-4K 3840 + Occlusion-Aware Shoe Merge
                draw_top_badge(draw, "STEP 03 · SeeThrough V3 拆层 + 8 格漏件热力图 + 方案 1 Ultra-4K", accent=(192, 132, 252))
                qa_im = qa_sheets.get("promo_04_silver_maid") or qa_sheets.get("promo_03_gothic")
                if qa_im is not None:
                    qbox = (72, 114, 1848, 825)
                    draw_rounded_panel(draw, qbox, 22, fill=(18, 22, 32), outline=(192, 132, 252), width=3)
                    paste_fit(frame, qa_im, qbox, pad=12)

                pills = [
                    ("1. 原生 1280 raw_head 直贴 3840", "零糊脸 · 虹膜/睫毛原画锐度", (56, 189, 248)),
                    ("2. 遮挡感知腿鞋一体化融合", "先解袜/鞋舌遮挡再合层 · 零错位", (52, 211, 153)),
                    ("3. 完整竖椭圆眼球 + 头皮修剪", "上下看零截断线 · 大转头零露头皮", (192, 132, 252)),
                    ("4. Cubism 5.3 全自动原生绑定", "九点转头 + 2-Bone IK + 3 节点物理", (251, 191, 36)),
                ]
                for idx_p, (pt, ps, col) in enumerate(pills):
                    px0 = 72 + idx_p * 448
                    draw_rounded_panel(draw, (px0, 850, px0 + 432, 1002), 18, fill=(20, 26, 40), outline=col, width=2)
                    draw.text((px0 + 20, 872), pt, font=get_font(FONT_CN_BOLD, 22), fill=col)
                    draw.text((px0 + 20, 922), ps, font=get_font(FONT_CN_REG, 21), fill=(215, 225, 240))

        # ═══════════════════════════════════════════════════════════════════
        # ACT 4 (31.5s - 50.0s): Multi-Character Real-Time WebGL2 Live2D Showcase!
        # ═══════════════════════════════════════════════════════════════════
        elif t < 50.0:
            lt = t - 31.5
            if lt < 7.5:
                # Showcase A: Spotlight Duo (可乐鸡 + 商业精绘白发魔女帽) side-by-side in full WebGL2 glory!
                draw_top_badge(draw, "LIVE SHOWCASE · 真实 Cubism Core6 WebGL2 实时渲染实拍", accent=(94, 234, 212))
                witch_cid = "witch_anime_20261201" if "witch_anime_20261201" in clips else ("witch_reset_20261201" if "witch_reset_20261201" in clips else "promo_03_gothic")
                duo = [
                    ("char_1201_001519", "可乐鸡 · 遮挡感知腿鞋一体化 + 360° 视线跟随", (72, 114, 944, 986), (56, 189, 248)),
                    (witch_cid,
                     "白发魔女帽 (画风精绘) · 宽檐帽前后帽衬分层 + 3 节点物理" if witch_cid.startswith("witch_") else "哥特背带裙 · Mouth v2 精致口型 + 3 节点头发物理",
                     (976, 114, 1848, 986), (192, 132, 252)),
                ]
                for cid, cap, box, col in duo:
                    draw_rounded_panel(draw, box, 26, fill=(22, 28, 42), outline=col, width=3)
                    c_im = clips[cid].get(int(lt * FPS) + 60) if cid in clips else portraits.get(cid)
                    if c_im is not None:
                        paste_fit(frame, c_im, (box[0] + 12, box[1] + 12, box[2] - 12, box[3] - 74))
                    draw_rounded_panel(draw, (box[0] + 24, box[3] - 66, box[2] - 24, box[3] - 16), 14, fill=(14, 20, 32), outline=col, width=2)
                    draw.text((box[0] + 44, box[3] - 54), cap, font=get_font(FONT_CN_BOLD, 24), fill=(242, 248, 255))
            else:
                # Showcase B: 6-Character All-Star Live2D Grid! All moving simultaneously!
                glt = lt - 7.5
                draw_top_badge(draw, "ALL-STAR SHOWCASE · 6 位不同画风角色全流程 100% 自动出模实拍", accent=(251, 191, 36))
                cols_g, rows_g = 3, 2
                cell_w, cell_h = 580, 405
                gap_x, gap_y = 24, 20
                start_x = (W - (cols_g * cell_w + (cols_g - 1) * gap_x)) // 2
                start_y = 110
                accents = [(56, 189, 248), (192, 132, 252), (52, 211, 153), (251, 191, 36), (244, 114, 182), (96, 165, 250)]

                for idx, (cid, cname) in enumerate(char_defs):
                    r, c = divmod(idx, cols_g)
                    x0 = start_x + c * (cell_w + gap_x)
                    y0 = start_y + r * (cell_h + gap_y)
                    box = (x0, y0, x0 + cell_w, y0 + cell_h)
                    col = accents[idx % len(accents)]
                    draw_rounded_panel(draw, box, 20, fill=(22, 28, 42), outline=col, width=3)
                    c_im = clips[cid].get(int(glt * FPS) + idx * 18) if cid in clips else portraits.get(cid)
                    if c_im is not None:
                        paste_fit(frame, c_im, (x0 + 8, y0 + 8, x0 + cell_w - 8, y0 + cell_h - 48))
                    draw.rectangle((x0 + 14, y0 + cell_h - 46, x0 + cell_w - 14, y0 + cell_h - 10), fill=(14, 18, 28))
                    draw.text((x0 + 26, y0 + cell_h - 41), f"#{idx + 1} {cname}", font=get_font(FONT_CN_BOLD, 21), fill=(242, 248, 255))
                    draw.text((x0 + cell_w - 155, y0 + cell_h - 40), "4K · SDK OK", font=get_font(FONT_MONO_BOLD, 19), fill=col)

                # Bottom feature ticker ribbon
                draw_rounded_panel(draw, (64, 962, W - 64, 1024), 18, fill=(16, 22, 36), outline=(56, 189, 248), width=2)
                draw.text((88, 978), "★ 2-Bone 腿部 IK 锁地   ★ 3 节点欠阻尼头发物理   ★ Mouth v2 精致口型   ★ 遮挡感知腿鞋一体化   ★ 4096 无损多页图集   ★ LLM 语义驱动", font=get_font(FONT_CN_BOLD, 23), fill=(235, 244, 255))

        # ═══════════════════════════════════════════════════════════════════
        # ACT 5 (50.0s - 56.0s): Sleek Open-Source CTA Outro
        # ═══════════════════════════════════════════════════════════════════
        else:
            lt = t - 50.0
            p = ease_out_cubic(lt / 0.7)
            # Side decorative portrait strips
            left_ids = ["char_1201_001519", "promo_01_uniform", "promo_02_cape"]
            right_ids = ["promo_03_gothic", "promo_04_silver_maid", "promo_05_blonde_maid"]
            for i, cid in enumerate(left_ids):
                im = clips[cid].get(f) if cid in clips else portraits.get(cid)
                if im is not None:
                    paste_fit(frame, im, (42, 70 + i * 320, 340, 370 + i * 320), pad=6)
            for i, cid in enumerate(right_ids):
                im = clips[cid].get(f) if cid in clips else portraits.get(cid)
                if im is not None:
                    paste_fit(frame, im, (W - 340, 70 + i * 320, W - 42, 370 + i * 320), pad=6)

            # Center glass hero card
            draw_rounded_panel(draw, (395, 165, W - 395, 915), 34, fill=(18, 24, 38), outline=(56, 189, 248), width=4)
            draw.text((535, 230), "Live2D Generator Studio", font=get_font(FONT_CN_BOLD, 70), fill=(248, 250, 252))
            draw.text((570, 328), "让每一张二次元原画，一键活起来", font=get_font(FONT_CN_BOLD, 38), fill=(94, 234, 212))

            # Command box
            draw_rounded_panel(draw, (475, 430, W - 475, 610), 20, fill=(10, 12, 18), outline=(94, 234, 212), width=2)
            draw.text((515, 464), "git clone https://github.com/rRNAdesuwa/live2d-generator.git", font=get_font(FONT_MONO_BOLD, 24), fill=(248, 250, 252))
            draw.text((515, 514), 'cd "./live2D generator"', font=get_font(FONT_MONO_BOLD, 24), fill=(134, 239, 172))
            draw.text((515, 558), "python start.py", font=get_font(FONT_MONO_BOLD, 26), fill=(250, 204, 21))

            # Bottom tags
            draw.text((505, 675), "[LOCAL] 本机 GPU 免费  ·  [HF] 专享 L40S  ·  [KAGGLE] 免费双 T4", font=get_font(FONT_CN_BOLD, 27), fill=(226, 232, 240))
            draw_rounded_panel(draw, (655, 765, W - 655, 845), 24, fill=(56, 189, 248))
            draw.text((696, 785), "★ 欢迎开源试用 & GitHub Star 支持！", font=get_font(FONT_CN_BOLD, 32), fill=(12, 16, 26))

        draw_progress_bar(draw, f)

        # Fade-in first 0.4s, fade-out last 0.6s
        arr = np.asarray(frame)
        if t < 0.4:
            arr = (arr.astype(np.float32) * (t / 0.4)).astype(np.uint8)
        elif t > TOTAL_DURATION - 0.6:
            arr = (arr.astype(np.float32) * max(0.0, (TOTAL_DURATION - t) / 0.6)).astype(np.uint8)

        proc.stdin.write(arr.tobytes())
        if (f + 1) % 150 == 0 or f == TOTAL_FRAMES - 1:
            print(f"  Encoded {f + 1}/{TOTAL_FRAMES} frames ({t:.1f}s / {TOTAL_DURATION:.1f}s)", flush=True)

    proc.stdin.close()
    rc = proc.wait(timeout=120)
    ff_log.close()
    if rc != 0:
        raise RuntimeError(f"FFmpeg failed rc={rc}, see {out_mp4.with_suffix('.ffmpeg.log')}")
    print(f"[Promo] DONE! {out_mp4} ({out_mp4.stat().st_size / (1024*1024):.2f} MB)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default=str(ROOT / "output/videos/live2d_generator_promo_2026.mp4"))
    p.add_argument("--clips-dir", required=True)
    p.add_argument("--ui-dir", required=True)
    a = p.parse_args()
    build_promo(Path(a.output), Path(a.clips_dir), Path(a.ui_dir))


if __name__ == "__main__":
    main()
