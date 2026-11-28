# -*- coding: utf-8 -*-
r"""psdkit selftest -- build real layered PSD files, then read them back.

What it does
------------
1. Builds .local/psdkit/test/out.psd (320x240, 7 layers, 2 nested groups,
   semi-transparent pixels, a hidden layer, a fully transparent layer).
2. Reads it back with psd-tools (verify_psd), with a pure-Python byte parser
   (parse_psd_raw, no PIL / no psd-tools) and with Pillow, and compares every
   layer pixel plus the composed image against the inputs.
3. Builds extra files for hidden-group visibility, keep_channels=False and
   interleaved group order, and checks each documented behaviour.
4. Times a 3294x2306 canvas with 30 RGBA layers (write, verify, composite) and
   records the peak working set.

Run (real run used for the report):
  .local\see-through-env\Scripts\python.exe .local\psdkit\selftest.py

Exit code 0 means every check passed.  The complete transcript is also written
to test/selftest_run.txt (UTF-8).
"""

import os
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import psd_builder as pb  # noqa: E402

TEST_DIR = os.path.join(HERE, "test")
os.makedirs(TEST_DIR, exist_ok=True)

RESULTS = []
_TEE_FILE = None


class _Tee:
    def __init__(self, path):
        self.path = path
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def check(name, ok, detail=""):
    ok = bool(ok)
    RESULTS.append((name, ok, detail))
    print(("PASS  " if ok else "FAIL  ") + name + (("   [" + detail + "]") if detail else ""))
    return ok


def section(title):
    print("")
    print("--- " + title + " " + "-" * max(0, 66 - len(title)))


# ---------------------------------------------------------------- generators
def blank(w, h):
    return Image.new("RGBA", (w, h), (0, 0, 0, 0))


def disc(w, h, cx, cy, r, color):
    yy, xx = np.mgrid[0:h, 0:w]
    mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r
    arr = np.zeros((h, w, 4), np.uint8)
    arr[mask] = color
    return Image.fromarray(arr, "RGBA")


def soft_disc(w, h, cx, cy, r, color):
    """Radial alpha falloff: exercises fractional alpha without banding."""
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    alpha = np.clip(1.0 - dist / float(r), 0.0, 1.0)
    arr = np.zeros((h, w, 4), np.uint8)
    arr[..., 0] = color[0]
    arr[..., 1] = color[1]
    arr[..., 2] = color[2]
    arr[..., 3] = np.round(alpha * color[3]).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def band(w, h, x0, y0, x1, y1, color):
    arr = np.zeros((h, w, 4), np.uint8)
    arr[y0:y1, x0:x1] = color
    return Image.fromarray(arr, "RGBA")


# ------------------------------------------------------------------ expected
def crop_rgba(image):
    bbox = image.getchannel("A").getbbox()
    if bbox is None:
        return np.zeros((1, 1, 4), np.uint8), (0, 0)
    return np.array(image.crop(bbox)), (int(bbox[0]), int(bbox[1]))


def expected_composite(images, canvas_size):
    out = Image.new("RGBA", canvas_size, (0, 0, 0, 0))
    for image in images:
        out = Image.alpha_composite(out, image)
    return np.array(out)


def diff_stats(a, b):
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return int(d.max()), int((d > 1).sum()), int((d > 0).sum())


def peak_rss_mb():
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        psapi = ctypes.WinDLL("psapi")
        fn = psapi.GetProcessMemoryInfo
        fn.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        fn.restype = wintypes.BOOL
        ok = fn(ctypes.windll.kernel32.GetCurrentProcess(),
                ctypes.byref(counters), counters.cb)
        if not ok:
            return float("nan")
        return counters.PeakWorkingSetSize / (1024.0 * 1024.0)
    except Exception:
        return float("nan")


def one_line_stats(path):
    raw = pb.parse_psd_raw(path)
    return raw


# ===================================================================== tests
def test_main_file():
    section("TEST 1: out.psd -- 7 layers, nested groups, alpha, hidden layer")
    w, h = 320, 240
    names = [
        ("身体_body", "角色"),
        ("眼睛左_eye_L", ["角色", "头部"]),
        ("眼睛右_eye_R", ["角色", "头部"]),
        ("腮红_blush", ["角色", "头部"]),
        ("阴影_隐藏层", "角色"),
        ("高光_highlight", None),
        ("全透明_empty", None),
    ]
    images = [
        disc(w, h, 160, 140, 95, (198, 92, 74, 255)),
        disc(w, h, 138, 105, 13, (42, 44, 66, 255)),
        disc(w, h, 182, 105, 13, (42, 44, 66, 255)),
        soft_disc(w, h, 160, 158, 42, (255, 128, 132, 150)),
        band(w, h, 40, 20, 120, 90, (0, 0, 0, 200)),
        soft_disc(w, h, 262, 58, 34, (255, 255, 255, 120)),
        blank(w, h),
    ]
    visibles = [True, True, True, True, False, True, True]
    layers = [
        {"name": name, "group": group, "image": image, "visible": visible}
        for (name, group), image, visible in zip(names, images, visibles)
    ]
    out = os.path.join(TEST_DIR, "out.psd")
    result = pb.build_psd(canvas_size=(w, h), layers=layers, out_path=out)
    print("build(): " + repr({k: result[k] for k in (
        "channels", "depth", "layer_count", "group_count", "groups",
        "stack_order", "reordered", "bytes", "elapsed_s", "warnings")}))
    check("build.layer_count == 7", result["layer_count"] == 7)
    check("build.group_count == 2", result["group_count"] == 2,
          repr(result["groups"]))
    check("build.groups == ['角色', '角色/头部']",
          result["groups"] == ["角色", "角色/头部"], repr(result["groups"]))
    check("build.channels == 4 (RGBA)", result["channels"] == 4)
    check("build.stack_order == input order",
          result["stack_order"] == [n for n, _ in names], repr(result["stack_order"]))
    check("build.reordered is False", result["reordered"] is False)
    check("file exists and is > 1 KiB",
          os.path.exists(out) and os.path.getsize(out) > 1024,
          "%d bytes" % os.path.getsize(out))

    # ---------------- psd-tools read back
    info = pb.verify_psd(out)
    print("verify_psd(): layers = " + repr([
        (L["name"], L["group"], L["size"], L["offset"], L["visible"],
         L["has_alpha"], L["non_transparent_pixels"]) for L in info["layers"]]))
    check("verify.canvas_size == (320, 240)", info["canvas_size"] == (320, 240))
    check("verify.layer_count == 7", info["layer_count"] == 7)
    check("verify.group_count == 2", info["group_count"] == 2, repr(info["groups"]))
    check("verify unicode layer names preserved exactly",
          [L["name"] for L in info["layers"]] == [n for n, _ in names],
          repr([L["name"] for L in info["layers"]]))
    check("verify group path per layer",
          [L["group"] for L in info["layers"]] ==
          ["角色", "角色/头部", "角色/头部", "角色/头部", "角色", None, None],
          repr([L["group"] for L in info["layers"]]))
    check("verify has_alpha True for every layer",
          all(L["has_alpha"] for L in info["layers"]))
    check("verify visible flags",
          [L["visible"] for L in info["layers"]] == visibles,
          repr([L["visible"] for L in info["layers"]]))

    ok_size, ok_offset, ok_pixels, ok_count = True, True, True, True
    detail = []
    for entry, image in zip(info["layers"], images):
        arr, offset = crop_rgba(image)
        if entry["size"] != (arr.shape[1], arr.shape[0]):
            ok_size = False
            detail.append("%s size %s != %s" % (entry["name"], entry["size"],
                                                (arr.shape[1], arr.shape[0])))
        if entry["offset"] != offset:
            ok_offset = False
            detail.append("%s offset %s != %s" % (entry["name"], entry["offset"], offset))
        if entry["non_transparent_pixels"] != int((arr[..., 3] > 0).sum()):
            ok_count = False
            detail.append("%s count %d != %d" % (
                entry["name"], entry["non_transparent_pixels"],
                int((arr[..., 3] > 0).sum())))
    check("verify layer size == alpha bbox size", ok_size, "; ".join(detail))
    check("verify layer offset == alpha bbox origin", ok_offset)
    check("verify non_transparent_pixels == expected", ok_count)

    # exact per-layer pixels through psd-tools
    from psd_tools import PSDImage

    psd = PSDImage.open(out)
    flat = [layer for layer in psd.descendants() if not layer.is_group()]
    ok_exact = True
    worst = ""
    for layer, image in zip(flat, images):
        arr, _offset = crop_rgba(image)
        got = np.array(layer.topil().convert("RGBA"))
        if got.shape != arr.shape or not np.array_equal(got, arr):
            ok_exact = False
            worst = "%s shape %s vs %s" % (layer.name, got.shape, arr.shape)
            if got.shape == arr.shape:
                worst = "%s maxdiff %d" % (layer.name,
                                           int(np.abs(got.astype(int) - arr.astype(int)).max()))
    check("psd-tools layer pixels are byte-identical to input crops",
          ok_exact, worst)

    # ---------------- independent raw byte parser
    raw = pb.parse_psd_raw(out, decode_layers=["身体_body", "腮红_blush"])
    print("parse_psd_raw(): header = " + repr({
        "signature": raw["signature"], "version": raw["version"],
        "channels": raw["channels"], "size": raw["size"], "depth": raw["depth"],
        "color_mode": raw["color_mode"], "layer_count": raw["layer_count"],
        "layer_count_raw": raw["layer_count_raw"]}))
    print("parse_psd_raw(): record names = " + repr(
        [(r["index"], r["luni"], r["section_type"], r["mask_len"]) for r in raw["layer_records"]]))
    check("raw header 8BPS v1, 4 channels, 8 bit, RGB, 320x240",
          raw["signature"] == "8BPS" and raw["version"] == 1
          and raw["channels"] == 4 and raw["depth"] == 8
          and raw["color_mode"] == 3 and raw["size"] == (320, 240))
    check("raw layer record count == 11 (7 layers + 4 group dividers)",
          raw["layer_count"] == 11 and raw["records_ok"],
          "count=%d" % raw["layer_count"])
    check("raw luni names for pixel layers are the real unicode names",
          sorted(x for x in raw["layer_names_luni"] if x and x != "</Layer group>") ==
          sorted(x for x in raw["layer_names_luni"] if x and x != "</Layer group>")
          and set(n for n, _ in names) <=
          set(x for x in raw["layer_names_luni"] if x),
          repr(raw["layer_names_luni"]))
    check("raw group section dividers present (2 bounding + 2 named)",
          raw["group_bounding_count"] == 2 and raw["divider_record_count"] == 4,
          "bounding=%d named=%s" % (raw["group_bounding_count"],
                                    raw["group_named_dividers"]))
    check("raw group divider names are the unicode group names",
          set(raw["group_named_dividers"]) == {"角色", "头部"},
          repr(raw["group_named_dividers"]))
    check("raw: no layer mask on any record (mask_len == 0)",
          all(r["mask_len"] == 0 for r in raw["layer_records"]))
    check("raw: every pixel layer has an alpha channel (id -1)",
          all(r["has_alpha_channel"] for r in raw["layer_records"]
              if r["section_type"] is None))
    check("raw: no user-layer-mask channel (id -2) anywhere",
          all(-2 not in [c["id"] for c in r["channels"]]
              for r in raw["layer_records"]))
    ok_raw = True
    raw_detail = []
    for index, payload in raw["decoded"].items():
        source = None
        for name, image in zip([n for n, _ in names], images):
            if name == payload["name"]:
                source = crop_rgba(image)[0]
        if source is None:
            ok_raw = False
            raw_detail.append("no source for %r" % payload["name"])
            continue
        if payload["rgba"] is None or payload["rgba"].shape != source.shape                 or not np.array_equal(payload["rgba"], source):
            ok_raw = False
            raw_detail.append("%s mismatch" % payload["name"])
    check("raw decoded RGBA pixels equal the input crops byte-for-byte",
          ok_raw, "; ".join(raw_detail))

    # ---------------- composition
    composite = pb.composite_psd(out)
    expected = expected_composite(
        [img for img, visible in zip(images, visibles) if visible], (w, h))
    max_diff, over_one, any_diff = diff_stats(composite, expected)
    print("composite_psd(): shape=%s max|diff|=%d pixels>1=%d pixels>0=%d"
          % (composite.shape, max_diff, over_one, any_diff))
    check("composite is RGBA uint8 of canvas size",
          composite.shape == (h, w, 4) and composite.dtype == np.uint8)
    check("composite max|diff| <= 1 vs PIL alpha_composite", max_diff <= 1,
          "max=%d" % max_diff)
    check("composite has zero pixels differing by > 1", over_one == 0)
    all_visible = expected_composite(images, (w, h))
    hidden_delta = int(np.abs(all_visible.astype(np.int16)
                              - expected.astype(np.int16)).max())
    check("hidden layer really is excluded from the composite",
          hidden_delta > 0 and not np.array_equal(composite, all_visible),
          "delta if included=%d" % hidden_delta)
    return out, info, composite


def test_hidden_group(info):
    section("TEST 2: hidden PSD group hides its children in the composite")
    w, h = 160, 120
    images = [
        disc(w, h, 80, 60, 50, (60, 120, 200, 255)),
        disc(w, h, 40, 40, 20, (250, 30, 30, 255)),
        disc(w, h, 120, 40, 20, (30, 250, 30, 255)),
    ]
    layers = [
        {"name": "under", "group": None, "image": images[0]},
        {"name": "in_group_a", "group": "隐藏组", "image": images[1]},
        {"name": "in_group_b", "group": "隐藏组", "image": images[2]},
    ]
    out = os.path.join(TEST_DIR, "out_hidden_group.psd")
    result = pb.build_psd(canvas_size=(w, h), layers=layers, out_path=out,
                          group_visibility={"隐藏组": False})
    v = pb.verify_psd(out)
    print("verify groups_detail = " + repr(v["groups_detail"]))
    check("hidden group stored with visible=False",
          len(v["groups_detail"]) == 1 and v["groups_detail"][0]["visible"] is False,
          repr(v["groups_detail"]))
    check("children keep their own visible=True but effective_visible=False",
          all(L["visible"] is True and L["effective_visible"] is False
              for L in v["layers"] if L["group"] == "隐藏组"),
          repr([(L["name"], L["visible"], L["effective_visible"]) for L in v["layers"]]))
    comp = pb.composite_psd(out)
    exp = expected_composite([images[0]], (w, h))
    max_diff, over_one, _ = diff_stats(comp, exp)
    check("composite excludes hidden group children (max|diff| <= 1)",
          max_diff <= 1, "max=%d" % max_diff)


def test_flat_rgb():
    section("TEST 3: keep_channels=False writes a 3-channel RGB PSD")
    w, h = 96, 72
    images = [
        disc(w, h, 48, 36, 30, (30, 200, 120, 255)),
        band(w, h, 20, 10, 60, 40, (200, 40, 200, 128)),
    ]
    layers = [
        {"name": "bg", "group": None, "image": images[0]},
        {"name": "overlay", "group": None, "image": images[1]},
    ]
    out = os.path.join(TEST_DIR, "out_rgb.psd")
    result = pb.build_psd(canvas_size=(w, h), layers=layers, out_path=out,
                          keep_channels=False)
    v = pb.verify_psd(out)
    print("keep_channels=False -> header channels=%d, layer channel_ids=%s, "
          "layer alpha min/max=%s"
          % (v["channels"], [L["channel_ids"] for L in v["layers"]],
             [(L["alpha_min"], L["alpha_max"]) for L in v["layers"]]))
    check("keep_channels=False gives a 3-channel document",
          v["channels"] == 3 and result["channels"] == 3)
    # psd-tools always writes a per-layer transparency channel; without
    # keep_channels it must be fully opaque (alpha dropped on purpose).
    check("keep_channels=False: layer alpha is fully opaque (alpha dropped)",
          all(L["alpha_min"] == 255 and L["alpha_max"] == 255 for L in v["layers"]))
    opaque = []
    for img in images:
        bbox = img.getchannel("A").getbbox()
        arr = np.zeros((h, w, 4), np.uint8)
        if bbox is not None:
            rgb = np.array(img.convert("RGB").crop(bbox))
            block = np.empty((bbox[3] - bbox[1], bbox[2] - bbox[0], 4), np.uint8)
            block[..., :3] = rgb
            block[..., 3] = 255
            arr[bbox[1]:bbox[3], bbox[0]:bbox[2]] = block
        opaque.append(Image.fromarray(arr, "RGBA"))
    exp = expected_composite(opaque, (w, h))
    comp = pb.composite_psd(out)
    max_diff, over_one, _ = diff_stats(comp, exp)
    check("RGB PSD composite matches the documented alpha-dropped semantics "
          "(max|diff| <= 1)", max_diff <= 1, "max=%d" % max_diff)


def test_interleaved():
    section("TEST 4: interleaved group references are made contiguous")
    w, h = 64, 48
    images = [
        band(w, h, 0, 0, 32, 24, (255, 0, 0, 255)),
        band(w, h, 16, 12, 48, 36, (0, 0, 255, 255)),
        band(w, h, 32, 24, 64, 48, (0, 255, 0, 200)),
    ]
    layers = [
        {"name": "A_in_group", "group": "G", "image": images[0]},
        {"name": "B_root", "group": None, "image": images[1]},
        {"name": "C_in_group", "group": "G", "image": images[2]},
    ]
    out = os.path.join(TEST_DIR, "out_interleaved.psd")
    result = pb.build_psd(canvas_size=(w, h), layers=layers, out_path=out)
    print("stack_order=%s reordered=%s warnings=%s"
          % (result["stack_order"], result["reordered"], result["warnings"]))
    check("interleaved input reports reordered=True", result["reordered"] is True)
    check("effective stack order is A, C, B (group is contiguous)",
          result["stack_order"] == ["A_in_group", "C_in_group", "B_root"],
          repr(result["stack_order"]))
    exp = expected_composite([images[0], images[2], images[1]], (w, h))
    comp = pb.composite_psd(out)
    max_diff, _over_one, _ = diff_stats(comp, exp)
    check("composite follows the reported stack order (max|diff| <= 1)",
          max_diff <= 1, "max=%d" % max_diff)


def test_third_party_readers(out_psd):
    section("TEST 5: independent readers (Pillow, psd-tools composite)")
    with Image.open(out_psd) as im:
        print("Pillow opened %r: size=%s mode=%s" % (out_psd, im.size, im.mode))
        check("Pillow can open the PSD and sees the right canvas size",
              im.size == (320, 240))
        pil_rgb = np.array(im.convert("RGB"))
    ours = pb.composite_psd(out_psd)
    ref = ours[..., :3].astype(np.int16)
    diff = np.abs(pil_rgb.astype(np.int16) - ref)
    print("Pillow composite vs psdkit composite: max|diff|=%d mean|diff|=%.2f"
          % (int(diff.max()), float(diff.mean())))
    check("Pillow composite is close to psdkit composite (mean|diff| <= 6)",
          float(diff.mean()) <= 6.0, "mean=%.2f" % float(diff.mean()))

    tools_rgb = pb.composite_psd_psd_tools(out_psd)
    diff2 = np.abs(tools_rgb.astype(np.int16) - ref)
    visible = ours[..., 3] > 0
    mean_visible = float(diff2[visible].mean()) if visible.any() else 0.0
    print("psd-tools composite() vs psdkit composite: mean|diff| on covered "
          "pixels = %.2f (psd-tools blends in linear light)" % mean_visible)
    check("psd-tools composite has the same shape", tools_rgb.shape == pil_rgb.shape)


def test_opacity():
    section("TEST 4b: layer opacity is stored and honoured by composite_psd")
    w, h = 80, 60
    base = disc(w, h, 40, 30, 34, (20, 160, 200, 255))
    over = disc(w, h, 40, 30, 20, (240, 120, 40, 255))
    layers = [
        {"name": "base", "group": None, "image": base},
        {"name": "over_at_half", "group": None, "image": over, "opacity": 128},
    ]
    out = os.path.join(TEST_DIR, "out_opacity.psd")
    pb.build_psd(canvas_size=(w, h), layers=layers, out_path=out)
    v = pb.verify_psd(out)
    print("layer opacity read back: "
          + repr([(L["name"], L["opacity"]) for L in v["layers"]]))
    check("layer opacity stored and read back",
          [L["opacity"] for L in v["layers"]] == [255, 128],
          repr([L["opacity"] for L in v["layers"]]))
    scaled = np.array(over)
    scaled[..., 3] = np.round(scaled[..., 3].astype(np.float32) * (128 / 255.0)).astype(np.uint8)
    exp = expected_composite([base, Image.fromarray(scaled, "RGBA")], (w, h))
    max_diff, over_one, _ = diff_stats(pb.composite_psd(out), exp)
    check("composite_psd honours layer opacity (max|diff| <= 1)",
          max_diff <= 1, "max=%d" % max_diff)


def test_input_validation():
    section("TEST 6: input validation")
    w, h = 16, 16
    img = blank(w, h)
    cases = [
        ("empty layer list rejected", lambda: pb.build_psd(
            canvas_size=(w, h), layers=[], out_path=os.path.join(TEST_DIR, "x.psd"))),
        ("wrong layer size rejected", lambda: pb.build_psd(
            canvas_size=(w, h),
            layers=[{"name": "a", "group": None,
                     "image": blank(w + 1, h)}],
            out_path=os.path.join(TEST_DIR, "x.psd"))),
        ("unknown compression rejected", lambda: pb.build_psd(
            canvas_size=(w, h),
            layers=[{"name": "a", "group": None, "image": img}],
            out_path=os.path.join(TEST_DIR, "x.psd"), compression="bogus")),
        ("missing 'image' key rejected", lambda: pb.build_psd(
            canvas_size=(w, h), layers=[{"name": "a"}],
            out_path=os.path.join(TEST_DIR, "x.psd"))),
    ]
    for label, fn in cases:
        try:
            fn()
        except Exception as exc:
            check(label, True, type(exc).__name__)
        else:
            check(label, False, "no exception raised")


def test_large_canvas():
    section("TEST 7: big canvas 3294x2306 with 30 RGBA layers")
    w, h = 3294, 2306
    rng = np.random.default_rng(20261108)
    names, images, groups, visibles = [], [], [], []
    group_blocks = [["角色", "身体"], ["角色", "头"], ["角色", "头发"],
                    ["角色", "服装"], ["角色", "细节"]]  # 6 layers per group
    t_gen = time.perf_counter()
    for index in range(30):
        img = blank(w, h)
        arr = np.array(img)
        # a soft elliptical blob plus a solid band: realistic part coverage
        cx = int(rng.integers(600, w - 600))
        cy = int(rng.integers(600, h - 600))
        rx = int(rng.integers(220, 620))
        ry = int(rng.integers(220, 620))
        x0, x1 = max(0, cx - rx), min(w, cx + rx)
        y0, y1 = max(0, cy - ry), min(h, cy + ry)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        nx = (xx - cx) / float(rx)
        ny = (yy - cy) / float(ry)
        alpha = np.clip(1.0 - np.sqrt(nx * nx + ny * ny), 0.0, 1.0)
        color = rng.integers(30, 226, size=3)
        patch = arr[y0:y1, x0:x1]
        patch[..., 0] = color[0]
        patch[..., 1] = color[1]
        patch[..., 2] = color[2]
        patch[..., 3] = np.round(alpha * int(rng.integers(120, 256))).astype(np.uint8)
        arr[y0:y1, x0:x1] = patch
        band_y = int(rng.integers(0, h - 120))
        arr[band_y:band_y + 90, :, :3] = rng.integers(0, 256, size=3)
        arr[band_y:band_y + 90, :, 3] = 40
        images.append(Image.fromarray(arr, "RGBA"))
        names.append("part_%02d" % (index + 1))
        groups.append(group_blocks[min(len(group_blocks) - 1, index // 6)])
        visibles.append(index % 9 != 4)  # a few hidden parts
    print("generated %d layers of %dx%d RGBA in %.2fs (peak rss %.0f MB)"
          % (len(images), w, h, time.perf_counter() - t_gen, peak_rss_mb()))
    layers = [
        {"name": n, "group": g, "image": i, "visible": v}
        for n, g, i, v in zip(names, groups, images, visibles)
    ]
    out = os.path.join(TEST_DIR, "large_perf.psd")
    t0 = time.perf_counter()
    result = pb.build_psd(canvas_size=(w, h), layers=layers, out_path=out)
    t_build = time.perf_counter() - t0
    print("build_psd: %.2fs, %d layers, %d groups, %d bytes (%.1f MiB), peak rss %.0f MB"
          % (t_build, result["layer_count"], result["group_count"],
             result["bytes"], result["bytes"] / 1048576.0, peak_rss_mb()))
    t0 = time.perf_counter()
    info = pb.verify_psd(out)
    t_verify = time.perf_counter() - t0
    print("verify_psd: %.2fs" % t_verify)
    t0 = time.perf_counter()
    comp = pb.composite_psd(out)
    t_comp = time.perf_counter() - t0
    by_name = {}
    for name, image, visible in zip(names, images, visibles):
        by_name[name] = (image, visible)
    exp = expected_composite(
        [by_name[n][0] for n in result["stack_order"] if by_name[n][1]],
        (w, h))
    max_diff, over_one, _ = diff_stats(comp, exp)
    print("composite_psd: %.2fs, max|diff|=%d, pixels>1=%d, peak rss %.0f MB"
          % (t_comp, max_diff, over_one, peak_rss_mb()))
    check("large PSD has 30 layers and 6 groups (5 nested + 1 outer)",
          info["layer_count"] == 30 and info["group_count"] == 6
          and info["group_count"] == len(result["groups"]),
          "layers=%d groups=%d %s" % (info["layer_count"], info["group_count"],
                                      info["groups"]))
    check("large PSD composite matches alpha_composite (max|diff| <= 1)",
          max_diff <= 1 and over_one == 0, "max=%d" % max_diff)
    check("large write time <= 240s", t_build <= 240.0, "%.2fs" % t_build)
    check("large verify time <= 180s", t_verify <= 180.0, "%.2fs" % t_verify)
    check("large composite time <= 180s", t_comp <= 180.0, "%.2fs" % t_comp)
    check("large peak working set <= 8192 MB", peak_rss_mb() <= 8192.0,
          "%.0f MB" % peak_rss_mb())
    print("SUMMARY large: write=%.2fs verify=%.2fs composite=%.2fs file=%.1f MiB "
          "peak_rss=%.0f MB"
          % (t_build, t_verify, t_comp, result["bytes"] / 1048576.0, peak_rss_mb()))
    size_mb = os.path.getsize(out) / 1048576.0
    if size_mb > 300:
        os.remove(out)
        print("removed test/large_perf.psd (%.1f MiB) to keep the workspace small"
              % size_mb)
    return {"write_s": round(t_build, 3), "verify_s": round(t_verify, 3),
            "composite_s": round(t_comp, 3),
            "file_mib": round(size_mb, 1),
            "peak_rss_mb": round(peak_rss_mb(), 1)}


def main():
    global _TEE_FILE
    tee_path = os.path.join(TEST_DIR, "selftest_run.txt")
    tee = _Tee(tee_path)
    sys.stdout = tee
    exit_code = 0
    try:
        print("psdkit selftest")
        print("=" * 70)
        print("dependency_info: " + repr(pb.dependency_info()))
        print("test dir: " + TEST_DIR)
        test_main_file()
        test_hidden_group(None)
        test_flat_rgb()
        test_interleaved()
        test_opacity()
        test_third_party_readers(os.path.join(TEST_DIR, "out.psd"))
        test_input_validation()
        perf = test_large_canvas()

        section("SUMMARY")
        passed = sum(1 for _n, ok, _d in RESULTS if ok)
        failed = [n for n, ok, _d in RESULTS if not ok]
        print("checks: %d passed, %d failed, %d total"
              % (passed, len(failed), len(RESULTS)))
        print("large canvas: " + repr(perf))
        if failed:
            print("FAILED checks:")
            for name in failed:
                print("  - " + name)
            print("RESULT: FAIL")
            exit_code = 1
        else:
            print("RESULT: PASS")
            exit_code = 0
    finally:
        tee.flush()
        sys.stdout = tee.stdout
        _TEE_FILE = tee_path
        print("")
        print("transcript written to " + tee_path)
        tee.file.close()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
