# -*- coding: utf-8 -*-
"""psdkit.psd_builder -- real layered PSD writer, reader-verifier and compositor.

Public API
----------
build_psd(canvas_size=(W, H), layers=[...], out_path=..., keep_channels=True)
    Write a real layered PSD (8BPS, 8-bit, RGB/RGBA) with true layer names
    (luni), true per-layer offsets, per-layer alpha, real PSD layer groups
    (layer-section dividers) and per-layer visibility.

verify_psd(path, pixel_stats=True) -> dict
    Re-open the file with psd-tools and report canvas plus layer/group
    structure: per-layer name / size / offset / visible / has_alpha /
    non-transparent pixel count.

composite_psd(path) -> numpy.ndarray (H, W, 4) uint8
    Compose the visible layers of the file with the standard source-over
    operator (same semantics as PIL.Image.alpha_composite).

parse_psd_raw(path, decode_layers=None) -> dict
    Pure-Python PSD byte parser (no PIL, no psd-tools) used as an independent
    cross-check of the written bytes: header, layer records, luni names, lsct
    section dividers, per-channel compression, optional pixel decode.

Ordering and grouping semantics
-------------------------------
* layers[0] is the BOTTOM-most layer, layers[-1] is the TOP-most layer.
* the "group" field is None (document root), a str (one group) or a
  list/tuple of str (nested groups, outermost first).
* A PSD group is a contiguous subtree, so consecutive layers that reference
  the same group stay together; a group's stacking position is fixed by the
  first layer that references it. Interleaved references are made contiguous
  and reported via result["reordered"] / result["stack_order"].
* Images must be PIL images with exactly the canvas size.  With the default
  crop_to_content=True every layer is cropped to its non-transparent bbox and
  the offset is stored in the layer record (lossless).  A fully transparent
  layer is stored as a real 1x1 transparent layer at (0, 0).
"""

from __future__ import annotations

import hashlib
import os
import struct
import time

import numpy as np
from PIL import Image

__all__ = [
    "build_psd",
    "verify_psd",
    "composite_psd",
    "parse_psd_raw",
    "dependency_info",
    "PSDKitError",
]


class PSDKitError(RuntimeError):
    """Raised for unrecoverable builder/verifier errors."""


# --------------------------------------------------------------------------
# psd-tools import (lazy so the raw byte parser works without it)
# --------------------------------------------------------------------------
_PSD_MOD = None


def _psd_tools():
    global _PSD_MOD
    if _PSD_MOD is None:
        try:
            import psd_tools  # noqa: F401
            from psd_tools import PSDImage  # noqa: F401
            from psd_tools.constants import BlendMode, Compression  # noqa: F401
        except Exception as exc:
            raise PSDKitError(
                "psd-tools is required to write/verify layered PSDs but could not "
                "be imported: " + repr(exc) + ". Run this module with the "
                "interpreter that provides psd-tools (see .local/psdkit/report.md)."
            ) from exc
        _PSD_MOD = psd_tools
    return _PSD_MOD


def dependency_info():
    """Report the interpreter / library versions actually in use."""
    import sys

    info = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "pillow": Image.__version__,
        "numpy": np.__version__,
        "psd_tools": None,
        "psd_tools_path": None,
    }
    try:
        import psd_tools

        info["psd_tools"] = getattr(psd_tools, "__version__", "unknown")
        info["psd_tools_path"] = os.path.dirname(psd_tools.__file__)
    except Exception as exc:
        info["psd_tools_error"] = repr(exc)
    return info


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _norm_group(group):
    """Normalise the group field into a tuple of group names."""
    if group is None:
        return ()
    if isinstance(group, str):
        name = group.strip()
        return (name,) if name else ()
    if isinstance(group, (list, tuple)):
        out = []
        for item in group:
            if item is None:
                continue
            name = str(item).strip()
            if name:
                out.append(name)
        return tuple(out)
    raise TypeError(
        "layer['group'] must be None, str or list/tuple of str, got " + repr(type(group))
    )


def _as_rgba(image, canvas_size):
    if not isinstance(image, Image.Image):
        raise TypeError("layer['image'] must be a PIL.Image, got " + repr(type(image)))
    if image.size != tuple(canvas_size):
        raise ValueError(
            "layer['image'] size %s != canvas_size %s; psd_builder expects "
            "full-canvas layer images (cropping to the content bbox is done "
            "internally)" % (image.size, tuple(canvas_size))
        )
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    return image


def _crop_to_content(image):
    """Return (cropped RGBA image, left, top); pixels are preserved exactly."""
    bbox = image.getchannel("A").getbbox()
    if bbox is None:
        return Image.new("RGBA", (1, 1), (0, 0, 0, 0)), 0, 0
    if bbox == (0, 0, image.width, image.height):
        return image, 0, 0
    return image.crop(bbox), int(bbox[0]), int(bbox[1])


def _legacy_name(name, index=0):
    """ASCII/macroman-safe legacy (Pascal) layer name.

    The real name always travels in the Unicode 'luni' tagged block; the legacy
    field only keeps old readers happy, so a slug is enough when the name is
    non-ASCII.
    """
    try:
        name.encode("macroman")
        return str(name)[:255]
    except UnicodeEncodeError:
        slug = "".join(ch if 32 <= ord(ch) < 127 else "_" for ch in str(name))
        slug = slug.strip("_")[:60]
        return slug or ("layer_%03d" % index)


def _flatten(node, group_path=(), inherited_visible=True):
    """Yield (layer, group_path, effective_visible) in bottom -> top order."""
    for child in node:
        if child.is_group():
            sub_visible = inherited_visible and (child.visible is not False)
            for item in _flatten(child, group_path + (child.name,), sub_visible):
                yield item
        else:
            yield child, group_path, (inherited_visible and child.visible is not False)


_COMPRESSIONS = {"raw": 0, "rle": 1, "zip": 2, "zip_prediction": 3}


# --------------------------------------------------------------------------
# writer
# --------------------------------------------------------------------------
def build_psd(
    canvas_size=(512, 512),
    layers=None,
    out_path=None,
    keep_channels=True,
    crop_to_content=True,
    compression="rle",
    overwrite=True,
    group_visibility=None,
):
    """Write a real layered PSD file.  See the module docstring.

    Extra keyword arguments (all optional):
        crop_to_content : bool  crop each layer to its alpha bbox (default True)
        compression     : str   "rle" (default) | "raw" | "zip" | "zip_prediction"
        overwrite       : bool  replace an existing file (default True)
        group_visibility: dict  {"group/path": bool} hides whole PSD groups

    Returns a dict: path / canvas_size / channels / layer_count / group_count /
    groups / stack_order / input_order / reordered / bytes / elapsed_s /
    warnings.
    """
    t_start = time.perf_counter()
    _psd_tools()
    from psd_tools import PSDImage
    from psd_tools.constants import BlendMode, Compression, Tag

    if not layers:
        raise ValueError("build_psd() needs a non-empty 'layers' list")
    try:
        width, height = int(canvas_size[0]), int(canvas_size[1])
    except Exception as exc:
        raise ValueError("canvas_size must be (W, H), got " + repr(canvas_size)) from exc
    if width <= 0 or height <= 0:
        raise ValueError("canvas_size must be positive, got " + repr(canvas_size))
    if out_path is None:
        raise ValueError("build_psd() needs out_path")
    out_path = os.path.abspath(os.fspath(out_path))
    if os.path.exists(out_path) and not overwrite:
        raise FileExistsError(out_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    comp_key = str(compression).lower()
    if comp_key not in _COMPRESSIONS:
        raise ValueError("compression must be one of " + repr(sorted(_COMPRESSIONS)))
    compression_enum = Compression(_COMPRESSIONS[comp_key])

    warnings = []
    canvas = (width, height)
    psd = PSDImage.new(mode=("RGBA" if keep_channels else "RGB"), size=canvas)

    containers = {(): psd}

    def ensure_container(path):
        if path in containers:
            return containers[path]
        parent = ensure_container(path[:-1])
        real_name = path[-1]
        group = psd.create_group([], name=_legacy_name(real_name, 0))
        # psd-tools writes the layer name as a macroman Pascal string; the real
        # (possibly Unicode) name must go into the 'luni' tagged block.
        group._record.tagged_blocks.set_data(Tag.UNICODE_LAYER_NAME, real_name)
        if parent is not psd:
            parent.append(group)
        containers[path] = group
        return group

    n_layers = 0
    for index, spec in enumerate(layers):
        if not isinstance(spec, dict):
            raise TypeError("layers[%d] must be a dict, got %r" % (index, type(spec)))
        for key in ("name", "image"):
            if key not in spec:
                raise KeyError("layers[%d] is missing required key %r" % (index, key))
        name = str(spec["name"])
        group_path = _norm_group(spec.get("group"))
        visible = bool(spec.get("visible", True))
        opacity = int(spec.get("opacity", 255))
        if not 0 <= opacity <= 255:
            raise ValueError("layers[%d]['opacity'] must be 0..255" % index)

        image = _as_rgba(spec["image"], canvas)
        fully_transparent = image.getchannel("A").getbbox() is None

        if keep_channels:
            layer_image, left, top = (
                _crop_to_content(image) if crop_to_content else (image, 0, 0)
            )
        else:
            if crop_to_content and not fully_transparent:
                bbox = image.getchannel("A").getbbox()
                if bbox == (0, 0, width, height):
                    layer_image, left, top = image.convert("RGB"), 0, 0
                else:
                    cropped = image.convert("RGB").crop(bbox)
                    layer_image, left, top = cropped, int(bbox[0]), int(bbox[1])
            else:
                layer_image, left, top = image.convert("RGB"), 0, 0
        if fully_transparent:
            warnings.append(
                "layer %r is fully transparent; stored as a real 1x1 transparent "
                "layer at (0, 0)" % name
            )

        blend = spec.get("blend_mode", "NORMAL")
        if isinstance(blend, str):
            try:
                blend = BlendMode[blend.upper()]
            except KeyError as exc:
                raise ValueError(
                    "unknown blend_mode %r" % (spec.get("blend_mode"),)
                ) from exc

        container = ensure_container(group_path)
        layer = psd.create_pixel_layer(
            layer_image,
            name=_legacy_name(name, index),
            top=int(top),
            left=int(left),
            compression=compression_enum,
            opacity=opacity,
            blend_mode=blend,
        )
        # psd-tools >= 1.14 auto-creates a layer mask from the alpha channel for
        # every RGBA layer; a real Live2D part layer must not carry a mask.
        if layer.has_mask():
            layer.remove_mask()
        # Real (possibly Unicode) layer name -> 'luni' tagged block.
        layer._record.tagged_blocks.set_data(Tag.UNICODE_LAYER_NAME, name)
        if container is not psd:
            container.append(layer)
        if not visible:
            layer.visible = False
        n_layers += 1

    # Optional group visibility: {"角色/隐藏": False} or {"隐藏": False}
    if group_visibility:
        for group_path, container in containers.items():
            if not group_path:
                continue
            key = "/".join(group_path)
            if key in group_visibility:
                container.visible = bool(group_visibility[key])
            elif group_path[-1] in group_visibility and key not in group_visibility:
                container.visible = bool(group_visibility[group_path[-1]])

    psd.save(out_path)
    elapsed = time.perf_counter() - t_start

    stack_order = []
    for layer, _group_path, _eff in _flatten(psd):
        stack_order.append(layer.name)
    # every group of the document, outermost first (creation order)
    groups = [path for path in containers if path]

    input_order = [str(spec["name"]) for spec in layers]
    reordered = stack_order != input_order
    if reordered:
        warnings.append(
            "input order had interleaved group references; a PSD group is a "
            "contiguous subtree, so the effective order is stack_order"
        )

    return {
        "path": out_path,
        "canvas_size": canvas,
        "channels": int(psd.channels),
        "keep_channels": bool(keep_channels),
        "depth": int(psd.depth),
        "layer_count": n_layers,
        "group_count": len(groups),
        "groups": ["/".join(g) for g in groups],
        "stack_order": stack_order,
        "input_order": input_order,
        "reordered": reordered,
        "compression": comp_key,
        "crop_to_content": bool(crop_to_content),
        "bytes": os.path.getsize(out_path),
        "elapsed_s": round(elapsed, 4),
        "warnings": warnings,
    }


# --------------------------------------------------------------------------
# verifier (psd-tools based)
# --------------------------------------------------------------------------
def verify_psd(path, pixel_stats=True):
    """Re-read a PSD and describe its structure and per-layer facts."""
    _psd_tools()
    from psd_tools import PSDImage

    path = os.path.abspath(os.fspath(path))
    psd = PSDImage.open(path)

    def channel_ids(layer):
        try:
            return [int(c.id) for c in layer._record.channel_info]
        except Exception:
            return []

    layers = []
    top_level = []
    group_names = []
    groups_detail = []

    def walk(node, group_path, inherited_visible=True):
        for child in node:
            if child.is_group():
                if not group_path:
                    top_level.append(child.name)
                gpath = group_path + (child.name,)
                group_names.append("/".join(gpath))
                groups_detail.append({
                    "path": "/".join(gpath),
                    "name": child.name,
                    "visible": bool(child.visible),
                    "effective_visible": inherited_visible and bool(child.visible),
                    "size": (int(child.width), int(child.height)),
                    "offset": (int(child.left), int(child.top)),
                })
                walk(child, gpath, inherited_visible and bool(child.visible))
                continue
            entry = {
                "name": child.name,
                "group": "/".join(group_path) if group_path else None,
                "group_path": list(group_path),
                "size": (int(child.width), int(child.height)),
                "offset": (int(child.left), int(child.top)),
                "visible": bool(child.visible),
                "effective_visible": inherited_visible and bool(child.visible),
                "opacity": int(getattr(child, "opacity", 255)),
                "kind": str(child.kind),
            }
            cids = channel_ids(child)
            entry["channel_ids"] = cids
            entry["has_alpha"] = -1 in cids
            if pixel_stats:
                pixels = child.topil() if child.has_pixels() else None
                if pixels is None:
                    entry.update(non_transparent_pixels=0, alpha_min=None,
                                 alpha_max=None, rgba_sha256=None)
                else:
                    arr = np.array(pixels.convert("RGBA"))
                    alpha = arr[..., 3]
                    entry["non_transparent_pixels"] = int((alpha > 0).sum())
                    entry["alpha_min"] = int(alpha.min())
                    entry["alpha_max"] = int(alpha.max())
                    entry["rgba_sha256"] = hashlib.sha256(arr.tobytes()).hexdigest()
            layers.append(entry)

    walk(psd, ())

    return {
        "path": path,
        "bytes": os.path.getsize(path),
        "canvas_size": (int(psd.width), int(psd.height)),
        "channels": int(psd.channels),
        "depth": int(psd.depth),
        "color_mode": str(psd.color_mode),
        "layer_count": len(layers),
        "group_count": len(group_names),
        "groups": group_names,
        "groups_detail": groups_detail,
        "top_level_groups": top_level,
        "top_level_order": [child.name for child in psd],
        "stack_order": [entry["name"] for entry in layers],
        "layers": layers,
        "psd_tools": _psd_lib_version(),
    }


def _psd_lib_version():
    try:
        import psd_tools

        return getattr(psd_tools, "__version__", "unknown")
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------
# compositor
# --------------------------------------------------------------------------
def composite_psd(path):
    """Compose visible layers with source-over; return RGBA uint8 (H, W, 4)."""
    _psd_tools()
    from psd_tools import PSDImage

    path = os.path.abspath(os.fspath(path))
    psd = PSDImage.open(path)
    width, height = int(psd.width), int(psd.height)
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    for layer, _group_path, effective_visible in _flatten(psd):
        if not effective_visible or not layer.has_pixels():
            continue
        pixels = layer.topil()
        if pixels is None:
            continue
        if pixels.mode != "RGBA":
            pixels = pixels.convert("RGBA")
        opacity = int(getattr(layer, "opacity", 255))
        if opacity < 255:
            # source-over with a layer opacity (normal blend mode only)
            arr = np.array(pixels)
            arr[..., 3] = np.round(
                arr[..., 3].astype(np.float32) * (opacity / 255.0)
            ).astype(np.uint8)
            pixels = Image.fromarray(arr, "RGBA")
        tile = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        tile.paste(pixels, (int(layer.left), int(layer.top)))
        canvas = Image.alpha_composite(canvas, tile)
    return np.array(canvas)


def composite_psd_psd_tools(path):
    """Cross-check only: psd-tools' own composite as uint8 RGB.

    psd-tools 1.14.x blends in linear light, so its RGB values are NOT
    bit-comparable with PIL alpha_composite; use this only as a rough
    structural sanity check.
    """
    _psd_tools()
    from psd_tools import PSDImage

    psd = PSDImage.open(os.path.abspath(os.fspath(path)))
    return np.array(psd.composite(apply_icc=False).convert("RGB"))


# --------------------------------------------------------------------------
# pure-python raw byte parser (no PIL, no psd-tools)
# --------------------------------------------------------------------------
def _read_exact(f, n, what="PSD"):
    data = f.read(n)
    if len(data) != n:
        raise PSDKitError(
            "truncated %s: wanted %d bytes, got %d" % (what, n, len(data))
        )
    return data


def _rle_decode_channel(data, width, height):
    """Decode PackBits RLE data for one PSD channel (runs per scanline)."""
    out = bytearray()
    pos = 0
    data_len = len(data)
    for _row in range(height):
        target = len(out) + width
        while len(out) < target and pos < data_len:
            n = data[pos]
            pos += 1
            if n < 128:
                count = n + 1
                out += data[pos:pos + count]
                pos += count
            elif n > 128:
                count = 257 - n
                if pos >= data_len:
                    break
                out += bytes([data[pos]]) * count
                pos += 1
        if len(out) < target:
            out += b"\x00" * (target - len(out))
    return bytes(out[: width * height])


def _peek_signature(f, end):
    """Return (signature, block_start), skipping one optional even pad byte."""
    pos = f.tell()
    if pos + 4 > end:
        return None, pos
    f.seek(pos)
    sig = f.read(4)
    if sig in (b"8BIM", b"8B64"):
        f.seek(pos)
        return sig, pos
    if pos + 5 <= end:
        f.seek(pos + 1)
        sig2 = f.read(4)
        if sig2 in (b"8BIM", b"8B64"):
            return sig2, pos + 1
    f.seek(pos)
    return None, pos


def parse_psd_raw(path, decode_layers=None):
    """Parse a PSD from raw bytes, independently of PIL and psd-tools.

    decode_layers: optional list of layer names (luni / legacy name) or integer
    indices whose channel data should be decoded to RGBA for byte-exact pixel
    verification.
    """
    path = os.path.abspath(os.fspath(path))
    with open(path, "rb") as f:
        signature = _read_exact(f, 4)
        if signature != b"8BPS":
            raise PSDKitError("not a PSD file (signature %r)" % (signature,))
        version = struct.unpack(">H", _read_exact(f, 2))[0]
        _read_exact(f, 6, "reserved")
        channels, height, width, depth, color_mode = struct.unpack(
            ">HIIHH", _read_exact(f, 14)
        )
        color_mode_len = struct.unpack(">I", _read_exact(f, 4))[0]
        f.seek(color_mode_len, 1)
        image_resources_len = struct.unpack(">I", _read_exact(f, 4))[0]
        f.seek(image_resources_len, 1)
        layer_mask_len = struct.unpack(">I", _read_exact(f, 4))[0]
        layer_mask_end = f.tell() + layer_mask_len
        layer_info_len = struct.unpack(">I", _read_exact(f, 4))[0]
        layer_info_end = f.tell() + layer_info_len
        raw_count = struct.unpack(">h", _read_exact(f, 2))[0]
        layer_count = abs(raw_count)

        records = []
        for index in range(layer_count):
            top, left, bottom, right = struct.unpack(">iiii", _read_exact(f, 16))
            n_channels = struct.unpack(">H", _read_exact(f, 2))[0]
            chan_info = []
            for _ in range(n_channels):
                cid, clen = struct.unpack(">hI", _read_exact(f, 6))
                chan_info.append({"id": int(cid), "length": int(clen)})
            blend_sig = _read_exact(f, 4)
            blend_key = _read_exact(f, 4)
            opacity, clipping, flags, _filler = struct.unpack(
                ">BBBB", _read_exact(f, 4)
            )
            extra_len = struct.unpack(">I", _read_exact(f, 4))[0]
            extra_end = f.tell() + extra_len
            mask_len = struct.unpack(">I", _read_exact(f, 4))[0]
            mask_data = _read_exact(f, mask_len) if mask_len else b""
            mask_flags = None
            mask_bbox = None
            mask_params_len = 0
            if mask_len >= 18:
                m_top, m_left, m_bottom, m_right = struct.unpack(
                    ">iiii", mask_data[:16]
                )
                mask_flags = mask_data[16]
                mask_bbox = (int(m_left), int(m_top), int(m_right), int(m_bottom))
                mask_params_len = mask_data[17]
            elif mask_len:
                mask_flags = mask_data[16] if mask_len > 16 else None
            blending_ranges_len = struct.unpack(">I", _read_exact(f, 4))[0]
            f.seek(blending_ranges_len, 1)
            name_len = _read_exact(f, 1)[0]
            legacy_name = _read_exact(f, name_len) if name_len else b""
            pad = (4 - ((name_len + 1) % 4)) % 4
            if pad:
                f.seek(pad, 1)
            luni = None
            section_type = None
            extra_keys = []
            while True:
                sig, block_start = _peek_signature(f, extra_end)
                if sig is None or block_start + 12 > extra_end:
                    break
                f.seek(block_start + 4)
                key = _read_exact(f, 4)
                block_len = struct.unpack(">I", _read_exact(f, 4))[0]
                if block_start + 12 + block_len > extra_end:
                    break
                block = _read_exact(f, block_len)
                extra_keys.append(key.decode("latin-1"))
                if key == b"luni" and block_len >= 4:
                    n_chars = struct.unpack(">I", block[:4])[0]
                    luni = block[4:4 + n_chars * 2].decode("utf-16-be", "replace")
                elif key == b"lsct" and block_len >= 4:
                    section_type = struct.unpack(">I", block[:4])[0]
            f.seek(extra_end)
            records.append({
                "index": index,
                "raw_name": legacy_name.decode("macroman", "replace"),
                "luni": luni,
                "bbox": (int(left), int(top), int(right), int(bottom)),
                "size": (int(right - left), int(bottom - top)),
                "offset": (int(left), int(top)),
                "channels": chan_info,
                "blend_sig": blend_sig.decode("latin-1"),
                "blend_mode": blend_key.decode("latin-1"),
                "opacity": int(opacity),
                "clipping": int(clipping),
                "flags": int(flags),
                "visible": not bool(flags & 0x02),
                "mask_len": int(mask_len),
                "mask_flags": mask_flags,
                "mask_params_len": int(mask_params_len),
                "mask_bbox": mask_bbox,
                "section_type": section_type,
                "extra_keys": extra_keys,
                "has_alpha_channel": any(c["id"] == -1 for c in chan_info),
            })

        channel_data_start = f.tell()
        positions = []
        cursor = channel_data_start
        for record in records:
            entry = []
            for chan in record["channels"]:
                entry.append(cursor)
                cursor += chan["length"]
            positions.append(entry)
        channel_data_end = cursor

        wanted = decode_layers
        if isinstance(wanted, (str, int)):
            wanted = [wanted]
        wanted_indices = set()
        if wanted:
            for item in wanted:
                if isinstance(item, int):
                    wanted_indices.add(item)
                else:
                    for record in records:
                        if item in (record["luni"], record["raw_name"]):
                            wanted_indices.add(record["index"])

        decoded = {}
        for index in sorted(wanted_indices):
            record = records[index]
            lay_w, lay_h = record["size"]
            chan_arrays = {}
            for chan, offset in zip(record["channels"], positions[index]):
                f.seek(offset)
                compression = struct.unpack(">H", _read_exact(f, 2))[0]
                payload = (
                    _read_exact(f, chan["length"] - 2) if chan["length"] >= 2 else b""
                )
                if lay_w == 0 or lay_h == 0:
                    pixels = b""
                elif compression == 0:
                    expected = lay_w * lay_h
                    pixels = payload[:expected].ljust(expected, b"\x00")
                elif compression == 1:
                    counts = [
                        struct.unpack(">H", payload[i * 2:i * 2 + 2])[0]
                        for i in range(lay_h)
                    ]
                    body = payload[2 * lay_h:]
                    bands = []
                    pos = 0
                    for count in counts:
                        bands.append(
                            _rle_decode_channel(body[pos:pos + count], lay_w, 1)
                        )
                        pos += count
                    pixels = b"".join(bands)
                else:
                    raise PSDKitError(
                        "layer %r channel %d uses compression %d which "
                        "parse_psd_raw() cannot decode"
                        % (record["luni"], chan["id"], compression)
                    )
                chan_arrays[int(chan["id"])] = {
                    "compression": int(compression),
                    "bytes": len(pixels),
                    "sha256": hashlib.sha256(pixels).hexdigest(),
                    "_pixels": pixels,
                }
            rgba = None
            if lay_w and lay_h and all(k in chan_arrays for k in (0, 1, 2)):
                planes = []
                for cid in (0, 1, 2):
                    planes.append(
                        np.frombuffer(
                            chan_arrays[cid]["_pixels"], np.uint8
                        ).reshape(lay_h, lay_w)
                    )
                if -1 in chan_arrays:
                    planes.append(
                        np.frombuffer(
                            chan_arrays[-1]["_pixels"], np.uint8
                        ).reshape(lay_h, lay_w)
                    )
                else:
                    planes.append(np.full((lay_h, lay_w), 255, np.uint8))
                rgba = np.stack(planes, axis=-1)
            decoded[index] = {
                "name": record["luni"],
                "size": record["size"],
                "offset": record["offset"],
                "channels": {
                    cid: {k: v for k, v in info.items() if k != "_pixels"}
                    for cid, info in chan_arrays.items()
                },
                "rgba": rgba,
                "rgba_sha256": (
                    hashlib.sha256(rgba.tobytes()).hexdigest()
                    if rgba is not None
                    else None
                ),
            }

        return {
            "path": path,
            "bytes": os.path.getsize(path),
            "signature": signature.decode("latin-1"),
            "version": int(version),
            "channels": int(channels),
            "size": (int(width), int(height)),
            "depth": int(depth),
            "color_mode": int(color_mode),
            "layer_count_raw": int(raw_count),
            "layer_count": int(layer_count),
            "layer_records": records,
            "layer_names_luni": [r["luni"] for r in records],
            "layer_sections": [r["section_type"] for r in records],
            "group_named_dividers": [
                r["luni"] for r in records if r["section_type"] in (1, 2)
            ],
            "group_open_count": sum(1 for r in records if r["section_type"] == 1),
            "group_closed_count": sum(1 for r in records if r["section_type"] == 2),
            "group_bounding_count": sum(
                1 for r in records if r["section_type"] == 3
            ),
            "divider_record_count": sum(
                1 for r in records if r["section_type"] is not None
            ),
            "channel_data_range": [channel_data_start, channel_data_end],
            "layer_info_range": [channel_data_start, layer_info_end],
            "composite_image_offset": layer_mask_end,
            "decoded": decoded,
            "records_ok": len(records) == layer_count,
        }
