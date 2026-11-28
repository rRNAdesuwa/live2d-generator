"""Import the indexed, unbound expression artwork alongside the character layers."""
from pathlib import Path

from PIL import Image

from library_assets import LIBRARY, expression, mouth, read_index
from psd_workflow import read, sha


def selected_parts():
    cheeks = expression("cheek-blush-v1", 0, 0)
    spiral = expression("spiral-eye-v1", 0, 0)
    lips = mouth("normal", 0, 0, "wide")
    mouth_asset = next(item for item in read_index()["assets"] if item["id"] == "mouth-art-v1")
    manifest = read(LIBRARY / mouth_asset["path"] / "manifest.json")
    view = next(item for item in manifest["sets"] if item["kind"] == "normal" and item["yaw"] == item["pitch"] == 0)
    anchors = view["states"]["wide"]["anchors"]
    entries = {}
    for item in cheeks["parts_bottom_to_top"]:
        if not item["optional"]:
            entries["Indexed_" + item["slot"]] = {**item, "asset_id": cheeks["asset_id"],
                "anchor": cheeks["nominal_anchors"]["cheek_center_" + item["slot"][-1]]}
    for side in ("L", "R"):
        entries["Indexed_spiral_" + side] = {**spiral["parts_bottom_to_top"][0], "asset_id": spiral["asset_id"],
            "anchor": spiral["nominal_anchors"]["center"], "radius": spiral["nominal_anchors"]["radius"]}
    for item in lips["parts_bottom_to_top"]:
        entries["Indexed_" + item["slot"]] = {**item, "asset_id": "mouth-art-v1",
            "anchor": [anchors["upper_mid"][0], anchors["corner_image_left"][1]],
            "width": anchors["corner_image_right"][0] - anchors["corner_image_left"][0],
            "height": anchors["lower_mid_checkpoint"][1] - anchors["upper_mid"][1]}
    for item in entries.values():
        if sha(item["png"]) != item["sha256"]:
            raise ValueError("Registered expression artwork has changed: " + item["png"])
    return entries


def import_size(canvas, source_size):
    ratio = min(1., *(outer / inner for outer, inner in zip(canvas, source_size)))
    return tuple(max(1, round(n * ratio)) for n in source_size)


def import_parts(canvas, rows, layers, parts):
    """Preserve high-resolution library texels; registration occurs in the native mesh."""
    selection = selected_parts()
    for identifier, item in selection.items():
        with Image.open(item["png"]) as source:
            raw = source.convert("RGBA")
        working = import_size(canvas, raw.size)
        image = Image.new("RGBA", canvas)
        image.paste(raw if raw.size == working else raw.resize(working, Image.Resampling.LANCZOS), (0, 0))
        x, y, right, bottom = image.getchannel("A").getbbox()
        rows.append({"artmesh_id": identifier, "slot": item["slot"], "part": "IndexedExpressions",
            "source": str(Path(item["png"])), "image_sha256": item["sha256"], "asset_id": item["asset_id"],
            "mesh_rect": [x, y, right - x, bottom - y], "source_kind": "prepared_generic_asset",
            "draw_order": 10, "pose": "center_level", "import_size": list(working),
            "native_source_size": list(raw.size)})
        layers.append({"name": identifier, "image": image, "visible": True})
        parts.setdefault("IndexedExpressions", []).append(identifier)
    return selection
