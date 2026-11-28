"""Write offset RGBA textures to a grouped PSD and verify them after reopening it."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms
from psd_tools import PSDImage
from psd_tools.constants import Compression, Resource, Tag
from psd_tools.psd.image_resources import ImageResource

from frozen_docs import verify_frozen_docs
from psd_workflow import read, sha, write


def export(project, layout_file, approval):
    project = project.resolve()
    layout_file = layout_file.resolve()
    if not layout_file.is_relative_to(project / "processed"):
        raise ValueError("Expected a registered layout from this project")
    layout, review = read(layout_file), read(approval)
    if (layout["frozen"] != verify_frozen_docs() or sha(layout["source"]) != layout["source_sha256"]
            or review["layout_sha256"] != sha(layout_file) or review["pass_for_psd"] is not True
            or sha(review["annotation"]) != review["annotation_sha256"]):
        raise ValueError("The original, layout or its inspection has changed")
    store = project.parents[1] / "output/psd" / project.name
    store.mkdir(parents=True, exist_ok=True)
    index = 1
    while (store / f"export_{index:03d}").exists():
        index += 1
    out = store / f"export_{index:03d}"
    out.mkdir()
    size = tuple(layout["grid"]["canvas"])
    document = PSDImage.new(mode="RGBA", size=size)
    document.image_resources[Resource.ICC_PROFILE] = ImageResource(
        key=Resource.ICC_PROFILE, data=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    group = None
    groups = set()
    for row in layout["layers"]:
        source = Path(row["tile"])
        if sha(source) != row["tile_sha256"]:
            raise ValueError("A reviewed texture changed: " + row["slot"])
        name = row["group"]
        if group is None or group.name != name:
            if name in groups:
                raise ValueError("Noncontiguous group would change drawing order: " + name)
            group = document.create_group([], name=name)
            groups.add(name)
        with Image.open(source) as image:
            layer = document.create_pixel_layer(image.convert("RGBA"), name=row["slot"],
                                                left=row["xy"][0], top=row["xy"][1],
                                                compression=Compression.RLE)
        if layer.has_mask():
            layer.remove_mask()
        group.append(layer)
        layer.visible = row.get("visible", True)
    document.tagged_blocks.set_data(Tag.SAVING_MERGED_TRANSPARENCY)
    path = out / "base_open.psd"
    document.save(path)
    del document
    reopened = PSDImage.open(path)
    layers = [layer for layer in reopened.descendants() if not layer.is_group()]
    if (reopened.size != size or reopened.depth != 8
            or [layer.name for layer in layers] != [row["slot"] for row in layout["layers"]]):
        raise ValueError("Reopened PSD canvas, bit depth or layer order differs")
    results = []
    for layer, row in zip(layers, layout["layers"]):
        if (layer.has_mask() or layer.opacity != 255 or layer.parent.name != row["group"]
                or layer.is_visible() != row.get("visible", True)
                or [layer.left, layer.top] != row["xy"] or list(layer.size) != row["size"]):
            raise ValueError("PSD layer registration differs: " + layer.name)
        actual = np.asarray(layer.topil().convert("RGBA"))
        with Image.open(row["tile"]) as image:
            wanted = np.asarray(image.convert("RGBA"))
        alpha = wanted[:, :, 3]
        if not np.array_equal(actual[:, :, 3], alpha) or not np.array_equal(actual[alpha > 0], wanted[alpha > 0]):
            raise ValueError("Reopened RGBA differs: " + layer.name)
        results.append({"slot": layer.name, "group": layer.parent.name, "bbox": list(layer.bbox),
                        "source_sha256": row["tile_sha256"], "visible": layer.is_visible(),
                        "alpha_equal": True, "visible_rgba_equal": True})
    composite = reopened.composite(force=True).convert("RGBA")
    composite.save(out / "psd_readback.png")
    manifest = {"project": project.name, "variant": "base_open", "psd": str(path),
                "psd_sha256": sha(path), "canvas": size, "frozen": verify_frozen_docs(),
                "layout": str(layout_file), "layout_sha256": sha(layout_file),
                "split_approval": str(approval), "split_approval_sha256": sha(approval),
                "layers": results, "readback": str(out / "psd_readback.png"),
                "readback_sha256": sha(out / "psd_readback.png"), "readback_visual_review": "pending"}
    write(out / "manifest.json", manifest)
    print(out / "manifest.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("layout", type=Path)
    parser.add_argument("approval", type=Path)
    args = parser.parse_args()
    export(args.project, args.layout, args.approval)
