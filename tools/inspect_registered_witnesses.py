"""Review registered image regions in the native resolution of each split group."""
import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw

from frozen_docs import verify_frozen_docs
from psd_workflow import read, sha, write


def frame(tile, panel, sources, reference):
    box = tile["box"]
    zoom = min(1.8, panel[0] / (box[2] - box[0]), panel[1] / (box[3] - box[1]))
    size = tuple(round(zoom * (box[i + 2] - box[i])) for i in range(2))
    if tile.get("reference"):
        return reference.crop(box).resize(size, Image.Resampling.LANCZOS).convert("RGB")
    checker = Image.new("RGBA", size, tile.get("background", "#dadde3"))
    if "background" not in tile:
        draw = ImageDraw.Draw(checker)
        for y in range(0, size[1], 14):
            for x in range((y // 14 % 2) * 14, size[0], 28):
                draw.rectangle((x, y, x + 13, y + 13), fill="#bec4cd")
    for name in tile["layers"]:
        picture, scale, (tx, ty) = sources[name]
        dx, dy = tile.get("move", {}).get(name, [0, 0])
        inverse = (scale / zoom, 0, (box[0] - dx) * scale + tx,
                   0, scale / zoom, (box[1] - dy) * scale + ty)
        placed = picture.transform(size, Image.Transform.AFFINE, inverse,
                                   resample=Image.Resampling.BICUBIC)
        checker.alpha_composite(placed)
    return checker.convert("RGB")


def run(spec_path):
    spec = read(spec_path)
    project = Path(spec["project"]).resolve()
    if not spec_path.resolve().is_relative_to(project / "processed/config"):
        raise ValueError("Use this project's inspection specification")
    split = Path(spec["split"]).resolve()
    if not split.is_relative_to(project / "raw/splited"):
        raise ValueError("Unexpected split")
    record = read(split / "execution-receipt.json")
    source = Path(record["input"])
    if verify_frozen_docs() != record["frozen_snapshot"] or sha(source) != spec["source_sha256"]:
        raise ValueError("The reference painting or the frozen requirements changed")
    source_map = {}
    source_records = {}
    used = {name for t in spec["tiles"] for name in t.get("layers", [])}
    overrides = {}
    if "overrides" in spec:
        index = Path(spec["overrides"]["path"]).resolve()
        replacements = read(index)
        if (not index.is_relative_to(project / "processed/config")
                or sha(index) != spec["overrides"]["sha256"]
                or replacements["source_sha256"] != record["input_sha256"]):
            raise ValueError("Different derivative selection")
        overrides = replacements["overrides"]
    for group in record["groups"]:
        scale = group["source_to_group"]["scale"]
        shift = group["source_to_group"]["translation"]
        for entry in group["parts"]:
            name = entry["tag"]
            if name not in used:
                continue
            path = Path(entry["native_path"])
            if not path.resolve().is_relative_to(split) or sha(path) != entry["native_sha256"]:
                raise ValueError("Native layer changed: " + name)
            if name in overrides:
                replacement = overrides[name]
                derived = Path(replacement["source"]).resolve()
                registry = Path(replacement["registry"]).resolve()
                if (not derived.is_relative_to(split) or not registry.is_relative_to(split)
                        or replacement["parent_sha256"] != entry["native_sha256"]
                        or sha(derived) != replacement["sha256"] or sha(registry) != replacement["registry_sha256"]):
                    raise ValueError("Changed native derivative: " + name)
                path = derived
            with Image.open(path) as image:
                source_map[name] = (image.convert("RGBA"), scale, shift)
            source_records[name] = {"path": str(path), "sha256": sha(path),
                                    "native_parent_sha256": entry["native_sha256"],
                                    "source_to_group": group["source_to_group"]}
    if set(source_map) != used:
        raise ValueError("Some required native layers have not been generated: " + str(used - set(source_map)))
    panel = tuple(spec["panel"])
    columns = spec["columns"]
    height = panel[1] + 26
    rows = math.ceil(len(spec["tiles"]) / columns)
    sheet = Image.new("RGB", (columns * (panel[0] + 4), rows * height), "#f5f6f8")
    draw = ImageDraw.Draw(sheet)
    with Image.open(source) as original:
        for index, tile in enumerate(spec["tiles"]):
            rendered = frame(tile, panel, source_map, original)
            x = index % columns * (panel[0] + 4)
            y = index // columns * height
            sheet.paste(rendered, (x + (panel[0] - rendered.width) // 2,
                                   y + (panel[1] - rendered.height) // 2))
            draw.text((x + 4, y + panel[1] + 3), f"{index + 1}. {tile['label']}", fill="#242833")
    target = spec_path.with_suffix(".png")
    sheet.save(target)
    write(target.with_suffix(".evidence.json"), {
        "source": str(source), "source_sha256": sha(source), "native_layers": source_records,
        "tiles": spec["tiles"], "sheet": str(target), "sheet_sha256": sha(target),
        "witness_spec_sha256": sha(spec_path), "purpose": "QA only",
    })
    print(target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    run(parser.parse_args().spec)
