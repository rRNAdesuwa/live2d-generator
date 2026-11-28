"""Inspect cuff and collar ordering on original native skin and cloth textures."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from inspect_registered_witnesses import frame
from partition_registered_texture import split_fold_rgba
from psd_workflow import read, sha, write


def inspect(spec_path, version):
    cfg = read(spec_path)
    split = Path(cfg["split"])
    record = read(split / "execution-receipt.json")
    body = next(group for group in record["groups"] if group["group"] == 0)
    transform = body["source_to_group"]
    original = Image.open(record["input"]).convert("RGBA")
    index = {}
    for name, row in cfg["drawn_boundaries"].items():
        parent = Path(row.get("updated_parent", split / "raw_body" / (row["part"] + ".png")))
        middle = split / "raw_body" / (row["between"] + ".png")
        if sha(parent) != row.get("updated_parent_sha256", row["parent_sha256"]) or sha(middle) != row["between_sha256"]:
            raise ValueError("Changed cloth or skin material for " + name)
        whole = Image.open(parent).convert("RGBA")
        front, back = [Image.fromarray(a) for a in split_fold_rgba(np.array(whole), row["folds"])]
        source_images = {"front": front, "back": back, "attachment": Image.open(middle).convert("RGBA"), "whole": whole}
        sources = {k:(im, transform["scale"], transform["translation"]) for k, im in source_images.items()}
        stack = ["back", "attachment", "front"]
        tests = [("Original", [], None), ("Unsplit cloth over skin", ["attachment", "whole"], None),
                 ("Corrected rest", stack, None), ("Front hidden", ["back", "attachment"], None),
                 ("Skin hidden", ["back", "front"], None), ("Skin left 3 px", stack, [-3, 0]),
                 ("Skin right 3 px", stack, [3, 0]), ("Skin up 3 px", stack, [0, -3])]
        panel = (263, 215)
        sheet = Image.new("RGB", (1080, 486), "#f3f5f8")
        draw = ImageDraw.Draw(sheet)
        for i, (label, layers, shift) in enumerate(tests):
            tile = {"box": row["box_original"], "layers": layers, "reference": not layers}
            if shift:
                tile["move"] = {"attachment": shift}
            im = frame(tile, panel, sources, original)
            x, y = i % 4 * 270, i // 4 * 243
            sheet.paste(im, (x + (270 - im.width) // 2, y + (215 - im.height) // 2))
            draw.text((x + 5, y + 220), f"{i + 1}. {label}", fill="black")
        target = spec_path.parent / f"{name}_fold_{version}.png"
        sheet.save(target)
        restored = Image.alpha_composite(back, front)
        difference = np.abs(np.asarray(restored.getchannel("A"), dtype=int) -
                            np.asarray(whole.getchannel("A"), dtype=int))
        if difference.max() > 1:
            raise ValueError("Internal fold compositing changed native coverage")
        index[name] = {"sheet": str(target), "sheet_sha256": sha(target), "parent_sha256": sha(parent),
                       "skin_sha256": sha(middle), "crop": row["box_original"], "states": tests,
                       "max_alpha_error_native_8bit": int(difference.max())}
    write(spec_path.parent / f"fold_checks_{version}.json",
          {"source_sha256": record["input_sha256"], "geometry_sha256": sha(spec_path), "checks": index})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("version")
    args = parser.parse_args()
    inspect(args.spec, args.version)
