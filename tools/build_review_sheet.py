"""Make a review-only contact sheet and record how to find each original frame."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from frozen_docs import verify_frozen_docs


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(spec_path):
    spec_path = spec_path.resolve()
    spec = json.loads(spec_path.read_text(encoding="utf-8-sig"))
    root = Path(__file__).resolve().parents[1]
    folder = spec_path.parent
    sheet_path = folder / "sheet.png"
    manifest_path = folder / "sheet.json"
    if sheet_path.exists() or manifest_path.exists():
        raise FileExistsError("Choose a new review directory to keep the earlier evidence.")
    freeze = verify_frozen_docs(root)
    canvas = Image.new("RGB", tuple(spec["size"]), "#e8ebef")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 20)
    frames = []
    for cell in spec["cells"]:
        path = (root / cell["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Frame must belong to this workspace: {path}")
        with Image.open(path) as raw:
            picture = ImageOps.exif_transpose(raw).convert("RGBA")
        crop = cell.get("crop", [0, 0, *picture.size])
        x, y, width, height = cell["tile"]
        if not (0 <= crop[0] < crop[2] <= picture.width and 0 <= crop[1] < crop[3] <= picture.height):
            raise ValueError(f"Source crop is outside {path}")
        if not (0 <= x < x + width <= canvas.width and 0 <= y < y + 32 < y + height <= canvas.height):
            raise ValueError(f"Tile is outside the sheet: {cell['label']}")
        patch = ImageOps.contain(picture.crop(tuple(crop)), (width, height - 32), Image.Resampling.LANCZOS)
        left = x + (width - patch.width) // 2
        top = y + 32 + (height - 32 - patch.height) // 2
        draw.rectangle((x, y, x + width - 1, y + height - 1), fill=cell.get("background", "white"))
        canvas.paste(patch, (left, top), patch.getchannel("A"))
        draw.rectangle((x, y, x + width - 1, y + 31), fill="#28313e")
        draw.text((x + 6, y + 3), cell["label"], font=font, fill="white")
        frames.append({**cell, "path": str(path), "sha256": digest(path), "source_size": list(picture.size),
                       "crop": crop, "sheet_image_box": [left, top, left + patch.width, top + patch.height]})
    canvas.save(sheet_path)
    manifest = {"purpose": "review_only", "stage": spec["stage"], "freeze": freeze,
                "spec_sha256": digest(spec_path), "frames": frames, "sheet": str(sheet_path),
                "sheet_sha256": digest(sheet_path)}
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(frames)} review tiles, SHA-256 {manifest['sheet_sha256']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    build(parser.parse_args().spec)
