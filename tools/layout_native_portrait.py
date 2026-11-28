"""Register selected native textures and their exact placement for a portrait PSD."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from frozen_docs import verify_frozen_docs
from indexed_expression_parts import selected_parts
from native_texture_registration import place_native, portrait_grid
from prepare_ds_native_static import geometric_points
from psd_workflow import read, sha, under, write


def expression_layers(out, grid, placements):
    """Place editable, initially hidden library artwork at the character's features."""
    assets = selected_parts()
    if set(placements) != set(assets):
        raise ValueError("Every selected library slot needs a measured placement")
    layers = []
    for name, item in assets.items():
        placement = placements[name]
        scale = placement["source_scale"] * grid["scale"]
        with Image.open(item["png"]) as opened:
            raw = opened.convert("RGBA")
        resized = raw.resize(tuple(max(1, round(v * scale)) for v in raw.size),
                             resample=Image.Resampling.LANCZOS)
        bounds = resized.getchannel("A").getbbox()
        actual_scale = [resized.size[i] / raw.size[i] for i in (0, 1)]
        origin = [round(placement["center"][i] * grid["scale"] + grid["translation"][i]
                        - item["anchor"][i] * actual_scale[i]) for i in (0, 1)]
        xy = [origin[i] + bounds[i] for i in (0, 1)]
        tile = resized.crop(bounds)
        tile_path = out / (name + ".png")
        tile.save(tile_path)
        layers.append({"slot":name, "group":"Expressions", "part":"IndexedExpressions",
                       "draw_order":10, "source":str(item["png"]), "asset_id":item["asset_id"],
                       "library_sha256":item["sha256"], "library_anchor":item["anchor"],
                       "source_placement":placement, "library_to_canvas":{"origin":origin,"scale":actual_scale},
                       "tile":str(tile_path), "tile_sha256":sha(tile_path), "xy":xy,
                       "size":list(tile.size), "visible":False})
    return layers


def native_sources(project, spec):
    freeze = verify_frozen_docs()
    allowed = project / "raw/splited"
    sources = {}
    base = None
    for item in spec["native_receipts"]:
        path = under(item["path"], allowed)
        receipt = read(path)
        if (sha(path) != item["sha256"] or receipt["frozen_snapshot"] != freeze
                or receipt["status"] != "completed" or receipt["input_sha256"] != spec["source_sha256"]
                or receipt["source_commit"] != "df019de5129d6c4b406587a14c3501669441a783"):
            raise ValueError("The native receipt does not match this picture")
        if base is None:
            base = receipt
        for group in receipt["groups"]:
            for part in group["parts"]:
                if part["tag"] == "head":
                    continue
                source = under(part["native_path"], path.parent)
                sources[source] = {"kind": "native_generated", "sha256": part["native_sha256"],
                                   "transform": group["source_to_group"], "receipt": str(path),
                                   "receipt_sha256": item["sha256"], "tag": part["tag"]}
    for item in spec.get("derivations", []):
        registry = under(item["path"], allowed)
        record = read(registry)
        if sha(registry) != item["sha256"] or record["source_sha256"] != spec["source_sha256"]:
            raise ValueError("The native derivation record changed")
        for row in record["outputs"]:
            parent = under(row["parent"], allowed)
            if parent not in sources or sha(parent) != row["parent_sha256"]:
                raise ValueError("Derivative lacks its native parent")
            source = under(row["path"], registry.parent)
            sources[source] = {**sources[parent], "kind": row["kind"], "sha256": row["sha256"],
                               "derivation": str(registry), "derivation_sha256": item["sha256"],
                               "parent": str(parent), "parent_sha256": row["parent_sha256"]}
    if base is None or sha(base["input"]) != spec["source_sha256"]:
        raise ValueError("No verified base split")
    return base, sources


def build(spec_path):
    spec_path = spec_path.resolve()
    spec = read(spec_path)
    project = Path(spec["project"]).resolve()
    if not spec_path.is_relative_to(project / "processed/config"):
        raise ValueError("Use a project-owned layout specification")
    base, sources = native_sources(project, spec)
    head = next(row for row in base["groups"] if row["group"] == 1)
    with Image.open(base["input"]) as original:
        grid = portrait_grid(original.size, head["source_to_group"])
    out = under(spec["layout_folder"], project / "processed")
    out.mkdir(exist_ok=False)
    slots = set()
    used = set()
    layers = expression_layers(out, grid, spec["indexed_placements"]) if spec.get("indexed_placements") else []
    for choice in spec["layers"]:
        slot = choice["slot"]
        path = Path(choice["source"]).resolve()
        if slot in slots or path in used or not slot.isascii() or not slot.isidentifier():
            raise ValueError("Layer sources and portable slot names must be unique")
        info = sources[path]
        if sha(path) != info["sha256"] or not choice["observation"]:
            raise ValueError("Missing visual observation or stale texture for " + slot)
        with Image.open(path) as image:
            if image.mode != "RGBA":
                raise ValueError("Expected native RGBA for " + slot)
            anchors, holdout = geometric_points(np.asarray(image.getchannel("A")))
            tile, xy = place_native(image, info["transform"], grid)
        tile_path = out / (slot + ".png")
        tile.save(tile_path)
        layers.append({**choice, "native": info, "anchors_native": anchors,
                       "independent_point_native": holdout, "tile": str(tile_path),
                       "tile_sha256": sha(tile_path), "xy": list(xy), "size": list(tile.size)})
        used.add(path)
        slots.add(slot)
    manifest = {"grid": grid, "layers": layers, "source": base["input"],
                "source_sha256": spec["source_sha256"], "frozen": verify_frozen_docs(),
                "selection": str(spec_path), "selection_sha256": sha(spec_path),
                "character_pixels": "registered native sources", "order": "back_to_front"}
    write(out / "layout.json", manifest)
    print(out / "layout.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    build(parser.parse_args().spec)
