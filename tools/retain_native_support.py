"""Trim isolated decoder specks beyond the measured anatomical extent of a native part."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from frozen_docs import verify_frozen_docs
from layout_native_portrait import native_sources
from psd_workflow import read, sha, under, write


def build(spec):
    cfg = read(spec)
    project = Path(cfg["project"]).resolve()
    if not spec.resolve().is_relative_to(project / "processed/config"):
        raise ValueError("The support measurements must belong to the project")
    _, sources = native_sources(project, cfg)
    out = under(cfg["output"], Path(cfg["native_receipts"][0]["path"]).parent)
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for row in cfg["parts"]:
        parent = Path(row["parent"]).resolve()
        if sha(parent) != sources[parent]["sha256"] or not row["name"].isidentifier():
            raise ValueError("Unexpected texture or slot")
        rgba = np.array(Image.open(parent).convert("RGBA"))
        opacity = rgba[:, :, 3]
        labels, _ = ndimage.label(opacity >= 16, np.ones((3, 3), dtype=bool))
        objects = ndimage.find_objects(labels)
        components = []
        for x, y in row["inside_xy"]:
            label = int(labels[y, x])
            if not label:
                raise ValueError(f"Point {x}, {y} outside {parent.name}")
            ys, xs = objects[label - 1]
            components.append([xs.start, ys.start, xs.stop, ys.stop])
        pad = row.get("antialias_margin", 8)
        x0 = max(0, min(b[0] for b in components) - pad)
        y0 = max(0, min(b[1] for b in components) - pad)
        x1 = min(rgba.shape[1], max(b[2] for b in components) + pad)
        y1 = min(rgba.shape[0], max(b[3] for b in components) + pad)
        keep = np.zeros(opacity.shape, dtype=bool)
        keep[y0:y1, x0:x1] = True
        lost = opacity[~keep]
        # On a thin closed mouth the total ink is small. The exterior can be
        # numerous one-level specks, even when only two texels reach 16/255.
        if (np.count_nonzero(lost >= 16) > 36 or int(lost.max(initial=0)) > 64
                or lost.astype(float).sum() > max(8192, .018 * opacity.astype(float).sum())):
            raise ValueError(f"Measure the separated shapes or enlarge the margin for {row['name']}: "
                             f"{np.count_nonzero(lost >= 16)} pixels, peak {lost.max(initial=0)}, "
                             f"sum {int(lost.sum())}")
        result = rgba.copy()
        result[~keep] = 0
        path = out / (row["name"] + ".png")
        Image.fromarray(result).save(path)
        records.append({"kind":"native_component_support", "path":str(path), "sha256":sha(path),
                        "parent":str(parent), "parent_sha256":sha(parent), "bounds_native":[x0,y0,x1,y1],
                        "core_components":components, "inside_xy":row["inside_xy"],
                        "maximum_excluded_alpha":int(lost.max(initial=0)), "excluded_alpha_sum":int(lost.sum()),
                        "exterior_pixels_at_alpha16":int(np.count_nonzero(lost >= 16)),
                        "inside_all_four_channels_identical":bool(np.array_equal(result[keep], rgba[keep]))})
    write(out / "derivatives.json", {"source_sha256": cfg["source_sha256"], "frozen":verify_frozen_docs(),
          "measurement_spec":str(spec), "measurement_spec_sha256":sha(spec), "outputs":records,
          "operation":"Keep the full native rectangle around measured anatomical components including antialias. "
                      "Remove only distant disconnected neural specks, in native coordinates. No recolouring."})
    print(out / "derivatives.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    build(parser.parse_args().spec)
