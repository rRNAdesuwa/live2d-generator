"""Separate measured regions of an actual native RGBA while conserving every visible texel."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from derive_front_rig_parts import seam_from_alpha
from frozen_docs import verify_frozen_docs
from layout_native_portrait import native_sources
from prepare_single_front_native import measured_pair_axis
from psd_workflow import read, sha, under, write


def split_fold_rgba(rgba, folds):
    """Separate a measured interior rim, retaining native texels beneath its antialias."""
    height, width = rgba.shape[:2]
    yy, xx = np.ogrid[:height, :width]
    signed = np.full((height, width), 4.0, dtype=np.float32)
    for fold in folds:
        points = np.asarray(fold["edge_xy"], dtype=float)
        if len(points) < 3 or np.any(np.diff(points[:, 0]) <= 0):
            raise ValueError("Measure consecutive points along the material fold")
        edge = np.interp(np.arange(width), points[:, 0], points[:, 1])
        inside = ((xx >= points[0, 0]) & (xx <= points[-1, 0]) & (yy >= fold["top_y"]))
        signed = np.minimum(signed, np.where(inside, yy + .5 - edge[None, :], 4))
    original = rgba[:, :, 3].astype(float) / 255
    front = np.rint(255 * original * np.clip(signed + .5, 0, 1)) / 255
    # Solve source-over for the back opacity. The small internal overlap on
    # fully opaque texels keeps independently sampled edges closed in the PSD.
    back = np.divide(original - front, 1 - front, out=np.zeros_like(front), where=front < 1)
    back[(front == 1) & (signed < 2)] = 1
    children = []
    for opacity in (front, back):
        image = rgba.copy()
        image[:, :, 3] = np.rint(255 * np.clip(opacity, 0, 1)).astype(np.uint8)
        image[image[:, :, 3] == 0] = 0
        children.append(image)
    return children


def partition(alpha, row):
    method = row["method"]
    if method == "paired_gap":
        geometry = measured_pair_axis(alpha)
        axis = geometry["axis_x_native"]
        return np.broadcast_to(np.arange(alpha.shape[1]) >= axis, alpha.shape), geometry
    if method == "measured_seam":
        seam = seam_from_alpha(alpha, row["band"], row["center"])
        contact = int(np.count_nonzero(alpha[np.arange(len(seam)), seam] >= 128))
        if contact > row["max_contact_rows"]:
            raise ValueError("The proposed seam crosses a continuous opaque surface")
        return np.arange(alpha.shape[1])[None, :] >= seam[:, None], {"opaque_contact_rows": contact}
    if method != "native_components":
        raise ValueError("Unsupported native partition")
    labels, count = ndimage.label(alpha >= 16, np.ones((3, 3), dtype=bool))
    if count < 2:
        raise ValueError("No separate native components at the declared landmarks")
    ids = {int(labels[y, x]) for x, y in row["selected_inside_xy"]}
    if 0 in ids or len(ids) == count:
        raise ValueError("Points must lie inside the selected native components")
    # Only attribute the antialiased fringe. Every original alpha and colour
    # survives in exactly one child, including faint isolated pixels.
    nearest = ndimage.distance_transform_edt(labels == 0, return_indices=True, return_distances=False)
    return np.isin(labels[tuple(nearest)], list(ids)), {"selected_components": sorted(ids),
                                                       "total_components": count}


def build(spec_path):
    cfg = read(spec_path)
    project = Path(cfg["project"]).resolve()
    if not spec_path.resolve().is_relative_to(project / "processed/config"):
        raise ValueError("Use the registered project specification")
    base, sources = native_sources(project, cfg)
    split = Path(cfg["native_receipts"][0]["path"]).parent.resolve()
    output = under(cfg["output"], split)
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for row in cfg["partitions"]:
        parent = Path(row["parent"]).resolve()
        if sha(parent) != sources[parent]["sha256"] or not row["reason"]:
            raise ValueError("Unexpected native parent or missing reason")
        with Image.open(parent) as image:
            rgba = np.asarray(image.convert("RGBA"))
        alpha = rgba[:, :, 3]
        if row["method"] == "measured_native_folds":
            depth = under(row["depth"], split)
            if sha(depth) != row["depth_sha256"]:
                raise ValueError("This fold does not refer to the reviewed native depth")
            children = split_fold_rgba(rgba, row["folds"])
            measurements = {"folds": row["folds"], "depth": str(depth), "depth_sha256": sha(depth)}
        else:
            mask, measurements = partition(alpha, row)
            children = [np.where(belongs[:, :, None], rgba, 0) for belongs in (~mask, mask)]
        if len(row["child_names"]) != 2 or len(set(row["child_names"])) != 2:
            raise ValueError("A two-way partition needs two distinct names")
        for name, child in zip(row["child_names"], children):
            if not name.isascii() or not name.isidentifier():
                raise ValueError("Use portable part names")
            path = output / (name + ".png")
            if path.exists() or not np.any(child[:, :, 3]):
                raise ValueError("Repeated or empty child: " + name)
            Image.fromarray(child).save(path)
            records.append({"kind": "native_rgba_partition", "path": str(path), "sha256": sha(path),
                            "parent": str(parent), "parent_sha256": sha(parent), "method": row["method"],
                            "measurements": measurements, "reason": row["reason"]})
    write(output / "derivatives.json", {"source_sha256": base["input_sha256"],
          "frozen": verify_frozen_docs(), "spec": str(spec_path), "spec_sha256": sha(spec_path),
          "outputs": records, "pixel_policy": "native parent RGB, registered geometric partitions; internal folds preserve source-over coverage"})
    print(output / "derivatives.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    build(parser.parse_args().spec)
