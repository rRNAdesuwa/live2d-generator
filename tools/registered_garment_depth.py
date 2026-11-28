"""Separate the garment, its rear panel and its background using native SeeThrough depth."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from frozen_docs import verify_frozen_docs
from layout_native_portrait import native_sources
from psd_workflow import read, sha, under, write


def connected(mask, seed):
    labels, _ = ndimage.label(mask, np.ones((3, 3), dtype=bool))
    code = labels[seed[1], seed[0]]
    if not code:
        raise ValueError(f"The measured witness {seed} is outside its depth plane")
    return labels == code


def with_coverage(rgba, alpha):
    output = rgba.copy()
    output[:, :, 3] = np.rint(np.clip(alpha, 0, 1) * 255).astype(np.uint8)
    output[output[:, :, 3] == 0] = 0
    return output


def split(spec_path):
    cfg = read(spec_path)
    project = Path(cfg["project"]).resolve()
    base, sources = native_sources(project, cfg)
    folder = Path(cfg["native_receipts"][0]["path"]).parent
    parent = under(cfg["parent"], folder)
    depth_file = under(cfg["depth"], folder)
    if sha(parent) != sources[parent]["sha256"] or sha(depth_file) != cfg["depth_sha256"]:
        raise ValueError("Native garment or registered depth changed")
    rgba = np.array(Image.open(parent).convert("RGBA"))
    depth = np.asarray(Image.open(depth_file).convert("L"), dtype=np.float32)
    alpha = rgba[:, :, 3].astype(np.float32) / 255
    body = connected((depth <= cfg["garment_limit"]) & (alpha > .04), cfg["garment_seed"])
    core = ndimage.binary_erosion(body, iterations=2)
    nearest = ndimage.distance_transform_edt(~core, return_indices=True, return_distances=False)
    inside_depth = depth[tuple(nearest)]
    outer = cfg["background_depth"]
    edge = np.clip((outer - depth) / np.maximum(1, outer - inside_depth), 0, 1)
    matte = np.where(core, 1., edge * ndimage.binary_dilation(body, iterations=2))
    garment = with_coverage(rgba, matte * alpha)
    garment_alpha = garment[:, :, 3].astype(np.float32) / 255
    support = ndimage.binary_erosion(body, iterations=3)
    support[:cfg["rear_starts_y"]] = False
    rear_seed = connected(support & (depth >= cfg["rear_limit"]), cfg["rear_seed"])
    neighborhood = ndimage.binary_dilation(rear_seed, iterations=6)
    rear_fraction = neighborhood * np.clip((depth - cfg["rear_ramp"][0]) /
                                           (cfg["rear_ramp"][1] - cfg["rear_ramp"][0]), 0, 1)
    front_alpha = np.rint(255 * garment_alpha * (1 - rear_fraction)) / 255
    back_alpha = np.divide(garment_alpha - front_alpha, 1 - front_alpha,
                           out=np.zeros_like(front_alpha), where=front_alpha < 1)
    back_alpha[(front_alpha == 1) & ndimage.binary_dilation(rear_seed, iterations=2)] = 1
    out = under(cfg["output"], folder)
    out.mkdir(parents=True, exist_ok=False)
    results = []
    def save(name, pixels, source):
        target = out / (name + ".png")
        Image.fromarray(pixels).save(target)
        results.append({"kind": "seethrough_depth_partition", "path": str(target), "sha256": sha(target),
                        "parent": str(source), "parent_sha256": sha(source), "depth": str(depth_file),
                        "depth_sha256": cfg["depth_sha256"]})
        return target
    cloth = save("garment_full", garment, parent)
    save("background_plane", with_coverage(rgba, alpha * (1 - matte)), parent)
    save("coat_front_with_shirt", with_coverage(garment, front_alpha), cloth)
    save("coat_inner_back", with_coverage(garment, back_alpha), cloth)
    Image.fromarray((255 * matte).round().astype(np.uint8)).save(out / "garment_depth_matte.png")
    write(out / "derivatives.json", {"source_sha256": base["input_sha256"], "frozen": verify_frozen_docs(),
          "spec": str(spec_path), "spec_sha256": sha(spec_path), "outputs": results,
          "matte_sha256": sha(out / "garment_depth_matte.png"),
          "operation": "native depth connected planes and depth edge coverage on unchanged native RGB"})
    print(out / "derivatives.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    split(parser.parse_args().spec)
