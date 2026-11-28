"""Produce review images and component measurements from a recorded SeeThrough group."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from frozen_docs import verify_frozen_docs
from prepare_front_rig_parts import contact
from psd_workflow import read, sha, under, write
from split_head_grid import BODY, HEAD


def measure(path):
    with Image.open(path) as image:
        if image.mode != "RGBA":
            raise ValueError(f"Expected native RGBA at {path}")
        alpha = np.asarray(image.getchannel("A"))
    labels, count = ndimage.label(alpha >= 16, np.ones((3, 3), dtype=bool))
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    bounds = ndimage.find_objects(labels)
    components = []
    for index in np.argsort(areas[1:])[::-1][:10]:
        rows, columns = bounds[index]
        components.append({"area": int(areas[index + 1]),
                           "xyxy": [columns.start, rows.start, columns.stop, rows.stop]})
    return {"max_alpha": int(alpha.max()), "pixels_alpha16": int(areas[1:].sum()),
            "components_alpha16": count, "largest_components": components}


def inspect(project, group_number):
    project = project.resolve()
    plan = read(project / "raw/config/plan.json")
    job = next(row for row in plan["jobs"] if row["id"] == "base_open")
    attempt = f"a{job['attempt']:02d}"
    split = project / "raw/splited/base_open" / attempt
    receipt = read(split / "execution-receipt.json")
    if receipt["frozen_snapshot"] != verify_frozen_docs() or sha(receipt["input"]) != receipt["input_sha256"]:
        raise ValueError("Source painting or frozen documents have changed")
    group = next((row for row in receipt["groups"] if row["group"] == group_number), None)
    names = BODY if group_number == 0 else HEAD
    if group is None or [part["tag"] for part in group["parts"]] != names:
        raise ValueError("The selected native group is still incomplete")
    target = project / "processed/config" / f"split_review_{attempt}"
    target.mkdir(exist_ok=True)
    title = "body" if group_number == 0 else "head"
    rows = []
    parts = []
    for item in group["parts"]:
        path = under(item["native_path"], split)
        if sha(path) != item["native_sha256"]:
            raise ValueError("Changed native image: " + item["tag"])
        rows.append((item["tag"], path))
        parts.append({"tag": item["tag"], "native_path": str(path),
                      "sha256": item["native_sha256"], **measure(path)})
    sheet = target / f"{title}_isolated.png"
    contact(rows, sheet, columns=4, size=(232, 210))
    write(target / f"{title}_geometry.json", {
        "source": receipt["input"], "source_sha256": receipt["input_sha256"],
        "group": group_number, "crop_xyxy": group["crop_xyxy"],
        "native_to_body": group["group_to_body"], "sheet_sha256": sha(sheet),
        "parts": parts, "alpha_threshold_for_measurement_only": 16,
    })
    print(sheet, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("group", type=int, choices=[0, 1])
    args = parser.parse_args()
    inspect(args.project, args.group)
