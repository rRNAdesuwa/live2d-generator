"""Lay out completed full-frame variants and original-size details beside their approved base."""

import argparse
from pathlib import Path

from build_review_sheet import build
from psd_workflow import ROOT, approved, completed_qwen, load_run, read, write


def prepare(project, selection):
    run, plan = load_run(project)
    selection = selection.resolve()
    if not selection.is_relative_to(run / "raw/config/reviews"):
        raise ValueError("Store the selection with the project drawing reviews.")
    spec = read(selection)
    jobs = {job["id"]: job for job in plan["jobs"]}
    base = plan["jobs"][0]
    requested = spec["jobs"]
    if not requested or len(set(requested)) != len(requested) or base["id"] in requested:
        raise ValueError("Select distinct variant IDs; their common base is added automatically.")
    baseline, _ = approved(run, base)
    columns = [(base, baseline)]
    for name in requested:
        job = jobs[name]
        directory, _ = completed_qwen(run, job)
        columns.append((job, directory))
    width, full_height, gap = 360, 600, 8
    rows = spec["details"]
    cells = []
    for index, (job, directory) in enumerate(columns):
        x = index * (width + gap)
        source = str((directory / "qwen.png").relative_to(ROOT))
        cells.append({"label": job["id"] + " full", "state": job["id"], "path": source,
                      "parameters": {"attempt": job["attempt"], "yaw": job.get("yaw"), "pitch": job.get("pitch")},
                      "tile": [x, 0, width, full_height]})
        y = full_height + gap
        for row in rows:
            crop = row.get("overrides", {}).get(job["id"], row["crop"])
            cells.append({"label": job["id"] + " " + row["label"], "state": job["id"], "path": source,
                          "crop": crop, "tile": [x, y, width, row["height"]]})
            y += row["height"] + gap
    board = selection.parent / "spec.json"
    if board.exists():
        raise FileExistsError("Choose a fresh review directory for a different group.")
    size = [width * len(columns) + gap * (len(columns) - 1),
            full_height + sum(row["height"] + gap for row in rows)]
    write(board, {"stage": spec["stage"], "size": size, "cells": cells})
    build(board)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("selection", type=Path)
    args = parser.parse_args()
    prepare(args.project, args.selection)
