"""Link an actual ImageGen annotation and original-frame observations to the reviewed Qwen attempts."""

import argparse
from pathlib import Path
import shutil

from frozen_docs import verify_frozen_docs
from psd_workflow import completed_qwen, load_run, read, sha, write


def artifact(path):
    return {"path": str(path), "sha256": sha(path)}


def record(project, folder, model_image):
    project, plan = load_run(project)
    folder = folder.resolve()
    if not folder.is_relative_to(project / "raw/config"):
        raise ValueError("Keep drawing reviews under this project's raw/config.")
    jobs = {job["id"]: job for job in plan["jobs"]}
    sheet = read(folder / "sheet.json")
    if sheet["sheet_sha256"] != sha(folder / "sheet.png"):
        raise ValueError("The annotated input sheet changed.")
    frame_hashes = {frame["sha256"] for frame in sheet["frames"]}
    for frame in sheet["frames"]:
        if sha(frame["path"]) != frame["sha256"]:
            raise ValueError("A frame used on the review sheet changed.")
    observations = read(folder / "observations.json")
    results = {}
    review_path = folder / "review.json"
    for entry in observations["candidates"]:
        name = entry["id"]
        job = jobs[name]
        directory, qwen = completed_qwen(project, job)
        if job["attempt"] != entry["attempt"] or qwen["output_sha256"] != entry["sha256"]:
            raise ValueError(f"The observation does not describe this attempt of {name}.")
        if entry["sha256"] not in frame_hashes or not entry["checks"] or name in results:
            raise ValueError(f"Check the review frames and observations for {name}.")
        states = {check["status"] for check in entry["checks"]}
        if not states <= {"pass", "fail", "uncertain"} or any(
            not check.get("part") or not check.get("original_observation") for check in entry["checks"]
        ):
            raise ValueError(f"Incomplete original-frame inspection for {name}.")
        status = "reject" if "fail" in states else "pending" if "uncertain" in states else "accept"
        results[name] = {**entry, "status": status, "original": str(directory / "qwen.png")}
    if not results:
        raise ValueError("No observations to record.")
    copied = folder / "imagegen.png"
    if copied.exists() and sha(copied) != sha(model_image):
        raise FileExistsError("Keep the earlier annotation and use a fresh review directory.")
    if not copied.exists():
        shutil.copyfile(model_image, copied)
    report = {"stage": sheet["stage"], "freeze": verify_frozen_docs(), "candidates": results,
              "imagegen": {"tool": "image_gen.imagegen", "returned_file_id": model_image.stem,
                           "returned_path": str(model_image), "model_version": None,
                           "prompt": artifact(folder / "imagegen_prompt.txt"), "input": artifact(folder / "sheet.png"),
                           "manifest": artifact(folder / "sheet.json"), "output": artifact(copied),
                           "annotations": observations["model_observations"]}, "user_acceptance": False}
    if review_path.exists() and read(review_path) != report:
        raise FileExistsError("Use a fresh review directory for revised observations.")
    write(review_path, report)
    index_path = project / "processed/config/review.json"
    index = read(index_path)
    for name, entry in results.items():
        index[name] = {k: entry[k] for k in ("status", "attempt", "sha256", "notes")}
        index[name]["receipt"] = artifact(review_path)
    write(index_path, index)
    for name, entry in results.items():
        print(f"{name} a{entry['attempt']:02d}: {entry['status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("review_directory", type=Path)
    parser.add_argument("returned_image", type=Path)
    args = parser.parse_args()
    record(args.project.resolve(), args.review_directory, args.returned_image.resolve())
