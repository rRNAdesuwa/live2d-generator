"""Register the next full-frame Qwen attempt after reviewing the previous drawing."""

import argparse
from copy import deepcopy
from pathlib import Path

from frozen_docs import verify_frozen_docs
from psd_workflow import completed_qwen, job_dir, load_run, read, sha, write


def advance(project, specification):
    project, active = load_run(project)
    cfg = project / "raw/config"
    spec = read(specification)
    previous = active["jobs"][0]
    review = read(project / "processed/config/review.json")[previous["id"]]
    receipt = Path(review["receipt"]["path"])
    current = sha(job_dir(project, previous) / "qwen.png")
    if (review["status"] != "reject" or review["sha256"] != current
            or review["attempt"] != previous["attempt"] or sha(receipt) != review["receipt"]["sha256"]):
        raise ValueError("The current attempt must have its own rejected visual review.")
    n = previous["attempt"] + 1
    if spec["attempt"] != n or spec["previous_output_sha256"] != current:
        raise ValueError("This correction was written for a different drawing.")
    freeze = verify_frozen_docs()
    source = cfg / "qwen_reference.png"
    prior_spec = Path(active["guided_base_spec"]["path"])
    if sha(prior_spec) != active["guided_base_spec"]["sha256"]:
        raise ValueError("The previous generation specification changed.")
    guided = read(prior_spec)
    if guided["frozen_snapshot"] != freeze or guided["reference_sha256"] != sha(source):
        raise ValueError("The four frozen documents or character identity reference changed.")
    job = {key: previous[key] for key in ("id", "kind", "yaw", "pitch")}
    job.update(attempt=n, prompt=spec["prompt"])
    if "drawing_reference_attempt" in spec:
        earlier = spec["drawing_reference_attempt"]
        if type(earlier) is not int or not 1 <= earlier < n:
            raise ValueError("Choose a previous full Qwen drawing for the edit.")
        _, rec = completed_qwen(project, {**job, "attempt": earlier})
        if spec["drawing_reference_sha256"] != rec["output_sha256"] or "guide" in spec:
            raise ValueError("The selected previous drawing differs from this edit specification.")
        job.update(drawing_reference_attempt=earlier, drawing_reference_sha256=rec["output_sha256"])
    else:
        guide = (cfg / "pose_guides" / spec["guide"]).resolve()
        if not guide.is_relative_to(cfg / "pose_guides") or sha(guide) != spec["guide_sha256"]:
            raise ValueError("Pose reference has changed.")
        job.update(pose_reference=str(guide), pose_reference_sha256=sha(guide),
                   pose_reference_first=spec["guide_first"])
    guided["jobs"] = [job]
    path = cfg / f"guided_base_a{n:02}.json"
    version = cfg / "plan_versions" / f"front_a{n:02}.json"
    if job_dir(project, job).exists():
        raise ValueError("This attempt already has generation data.")
    plan = deepcopy(active)
    plan["jobs"][0] = job
    plan["revisions"].append({"job": job["id"], "from": n-1, "to": n, "previous_review": review["receipt"],
                              "previous_plan_sha256": sha(cfg / "plan.json"), "change": spec["change"],
                              "correction_spec": {"path": str(specification), "sha256": sha(specification)},
                              "revision_tool_sha256": sha(Path(__file__))})
    if path.exists() and read(path) != guided:
        raise FileExistsError(path)
    if not path.exists():
        write(path, guided)
    plan["guided_base_spec"] = {"path": str(path), "sha256": sha(path)}
    if version.exists() and read(version) != plan:
        raise FileExistsError(version)
    if not version.exists():
        write(version, plan)
    (cfg / "base_open_prompt.txt").write_text(job["prompt"] + "\n", encoding="utf-8")
    write(cfg / "plan.json", plan)
    print(f"Registered base_open a{n:02} under {freeze['bundle_sha256'][:12]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("correction", type=Path)
    args = parser.parse_args()
    advance(args.project.resolve(), args.correction.resolve())
