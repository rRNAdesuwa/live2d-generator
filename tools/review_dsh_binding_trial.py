"""Check the visible producer's first exit and replay the exact delivery in reviewer-owned files."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil

from audit_binding_controls import audit_controls
from binding_stage_flow import (COMPLETED, KEYS, PAGE_HISTORY, frozen_cards, page_read_evidence,
                                reading_projection, render_slot, session_events, session_state, stage_todos)
from dsh_desktop_api import Desktop
from freeze_character_release import runtime_files
from frozen_docs import verify_frozen_docs
from native_rig_attachments import audit, native_source
from psd_workflow import read, sha, under, write


def review_page_reads(reviewer, project, session, events, checks):
    folder = reviewer/"binding_steps"
    if not (folder/"index.json").is_file():
        return {"confidence": "no_frozen_page_packet", "reads": [], "compactions": [], "pages": [],
                "missing": ["This trial did not retain a frozen stage-page packet; page reads cannot be verified"]}
    cards = frozen_cards(folder)
    hashes = read(folder/"index.json")["cards"]
    projection = reading_projection(events, project, cards)
    def seq_at(when):
        return max((e["seq"] for e in events if e.get("time", 0) <= when*1000), default=-1)

    history_path = reviewer/PAGE_HISTORY
    checks_at = {}
    problems = []
    if history_path.is_file():
        record = read(history_path)
        confidence = "service_publication_sequence"
        if record.get("session") not in (None, session):
            problems.append("The page publications name another DSH session")
        if record.get("prior_history") == "unknown":
            problems.append("Stage publications before the transport restart were not recorded")
        pages = record["pages"]
        for key, row in checks.items():
            witness = row.get("first_guide_read")
            if not witness:
                problems.append(f"[{key}] has no projection for the first successful checkpoint")
                continue
            checks_at[key] = witness["projection_seq"]
            matched = any(r == witness["read"] for r in projection["reads"])
            issued = any(p["stage"] == key and p["issued_seq"] == witness["issued_seq"] for p in pages)
            boundary = max([witness["issued_seq"], *(c["last_seq"] for c in projection["compactions"]
                            if c["last_seq"] <= checks_at[key])])
            if (not matched or not issued or witness["session"] != session or witness["guide_sha256"] != hashes.get(key)
                    or witness["read"]["stage"] != key or witness["read"]["call_seq"] <= boundary
                    or not witness["read"]["seq"] <= checks_at[key] <= projection["seq"]):
                problems.append(f"[{key}] checkpoint read receipt disagrees with the independent event trace")
    else:
        # The old service returned the actual page name and hash, but did not
        # bind a publication to a DSH seq. Compare timestamps with the original
        # session and label the ordering as inferred, never as a signed sequence.
        confidence = "legacy_service_times_without_publication_sequences"
        pages = [{"stage": KEYS[0], "guide_sha256": hashes[KEYS[0]], "issued_seq": -1, "source": "prepared_before_session"}]
        changes = []
        for path in (reviewer/"operations").glob("*/receipt.json"):
            stamp = read(path)
            if stamp.get("op") not in ("current_step", "checkpoint") or stamp.get("status") != "ok":
                continue
            name = path.parent.name
            reply, request = (project/"operations"/(name+suffix) for suffix in (".result.json", ".json"))
            if (not reply.is_file() or not request.is_file() or sha(reply) != stamp.get("response_sha256")
                    or sha(request) != stamp.get("request_sha256")):
                continue
            when = stamp["time"]
            if stamp["op"] == "current_step":
                data = read(reply).get("data", {})
                stage = data.get("stage")
                if stage in KEYS and data.get("guide_sha256") == hashes[stage]:
                    changes.append((when, stage))
            else:
                stage = read(request).get("stage")
                if stage in KEYS:
                    seq = seq_at(when)
                    checks_at[stage] = min(checks_at.get(stage, seq), seq)
        for when, key in sorted(changes):
            if pages[-1]["stage"] != key:
                pages.append({"stage": key, "guide_sha256": hashes[key], "issued_seq": seq_at(when),
                              "source": "legacy_service_time", "receipt_time": when})
        for key, row in checks.items():
            if key not in checks_at and row.get("time"):
                checks_at[key] = seq_at(row["time"])
    if (tuple(p["stage"] for p in pages) != KEYS or
            any(p["guide_sha256"] != hashes.get(p["stage"]) for p in pages) or
            any(a["issued_seq"] >= b["issued_seq"] for a, b in zip(pages, pages[1:]))):
        problems.append("The actual issue history does not contain eight ordered frozen stages")
    result = page_read_evidence(projection, pages, checks_at)
    result["missing"].extend(problems)
    return {**result, "reads": projection["reads"], "confidence": confidence}


def closure(trial):
    root, reviewer = trial / "studio", trial / "reviewer"
    ticket = read(reviewer / "prepared.json")
    state = session_state(reviewer, root)
    desktop = Desktop(reviewer / "gui.log")
    event = session_events(desktop, state["session"], state["seq"])
    begins = [e for e in event if e["type"] == "turn/start"]
    ends = [e for e in event if e["type"] == "turn/end"]
    user_texts = []
    foreign = []
    for e in event:
        data = e.get("data", {})
        if e["type"] == "user/message" and (data.get("source") or {}).get("kind") == "user":
            user_texts.append("".join(c.get("text", "") for c in data["content"] if c.get("type") == "text"))
        if e["type"] == "tool/call":
            args = data.get("arguments", "")
            if not isinstance(args, str):
                args = json.dumps(args)
            foreign.extend(x for x in re.findall(r"binding_[a-f0-9]{8}_[a-f0-9]{10}", args) if x != trial.name)
    want = (reviewer / "first_task.txt").read_text(encoding="utf-8-sig")
    approved = [e["seq"] for e in event if e["type"].startswith("approval/") and e["type"] != "approval/policy"]
    changed = [n for n, expected in ticket["sealed"].items() if not (root / n).is_file() or sha(root / n) != expected]
    counts = dict(Counter(t["status"] for t in state["todos"]))
    checks = read(reviewer / "stage_receipts.json") if (reviewer / "stage_receipts.json").exists() else {}
    verified = []
    for stamp in (reviewer / "operations").glob("*/receipt.json"):
        data = read(stamp)
        if data.get("op") == "verify_submission" and data.get("status") == "ok":
            output = Path(ticket["project"]) / "operations" / (stamp.parent.name + ".result.json")
            if sha(output) == data["response_sha256"] and read(output)["data"].get("status") == "verified_submission":
                verified.append(read(output)["data"])
    failures = []
    if (len(begins), len(ends)) != (1, 1) or state["turns"] != 1 or user_texts != [want]:
        failures.append("First turn not finished with exactly the original task")
    if not read(reviewer / "visible_verified.json")["blank"] or changed or approved or foreign:
        failures.append("Fresh visible single-session isolation check failed")
    if state["goal"] != "complete" or any(t["status"] not in COMPLETED for t in state["todos"]):
        failures.append("The producer goal or actual DSH todos were not completed")
    try:
        stage_todos(state)
    except ValueError as err:
        failures.append(str(err))
    if tuple(checks) != KEYS or not verified:
        failures.append("Missing staged checkpoints or final submission verification")
    reading = review_page_reads(reviewer, Path(ticket["project"]), state["session"], event, checks)
    failures.extend(reading["missing"])
    originals = reviewer / "standards" if ticket.get("service_standards") else root
    if verify_frozen_docs(originals) != ticket["frozen"]:
        failures.append("Frozen packet changed")
    return {"session": state["session"], "turns": state["turns"], "exact_original_prompt": user_texts == [want],
            "visible_blank_at_start": True, "goal": state["goal"], "todos": counts, "todo_items": state["todos"],
            "duration_seconds": (ends[0]["time"]-begins[0]["time"])/1000 if ends and begins else None,
            "approval_events": approved, "changed_sealed_files": changed, "foreign_trial_references": sorted(set(foreign)),
            "context_compactions": reading["compactions"], "stage_guide_read_sequences": [r["seq"] for r in reading["reads"]],
            "page_read_evidence": reading, "events": len(event),
            "checkpoints": list(checks), "verified_submissions": verified, "failures": failures}


def copy_file(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)
    if sha(source) != sha(dest):
        raise IOError("Byte mismatch while copying " + source.name)


def replay(trial, output):
    root, reviewer = trial / "studio", trial / "reviewer"
    proof = closure(trial)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "session.json", proof)
    # A missed instruction is a real failure. An otherwise authenticated delivery
    # can still supply independent rendering evidence for the same round.
    if any(issue not in proof["page_read_evidence"]["missing"] for issue in proof["failures"]):
        return proof
    spec = read(reviewer / "prepared.json")
    project = Path(spec["project"])
    result = read(project / "submission/RESULT.json")
    model = under(project / result["final_model"], project / "submission")
    entry = under(project / result["final_sdk"], project / "submission")
    native_receipt = entry.parent / "export_receipt.json"
    if not native_receipt.is_file():
        hits = [p for p in (reviewer / "operations/binding-proofs/exports").rglob("*.json")
                if read(p).get("source_sha256") == sha(model) and read(p).get("outputs")]
        if not hits:
            hits = [p for p in project.rglob("export_receipt.json") if read(p).get("source_sha256") == sha(model)]
        native_receipt = next((p for p in hits if compatible_receipt(model, entry, p)), None)
        if not native_receipt:
            raise ValueError("No matching native export for the finished submission")
    native_source(model, entry, native_receipt)
    local_model = output / model.name
    local_entry = output / "sdk" / entry.name
    copy_file(model, local_model)
    for resource in runtime_files(entry):
        copy_file(resource, local_entry.parent / resource.relative_to(entry.parent))
    copy_file(native_receipt, local_entry.parent / "export_receipt.json")
    # Isolate the independent audit from the producer's registry and its tolerances.
    scratch = output / "review_source" / "character"
    shutil.copytree(project / "artwork", scratch / "artwork")
    copy_file(project / "raw/config/plan.json", scratch / "raw/config/plan.json")
    handoff_path = reviewer / "approved_psd_handoff.json"
    if sha(handoff_path) != spec["approved_handoff_sha256"]:
        raise ValueError("Upstream PSD handoff changed")
    source = read(handoff_path)
    if (sha(scratch / "artwork/character.psd") != source["psd_sha256"]
            or sha(scratch / "artwork/front.png") != source["registered_front_sha256"]):
        raise ValueError("The independent measurement frame differs from the approved front")
    conf = scratch / "rigging/config"
    handoff = conf / "approved_handoff.json"
    write(handoff, {**source, "project": scratch.name})
    write(conf / "registered_psd.json", {"psd": str(scratch / "artwork/character.psd"), "psd_sha256": source["psd_sha256"],
          "front": str(scratch / "artwork/front.png"), "front_sha256": source["registered_front_sha256"],
          "handoff": handoff.name, "handoff_sha256": sha(handoff), "export_pointer_sha256": None})
    semantics = project / "rigging/config/control_semantics.json"
    if semantics.is_file():
        copy_file(semantics, conf / semantics.name)
    latest = under(project / result["final_audit"], project)
    combined = read(latest.parent / "poses.json")["poses"]["combined"]
    write(output / "combined.json", combined)
    port = read(reviewer / "renderer_ready.json")["loopback_port"]
    os.environ["CUBISM_TRIAL_RENDERER_PORT"] = str(port)
    os.environ["CUBISM_TRIAL_RUNNER"] = str(Path(__file__).resolve().parent / "run_web_preview_check.py")
    with render_slot():
        hair = audit(scratch, local_model, local_entry, output / "hair", "final",
                     local_entry.parent / "export_receipt.json", combined)
        controls = audit_controls(scratch, local_model, local_entry, output / "controls", local_entry.parent / "export_receipt.json")
    final = {"session": proof["session"], "model": local_model.name, "runtime": "sdk/" + local_entry.name,
             "original_input_sha256": spec["source"], "approved_psd_sha256": spec["approved_psd"],
             "source_sha256": sha(local_model), "moc_sha256": hair["moc_sha256"], "runtime_sha256": sha(local_entry),
             "public_parameters": len(controls["public_parameters"]), "required_parameters": len(controls["required_parameters"]),
             "failures": [*proof["failures"], *hair["failures"], *controls["failures"]], "visual_review": "pending"}
    write(output / "independent_playback.json", final)
    return final


def compatible_receipt(model, entry, path):
    try:
        native_source(model, entry, path)
        return True
    except (ValueError, KeyError, OSError):
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--output", type=Path, help="A new reviewer-owned directory for the independent SDK replay")
    args = parser.parse_args()
    summary = replay(args.trial.resolve(), args.output.resolve()) if args.output else closure(args.trial.resolve())
    print(json.dumps(summary, ensure_ascii=False))
    raise SystemExit(1 if summary["failures"] else 0)
