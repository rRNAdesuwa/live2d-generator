"""Keep native exports, actual frames and final SDK audits in the reviewer's trial directory."""
import hashlib
import json
from pathlib import Path

from cubism_sdk_probe import framework_bundle
from freeze_character_release import runtime_files
from psd_workflow import read, sha, under, write


class BindingProofs:
    def __init__(self, room, evidence, frozen):
        self.room = room
        self.base = room.parents[1]
        self.directory = evidence / "binding-proofs"
        self.frozen = frozen["bundle_sha256"]
        prepared = read(evidence.parent / "prepared.json")
        if (Path(prepared["project"]).resolve() != room or Path(prepared["root"]).resolve() != self.base
                or prepared["frozen"] != frozen or evidence.is_relative_to(self.base)):
            raise ValueError("The reviewer must own the records for this particular prepared trial.")
        self.psd = prepared["approved_psd"]
        handoff = evidence.parent / "approved_psd_handoff.json"
        if sha(handoff) != prepared["approved_handoff_sha256"]:
            raise ValueError("The reference for the approved unbound PSD changed.")
        self.approved = read(handoff)
        if self.approved["psd_sha256"] != self.psd or self.approved["input_sha256"] != prepared["source"]:
            raise ValueError("The prepared artwork and the approved neutral PSD are from different inputs.")
        self.software = {name: value for name, value in prepared["sealed"].items()
                         if name.startswith(("tools/", "toolkit/", "config/", "assets/library/"))
                         or name.endswith(("/toolkit/editor_client.py", "/rigging/config/standards.json"))}
        self.inputs = {name: value for name, value in prepared["sealed"].items()
                       if name.startswith("input/") or "/artwork/" in name}
        self.core = sha(self.base / ".local/reference_study/official_mouths/web_sdk/live2dcubismcore.min.js")
        self.page = sha(self.base / "tools/cubism_sdk_probe.html")
        self.framework = hashlib.sha256(framework_bundle(self.base / ".local/cubism_api/framework_cjs")).hexdigest()

    def verify_software(self):
        for name, expected in self.software.items():
            if sha(self.base / name) != expected:
                raise ValueError("The prepared tool or trial configuration changed: " + name)

    def declaration(self, psd, front, supplied):
        if sha(psd) != self.psd or sha(front) != self.approved["registered_front_sha256"]:
            raise ValueError("Register this trial's original approved PSD and aligned front.")
        for key in ("hair_layout", "neckwear_kind"):
            expected = self.approved.get(key)
            if key in supplied and expected not in (None, "needs_review") and supplied[key] != expected:
                raise ValueError("Recheck the visible " + key + " on this PSD; the submitted classification contradicts its approved materials.")
        for key, slot in supplied.get("slots", {}).items():
            known = self.approved["slots"].get(key)
            if known is not None and slot != known:
                raise ValueError("The selected artwork is not the approved PSD material for " + key)
        limits = self.approved.get("tolerances_px", {})
        for key, value in supplied.get("tolerances_px", {}).items():
            if key not in limits or not isinstance(value, (int, float)) or not 0 < value <= limits[key]:
                raise ValueError("Use the source-approved attachment tolerances for formal review. Recheck the failed pose.")
        return {**supplied, "tolerances_px": {**limits, **supplied.get("tolerances_px", {})}}

    def remember_registration(self, path):
        handoff = read(path)
        for field in ("input_sha256", "psd_sha256", "registered_front_sha256"):
            if handoff[field] != self.approved[field]:
                raise ValueError("The registration did not use the supplied character, aligned front and approved PSD.")
        if any(handoff["materials"].get(role) != material for role, material in self.approved["materials"].items()):
            raise ValueError("Material fingerprints differ from the registered unbound PSD.")
        # Production may legitimately choose a different witness on the same ink.
        # Preserve its measured coordinates and seal this particular registration.
        digest = hashlib.sha256(json.dumps(handoff, sort_keys=True).encode()).hexdigest()
        write(self.directory / "registration.json", {"digest": digest, "original_sha256": sha(path)})

    def require_registration(self):
        from rigging_handoff import project_handoff
        for name, expected in self.inputs.items():
            if sha(self.base / name) != expected:
                raise ValueError("The original registered artwork changed: " + name)
        witness = self.directory / "registration.json"
        if not witness.is_file():
            raise ValueError("Register the evaluated PSD and its material witnesses with rig_attachments/action=register.")
        current = project_handoff(self.room)
        digest = hashlib.sha256(json.dumps(current, sort_keys=True).encode()).hexdigest()
        if read(witness)["digest"] != digest:
            raise ValueError("The material map changed after registration. Submit the corrected PSD declaration to the service again.")
        return digest

    def record_export(self, source, out):
        report = read(out / "export_receipt.json")
        source_sha = sha(source)
        if (report.get("status") != "generated_needs_runtime_and_visual_qa" or not report.get("source_unchanged")
                or report["source_sha256"] != source_sha or Path(report["source"]).resolve() != source):
            raise ValueError("The native exporter did not finish on this editable source.")
        entry = out / (source.stem + ".model3.json")
        files = read(entry)["FileReferences"]
        expected = {r["path"]: r["sha256"] for r in report["outputs"]}
        names = [files["Moc"], *files["Textures"]]
        hashes = [sha(under(out / name, out)) for name in names]
        if not files["Textures"] or hashes != [expected[name] for name in names]:
            raise ValueError("The native MOC3 or atlas differs from the completed native export.")
        record = self.directory / "exports" / hashes[0] / (source_sha + ".json")
        write(record, {"source_sha256": source_sha, "moc_sha256": hashes[0],
                       "textures": hashes[1:], "native_receipt_sha256": sha(out / "export_receipt.json")})
        return entry

    def exported_source(self, runtime, model=None, receipt=None):
        """Resolve a witnessed CMO by its actual MOC and ordered atlas bytes, including renamed copies."""
        refs = read(runtime)["FileReferences"]
        moc = sha(under(runtime.parent / refs["Moc"], runtime.parent))
        atlas = [sha(under(runtime.parent / name, runtime.parent)) for name in refs["Textures"]]
        folder = self.directory / "exports" / moc
        candidates = [read(f) for f in folder.glob("*.json")]
        candidates = [r for r in candidates if r["textures"] == atlas]
        if model is not None:
            candidates = [r for r in candidates if r["source_sha256"] == sha(model)]
        native = receipt or runtime.parent / "export_receipt.json"
        if native.is_file():
            claimed = read(native)["source_sha256"]
            candidates = [r for r in candidates if r["source_sha256"] == claimed]
        if len(candidates) != 1:
            raise ValueError("Use the project export operation on this exact CMO3, then use its MOC3 and ordered textures. "
                             "For identical native outputs supply the correct export_receipt or editable model.")
        return candidates[0]["source_sha256"]

    @staticmethod
    def runtime_assets(runtime):
        return {p.relative_to(runtime.parent).as_posix(): sha(p) for p in runtime_files(runtime)[1:]}

    def remember_frames(self, model_hash, records):
        index = self.directory / "frames" / (model_hash + ".json")
        frames = read(index) if index.is_file() else {}
        for image, record in records.items():
            relative = image.relative_to(self.room).as_posix()
            frames[relative] = {"source_sha256": model_hash, "path": str(image), **record}
        write(index, frames)

    def verified_frames(self, model, images):
        source = sha(model)
        index = self.directory / "frames" / (source + ".json")
        if not images or not index.is_file():
            raise ValueError("Capture the current CMO3 via capture or probe its native SDK export before this checkpoint.")
        records = read(index)
        verified = []
        for image in images:
            digest = sha(image)
            record = records.get(image.relative_to(self.room).as_posix())
            if not record:
                # Copying a frame is safe if its bytes identify one particular recorded state.
                matches = [r for r in records.values() if r["sha256"] == digest]
                if matches and all(r["parameters"] == matches[0]["parameters"] and r["kind"] == matches[0]["kind"]
                                   for r in matches):
                    record = matches[0]
            if not record or digest != record["sha256"]:
                raise ValueError("Use the original image returned by capture or SDK playback for this same CMO3: " + image.name)
            verified.append({**record, "path": str(image)})
        return verified

    def playback(self, model_hash, runtime, folder):
        """Index images and actual control readbacks emitted by the service's official renderer."""
        proof = read(folder / "probe_receipt.json")
        actual = read(folder / "runtime_result.json")
        assets = self.runtime_assets(runtime)
        measured = {Path(row["file"]).as_posix(): row["sha256"] for row in proof["sdk_files"]}
        if (proof.get("schema") != "official-cubism-probe/1" or actual.get("kind") != "generic_sdk_probe"
                or proof.get("status") != "rendered_actual_official_Core_and_Framework"
                or actual.get("status") != proof["status"] or proof.get("browser_returncode") != 0
                or actual.get("load_errors") or actual.get("nonfinite") or not proof.get("source_files_unchanged")
                or proof.get("core_sha256") != self.core or proof.get("page_sha256") != self.page
                or proof.get("framework_sha256") != self.framework or not proof.get("images")
                or proof["model3_sha256"] != sha(runtime) or measured != assets):
            raise ValueError("The official renderer, its inputs or the runtime references differ from this trial's playback.")

        defaults = {row["id"]: row["default"] for row in actual["definitions"]}
        states = {"neutral": ("sdk_pose", "neutral", defaults)}
        for label, row in actual["poses"].items():
            states[row["frame"]] = ("sdk_pose", label, row["actual_parameters"])
        for axis, row in actual["sliders"].items():
            for sample in row["samples"]:
                states[sample["frame"]] = ("sdk_slider", axis, sample["actual_parameters"])
        for axis, row in actual.get("control_tests", {}).items():
            if row.get("baseline_parameters") is not None:
                states[row["baseline_frame"]] = ("sdk_slider", axis, row["baseline_parameters"])
            for sample in row["samples"]:
                states[sample["frame"]] = ("sdk_slider", axis, sample["actual_parameters"])
        for row in actual["expressions"]:
            states[row["frame"]] = ("sdk_expression", row["name"], row["actual_parameters"])
        for motion in actual["motions"]:
            for sample in motion["samples"]:
                states[sample["frame"]] = ("sdk_motion", motion["file"], sample["parameters"])
        for sample in (actual.get("physics") or {}).get("samples", []):
            states[sample["frame"]] = ("sdk_physics", sample["frame"], sample["parameters"])
        frames = {}
        for row in proof["images"]:
            file = under(folder / row["file"], folder)
            if sha(file) != row["sha256"]:
                raise ValueError("The SDK original frame changed: " + file.name)
            if file.stem in states:
                kind, label, values = states[file.stem]
                frames[file] = {"sha256": row["sha256"], "kind": kind, "label": label, "parameters": values,
                                "different_from_neutral": row.get("different_from_neutral")}
        self.remember_frames(model_hash, frames)
        return assets

    def record_audit(self, kind, model, runtime, report):
        self.verify_software()
        handoff = self.require_registration()
        data = read(report)
        model_hash = sha(model)
        folder = report.parent / "playback"
        capture = folder / "probe_receipt.json"
        if (data.get("status") != ("passed" if kind == "controls" else "within_measured_limits")
                or data.get("failures") != [] or data.get("model_sha256") != model_hash
                or data.get("model3_sha256") != sha(runtime) or data.get("psd_sha256") != self.psd
                or data.get("frozen_bundle_sha256") != self.frozen or data.get("sdk_receipt_sha256") != sha(capture)
                or data.get("moc_sha256") != sha(under(runtime.parent / read(runtime)["FileReferences"]["Moc"], runtime.parent))):
            raise ValueError("Only a passing SDK audit on this registered model and frozen revision can be recorded.")
        assets = self.playback(model_hash, runtime, folder)
        sampled = [capture, folder / "runtime_result.json", folder / "probe_spec.json", *folder.glob("geometry_*.json")]
        support = {f.name: sha(f) for f in sampled}
        support.update({row["file"]: row["sha256"] for row in read(capture)["images"]})
        record = {"kind": kind, "report": str(report), "report_sha256": sha(report), "source_sha256": model_hash,
                  "runtime": str(runtime), "runtime_sha256": sha(runtime), "sdk_files": assets, "playback_files": support,
                  "handoff_digest": handoff,
                  "psd_sha256": self.psd, "frozen_bundle_sha256": self.frozen}
        write(self.directory / "audits" / kind / model_hash / (record["runtime_sha256"] + ".json"), record)
        write(self.directory / "reports" / (record["report_sha256"] + ".json"), {"kind": kind})
        return record

    def checked_audit(self, kind, model, runtime, report=None):
        folder = self.directory / "audits" / kind / sha(model)
        if runtime is None:
            known = list(folder.glob("*.json"))
            if len(known) != 1:
                raise ValueError("Pass runtime for the current SDK audit and complete it before this checkpoint: " + kind)
            runtime = under(read(known[0])["runtime"], self.room)
        marker = folder / (sha(runtime) + ".json")
        if not marker.is_file():
            operation = "audit_controls" if kind == "controls" else "rig_attachments/audit"
            raise ValueError("Submit " + operation + " for phase " + kind + " on this exact editable model and SDK package.")
        stamp = read(marker)
        source = under(stamp["report"], self.room)
        if (stamp["psd_sha256"] != self.psd or stamp["frozen_bundle_sha256"] != self.frozen
                or stamp["handoff_digest"] != self.require_registration()
                or sha(source) != stamp["report_sha256"] or report and sha(report) != stamp["report_sha256"]
                or self.runtime_assets(runtime) != stamp["sdk_files"]):
            raise ValueError("The supplied audit, source or runtime assets differ from the witnessed playback. Re-run " + kind + ".")
        base = source.parent / "playback"
        for name, expected in stamp["playback_files"].items():
            if sha(under(base / name, base)) != expected:
                raise ValueError("The original SDK evidence changed. Re-run " + kind + ": " + name)
        return {"report": str(source), "sha256": stamp["report_sha256"], "runtime": str(runtime)}

    def check_hair_reference(self, path):
        stamp = self.directory / "reports" / (sha(path) + ".json")
        if not stamp.is_file() or read(stamp).get("kind") != "hair":
            raise ValueError("hair_audit must name a successful hair-phase SDK audit issued for this trial.")
