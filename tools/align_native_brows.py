"""Attach native brow expression branches to the registered forehead after the four head corners."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from bind_secondary_controls import remove_axes, rest_form
from bind_twin_tails import preserve_programs
from cubism_attachment import anchor, at, locate, parents, points, transform
from cubism_doc_api import ModelDocument
from cubism_sdk_probe import probe
from frozen_docs import verify_frozen_docs
from native_rig_attachments import ancestors, native_source, only, registered_meshes
from psd_workflow import ROOT, read, sha, write
from rigging_handoff import project_handoff


XY = ("ParamAngleX", "ParamAngleY")


def registered(doc, handoff):
    roles, pictures = registered_meshes(doc, handoff)
    brow_ids = list(dict.fromkeys(k for role in ("brows", "left_brow", "right_brow") for k in roles.get(role, [])))
    if not brow_ids:
        if (any(handoff["slots"].get(k) for k in ("brows", "left_brow", "right_brow"))
                or any("brow" in k.lower() for k in pictures)):
            raise ValueError("Register the visible source eyebrows from this PSD before checking the forehead")
        return None, {}, {}
    face = only(roles, "face")
    samples = {}
    for side in ("viewer_left", "viewer_right"):
        marks = handoff["anchors"].get("brows", {}).get(side, [])
        if len(marks) < 3:
            raise ValueError("Register inner, middle and outer positions on the visible brow: " + side)
        for i, xy in enumerate(marks):
            matches = []
            for ident in brow_ids:
                try:
                    indices, weights = anchor(doc, ident, xy)
                except ValueError:
                    continue
                matches.append((ident, (indices, weights)))
            if len(matches) != 1:
                raise ValueError(f"Register one visible eyebrow material at {xy} on {side}")
            mesh, brow_point = matches[0]
            samples[f"{side}_{i}"] = (mesh, xy, brow_point, anchor(doc, face, xy))
    return face, samples, pictures


def states(doc, targets):
    limits = {}
    for pid in XY:
        param = doc.parameters[pid]
        lo, default, hi = (float(doc.field(param, k).text) for k in ("minValue", "defaultValue", "maxValue"))
        if default != 0 or not lo < 0 < hi:
            raise ValueError("Calibrate the registered native head at its zero rest pose")
        limits[pid] = [lo, lo/2, 0., hi/2, hi]
    poses = {"neutral": {}}
    for j, y in enumerate(limits[XY[1]]):
        for i, x in enumerate(limits[XY[0]]):
            if x or y:
                poses[f"xy_{i}_{j}"] = dict(zip(XY, (x, y)))
    graph = parents(doc)
    expression = {pid for mesh in targets for node in ancestors(graph, mesh)
                  for pid in doc.forms(doc.source(node))[0][0] if pid.startswith("ParamBrow")}
    for pid in sorted(expression):
        for k in ("minValue", "maxValue"):
            poses[pid+"_"+k] = {pid: float(doc.field(doc.parameters[pid], k).text)}
    return poses


def playback(runtime, poses, face, samples, handoff, output):
    targets = sorted({row[0] for row in samples.values()})
    x, y, r, b = handoff["observed"]["face_box"]
    spec = output/"poses.json"
    write(spec, {"poses": poses, "capture_sliders": False, "geometry_meshes": [face, *targets],
                 "camera_canvas": [(x+r)/2, (y+b)/2, max(r-x, b-y)*1.3]})
    result = probe(runtime, spec, output/"playback")
    run = read(Path(result["runtime_result"]))
    if run["load_errors"] or run["nonfinite"] or set(run["poses"]) != set(poses):
        raise ValueError("The official SDK did not evaluate every brow pose with finite, loaded geometry")
    unit = run["canvas"]["pixels_per_unit"]
    geometry = {}
    for name, state in run["poses"].items():
        data = read(output/"playback"/state["geometry_file"])
        geometry[name] = {mesh: np.asarray(data[mesh], dtype=float).reshape(-1, 2)*[unit, -unit]
                          for mesh in (face, *targets)}
    table = {}
    for label, (mesh, xy, brow, forehead) in samples.items():
        def difference(pose):
            return at(geometry[pose][mesh], brow)-at(geometry[pose][face], forehead)
        neutral = difference("neutral")
        moves = {name: np.linalg.norm(difference(name)-neutral) for name in poses if name.startswith("xy_")}
        worst = max(moves, key=moves.get)
        table[label] = {"mesh": mesh, "source_xy": xy, "worst": worst, "max_px": float(moves[worst]),
                        "per_pose_px": {k: round(float(v), 5) for k, v in moves.items()}}
    return geometry, table


def map_points(source, target, triangles, query):
    """Interpolate within material cells and continue the rest frame outside their small padded rectangle."""
    matrix = np.linalg.lstsq(np.c_[source, np.ones(len(source))], target, rcond=None)[0]
    result = transform(query, matrix)
    indices, weights, inside = locate(source, triangles, query)
    if inside.any():
        result[inside] = np.einsum("ij,ijk->ik", weights[inside], target[triangles[indices[inside]]])
    return result


def to_outer_parent(doc, graph, mesh, root):
    coords = points(doc, rest_form(doc, doc.source(mesh)))
    node = mesh
    while node != root:
        node = graph[node]
        obj = doc.source(node)
        if obj.tag != "CWarpDeformerSource":
            raise ValueError("Keep the native eyebrow-expression warps together below the head rotation: " + mesh)
        cols, rows = (int(doc.field(obj, key).text) for key in ("col", "row"))
        xs, ys = np.meshgrid(np.linspace(0, 1, cols+1), np.linspace(0, 1, rows+1))
        unit = np.c_[xs.ravel(), ys.ravel()]
        grid = np.arange(unit.shape[0]).reshape(rows+1, cols+1)
        a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]
        triangles = np.concatenate((np.stack((a,b,c), axis=-1).reshape(-1,3),
                                    np.stack((a,c,d), axis=-1).reshape(-1,3)))
        coords = map_points(unit, points(doc, rest_form(doc, obj)), triangles, coords)
    return coords


def attach(doc, face, targets, pictures, neutral):
    graph = parents(doc)
    face_parent = graph[face]
    if not face_parent:
        raise ValueError("The registered forehead needs the native face XY parent before brow alignment")
    face_chain = set(ancestors(graph, face_parent))
    face_obj = doc.source(face)
    face_local = points(doc, rest_form(doc, face_obj))
    triangles = np.fromstring(doc.field(face_obj, "indices").text, sep=" ", dtype=int).reshape(-1, 3)
    subtrees = {}
    for ident in sorted(targets):
        path = []
        for node in ancestors(graph, ident):
            occupants = {name for name in pictures if node in ancestors(graph, name)}
            if node in face_chain or not occupants.issubset(targets):
                break
            path.append(node)
        # Moving a brow across a mixed-purpose branch must not discard a separate expression controller.
        for node in ancestors(graph, graph[path[-1]]):
            if node in face_chain:
                break
            keys = set(doc.forms(doc.source(node))[0][0]) - set(XY)
            if keys:
                raise ValueError(f"Keep the eyebrow's independent {sorted(keys)} branch below its dedicated XY warp")
        subtrees.setdefault(path[-1], {})[ident] = path
    moved = []
    for root, paths in subtrees.items():
        branch = doc.source(root)
        if branch.tag not in ("CArtMeshSource", "CWarpDeformerSource"):
            raise ValueError("Place the editable brow expression warps under their dedicated native XY branch")
        # Fit actual authoring-parent coordinates to the SDK's neutral material positions.
        # Scaling both axes first keeps narrow brow strips well conditioned even at a large PPU.
        old = np.concatenate([to_outer_parent(doc, graph, mesh, root) for mesh in paths])
        actual = np.concatenate([neutral[mesh] for mesh in paths])
        mean, scale = old.mean(0), np.ptp(old, axis=0)
        if min(scale) < 1.e-10:
            raise ValueError("The eyebrow has no usable two-dimensional neutral mesh")
        domain = (old-mean)/scale
        to_canvas = np.linalg.lstsq(np.c_[domain, np.ones(len(domain))], actual, rcond=None)[0]
        residual = float(np.max(np.linalg.norm(transform(domain, to_canvas)-actual, axis=1)))
        if residual > .08:
            raise ValueError(f"{root} has a nonlinear neutral outer frame ({residual:.3f} px); attach it below the same forehead warp first")
        for node in sorted({n for path in paths.values() for n in path}):
            remove_axes(doc, doc.source(node), set(XY))
        # Convert every surviving expression key, including independent brow angle or curvature.
        for key, form in doc.forms(branch):
            old_coords = points(doc, form)
            screen = transform((old_coords-mean)/scale, to_canvas)
            local = map_points(neutral[face], face_local, triangles, screen)
            doc.apply({"op": "set_form_positions", "target": root, "parameters": key, "space": "parent_local",
                       "positions": local.tolist()})
        doc.set_ref(doc.named(branch, "targetDeformerGuid", "CDeformerGuid"), doc.source_guid(doc.source(face_parent)))
        moved.append({"branch": root, "old_parent": graph[root], "new_parent": face_parent,
                      "drawables": list(paths), "neutral_fit_px": residual})
    return moved


def align_brows(project, model, runtime, out):
    project, model, runtime, out = (Path(p).resolve() for p in (project, model, runtime, out))
    snapshot = verify_frozen_docs()
    source_sha = sha(model)
    runtime_sha = sha(runtime)
    moc_sha = native_source(model, runtime, None)
    handoff = project_handoff(project)
    doc = ModelDocument(model)
    face, samples, pictures = registered(doc, handoff)
    out.mkdir(parents=True, exist_ok=False)
    receipt = out/"brow_alignment.json"
    record = {"schema": "registered-forehead-follow/1", "source_sha256": source_sha,
              "input_moc_sha256": moc_sha, "psd_sha256": handoff["psd_sha256"],
              "frozen_sha256": snapshot["bundle_sha256"], "model": str(model), "runtime": str(runtime),
              "model_sha256": source_sha, "runtime_sha256": runtime_sha, "status": "measuring"}
    write(receipt, record)
    if face is None:
        record.update(status="passed", applicability="no_visible_eyebrows_in_registered_psd", corrected=False)
        write(receipt, record)
        return {"model": str(model), "runtime": str(runtime), "receipt": str(receipt)}
    poses = states(doc, {row[0] for row in samples.values()})
    width = handoff["observed"]["face_box"][2]-handoff["observed"]["face_box"][0]
    limit = min(max(1.5, .035*width), handoff.get("tolerances_px", {}).get("brow", float("inf")))
    record["limit_px"] = limit
    try:
        before, first = playback(runtime, poses, face, samples, handoff, out/"before")
        record["before"] = first
        offenders = {v["mesh"] for v in first.values() if v["max_px"] > limit}
        record["corrected"] = bool(offenders)
        if offenders:
            record["changed_branches"] = attach(doc, face, offenders, pictures, before["neutral"])
            candidate = out/"Brows.cmo3"
            doc.write_new(candidate)
            native_info = read(out/"before/playback/runtime_result.json")["canvas"]
            bundle = out/"sdk"
            command = [sys.executable, "-B", str(ROOT/"tools/cubism_native_export.py"), str(candidate),
                       "--output-dir", str(bundle), "--pixels-per-unit", str(native_info["pixels_per_unit"]),
                       "--origin", *map(str, native_info["origin"]), "--heap-gb", "4"]
            subprocess.run(command, check=True)
            new_runtime = bundle/"Brows.model3.json"
            preserve_programs(runtime, new_runtime)
            record["corrected_moc_sha256"] = native_source(candidate, new_runtime, bundle/"export_receipt.json")
            after, final = playback(new_runtime, poses, face, samples, handoff, out/"after")
            record.update(after=final, model=str(candidate), runtime=str(new_runtime),
                          model_sha256=sha(candidate), runtime_sha256=sha(new_runtime))
            # The neutral and the previously authored independent expressions retain their actual shape.
            drift = {pose: max(float(np.max(np.linalg.norm(before[pose][g]-after[pose][g], axis=1)))
                               for g in before[pose]) for pose in poses if not pose.startswith("xy_")}
            record["neutral_and_expression_delta_px"] = drift
            if max(drift.values()) > .08:
                raise ValueError("Neutral or independent expression geometry changed: " + str(drift))
            failed = {k: v["max_px"] for k, v in final.items() if v["max_px"] > limit}
            if failed:
                raise ValueError("Forehead tracking still exceeds its registered limit: " + str(failed))
        if sha(model) != source_sha or sha(runtime) != runtime_sha or snapshot != verify_frozen_docs():
            raise ValueError("Source or frozen registration changed during the official brow replay")
        record["status"] = "passed"
    except Exception as exc:
        record.update(status="failed", error=str(exc))
        raise
    finally:
        write(receipt, record)
    return {"model": record["model"], "runtime": record["runtime"], "receipt": str(receipt)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("project", "model", "runtime", "output"):
        parser.add_argument("--"+option, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(align_brows(args.project, args.model, args.runtime, args.output), ensure_ascii=False))
