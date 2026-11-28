"""Serve one frozen binding instruction at a time and read DSH's own task projection."""
from contextlib import contextmanager
import json
import ntpath
import os
from pathlib import Path
import re
import shlex
import time
import uuid

from dsh_desktop_api import Desktop
from frozen_docs import sha, verify_frozen_docs


STAGES = (
    ("static", "静态导入与图层登记"),
    ("cardinals", "原生左右与上下转头"),
    ("corners", "原生四角"),
    ("hair_body", "头身、颈饰与发束"),
    ("blink", "左右眨眼与笑眼"),
    ("physics", "物理、肢体与待机"),
    ("expressions", "眉眼、嘴型与全控件"),
    ("final", "正式导出与实际复播"),
)
KEYS = tuple(key for key, _ in STAGES)
COMPLETED = {"completed", "done"}
CARD_PATH = "rigging/config/CURRENT_STEP.md"
PAGE_HISTORY = "stage_page_history.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_card(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_bytes() == body:
        return
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_bytes(body)
    temp.replace(path)


def prepare_steps(standards, project, reviewer):
    frozen = verify_frozen_docs(standards)
    rigging = (standards / "RIGGING.md").read_text(encoding="utf-8-sig")
    matches = re.findall(r"<!-- BINDING_STEP (\w+) -->\s*(.*?)\s*<!-- END_BINDING_STEP -->", rigging, re.S)
    if tuple(key for key, _ in matches) != KEYS:
        raise ValueError("The eight binding steps in frozen RIGGING.md are incomplete or out of order")
    doc = reviewer / "binding_steps"
    doc.mkdir()
    hashes = {}
    for key, body in matches:
        card = doc / (key + ".md")
        card.write_text(body + "\n", encoding="utf-8")
        hashes[key] = sha(card)
    save(doc / "index.json", {"frozen_sha256": frozen["bundle_sha256"], "cards": hashes})
    write_card(project / CARD_PATH, (doc / (KEYS[0] + ".md")).read_bytes())
    save(reviewer / PAGE_HISTORY, {"schema": "binding-page-publications/1", "session": None, "pages": [
        {"stage": KEYS[0], "guide_sha256": hashes[KEYS[0]], "issued_seq": -1, "source": "prepared_before_session"}]})


def session_events(desktop, sid, seq, after=-1):
    """Read only the suffix since the last projection, in the original event order."""
    records = {}
    while seq > after:
        page = desktop.rpc("session/page", {"request": {"address": {"kind": "session", "sessionId": sid},
                                                       "throughSeq": seq, "maxMessages": min(300, seq-after)}})
        batch = [item["event"] for item in page["records"] if "event" in item]
        if not batch:
            break
        records.update((e["seq"], e) for e in batch if after < e["seq"] <= seq)
        earlier = min(e["seq"] for e in batch) - 1
        if not page.get("hasMore") or earlier >= seq:
            break
        seq = earlier
    return [records[k] for k in sorted(records)]


def frozen_cards(folder):
    index = read(folder/"index.json")["cards"]
    cards = {}
    for key in KEYS:
        path = folder/(key+".md")
        if sha(path) != index[key]:
            raise ValueError("The published page differs from the prepared packet: " + key)
        cards[key] = path.read_text(encoding="utf-8-sig")
    return cards


def read_path(tool, args):
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (ValueError, TypeError):
            return None
    if not isinstance(args, dict):
        return None
    if tool in {"read", "read_file"}:
        return args.get("file_path") or args.get("path")
    if tool not in {"pwsh", "powershell", "bash", "shell", "exec_command"}:
        return None
    command = args.get("command") or args.get("cmd")
    if not isinstance(command, str) or re.search(r"[;&`$<>\r\n]", command):
        return None
    # Interpret a standalone file read only. Shell snippets writing a command or
    # quoting a guide in a log are not executions of that command.
    pipeline = re.split(r"\s*\|\s*", command.strip())
    if any(not re.fullmatch(r"(?:Out-String(?:\s+-Width\s+\d+)?|Select-Object\s+-(?:First|Last)\s+\d+)",
                            piece, re.I) for piece in pipeline[1:]):
        return None
    try:
        words = [s.strip("\"'") for s in shlex.split(pipeline[0], posix=False)]
    except ValueError:
        return None
    if not words or words.pop(0).lower() not in {"get-content", "cat", "type", "gc"}:
        return None
    names = []
    while words:
        word = words.pop(0)
        if word.lower() in {"-encoding", "-readcount", "-totalcount", "-tail", "-erroraction"}:
            if not words:
                return None
            words.pop(0)
        elif word.lower() in {"-raw", "-literalpath", "-path", "--"}:
            continue
        elif word.startswith("-"):
            return None
        else:
            names.append(word)
    return names[0] if len(names) == 1 else None


def matches_path(raw, room, cwd=None):
    if not isinstance(raw, str) or not raw:
        return False
    normalize = lambda path: ntpath.normcase(ntpath.normpath(str(path)))
    wanted = normalize(room/CARD_PATH)
    if ntpath.isabs(raw):
        return normalize(raw) == wanted
    bases = [cwd] if cwd else [room.parents[1], room]
    return any(normalize(ntpath.join(str(base), raw)) == wanted for base in bases)


def compaction_kind(event):
    typ = event["type"].lower()
    if typ == "compaction/prune":
        return "prune"
    data = event.get("data") or {}
    if typ.startswith(("compaction/", "context/compact", "context/summary", "context-compaction/")):
        tail = re.split(r"[/_.-]", typ)[-1]
        if tail in {"end", "ended", "done", "complete", "completed", "finished", "compact", "compacted",
                    "summary", "summarized", "summarised", "written", "applied"}:
            return "summary"
    if typ in {"session/compacted", "session/context-compacted", "conversation/compacted",
               "context/compaction", "context-compressed", "compaction"}:
        return "summary"
    if typ in {"system/message", "context/message", "session/message", "message/created"}:
        msg = data.get("message") or data
        source = msg.get("source") or {}
        if isinstance(source, dict) and source.get("kind") in {"compaction", "context-summary", "compaction-summary"}:
            return "summary"
        if msg.get("role") == "system" and msg.get("kind") in {"context-summary", "compaction-summary"}:
            return "summary"
    return None


def compact_text(text):
    return "".join(text.split())


def successful_card(data, call, room, cards):
    message = data.get("message") or {}
    metadata = data.get("meta") or {}
    if (message.get("isError") or data.get("isError") or metadata.get("exitCode") not in (None, 0)
            or metadata.get("exit_code") not in (None, 0)
            or str(metadata.get("status", "")).lower() in {"failed", "error", "canceled", "cancelled"}):
        return None
    path = call[2]
    if call[1] in {"read", "read_file"}:
        if metadata.get("path") and not matches_path(metadata["path"], room):
            return None
    elif not matches_path(path, room, metadata.get("cwd") or call[3]):
        return None
    body = "\n".join(c.get("text", "") for c in message.get("content", [])
                     if isinstance(c, dict) and c.get("type") == "text")
    if not body:
        return None
    if call[1] in {"read", "read_file"}:
        match = re.search(r"<content>\s*(.*?)</content>", body, re.S)
        if match:
            body = re.sub(r"(?m)^\s*\d+[:|]\s?", "", match[1])
    body = compact_text(body)
    return next((key for key, card in cards.items() if compact_text(card) in body), None)


def reading_projection(events, room, cards, projection=None):
    report = projection if projection is not None else {
        "seq": -1, "pending": {}, "reads": [], "compactions": [], "prune_batch_open": False}
    for event in events:
        seq, typ, data = event["seq"], event["type"], event.get("data") or {}
        if seq <= report["seq"]:
            continue
        report["seq"] = seq
        kind = compaction_kind(event)
        if kind:
            if report["prune_batch_open"]:
                batch = report["compactions"][-1]
                batch["last_seq"] = seq
                batch["count"] += 1
                if kind == "summary":
                    batch["kind"] = kind
            else:
                report["compactions"].append({"kind": kind, "type": typ, "first_seq": seq, "last_seq": seq, "count": 1})
            if kind == "summary":
                report["compactions"][-1].setdefault("summary_events", []).append({"type": typ, "seq": seq})
            report["prune_batch_open"] = True
        elif typ in {"step/start", "tool/call", "assistant/message", "turn/start", "turn/end"}:
            report["prune_batch_open"] = False
        if typ == "tool/call":
            tool = data.get("name", "").lower()
            args = data.get("arguments") or {}
            path = read_path(tool, args)
            if isinstance(path, str) and ntpath.basename(path).lower() == "current_step.md":
                if isinstance(args, str):
                    args = json.loads(args)
                cwd = args.get("cwd") or args.get("workdir")
                if matches_path(path, room, cwd):
                    report["pending"][data["callId"]] = [seq, tool, path, cwd]
        elif typ == "tool/result":
            msg = data.get("message") or {}
            call_id = msg.get("toolCallId") or (msg.get("source") or {}).get("callId")
            call = report["pending"].pop(call_id, None)
            if call:  # Old tool results replayed during prune have no new read call.
                stage = successful_card(data, call, room, cards)
                if stage:
                    report["reads"].append({"stage": stage, "call_seq": call[0], "seq": seq, "tool": call[1]})
    return report


def live_read(projection, issue):
    recent = projection["compactions"][-1] if projection["compactions"] else {}
    floor = max(issue["issued_seq"], recent.get("last_seq", -1))
    return next((r for r in reversed(projection["reads"]) if r["stage"] == issue["stage"] and r["call_seq"] > floor), None)


def page_read_evidence(projection, pages, checkpoints=None):
    epochs = []
    compactions = []
    missing = []
    end = projection["seq"] + 1
    for i, page in enumerate(pages):
        key, start = page["stage"], page["issued_seq"]
        stop = pages[i+1]["issued_seq"] if i+1 < len(pages) else end
        checkpoint = (checkpoints or {}).get(key)
        cutoff = min(stop, checkpoint if checkpoint is not None and checkpoint > start else stop)
        within = [r["seq"] for r in projection["reads"] if r["stage"] == key
                  and start < r["call_seq"] <= r["seq"] <= cutoff]
        epochs.append({**page, "checkpoint_seq": checkpoint, "read_seqs": within})
        if not within:
            missing.append(f"[{key}] no successful full read of the issued page before its checkpoint")
        for c in projection["compactions"]:
            last = c["last_seq"]
            if not start < last <= stop:
                continue
            next_boundary = next((v["first_seq"] for v in projection["compactions"] if v["first_seq"] > last), end)
            reads = [r["seq"] for r in projection["reads"] if r["stage"] == key
                     and last < r["call_seq"] <= r["seq"] < min(stop, next_boundary)]
            compactions.append({**c, "stage": key, "reread_seqs": reads})
            if not reads:
                missing.append(f"[{key}] page not reread after {c['kind']} at {c['first_seq']}..{last}")
    return {"pages": epochs, "compactions": compactions, "missing": missing}


@contextmanager
def render_slot():
    """Separate workspaces can reason concurrently. Only one native render uses the GPU."""
    if os.name != "nt":
        import fcntl
        import tempfile
        with (Path(tempfile.gettempdir()) / f"cubism-binding-{os.getuid()}.lock").open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            yield
        return
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.ReleaseMutex.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.CreateMutexW(None, False, r"Local\Live2DBindingRender")
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        result = kernel.WaitForSingleObject(handle, 0xFFFFFFFF)
        if result not in (0, 0x80):  # The preceding renderer may have exited.
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield
        finally:
            kernel.ReleaseMutex(handle)
    finally:
        kernel.CloseHandle(handle)


def session_state(reviewer, studio):
    selected = read(reviewer / "visible_verified.json")
    session_id = selected["session"]
    if not selected["blank"] or selected["prior_turns"] != 0 or Path(selected["cwd"]).resolve() != studio:
        raise ValueError("Expected the new visible DSH session of this workspace")
    desktop = Desktop(reviewer / "gui.log")
    items = desktop.rpc("session/list", {"_request": {}})["items"]
    item = next((s for s in items if s["sessionId"] == session_id and Path(s["cwd"]).resolve() == studio), None)
    if not item:
        raise ValueError("The visible DSH session for this project is not listed")
    values = item["projections"]["values"]
    return {"session": session_id, "seq": item["projections"]["asOfSeq"],
            "todos": values.get("todos") or [], "goal": ((values.get("goal") or {}).get("goal") or {}).get("phase"),
            "turns": values["sessionStats"]["turns"]}


def stage_todos(projection):
    todos = projection["todos"]
    indexed = {}
    for row in todos:
        tag = re.match(r"^\s*[\[【]([a-z_]+)[\]】]", row["content"])
        if not tag or tag[1] not in KEYS:
            continue
        if tag[1] in indexed:
            raise ValueError(f"DSH has two todos for [{tag[1]}]. Keep one per stage.")
        indexed[tag[1]] = row["status"]
    missing = [key for key in KEYS if key not in indexed]
    if missing:
        raise ValueError("Use DSH's own todo tool to keep the eight [stage] entries. Missing: " + ", ".join(missing))
    return indexed


def check_poses(stage, frames, model):
    if not frames:
        raise ValueError("Submit original Editor or official SDK frames from this editable model")
    poses = [f.get("parameters") or {} for f in frames]
    if stage in {"cardinals", "corners"}:
        from cubism_doc_api import ModelDocument
        doc = ModelDocument(model)
        endpoints = {axis: {sign: float(doc.field(doc.parameters[axis], name).text)
                            for sign, name in ((-1, "minValue"), (1, "maxValue"))}
                     for axis in ("ParamAngleX", "ParamAngleY")}
        def at(pose, axis, sign):
            return axis in pose and abs(pose[axis] - endpoints[axis][sign]) <= .05
    if stage == "cardinals":
        pure = {(axis, sign) for axis, other in [("ParamAngleX", "ParamAngleY"), ("ParamAngleY", "ParamAngleX")]
                for sign in (-1, 1) if any(at(p, axis, sign) and abs(p.get(other, 0)) < .01 for p in poses)}
        if len(pure) < 4:
            raise ValueError("Capture the four individual X/Y endpoints on this model, resetting the other axis to zero")
    if stage == "corners":
        if not all(any(at(p, "ParamAngleX", x) and at(p, "ParamAngleY", y) for p in poses)
                   for x in (-1, 1) for y in (-1, 1)):
            raise ValueError("Capture all four X/Y corners on this model in the same checked camera")
    if stage == "blink":
        for eye, other in [("ParamEyeLOpen", "ParamEyeROpen"), ("ParamEyeROpen", "ParamEyeLOpen")]:
            single = [p.get(eye, 1) for p in poses if p.get(other, 1) >= .9]
            if not any(v <= .05 for v in single) or not any(.2 <= v <= .8 for v in single):
                raise ValueError("Capture each eye independently at half and fully closed, with the other eye open")
        if not any(p.get("ParamEyeLOpen", 1) >= .9 and p.get("ParamEyeROpen", 1) >= .9 for p in poses):
            raise ValueError("Include the reopened neutral frame with the blink sequence")


class StageFlow:
    def __init__(self, room, evidence):
        self.room = Path(room).resolve()
        self.studio = self.room.parents[1]
        self.reviewer = Path(evidence).resolve().parent
        self.folder = self.reviewer / "binding_steps"
        self.index = read(self.folder / "index.json")
        if self.index["frozen_sha256"] != verify_frozen_docs(self.studio)["bundle_sha256"]:
            raise ValueError("The step packet belongs to another frozen version")
        self.ledger_path = self.reviewer / "stage_receipts.json"
        self.cards = frozen_cards(self.folder)
        self.history = self.reviewer / PAGE_HISTORY
        self.read_cache = self.reviewer / "stage_read_projection.json"

    def ledger(self):
        return read(self.ledger_path) if self.ledger_path.is_file() else {}

    def pages(self, state):
        if self.history.is_file():
            history = read(self.history)
            if history.get("session") not in (None, state["session"]):
                raise ValueError("Page publications belong to another DSH session")
            return history
        # An older transport may resume with no publication record. Register the
        # actual current page now; older gaps remain unknown to independent review.
        current = sha(self.room/CARD_PATH)
        key = next((k for k in KEYS if self.index["cards"][k] == current), None)
        if not key:
            raise ValueError("The current instruction differs from this frozen packet")
        data = {"schema": "binding-page-publications/1", "session": state["session"], "prior_history": "unknown",
                "pages": [{"stage": key, "guide_sha256": current, "issued_seq": state["seq"], "source": "recovered_current_page"}]}
        save(self.history, data)
        return data

    def observed_reads(self, state):
        cache = read(self.read_cache) if self.read_cache.is_file() else None
        if cache is not None and (cache["session"] != state["session"] or cache["seq"] > state["seq"]):
            raise ValueError("Reading projection belongs to a different session or snapshot")
        cursor = cache["seq"] if cache is not None else -1
        if cache is not None and cursor == state["seq"]:
            return cache
        events = session_events(Desktop(self.reviewer/"gui.log"), state["session"], state["seq"], cursor)
        cache = reading_projection(events, self.room, self.cards, cache)
        cache["session"] = state["session"]
        save(self.read_cache, cache)
        return cache

    def require_read(self, state):
        issue = self.pages(state)["pages"][-1]
        if sha(self.room/CARD_PATH) != issue["guide_sha256"]:
            raise ValueError("Request current_step to restore the current frozen instruction")
        projection = self.observed_reads(state)
        seen = live_read(projection, issue)
        if not seen:
            raise ValueError(f"Open the complete [{issue['stage']}] page at {CARD_PATH} now with the DSH read tool, "
                             "then resubmit this operation under a new operations filename. "
                             "Read the page again after a new page or context compaction.")
        return {"session": state["session"], "issued_seq": issue["issued_seq"],
                "guide_sha256": issue["guide_sha256"], "read": seen, "projection_seq": state["seq"]}

    def select(self, key, state=None):
        card = self.folder / (key + ".md")
        if sha(card) != self.index["cards"][key]:
            raise ValueError("The stage guide differs from the prepared packet")
        history = read(self.history) if self.history.is_file() else None
        if not history or history["pages"][-1]["stage"] != key:
            state = state or session_state(self.reviewer, self.studio)
            history = self.pages(state)
            previous = history["pages"][-1]
            if previous["stage"] != key:
                # A compression after a checkpoint still belongs to the currently
                # displayed page. The producer can read this page and retry.
                write_card(self.room/CARD_PATH, (self.folder/(previous["stage"]+".md")).read_bytes())
                self.require_read(state)
                history["session"] = state["session"]
                history["pages"].append({"stage": key, "guide_sha256": self.index["cards"][key],
                                         "issued_seq": state["seq"], "source": "service_projection"})
                save(self.history, history)
        write_card(self.room / CARD_PATH, card.read_bytes())
        return {"stage": key, "guide": CARD_PATH, "guide_sha256": self.index["cards"][key],
                "issued_seq": history["pages"][-1]["issued_seq"]}

    def current(self):
        receipts = self.ledger()
        if not receipts:
            return {**self.select(KEYS[0]), "state": "in_progress"}
        projection = session_state(self.reviewer, self.studio)
        statuses = stage_todos(projection)
        for key in KEYS:
            if key not in receipts:
                return {**self.select(key, projection), "state": "in_progress"}
            if statuses[key] not in COMPLETED:
                return {**self.select(key, projection), "state": "checkpoint_recorded",
                        "next_action": f"Mark [{key}] completed in the DSH todo tool, then request current_step."}
        return {**self.select(KEYS[-1], projection), "state": "all_checkpoints_recorded", "next_action": "verify_submission"}

    def before_checkpoint(self, stage):
        if stage not in KEYS:
            raise ValueError("Unknown binding stage")
        receipts = self.ledger()
        missing = next((key for key in KEYS if key not in receipts), KEYS[-1])
        if stage != missing and stage not in receipts:
            raise ValueError(f"Finish [{missing}] first. Request current_step for its instruction.")
        if stage not in receipts and sha(self.room / CARD_PATH) != self.index["cards"][stage]:
            raise ValueError("Request current_step and read its frozen instruction before submitting this stage")
        state = session_state(self.reviewer, self.studio)
        todos = stage_todos(state)
        self.require_read(state)
        if stage in receipts and stage != missing:
            return  # A producer may recheck earlier work during its own later-stage repair.
        if any(todos[key] not in COMPLETED for key in KEYS[:KEYS.index(stage)]):
            raise ValueError("Mark each earlier reviewed stage complete in DSH, then request current_step")
        if todos[stage] != "in_progress" or sum(t["status"] == "in_progress" for t in state["todos"]) != 1:
            raise ValueError(f"Use DSH's todo tool to set just [{stage}] in_progress while its checkpoint is running")
        if state["goal"] in (None, "complete", "blocked", "paused"):
            raise ValueError("Keep the DSH goal active until verify_submission succeeds")

    def record_checkpoint(self, stage, source, images, reply):
        request = read(Path(reply["request"]))
        if not images or request["source_sha256"] != sha(source):
            raise ValueError("Checkpoint version or original frames missing")
        check_poses(stage, request["details"].get("verified_frames", []), source)
        entry = {"stage": stage, "source_sha256": request["source_sha256"], "source": str(source),
                 "request": reply["request"], "frames": len(images), "time": time.time()}
        if stage == "final":
            runtime = Path(request["details"]["runtime"]).resolve()
            entry["runtime_sha256"] = sha(runtime)
        receipts = self.ledger()
        witness = self.require_read(session_state(self.reviewer, self.studio))
        previous = receipts.get(stage, {})
        if witness["read"]["stage"] != stage and not previous:
            raise ValueError("Request and read the current stage before its first checkpoint")
        if previous.get("first_guide_read"):
            entry["first_guide_read"] = previous["first_guide_read"]
        elif witness["read"]["stage"] == stage:
            entry["first_guide_read"] = witness
        entry["current_guide_read"] = witness
        receipts[stage] = entry
        save(self.ledger_path, receipts)

    def verify_ready(self, model, runtime):
        receipts = self.ledger()
        missing = [key for key in KEYS if key not in receipts]
        if missing:
            raise ValueError("Current-stage checkpoint still needed: " + ", ".join(missing))
        if (receipts["final"]["source_sha256"], receipts["final"]["runtime_sha256"]) != (sha(model), sha(runtime)):
            raise ValueError("Submit a final checkpoint for this exact editable model and runtime")
        state = session_state(self.reviewer, self.studio)
        stage_todos(state)
        unfinished = [row["content"] for row in state["todos"] if row["status"] not in COMPLETED]
        if unfinished:
            raise ValueError("Complete the actual DSH todos after checking their evidence: " + " | ".join(unfinished))
        if state["turns"] != 1:
            raise ValueError("Expected exactly the user's first prompt in this blind production session")
        witness = self.require_read(state)
        pages = self.pages(state)["pages"]
        reading = page_read_evidence(self.observed_reads(state), pages,
                  {key: row["first_guide_read"]["projection_seq"] for key, row in receipts.items() if row.get("first_guide_read")})
        save(self.reviewer / "verified_todos.json", {**state, "final_guide_read": witness, "page_evidence": reading})
        return {"stages": list(KEYS), "completed_todos": len(state["todos"]), "session": state["session"],
                "projection_seq": state["seq"], "final_guide_read": witness, "historical_page_gaps": reading["missing"]}
