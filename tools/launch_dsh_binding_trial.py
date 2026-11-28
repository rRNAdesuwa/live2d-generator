"""Start this trial's Cubism host, file transport and visible DSH Desktop with isolated state."""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
import urllib.parse
import urllib.request

import websocket

from dsh_desktop_api import Desktop
from frozen_docs import verify_frozen_docs
from psd_workflow import read, sha, write
from run_web_preview_check import CHROME


def check_alive(process, label):
    code = process.poll()
    if code is not None:
        raise RuntimeError(f"{label} exited with code {code} (0x{code & 0xffffffff:08X}); see reviewer/{label}.log")


def request_json(url, payload=None, timeout=4):
    request = urllib.request.Request(url, data=json.dumps(payload).encode() if payload is not None else None,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def browser_call(ws, method, params=None):
    ws.send(json.dumps({"id": 1, "method": method, "params": params or {}}))
    while True:
        reply = json.loads(ws.recv())
        if reply.get("id") == 1:
            if "error" in reply:
                raise RuntimeError(f"{method}: {reply['error']}")
            return reply["result"]


def editor_ready(editor, root, port):
    bridge_file = root / "service/bridge.json"
    api = f"http://127.0.0.1:{port}/api"
    last = "no native bridge"
    for _ in range(90):
        check_alive(editor, "editor")
        try:
            bridge = read(bridge_file)
            if bridge["port"] != port:
                raise RuntimeError("The editor bridge registered another port")
            status = request_json(api, {"op": "status"})
            if status.get("ok"):
                details = status["result"]
                if details["pid"] != bridge["pid"] or details["installed_jar_sha256"] != bridge["installed_jar_sha256"]:
                    raise RuntimeError("The editor on this port differs from this trial's native process")
                if details["documents"] or details["current"]:
                    raise RuntimeError("Fresh binding startup requires an empty Editor")
                modals = [w for w in details["windows"] if w["modal"]]
                frames = [w for w in details["windows"] if w["title"].startswith("Live2D Cubism Editor")
                          and w["width"] > 0 and w["height"] > 0 and not w["modal"]]
                if frames and not modals:
                    return {"pid": details["pid"], "launcher_pid": editor.pid, "port": port,
                            "installed_jar_sha256": bridge["installed_jar_sha256"], "open_documents": 0,
                            "main_window": frames[0]["title"], "ready_at": time.time()}
                last = [w["title"] for w in details["windows"]]
                if any("试用期剩余" in label for w in modals for label in w.get("labels", [])):
                    request_json(api, {"op": "extension", "action": "continue_valid_trial"})
            else:
                last = status.get("error", "native controller pending")
        except (OSError, ValueError) as exc:
            last = str(exc)
        time.sleep(1)
    raise RuntimeError(f"Empty native Editor did not become ready; last observation {last}")


def start_renderer(evidence, spawn, backend):
    profile = evidence / "sdk_browser"
    flags = ["--use-gl=angle", "--use-angle=swiftshader"] if backend == "swiftshader" else []
    process = spawn("sdk_renderer", [CHROME, "--headless=new", "--no-first-run", "--no-default-browser-check",
                    "--enable-unsafe-swiftshader", "--disable-dev-shm-usage", "--window-size=760,820",
                    "--remote-debugging-address=127.0.0.1", "--remote-debugging-port=0",
                    "--user-data-dir=" + str(profile), *flags, "about:blank"])
    for _ in range(75):
        check_alive(process, "sdk_renderer")
        try:
            port = int((profile / "DevToolsActivePort").read_text().splitlines()[0])
            page = next(p for p in request_json(f"http://127.0.0.1:{port}/json/list", timeout=3) if p["type"] == "page")
            break
        except (OSError, IndexError, ValueError, StopIteration):
            time.sleep(.4)
    else:
        raise RuntimeError("Could not reach the SDK renderer in its trial profile")
    ws = websocket.create_connection(page["webSocketDebuggerUrl"], suppress_origin=True, timeout=7)
    try:
        check = """(()=>{const c=document.createElement('canvas'),g=c.getContext('webgl');
            if(!g)return null;const ext=g.getExtension('WEBGL_debug_renderer_info');if(!ext)return null;
            g.clearColor(0,1,0,1);g.clear(g.COLOR_BUFFER_BIT);const p=new Uint8Array(4);
            g.readPixels(0,0,1,1,g.RGBA,g.UNSIGNED_BYTE,p);
            return {rgba:[...p],renderer:g.getParameter(ext.UNMASKED_RENDERER_WEBGL),
                    vendor:g.getParameter(ext.UNMASKED_VENDOR_WEBGL)};})()"""
        observed = browser_call(ws, "Runtime.evaluate", {"expression": check, "returnByValue": True})["result"].get("value")
    finally:
        ws.close()
    if not observed or observed["rgba"] != [0, 255, 0, 255] or not observed["renderer"]:
        raise RuntimeError(f"SDK WebGL preflight failed its green framebuffer and renderer readback: {observed}")
    name = observed["renderer"].lower()
    software = any(word in name for word in ("swiftshader", "llvmpipe", "softpipe", "software rasterizer", "basic render driver", "warp"))
    if (backend == "gpu" and software) or (backend == "swiftshader" and "swiftshader" not in name):
        raise RuntimeError(f"SDK requested {backend}, but the actual WebGL context uses {observed['renderer']}")
    write(evidence / "renderer_ready.json", {"pid": process.pid, "loopback_port": port,
          "requested_backend": backend, "renderer": observed["renderer"], "vendor": observed["vendor"],
          "webgl_readback": observed["rgba"], "character_loaded": False, "ready_at": time.time()})
    return port


def close_local_browser(port, expected_path):
    url = request_json(f"http://127.0.0.1:{port}/json/version", timeout=3)["webSocketDebuggerUrl"]
    if not expected_path.startswith("/devtools/browser/") or urllib.parse.urlsplit(url).path != expected_path:
        raise ValueError("The browser endpoint differs from this trial's newly created profile")
    ws = websocket.create_connection(url, suppress_origin=True, timeout=3)
    try:
        # Chromium can close this connection before acknowledging Browser.close.
        ws.send(json.dumps({"id": 1, "method": "Browser.close"}))
    finally:
        ws.close()


def close_editor_window(process, root, port):
    bridge = read(root/"service/bridge.json")
    if bridge["port"] != port:
        raise ValueError("Not this trial's editor port")
    native_pid = int(bridge["pid"])
    try:
        result = request_json(f"http://127.0.0.1:{port}/api", {"op": "status"}, timeout=3)
        if result.get("ok") and (result["result"]["pid"] != native_pid or result["result"]["documents"]):
            return "kept_editor_with_documents_or_changed_identity"
    except OSError:
        pass  # Startup may have stopped before the controller became available.
    # Use only the Popen process or its directly registered native child. A
    # normal window close leaves any unexpected Cubism save confirmation intact.
    ps = f"""$targetId={native_pid}
$ownerId={int(process.pid)}
$p=Get-CimInstance Win32_Process -Filter "ProcessId = $targetId"
if (!$p -or ($p.ProcessId -ne $ownerId -and $p.ParentProcessId -ne $ownerId)) {{exit 3}}
$window=Get-Process -Id $targetId -ErrorAction Stop
if (!$window.MainWindowHandle -or ($window.MainWindowTitle -notlike 'Live2D Cubism Editor*')) {{exit 4}}
if (!($window.CloseMainWindow())) {{exit 5}}"""
    attempt = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps],
                             creationflags=subprocess.CREATE_NO_WINDOW, capture_output=True, timeout=8)
    return "normal_window_close" if attempt.returncode == 0 else f"no_confirmed_owned_main_window_{attempt.returncode}"


def cleanup_startup(evidence, root, port, processes, cdp, session_requested, error):
    report = {"error": str(error), "time": time.time(), "services": {}, "model_or_prompt_submitted": False}
    try:
        if ((evidence/"initial_prompt.json").exists() or (evidence/"visible_session.json").exists()):
            report["preserved"] = "This trial already has a session or prompt"
            return
        if session_requested:
            # An RPC may have created a session just before its response was lost.
            try:
                sessions = Desktop(evidence/"gui.log").rpc("session/list", {"_request": {}})["items"]
                if any(Path(s["cwd"]).resolve() == root for s in sessions):
                    report["preserved"] = "A workspace session exists"
                    return
            except Exception as exc:
                report["preserved"] = f"Session creation outcome is unknown: {exc}"
                return
        for label, process in reversed(list(processes.items())):
            action = "already_exited"
            try:
                if process.poll() is None:
                    if label == "transport":
                        folder = evidence/"operations"
                        folder.mkdir(exist_ok=True)
                        (folder/"STOP").touch()
                        action = "transport_stop_file"
                    elif label == "sdk_renderer":
                        lines = (evidence/"sdk_browser/DevToolsActivePort").read_text().splitlines()
                        close_local_browser(int(lines[0]), lines[1])
                        action = "cdp_browser_close"
                    elif label == "gui":
                        lines = (evidence/"electron_user_data/DevToolsActivePort").read_text().splitlines()
                        if int(lines[0]) != cdp:
                            raise ValueError("The DSH profile belongs to another browser")
                        close_local_browser(cdp, lines[1])
                        action = "electron_browser_close"
                    elif label == "editor":
                        action = close_editor_window(process, root, port)
                    try:
                        process.wait(timeout=6)
                    except subprocess.TimeoutExpired:
                        action += "; process still present"
            except Exception as exc:
                action = f"Could not confirm a normal close: {exc}"
            report["services"][label] = {"pid": process.pid, "action": action, "exit_code": process.poll()}
    finally:
        write(evidence / "startup_failure.json", report)


def start(trial, sdk_backend=None):
    sdk_backend = sdk_backend or os.environ.get("CUBISM_TRIAL_SDK_BACKEND") or "gpu"
    if sdk_backend not in {"gpu", "swiftshader"}:
        raise ValueError("SDK backend must be gpu or swiftshader")
    trial=trial.resolve()
    evidence=trial/"reviewer"
    spec=read(evidence/"prepared.json")
    root,project,home=(Path(spec[k]).resolve() for k in ("root","project","home"))
    if (evidence/"processes.json").exists() or (home/"sessions").exists():
        raise ValueError("Start with an unused binding workspace and DSH home")
    standards=evidence/"standards" if spec.get("service_standards") else root
    if (verify_frozen_docs(standards)!=spec["frozen"] or sha(standards/"FROZEN_DOCS.lock.json")!=sha(root/"FROZEN_DOCS.lock.json")
            or any(sha(root/p)!=v for p,v in spec["sealed"].items())):
        raise ValueError("Prepared inputs changed before the first message")
    python=root/".local/see-through-env/Scripts/python.exe"
    env={**os.environ,"PYTHONUTF8":"1","PYTHONDONTWRITEBYTECODE":"1","DSH_HOME":str(home),
         "DSH_PERMISSION_MODE":"workspace-write","DSH_TOOLS_MODE":"native","DSH_TELEMETRY_DISABLED":"1"}
    env.pop("ELECTRON_RUN_AS_NODE",None)
    scratch=root/"service/tmp"
    scratch.mkdir(parents=True,exist_ok=True)
    env.update(TEMP=str(scratch),TMP=str(scratch),TMPDIR=str(scratch))
    if spec.get("service_standards"):
        env["CUBISM_BINDING_STANDARDS"]=str(standards)
    env["JAVA_TOOL_OPTIONS"]=(env.get("JAVA_TOOL_OPTIONS","")+' -Djava.io.tmpdir="'+str(scratch)+'"').strip()
    processes = {}
    def spawn(label,argv,window=False,extra_env=None):
        with (evidence/(label+".log")).open("xb") as stream:
            proc=subprocess.Popen(list(map(str,argv)),cwd=root,env={**env,**(extra_env or {})},stdout=stream,stderr=stream,
                                  creationflags=0 if window else subprocess.CREATE_NO_WINDOW)
        processes[label]=proc
        write(evidence/"processes.json",{name: handle.pid for name, handle in processes.items()})
        return proc

    if any(p.exists() for p in (root/"service/bridge.json", evidence/"sdk_browser", evidence/"electron_user_data")):
        raise ValueError("Binding startup requires new native and SDK service profiles")
    with (evidence/"startup_started.json").open("x", encoding="utf-8") as marker:
        json.dump({"requested_backend": sdk_backend, "time": time.time()}, marker)
    cdp = None
    session_requested = False
    try:
        editor=spawn("editor",[python,"-X","utf8","-u","-B",root/"tools/cubism_live_editor_api.py",
                               "--port",spec["port"],"--output",root/"service"])
        write(evidence/"editor_ready.json", editor_ready(editor, root, spec["port"]))
        render_port = start_renderer(evidence, spawn, sdk_backend)
        runner=evidence/"sdk_runner.py"
        shutil.copyfile(root/"tools/run_web_preview_check.py",runner)
        renderer_env={"CUBISM_TRIAL_RENDERER_PORT":str(render_port),"CUBISM_TRIAL_RUNNER":str(runner)}
        transport=spawn("transport",[python,"-X","utf8","-u","-B",root/"tools/ds_trial_io.py",project,evidence/"operations"],extra_env=renderer_env)
        request=project/"operations/preflight_frozen.json"
        write(request,{"op":"verify_frozen"})
        answer=request.with_suffix(".result.json")
        for _ in range(45):
            if answer.is_file():break
            check_alive(transport, "transport")
            time.sleep(.5)
        if not answer.is_file() or read(answer).get("data")!=spec["frozen"]:
            raise RuntimeError("Binding transport could not verify the trial's four frozen documents")
        binary=Path(os.environ["LOCALAPPDATA"])/"Programs/DeepSeek Harness/DeepSeek Harness.exe"
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0)); cdp=sock.getsockname()[1]
        desktop_tmp=trial/"dsh_temp"
        desktop_tmp.mkdir(exist_ok=False)
        gui=spawn("gui",[binary,"--user-data-dir="+str(evidence/"electron_user_data"),
                         "--remote-debugging-address=127.0.0.1","--remote-debugging-port="+str(cdp)],window=True,
                  extra_env={"TEMP":str(desktop_tmp),"TMP":str(desktop_tmp),"TMPDIR":str(desktop_tmp),
                             "CUBISM_BINDING_STANDARDS":"","JAVA_TOOL_OPTIONS":os.environ.get("JAVA_TOOL_OPTIONS","")})
        for _ in range(90):
            check_alive(gui, "gui")
            try:
                desktop=Desktop(evidence/"gui.log")
                break
            except (OSError,RuntimeError,ValueError):
                time.sleep(1)
        else:raise RuntimeError("The visible DSH host did not become ready")
        workspace=desktop.rpc("workspace/create",{"request":{"path":str(root)}})["workspace"]
        session_requested = True
        result=desktop.rpc("session/create",{"request":{"workspaceId":workspace["workspaceId"]}})
        sid=result["sessionId"]
        write(evidence/"visible_session.json",{"id":sid,"cwd":str(root),"cdp":cdp,"gui_pid":gui.pid,"created":time.time()})
        print(json.dumps({"session":sid,"project":str(project),"cdp":cdp},ensure_ascii=False),flush=True)
    except BaseException as exc:
        cleanup_startup(evidence, root, spec["port"], processes, cdp, session_requested, exc)
        raise


def send(trial):
    evidence=trial.resolve()/"reviewer"
    spec=read(evidence/"prepared.json")
    selected=read(evidence/"visible_session.json")
    task=evidence/"first_task.txt"
    if sha(task)!=spec["prompt_sha256"] or not (evidence/"visible_verified.json").is_file():
        raise ValueError("Verify the fresh visible session and the original prompt before dispatch")
    Desktop(evidence/"gui.log").prompt_once(selected["id"],task,evidence)
    print("Submitted one prompt to "+selected["id"])


def show(trial):
    """Attach the unused conversation to its visible workspace before its only prompt."""
    evidence=trial.resolve()/"reviewer"
    if (evidence/"initial_prompt.json").exists():
        raise ValueError("Display setup is only permitted before dispatch")
    selected=read(evidence/"visible_session.json")
    desktop=Desktop(evidence/"gui.log")
    workspace=desktop.rpc("workspace/create",{"request":{"path":selected["cwd"]}})["workspace"]
    if selected["id"] not in workspace["sessionIds"]:
        session=desktop.rpc("session/create",{"request":{"workspaceId":workspace["workspaceId"],"sessionId":selected["id"]}})
        selected["id"]=session["sessionId"]
        write(evidence/"visible_session.json",selected)
    catalog=desktop.rpc("session/modelCatalog",{})
    provider,model=next((group["id"],m) for group in catalog["groups"] for m in group["models"]
                        if "flash" in m["id"].lower() and any(e["id"]=="max" for e in m.get("reasoning",{}).get("efforts",[])))
    selection=desktop.rpc("session/selectModel",{"request":{"sessionId":selected["id"],"provider":provider,
                                                            "model":model["id"],"reasoningEffort":"max"}})["selected"]
    with urllib.request.urlopen(f'http://127.0.0.1:{selected["cdp"]}/json/list',timeout=5) as response:
        page=next(p for p in json.load(response) if p["type"]=="page")
    ws=websocket.create_connection(page["webSocketDebuggerUrl"],suppress_origin=True,timeout=6)
    def page_call(method,params):
        ws.send(json.dumps({"id":1,"method":method,"params":params}))
        while True:
            result=json.loads(ws.recv())
            if result.get("id")==1:
                return result["result"]
    def evaluate(script):
        return page_call("Runtime.evaluate",{"expression":script,"returnByValue":True})["result"].get("value")
    try:
        evaluate("localStorage.setItem('dsh.sessions.current',JSON.stringify({sessionId:"+json.dumps(selected["id"])+"}))")
        page_call("Page.reload",{})
        for _ in range(40):
            time.sleep(.4)
            view=evaluate("""JSON.stringify({sid:JSON.parse(localStorage.getItem('dsh.sessions.current')||'{}').sessionId,
                           title:document.body?.innerText.split('\u005cn').includes('studio'),ready:document.body?.innerText.includes('Workspace Write')})""")
            if view:
                view=json.loads(view)
                if view.get("sid")==selected["id"] and view["title"] and view["ready"]:break
        else: raise RuntimeError("Visible DSH did not select the trial workspace")
    finally:
        ws.close()
    item=next(s for s in desktop.rpc("session/list",{"_request":{}})["items"] if s["sessionId"]==selected["id"])
    values=item["projections"]["values"]
    if not item["blank"] or item["running"] or Path(item["cwd"])!=Path(selected["cwd"]) or values["sessionStats"]["turns"]!=0:
        raise ValueError("Expected an unused conversation in its registered workspace")
    if values["permissions"]["currentValue"]!="workspace-write":
        raise ValueError("Expected the isolated workspace-write preset")
    write(evidence/"visible_verified.json",{"session":item["sessionId"],"workspace":workspace["workspaceId"],
          "cwd":item["cwd"],"blank":True,"prior_turns":0,"model":selection,"permission":"workspace-write","view":view})
    print("Verified empty visible conversation "+item["sessionId"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("start","show","send"))
    parser.add_argument("trial",type=Path)
    parser.add_argument("--sdk-backend", choices=("gpu", "swiftshader"),
                        help="WebGL backend for a new trial (overrides CUBISM_TRIAL_SDK_BACKEND; default: gpu)")
    args=parser.parse_args()
    if args.action == "start":
        start(args.trial, args.sdk_backend)
    else:
        if args.sdk_backend:
            parser.error("--sdk-backend applies to start only")
        {"show":show,"send":send}[args.action](args.trial)
