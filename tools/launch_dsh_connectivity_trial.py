"""Start sealed host APIs, run one fresh DSH invocation and stop its process tree.

This supervisor never reads production results to decide art/modeling work and
never sends a second prompt, a review decision, a patch or a resume request.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import psutil
from hf_spaces import endpoint
from run_dsh_fullflow import run


def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def call(url,payload):
    req=urllib.request.Request(url,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=10) as response:return json.load(response)


def launch(task,evidence):
    task,evidence=task.resolve(),evidence.resolve()
    if (evidence/'invocation.json').exists():raise ValueError('Never restart a used workspace or invocation')
    qwen_space = endpoint('qwen')
    for port in ((47849,) if qwen_space else (47844,47849)):
        with socket.socket() as sock:
            if sock.connect_ex(('127.0.0.1',port))==0:raise RuntimeError('Port '+str(port)+' belongs to an existing service; inspect ownership before starting a fresh trial')
    manifest=read(evidence/'prepared_manifest.json')
    import hashlib
    for record in manifest['sealed_files']:
        path=task/record['path']
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:raise ValueError('Sealed input changed: '+record['path'])
    python=task/'.local/see-through-env/Scripts/python.exe';owned={};processes=[]
    def track(proc):
        owned[proc.pid]=proc.create_time()
    def snapshot():
        for child in psutil.Process(os.getpid()).children(recursive=True):
            try:track(child)
            except psutil.NoSuchProcess:pass
        roots=list(owned)
        for pid in roots:
            try:
                proc=psutil.Process(pid)
                if proc.create_time()!=owned[pid]:continue
                for child in proc.children(recursive=True):track(child)
            except psutil.NoSuchProcess:pass
    def spawn(argv,name):
        env={**os.environ,'PYTHONUTF8':'1','PYTHONDONTWRITEBYTECODE':'1'}
        if Path(str(argv[0])).name.lower()=='powershell.exe':
            # Codex's PowerShell 7 module path can shadow Windows PowerShell
            # 5.1's Utility module and silently remove Get-FileHash. Restrict
            # this child to its matching built-in modules, no global change.
            env['PSModulePath']=os.pathsep.join([
                str(Path(os.environ['SystemRoot'])/'System32/WindowsPowerShell/v1.0/Modules'),
                str(Path(os.environ['ProgramFiles'])/'WindowsPowerShell/Modules'),
                str(Path.home()/'Documents/WindowsPowerShell/Modules')])
        with (evidence/(name+'.log')).open('w',encoding='utf-8') as log:
            proc=subprocess.Popen(list(map(str,argv)),cwd=task,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW,
                                  env=env)
        processes.append(proc);track(psutil.Process(proc.pid));return proc
    try:
        if not qwen_space:
            command=['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(task/'scripts/start-local-services.ps1'),
                     '-Service','Comfy','-ComfyPython',str(task/'.local/comfy-qwen21-env/Scripts/python.exe'),'-ComfySource',str(task/'vendor/ComfyUI_qwen21_restored')]
            comfy=spawn(command,'comfy_bootstrap')
            while comfy.poll() is None:snapshot();time.sleep(1)
            runtime=task/'.local/comfy-runtime/runtime.json'
            if runtime.is_file():
                try:track(psutil.Process(int(read(runtime)['pid'])))
                except psutil.NoSuchProcess:pass
            if comfy.returncode:raise RuntimeError('Comfy preflight failed; inspect comfy_bootstrap.log')
        editor=spawn([python,'-X','utf8','-B',task/'tools/cubism_live_editor_api.py','--output',task/'service'],'editor_bootstrap')
        ready=False
        for _ in range(90):
            if editor.poll() is not None:raise RuntimeError('Editor host exited before readiness')
            snapshot()
            try:
                state=call('http://127.0.0.1:47849/api',{'op':'status'})
                if state.get('ok'):
                    call('http://127.0.0.1:47849/api',{'op':'extension','action':'continue_valid_trial'})
                    ready=True;break
            except (OSError,ValueError):pass
            time.sleep(1)
        if not ready:raise RuntimeError('Editor host readiness timed out')
        pipeline=spawn([python,'-X','utf8','-u','-B',task/'tools/dsh_pipeline_io.py',evidence/'pipeline_transport'],'pipeline_host')
        queue=task/'operations';queue.mkdir(exist_ok=True)
        write(queue/'preflight_verify.json',{'op':'verify_frozen'})
        for _ in range(60):
            if pipeline.poll() is not None:raise RuntimeError('Pipeline host exited before readiness')
            if (queue/'preflight_verify.result.json').exists():break
            snapshot();time.sleep(.5)
        if read(queue/'preflight_verify.result.json')['status']!='ok':raise RuntimeError('Frozen host transport check failed')
        # No character project or generated output exists at this boundary.
        write(evidence/'host_preflight.json',{'status':'ready_before_first_prompt','processes':owned,
              'reviewer_process':False,'automatic_resume':False,'character_outputs_created':False,'time':time.time()})
        import threading
        stop=threading.Event()
        def monitor():
            while not stop.wait(2):snapshot()
        thread=threading.Thread(target=monitor,daemon=True);thread.start()
        try:return run(task,evidence,evidence/'first_task.txt',model='deepseek-flash')
        finally:stop.set();thread.join(timeout=4);snapshot()
    finally:
        snapshot();victims=[]
        for pid,created in owned.items():
            try:
                proc=psutil.Process(pid)
                if proc.create_time()==created:victims.append(proc)
            except psutil.NoSuchProcess:pass
        for proc in reversed(victims):
            try:proc.terminate()
            except psutil.NoSuchProcess:pass
        _,alive=psutil.wait_procs(victims,timeout=8)
        for proc in alive:
            try:proc.kill()
            except psutil.NoSuchProcess:pass
        _,alive=psutil.wait_procs(alive,timeout=5)
        write(evidence/'automatic_cleanup.json',{'tracked':owned,'stopped':[p.pid for p in victims],
              'remaining':[p.pid for p in alive if p.is_running()],'after_first_exit':(evidence/'first_end.json').exists(),
              'production_intervention':False,'time':time.time()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--evidence',type=Path,required=True)
    a=p.parse_args();raise SystemExit(launch(a.workspace,a.evidence))
