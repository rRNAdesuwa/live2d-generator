"""Lightweight built-in Live2D Web Studio:
  1. Image Generation & Custom Model Studio (Beginner single-image default + Local/HF custom models
     + img2img / text2img self-design / direct import + Pre-Split User Approval Gate & Revision Loop)
  2. Built-in Standalone Studio Agent (DSH-free, clean tool calling without bloated doc prompts)
  3. Live2D WebGL2 Preview & LLM Semantic Expression/Action Control (`POST /api/intent` + SSE)
"""
from pathlib import Path
import argparse
import base64
import http.server
import json
import mimetypes
import os
import queue
import sys
import threading
import time
import uuid
import webbrowser
from urllib.parse import parse_qs, unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

from build_preview_bundle import build_preview_motion, build_semantic_presets, generate_preview_bundle
from cubism_sdk_probe import framework_bundle
from studio_agent import (
    WORKSPACE,
    BatchQueueManager,
    JobRunner,
    active_providers_file,
    compose_qwen_prompt_with_ds,
    discover_models,
    get_env_status,
    get_project_status,
    list_projects,
    load_providers_config,
    save_env_values,
    save_providers_config,
)

UPLOADS_DIR = ROOT / '.local/studio_uploads'


def _find_cubism_web_assets() -> tuple[Path | None, Path | None, Path | None]:
    core_candidates = [
        ROOT / '.local/reference_study/official_mouths/web_sdk/live2dcubismcore.min.js',
        ROOT / 'vendor/CubismWebSDK/Core/live2dcubismcore.min.js',
    ]
    framework_candidates = [
        ROOT / '.local/cubism_api/framework_cjs',
    ]
    shader_candidates = [
        ROOT / 'vendor/CubismWebFramework_physics_checks/Shaders/WebGL',
        ROOT / 'vendor/CubismWebSDK/Framework/src/rendering/shaders/webgl',
    ]
    core = next((p for p in core_candidates if p.is_file()), None)
    compiled = next((p for p in framework_candidates if p.is_dir()), None)
    shaders = next((p for p in shader_candidates if p.is_dir()), None)
    return core, compiled, (shaders.resolve() if shaders else None)


def start_server(
    model3_path: Path | None = None,
    *,
    host: str = '127.0.0.1',
    port: int = 8765,
    readonly: bool = False,
    default_tab: str = 'studio',
) -> tuple[http.server.ThreadingHTTPServer, str, dict]:
    # Discover available models; pick explicitly requested model or newest discovered model
    discovered = discover_models(model3_path)
    active_model_lock = threading.Lock()
    state_holder: dict = {
        'model3': None,
        'sdk_dir': None,
        'model_bytes': b'{}',
        'presets_bytes': b'{}',
        'in_memory_files': {},
    }

    def load_active_model(target: Path | None):
        if target is None:
            return
        mpath = Path(target).resolve()
        if not mpath.is_file() or not mpath.name.endswith('.model3.json'):
            raise ValueError(f'Expected an existing *.model3.json: {mpath}')
        sdk_dir = mpath.parent
        stem = mpath.name[:-len('.model3.json')]
        presets_file = sdk_dir / f'{stem}.preview_presets.json'
        motion_file = sdk_dir / f'{stem}.preview.motion3.json'
        in_mem: dict[str, bytes] = {}
        if not readonly:
            if not presets_file.is_file() or not motion_file.is_file():
                generate_preview_bundle(mpath, register_in_model3=True)
            m_bytes = mpath.read_bytes()
            p_bytes = presets_file.read_bytes()
        else:
            m_data = json.loads(mpath.read_text(encoding='utf-8-sig'))
            if not motion_file.is_file():
                in_mem[motion_file.name] = (
                    json.dumps(build_preview_motion(), ensure_ascii=False, indent=2) + '\n'
                ).encode('utf-8')
            if presets_file.is_file():
                p_bytes = presets_file.read_bytes()
            else:
                p_bytes = (
                    json.dumps(build_semantic_presets(mpath, m_data, motion_file.name),
                               ensure_ascii=False, indent=2) + '\n'
                ).encode('utf-8')
            m_bytes = mpath.read_bytes()
        with active_model_lock:
            state_holder['model3'] = mpath
            state_holder['sdk_dir'] = sdk_dir
            state_holder['model_bytes'] = m_bytes
            state_holder['presets_bytes'] = p_bytes
            state_holder['in_memory_files'] = in_mem

    if model3_path is not None:
        load_active_model(model3_path)
    elif discovered:
        try:
            load_active_model(Path(discovered[0]['path']))
        except Exception:
            pass

    core_path, compiled_dir, shaders_dir = _find_cubism_web_assets()
    page_path = Path(__file__).with_suffix('.html')
    core_bytes = core_path.read_bytes() if core_path else b''
    framework_bytes = framework_bundle(compiled_dir) if compiled_dir else b''

    subscribers_lock = threading.Lock()
    subscribers: list[queue.Queue[bytes]] = []
    last_intent: dict = {'emotion': 'neutral', 'intensity': 1.0}

    def broadcast(event_obj: dict) -> int:
        payload = f"data: {json.dumps(event_obj, ensure_ascii=False)}\n\n".encode('utf-8')
        with subscribers_lock:
            alive = []
            for q in subscribers:
                try:
                    q.put_nowait(payload)
                    alive.append(q)
                except queue.Full:
                    pass
            subscribers[:] = alive
            return len(alive)

    def broadcast_intent(intent: dict) -> int:
        last_intent.clear()
        last_intent.update(intent)
        return broadcast({'type': 'intent', 'payload': intent})

    def on_model_ready(m3_path: Path):
        load_active_model(m3_path)
        broadcast({'type': 'reload_model', 'model': m3_path.name})

    runner = JobRunner(on_model_ready=on_model_ready)
    batch_mgr = BatchQueueManager(runner, on_model_ready=on_model_ready)

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def handle(self):
            try:
                super().handle()
            except (ConnectionResetError, BrokenPipeError, OSError):
                pass

        def log_message(self, format, *args):
            pass

        def _send_bytes(self, code: int, body: bytes, content_type: str):
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, obj: dict | list):
            self._send_bytes(code, json.dumps(obj, ensure_ascii=False).encode('utf-8'), 'application/json; charset=utf-8')

        def _read_json_body(self, max_bytes: int = 32 * 1024 * 1024):
            size = int(self.headers.get('Content-Length', '0'))
            if size <= 0 or size > max_bytes:
                return None, 'Invalid Content-Length'
            try:
                return json.loads(self.rfile.read(size).decode('utf-8')), None
            except Exception as exc:
                return None, str(exc)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization')
            self.end_headers()

        def do_GET(self):
            raw_path, _, query_str = self.path.partition('?')
            url = unquote(raw_path)
            qs = parse_qs(query_str)

            if url == '/favicon.ico':
                self.send_response(204)
                self.end_headers()
                return
            if url == '/':
                self._send_bytes(200, page_path.read_bytes(), 'text/html; charset=utf-8')
                return
            if url == '/web_preview.css':
                css_p = page_path.with_name('web_preview.css')
                if css_p.is_file():
                    self._send_bytes(200, css_p.read_bytes(), 'text/css; charset=utf-8')
                    return
            if url == '/web_preview.js':
                js_p = page_path.with_name('web_preview.js')
                if js_p.is_file():
                    self._send_bytes(200, js_p.read_bytes(), 'application/javascript; charset=utf-8')
                    return
            if url == '/core.js':
                self._send_bytes(200, core_bytes, 'application/javascript; charset=utf-8')
                return
            if url == '/framework.js':
                self._send_bytes(200, framework_bytes, 'application/javascript; charset=utf-8')
                return
            if url == '/model.json':
                with active_model_lock:
                    self._send_bytes(200, state_holder['model_bytes'], 'application/json; charset=utf-8')
                return
            if url == '/api/presets':
                with active_model_lock:
                    self._send_bytes(200, state_holder['presets_bytes'], 'application/json; charset=utf-8')
                return
            if url == '/api/health':
                with active_model_lock:
                    m = state_holder['model3']
                self._send_json(200, {
                    'status': 'ok',
                    'default_tab': default_tab,
                    'has_cubism_web_sdk': bool(core_bytes and framework_bytes and shaders_dir),
                    'model': m.name if m else None,
                    'model_path': str(m) if m else None,
                    'last_intent': last_intent,
                    'clients': len(subscribers),
                })
                return

            # Studio APIs
            if url == '/api/studio/env':
                self._send_json(200, get_env_status())
                return
            if url == '/api/studio/hf_quota':
                from hf_l40s_manager import get_zerogpu_quota
                self._send_json(200, get_zerogpu_quota())
                return
            if url == '/api/studio/kaggle_status':
                from kaggle_gpu_backend import check_kaggle_worker
                kurl = (qs.get('url') or [''])[0]
                ktok = (qs.get('token') or [''])[0]
                self._send_json(200, check_kaggle_worker(kurl, ktok))
                return

            if url == '/api/studio/providers':
                self._send_json(200, {
                    'config': load_providers_config(),
                    'config_file': str(active_providers_file()),
                })
                return
            if url == '/api/studio/projects':
                self._send_json(200, {'projects': list_projects()})
                return
            if url == '/api/studio/project':
                name = (qs.get('name') or [''])[0]
                if not name:
                    self._send_json(400, {'error': 'name required'})
                    return
                try:
                    st = get_project_status(name)
                    st['active_job'] = runner.get_active_job_for_project(name)
                    self._send_json(200, st)
                except Exception as exc:
                    self._send_json(400, {'error': str(exc)})
                return
            if url == '/api/studio/jobs':
                proj = (qs.get('project') or [''])[0] or None
                active_only = (qs.get('active_only') or ['0'])[0] in ('1', 'true', 'yes')
                self._send_json(200, {'jobs': runner.list_jobs(project=proj, active_only=active_only)})
                return
            if url == '/api/studio/job':
                jid = (qs.get('id') or [''])[0]
                job = runner.get(jid)
                if not job:
                    self._send_json(404, {'error': 'job not found'})
                    return
                self._send_json(200, job)
                return
            if url == '/api/studio/models':
                with active_model_lock:
                    cur = str(state_holder['model3']) if state_holder['model3'] else None
                self._send_json(200, {
                    'active': cur,
                    'models': discover_models(state_holder['model3']),
                })
                return
            if url == '/api/studio/batch/status':
                self._send_json(200, {'ok': True, **batch_mgr.get_status()})
                return

            # Serve workspace images safely for visual comparison in Studio UI
            if url.startswith('/ws/'):
                rel = url[len('/ws/'):].lstrip('/')
                target = (WORKSPACE / rel).resolve()
                if target.is_relative_to(WORKSPACE.resolve()) and target.is_file():
                    kind = mimetypes.guess_type(target)[0] or 'application/octet-stream'
                    self._send_bytes(200, target.read_bytes(), kind)
                    return

            if url == '/api/events':
                q: queue.Queue[bytes] = queue.Queue(maxsize=64)
                with subscribers_lock:
                    subscribers.append(q)
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('Connection', 'keep-alive')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                try:
                    self.wfile.write(b': connected\n\n')
                    self.wfile.flush()
                    while True:
                        try:
                            msg = q.get(timeout=15.0)
                        except queue.Empty:
                            msg = b': ping\n\n'
                        self.wfile.write(msg)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with subscribers_lock:
                        if q in subscribers:
                            subscribers.remove(q)
                return

            if url.startswith('/sdk/'):
                rel = url[len('/sdk/'):].lstrip('/')
                with active_model_lock:
                    in_mem = state_holder['in_memory_files']
                    sdk_dir = state_holder['sdk_dir']
                if rel in in_mem:
                    self._send_bytes(200, in_mem[rel], 'application/json; charset=utf-8')
                    return
                if sdk_dir:
                    target = (sdk_dir / rel).resolve()
                    if target.is_relative_to(sdk_dir) and target.is_file():
                        kind = mimetypes.guess_type(target)[0] or 'application/octet-stream'
                        self._send_bytes(200, target.read_bytes(), kind)
                        return

            if url.startswith('/shaders/') and shaders_dir:
                rel = url[len('/shaders/'):].lstrip('/')
                target = (shaders_dir / rel).resolve()
                if target.is_relative_to(shaders_dir) and target.is_file():
                    self._send_bytes(200, target.read_bytes(), 'application/octet-stream')
                    return

            self.send_error(404)

        def do_POST(self):
            url = unquote(self.path.split('?')[0])
            payload, err = self._read_json_body()
            if err or not isinstance(payload, dict):
                self._send_json(400, {'ok': False, 'error': err or 'JSON object required'})
                return

            if url == '/api/intent':
                delivered = broadcast_intent(payload)
                self._send_json(200, {'ok': True, 'delivered_clients': delivered, 'intent': payload})
                return

            if url == '/api/motion':
                if not payload.get('file'):
                    self._send_json(400, {'ok': False, 'error': 'file required'})
                    return
                delivered = broadcast({'type': 'motion', 'file': payload['file'], 'label': payload.get('label', payload['file'])})
                self._send_json(200, {'ok': True, 'delivered_clients': delivered})
                return

            if url == '/api/studio/env':
                try:
                    st = save_env_values(payload)
                    self._send_json(200, {'ok': True, **st})
                except Exception as exc:
                    self._send_json(400, {'ok': False, 'error': str(exc)})
                return

            if url == '/api/studio/providers':
                try:
                    saved = save_providers_config(payload.get('config') or payload)
                    self._send_json(200, {'ok': True, 'config_file': str(saved)})
                except Exception as exc:
                    self._send_json(400, {'ok': False, 'error': str(exc)})
                return

            if url == '/api/studio/upload':
                try:
                    b64 = payload.get('data_url') or ''
                    if ',' in b64:
                        b64 = b64.split(',', 1)[1]
                    raw = base64.b64decode(b64)
                    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
                    orig_name = Path(payload.get('filename') or 'input.png').name
                    ext = Path(orig_name).suffix.lower()
                    if ext not in ('.png', '.jpg', '.jpeg', '.webp'):
                        ext = '.png'
                    dest = UPLOADS_DIR / f'upload_{time.strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:6]}{ext}'
                    dest.write_bytes(raw)
                    self._send_json(200, {'ok': True, 'path': str(dest), 'filename': orig_name, 'bytes': len(raw)})
                except Exception as exc:
                    self._send_json(400, {'ok': False, 'error': str(exc)})
                return

            if url in ('/api/studio/create', '/api/studio/create_generate'):
                try:
                    import re as _re
                    start_gen = (url == '/api/studio/create_generate') and (payload.get('start_generate', True) is not False)
                    raw_proj = (payload.get('project') or '').strip()
                    if raw_proj:
                        safe_base = _re.sub(r'[^A-Za-z0-9_-]+', '_', raw_proj).strip('_-')[:48] or f'char_{time.strftime("%m%d_%H%M%S")}'
                    else:
                        safe_base = f'char_{time.strftime("%m%d_%H%M%S")}'
                    project = safe_base
                    renamed_from = None
                    if (WORKSPACE / project).exists():
                        renamed_from = project
                        for idx in range(2, 100):
                            cand = f'{safe_base}_{idx:02d}'
                            if not (WORKSPACE / cand).exists():
                                project = cand
                                break
                        else:
                            project = f'{safe_base}_{time.strftime("%H%M%S")}'

                    gen_mode = payload.get('gen_mode') or 'default'
                    provider = payload.get('provider') or ('direct' if gen_mode == 'direct' else 'qwen-default')
                    args = ['new', '--project', project, '--gen-mode', gen_mode, '--provider', provider,
                            '--provider-config', str(active_providers_file())]
                    if payload.get('input_path'):
                        args += ['--input', payload['input_path']]
                    if payload.get('design_prompt'):
                        args += ['--design-prompt', payload['design_prompt']]
                    if payload.get('canvas'):
                        args += ['--canvas', payload['canvas']]
                    if payload.get('max_attempts'):
                        args += ['--max-attempts', str(int(payload['max_attempts']))]
                    if payload.get('require_user_approval') is True:
                        args += ['--require-user-approval']
                    elif payload.get('require_user_approval') is False:
                        args += ['--no-user-approval']
                    compute_backend = (payload.get('compute_backend') or '').strip()
                    if not compute_backend:
                        compute_backend = 'hf_l40s' if payload.get('use_hf_zerogpu') is True else 'local'
                    extra_env = {'LIVE2D_HF_BACKEND': compute_backend}
                    r1 = runner.run_sync(args, extra_env=extra_env)
                    if not r1['ok']:
                        self._send_json(400, {'ok': False, 'stage': 'new', 'error': r1['stderr'] or r1['stdout']})
                        return

                    if not start_gen:
                        self._send_json(200, {
                            'ok': True,
                            'project': project,
                            'renamed_from': renamed_from,
                            'created_only': True,
                            'plan_stdout': r1['stdout'],
                        })
                        return

                    # Only auto-compose prompt via API key when the user left design_prompt blank.
                    compose_opts = None
                    user_prompt_txt = (payload.get('design_prompt') or '').strip()
                    if gen_mode != 'direct' and not user_prompt_txt and payload.get('ds_compose_prompt', True):
                        compose_opts = {
                            'input_path': payload.get('input_path') or '',
                            'user_notes': '',
                        }

                    # Pause after Qwen image generation so the user inspects & provides any revision guidance.
                    job = runner.start_async(
                        'generate',
                        project,
                        [['generate', '--run', str(WORKSPACE / project), '--stage', 'base']],
                        extra_env=extra_env,
                        auto_chain_pipeline=False,
                        compose_prompt_opts=compose_opts,
                    )
                    self._send_json(200, {
                        'ok': True,
                        'project': project,
                        'renamed_from': renamed_from,
                        'job_id': job['job_id'],
                        'plan_stdout': r1['stdout'],
                    })
                except Exception as exc:
                    self._send_json(400, {'ok': False, 'error': str(exc)})
                return

            if url == '/api/studio/generate':
                try:
                    project = (payload.get('project') or '').strip()
                    if not project or not (WORKSPACE / project / 'raw/config/plan.json').is_file():
                        self._send_json(400, {'ok': False, 'error': '请先创建一个包含参考图/设定的项目，再开始生图'})
                        return
                    run_p = WORKSPACE / project
                    plan_d = json.loads((run_p / 'raw/config/plan.json').read_text(encoding='utf-8-sig'))
                    gen_mode = plan_d.get('gen_mode') or 'default'
                    compute_backend = (payload.get('compute_backend') or '').strip()
                    if not compute_backend:
                        compute_backend = 'hf_l40s' if payload.get('use_hf_zerogpu') is True else 'local'
                    extra_env = {'LIVE2D_HF_BACKEND': compute_backend}

                    compose_opts = None
                    user_prompt_txt = (payload.get('design_prompt') or '').strip()
                    has_custom_prompt = bool(user_prompt_txt) or ('角色自定义设计要求：' in ((plan_d.get('jobs') or [{}])[0].get('prompt') or ''))
                    if gen_mode != 'direct' and not has_custom_prompt and payload.get('ds_compose_prompt', True):
                        ref_img = run_p / 'raw/config/qwen_reference.png'
                        compose_opts = {
                            'input_path': str(ref_img) if ref_img.is_file() else '',
                            'user_notes': '',
                        }
                    elif user_prompt_txt and gen_mode != 'direct':
                        # Apply any prompt text the user edited before clicking Start Generate
                        cur_prompt = (plan_d['jobs'][0].get('prompt') or '')
                        if not cur_prompt.startswith('角色自定义设计要求：'):
                            plan_d['jobs'][0]['prompt'] = f'角色自定义设计要求：{user_prompt_txt}\n' + cur_prompt
                            (run_p / 'raw/config/plan.json').write_text(json.dumps(plan_d, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                            (run_p / 'raw/config/base_open_prompt.txt').write_text(plan_d['jobs'][0]['prompt'], encoding='utf-8')

                    job = runner.start_async(
                        'generate',
                        project,
                        [['generate', '--run', str(run_p), '--stage', 'base']],
                        extra_env=extra_env,
                        auto_chain_pipeline=False,
                        compose_prompt_opts=compose_opts,
                    )
                    self._send_json(200, {'ok': True, 'project': project, 'job_id': job['job_id']})
                except Exception as exc:
                    self._send_json(400, {'ok': False, 'error': str(exc)})
                return

            if url == '/api/studio/approve':
                try:
                    project = payload['project']
                    notes = payload.get('notes') or '用户在 Web Studio 确认通过，放行进入拆层'
                    run_dir = str((WORKSPACE / project).resolve())
                    app_args = ['approve-image', '--run', run_dir, '--notes', notes]
                    if payload.get('attempt') not in (None, ''):
                        app_args += ['--attempt', str(int(payload['attempt']))]
                    r = runner.run_sync(app_args)
                    if not r['ok']:
                        self._send_json(400, {'ok': False, 'error': r['stderr'] or r['stdout']})
                        return
                    out = {'ok': True, 'project': project, 'status': get_project_status(project)}
                    if payload.get('auto_pipeline', True):
                        compute_backend = (payload.get('compute_backend') or '').strip()
                        if not compute_backend:
                            compute_backend = 'hf_l40s' if payload.get('use_hf_zerogpu') is True else 'local'
                        extra_env = {'LIVE2D_HF_BACKEND': compute_backend}
                        job = runner.start_autonomous_pipeline(project, extra_env=extra_env)
                        out['job_id'] = job['job_id']
                    self._send_json(200, out)
                except Exception as exc:
                    self._send_json(400, {'ok': False, 'error': str(exc)})
                return

            if url == '/api/studio/revise':
                try:
                    project = payload['project']
                    notes = (payload.get('notes') or '').strip()
                    if not notes:
                        self._send_json(400, {'ok': False, 'error': '请填写具体的修改意见'})
                        return
                    run_dir = str((WORKSPACE / project).resolve())
                    rev_args = ['revise-image', '--run', run_dir, '--notes', notes]
                    if payload.get('prefix'):
                        rev_args += ['--prefix', payload['prefix']]
                    if payload.get('append'):
                        rev_args += ['--append', payload['append']]
                    if payload.get('seed') not in (None, ''):
                        rev_args += ['--seed', str(int(payload['seed']))]
                    if payload.get('base_attempt') not in (None, ''):
                        rev_args += ['--base-attempt', str(int(payload['base_attempt']))]
                    if payload.get('from_scratch') is True:
                        rev_args += ['--from-scratch']
                    if payload.get('new_input'):
                        rev_args += ['--input', payload['new_input']]
                    r1 = runner.run_sync(rev_args)
                    if not r1['ok']:
                        self._send_json(400, {'ok': False, 'error': r1['stderr'] or r1['stdout']})
                        return
                    # In-place image-edit mode: synthesize a short surgical edit prompt targeting the selected attempt PNG
                    compose_opts = None
                    if not payload.get('prefix') and not payload.get('append'):
                        run_p = WORKSPACE / project
                        plan_p = run_p / 'raw/config/plan.json'
                        if plan_p.is_file():
                            plan_d = json.loads(plan_p.read_text(encoding='utf-8-sig'))
                            if plan_d.get('gen_mode') != 'direct':
                                ref_img = run_p / 'raw/config/qwen_reference.png'
                                cur_job = plan_d['jobs'][0]
                                prev_img = (run_p / cur_job['edit_source']) if cur_job.get('edit_source') else None
                                if not (prev_img and prev_img.is_file()):
                                    prev_img = None
                                    vdir = run_p / 'raw/generated/base_open'
                                    cur_att = int(cur_job.get('attempt', 2))
                                    if vdir.is_dir():
                                        for adir in sorted(vdir.glob('a*'), reverse=True):
                                            if adir.is_dir() and adir.name[1:].isdigit() and int(adir.name[1:]) < cur_att and (adir / 'qwen.png').is_file():
                                                prev_img = adir / 'qwen.png'
                                                break
                                compose_opts = {
                                    'input_path': str(ref_img) if ref_img.is_file() else '',
                                    'revision_notes': notes,
                                    'prev_image': str(prev_img) if prev_img else '',
                                    'edit_mode': bool(prev_img and not payload.get('from_scratch')),
                                }
                    compute_backend = (payload.get('compute_backend') or '').strip()
                    if not compute_backend:
                        compute_backend = 'hf_l40s' if payload.get('use_hf_zerogpu') is True else 'local'
                    extra_env = {'LIVE2D_HF_BACKEND': compute_backend}
                    job = runner.start_async(
                        'generate',
                        project,
                        [['generate', '--run', run_dir, '--stage', 'base']],
                        extra_env=extra_env,
                        auto_chain_pipeline=False,
                        compose_prompt_opts=compose_opts,
                    )
                    self._send_json(200, {'ok': True, 'project': project, 'job_id': job['job_id'], 'revise_stdout': r1['stdout']})
                except Exception as exc:
                    self._send_json(400, {'ok': False, 'error': str(exc)})
                return

            if url == '/api/studio/stop':
                try:
                    out = runner.cancel_job(
                        job_id=payload.get('job_id'),
                        project=payload.get('project'),
                    )
                    self._send_json(200, out)
                except Exception as exc:
                    self._send_json(400, {'ok': False, 'error': str(exc)})
                return

            if url == '/api/studio/resume':
                try:
                    project = (payload.get('project') or '').strip()
                    if not project:
                        self._send_json(400, {'ok': False, 'error': '请先选择要继续的项目'})
                        return
                    compute_backend = (payload.get('compute_backend') or '').strip()
                    if not compute_backend:
                        compute_backend = 'hf_l40s' if payload.get('use_hf_zerogpu') is True else 'local'
                    extra_env = {'LIVE2D_HF_BACKEND': compute_backend}
                    att_val = int(payload['attempt']) if payload.get('attempt') not in (None, '') else None
                    out = runner.start_resume_pipeline(project, extra_env=extra_env, attempt=att_val)
                    self._send_json(200 if out.get('ok') else 400, out)
                except Exception as exc:
                    self._send_json(400, {'ok': False, 'error': str(exc)})
                return

            if url == '/api/studio/split':
                try:
                    project = payload['project']
                    if payload.get('attempt') not in (None, ''):
                        run_dir = str((WORKSPACE / project).resolve())
                        r_app = runner.run_sync([
                            'approve-image', '--run', run_dir,
                            '--attempt', str(int(payload['attempt'])),
                            '--notes', f"用户在 Web Studio 选定 a{int(payload['attempt']):02d} 启动拆层与绑定",
                        ])
                        if not r_app['ok']:
                            self._send_json(400, {'ok': False, 'error': r_app['stderr'] or r_app['stdout']})
                            return
                    compute_backend = (payload.get('compute_backend') or '').strip()
                    if not compute_backend:
                        compute_backend = 'hf_l40s' if payload.get('use_hf_zerogpu') is True else 'local'
                    extra_env = {'LIVE2D_HF_BACKEND': compute_backend}
                    job = runner.start_autonomous_pipeline(
                        project,
                        extra_env=extra_env,
                        resume_from_checkpoints=bool(payload.get('resume', True)),
                    )
                    self._send_json(200, {'ok': True, 'project': project, 'job_id': job['job_id']})
                except Exception as exc:
                    self._send_json(400, {'ok': False, 'error': str(exc)})
                return

            if url == '/api/studio/select_model':
                try:
                    target = Path(payload['path']).resolve()
                    load_active_model(target)
                    broadcast({'type': 'reload_model', 'model': target.name})
                    self._send_json(200, {'ok': True, 'model': target.name, 'path': str(target)})
                except Exception as exc:
                    self._send_json(400, {'ok': False, 'error': str(exc)})
                return

            if url == '/api/studio/batch/create':
                try:
                    items = payload.get('items') or []
                    auto_approve = bool(payload.get('auto_approve', True))
                    compute_policy = str(payload.get('compute_policy') or 'zerogpu_fallback_local')
                    vram_min_gb = float(payload.get('vram_min_gb', 8.0))
                    out = batch_mgr.start_batch(
                        items,
                        auto_approve=auto_approve,
                        compute_policy=compute_policy,
                        vram_min_gb=vram_min_gb,
                    )
                    self._send_json(200 if out.get('ok') else 400, out)
                except Exception as exc:
                    self._send_json(400, {'ok': False, 'error': str(exc)})
                return

            if url == '/api/studio/batch/cancel':
                try:
                    out = batch_mgr.cancel()
                    self._send_json(200, out)
                except Exception as exc:
                    self._send_json(400, {'ok': False, 'error': str(exc)})
                return

            self.send_error(404)

    class ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
        allow_reuse_address = True

    server = ReusableThreadingHTTPServer((host, port), Handler)
    actual_port = server.server_port
    base_url = f'http://{host}:{actual_port}'
    with active_model_lock:
        active_m = state_holder['model3']
    meta = {
        'url': base_url,
        'default_tab': default_tab,
        'model': str(active_m) if active_m else None,
        'intent_endpoint': f'{base_url}/api/intent',
        'agent_endpoint': f'{base_url}/api/agent/chat',
        'readonly': readonly,
    }
    return server, base_url, meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, help='Optional *.model3.json to preload in the Preview tab')
    parser.add_argument('--tab', choices=['studio', 'batch', 'preview'], default='studio',
                        help='Initial UI view: studio (image gen & auto pipeline), batch (bulk queue), or preview (Live2D viewer)')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765, help='Port (0 for random free port)')
    parser.add_argument('--open', dest='open_browser', action='store_true', help='Open URL in default browser')
    parser.add_argument('--readonly', action='store_true', help='Do not write preset files into model directory')
    args = parser.parse_args()

    server, url, meta = start_server(args.model, host=args.host, port=args.port, readonly=args.readonly, default_tab=args.tab)
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
