"""Embedded DSH-free backend pipeline agent for Live2D Web Studio.

No standalone chat page and no bloated markdown doc prompts:
Once a user approves a generated character image (or immediately in beginner default mode),
the embedded backend pipeline automatically orchestrates:
  1. SeeThrough native layer splitting
  2. Automated layer QA & rework decisions (scalp overpaint auto-trim via fix_face_scalp.py,
     hat/headwear crop completeness audit, essential layer presence check)
  3. Downstream PSD export & native rigging handoff with live structured step progress.
"""
from pathlib import Path
import base64
import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))
WORKSPACE = ROOT / 'workspace'
CONFIG_DIR = ROOT / 'config'
ENV_FILE = ROOT / '.env'
USER_PROVIDERS_FILE = CONFIG_DIR / 'gen_providers.json'
EXAMPLE_PROVIDERS_FILE = CONFIG_DIR / 'gen_providers.example.json'
PYTHON_EXE = ROOT / '.local/see-through-env/Scripts/python.exe'
if not PYTHON_EXE.is_file():
    PYTHON_EXE = Path(sys.executable)

ENV_KEYS = (
    'LIVE2D_AGENT_API_BASE',
    'LIVE2D_AGENT_MODEL',
    'LIVE2D_AGENT_API_KEY',
    'HF_TOKEN',
    'LIVE2D_HF_BACKEND',
    'LIVE2D_KAGGLE_URL',
    'LIVE2D_KAGGLE_TOKEN',
)


def load_dotenv() -> dict[str, str]:
    """Load key=value pairs from project root .env into os.environ (without overwriting explicit shell env)."""
    loaded = {}
    if not ENV_FILE.is_file():
        return loaded
    for raw in ENV_FILE.read_text(encoding='utf-8-sig').splitlines():
        line = raw.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            loaded[k] = v
            if v and not os.environ.get(k):
                os.environ[k] = v
    return loaded


def _mask_secret(val: str) -> str:
    if not val:
        return ''
    if len(val) <= 8:
        return '*' * len(val)
    return f'{val[:4]}...{val[-4:]}'


def get_env_status() -> dict:
    file_vals = load_dotenv()
    api_base = os.environ.get('LIVE2D_AGENT_API_BASE') or file_vals.get('LIVE2D_AGENT_API_BASE') or 'https://api.deepseek.com/v1'
    model = os.environ.get('LIVE2D_AGENT_MODEL') or file_vals.get('LIVE2D_AGENT_MODEL') or 'deepseek-flash'
    api_key = os.environ.get('LIVE2D_AGENT_API_KEY') or os.environ.get('DEEPSEEK_API_KEY') or os.environ.get('OPENAI_API_KEY') or file_vals.get('LIVE2D_AGENT_API_KEY') or ''
    hf_token = os.environ.get('HF_TOKEN') or file_vals.get('HF_TOKEN') or ''
    hf_cached = False
    if not hf_token:
        try:
            from huggingface_hub import get_token
            hf_cached = bool(get_token())
        except Exception:
            hf_cached = False
    hf_backend = os.environ.get('LIVE2D_HF_BACKEND') or file_vals.get('LIVE2D_HF_BACKEND') or 'local'
    kaggle_url = os.environ.get('LIVE2D_KAGGLE_URL') or file_vals.get('LIVE2D_KAGGLE_URL') or ''
    kaggle_token = os.environ.get('LIVE2D_KAGGLE_TOKEN') or file_vals.get('LIVE2D_KAGGLE_TOKEN') or ''
    return {
        'env_file_exists': ENV_FILE.is_file(),
        'agent_api_base': api_base,
        'agent_model': model,
        'agent_key_set': bool(api_key),
        'agent_key_masked': _mask_secret(api_key),
        'hf_token_set': bool(hf_token or hf_cached),
        'hf_token_masked': _mask_secret(hf_token) if hf_token else ('(已登录本机 HF 缓存)' if hf_cached else ''),
        'hf_backend': hf_backend,
        'kaggle_url': kaggle_url,
        'kaggle_token_set': bool(kaggle_token),
        'kaggle_token_masked': _mask_secret(kaggle_token),
    }


def save_env_values(updates: dict) -> dict:
    """Update allowed keys in gitignored project root .env and active process os.environ."""
    existing_lines = ENV_FILE.read_text(encoding='utf-8-sig').splitlines() if ENV_FILE.is_file() else []
    clean_updates = {}
    for k in ENV_KEYS:
        if k in updates and updates[k] is not None:
            val = str(updates[k]).strip()
            # Ignore empty secret fields so user doesn't accidentally wipe existing key when editing base URL
            if k in ('LIVE2D_AGENT_API_KEY', 'HF_TOKEN', 'LIVE2D_KAGGLE_TOKEN') and val == '':
                continue
            clean_updates[k] = val
            if val:
                os.environ[k] = val
            else:
                os.environ.pop(k, None)

    seen = set()
    new_lines = []
    for raw in existing_lines:
        stripped = raw.strip()
        if stripped and not stripped.startswith('#') and '=' in stripped:
            key = stripped.split('=', 1)[0].strip()
            if key in clean_updates:
                new_lines.append(f'{key}={clean_updates[key]}')
                seen.add(key)
                continue
        new_lines.append(raw)
    for k, v in clean_updates.items():
        if k not in seen:
            new_lines.append(f'{k}={v}')
    ENV_FILE.write_text('\n'.join(new_lines).rstrip('\n') + '\n', encoding='utf-8')
    return get_env_status()


load_dotenv()


def load_providers_config() -> dict:
    src = USER_PROVIDERS_FILE if USER_PROVIDERS_FILE.is_file() else EXAMPLE_PROVIDERS_FILE
    if not src.is_file():
        return {'default_provider': 'qwen-default', 'providers': {'qwen-default': {'type': 'qwen-default'}}}
    return json.loads(src.read_text(encoding='utf-8-sig'))


def save_providers_config(data: dict) -> Path:
    if not isinstance(data, dict) or not isinstance(data.get('providers'), dict):
        raise ValueError('Config must be a JSON object containing a "providers" dict')
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    USER_PROVIDERS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return USER_PROVIDERS_FILE


def active_providers_file() -> Path:
    return USER_PROVIDERS_FILE if USER_PROVIDERS_FILE.is_file() else EXAMPLE_PROVIDERS_FILE


def _safe_project_dir(project: str) -> Path:
    p = (WORKSPACE / project).resolve()
    if not p.is_relative_to(WORKSPACE.resolve()) or p == WORKSPACE.resolve():
        raise ValueError(f'Unsafe project name: {project}')
    return p


def detect_project_checkpoints(project: str | Path) -> dict:
    """Inspect real disk artifacts to find the exact last completed checkpoint and next stage to resume."""
    run = project if isinstance(project, Path) else _safe_project_dir(str(project))
    plan_path = run / 'raw/config/plan.json'
    if not plan_path.is_file():
        return {'exists': False, 'next_stage': 'new', 'next_stage_label': '尚未创建项目', 'can_resume': False}

    plan = json.loads(plan_path.read_text(encoding='utf-8-sig'))
    review_path = run / 'processed/config/review.json'
    reviews = json.loads(review_path.read_text(encoding='utf-8-sig')) if review_path.is_file() else {}
    base_job = next((j for j in plan.get('jobs', []) if j.get('kind') == 'base'), None) or {}
    vid = base_job.get('id', 'base_open')
    cur_attempt = int(base_job.get('attempt', 1))

    # Find latest generated image (prefer cur_attempt if present, else highest completed aNN)
    gen_root = run / 'raw/generated' / vid
    gen_att = cur_attempt
    gen_img = gen_root / f'a{cur_attempt:02d}/qwen.png'
    if not gen_img.is_file() and gen_root.is_dir():
        for adir in sorted(gen_root.glob('a*'), reverse=True):
            if adir.is_dir() and adir.name[1:].isdigit() and (adir / 'qwen.png').is_file():
                gen_att = int(adir.name[1:])
                gen_img = adir / 'qwen.png'
                break
    has_gen = gen_img.is_file()

    # Check approval
    rev = reviews.get(vid, {})
    gen_meta = gen_img.with_name('qwen.json')
    gen_sha = None
    if gen_meta.is_file():
        try:
            gen_sha = json.loads(gen_meta.read_text(encoding='utf-8-sig')).get('output_sha256')
        except Exception:
            pass
    user_approved = bool(
        (rev.get('user_approved') and (not gen_sha or rev.get('user_approved_sha256') == gen_sha))
        or rev.get('status') == 'accept'
    )

    # Check split (check gen_att first, fallback to cur_attempt)
    split_att = gen_att
    split_root = run / 'raw/splited' / vid / f'a{split_att:02d}'
    if not (split_root / 'qwen/face.png').is_file() and split_att != cur_attempt:
        alt_sr = run / 'raw/splited' / vid / f'a{cur_attempt:02d}'
        if (alt_sr / 'qwen/face.png').is_file():
            split_att = cur_attempt
            split_root = alt_sr
    has_split = bool((split_root / 'qwen/face.png').is_file() and (split_root / 'qwen/eyewhite.png').is_file())

    # Check Ultra-4K upgrade
    hires_dir = split_root / 'qwen_hires_3840'
    has_ultra4k = bool((hires_dir / 'face.png').is_file() and (hires_dir / 'front hair.png').is_file())

    # Check PSD + auto_materials
    materials_path = run / 'rigging/config' / f'auto_materials_a{split_att:02d}.json'
    if not materials_path.is_file():
        cands = sorted((run / 'rigging/config').glob('auto_materials_a*.json'), key=lambda p: p.stat().st_mtime, reverse=True) if (run / 'rigging/config').is_dir() else []
        if cands:
            materials_path = cands[0]
    psd_path = None
    has_psd = False
    if materials_path.is_file():
        try:
            md = json.loads(materials_path.read_text(encoding='utf-8-sig'))
            pp = Path(md.get('psd') or '')
            if pp.is_file():
                psd_path = pp
                has_psd = True
        except Exception:
            pass

    # Check final rigged runtime model3.json (prefer rigging/final_ds_*/runtime/*.model3.json)
    model3_path = None
    final_cmo3 = None
    rig_root = run / 'rigging'
    if rig_root.is_dir():
        final_dirs = sorted(
            [p for p in rig_root.glob('final_ds_*') if p.is_dir()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for fd in final_dirs:
            rt_models = sorted((fd / 'runtime').glob('*.model3.json')) if (fd / 'runtime').is_dir() else []
            if rt_models:
                m3 = rt_models[0]
                if any((fd / 'runtime').glob('*.moc3')):
                    model3_path = m3
                    cmo_cands = sorted(fd.glob('*.cmo3'))
                    final_cmo3 = cmo_cands[0] if cmo_cands else None
                    break
    has_rig = model3_path is not None

    # Check SDK verify sheet for the latest final_ds_* run
    verify_sheet = None
    if model3_path is not None:
        fd = model3_path.parent.parent
        for vd in sorted(fd.glob('sdk_verify_ds*'), key=lambda p: p.stat().st_mtime, reverse=True):
            sp = vd / 'sdk_verify_sheet.png'
            if sp.is_file():
                verify_sheet = sp
                break
    has_verify = verify_sheet is not None

    waiting_approval = bool(plan.get('require_user_approval') and has_gen and not user_approved and not has_split)

    if not has_gen:
        next_stage, next_label = 'generate', '第 2 步：生成正面立绘'
    elif waiting_approval:
        next_stage, next_label = 'user_review', '第 3 步：确认立绘并进入拆层'
    elif not has_split:
        next_stage, next_label = 'split', '第 4 步：SeeThrough 原生拆层'
    elif not has_ultra4k:
        next_stage, next_label = 'qa', '第 5 步：拆层质检与 Ultra-4K 升清'
    elif not has_psd:
        next_stage, next_label = 'psd', '第 6 步：封装 Ultra-4K PSD 与材料表'
    elif not has_rig:
        next_stage, next_label = 'rig', '第 7 步：Cubism 原生自动绑定与导出'
    elif not has_verify:
        next_stage, next_label = 'verify', '第 8 步：官方 SDK 实拍验收与载入预览'
    else:
        next_stage, next_label = 'completed', '全部步骤已完成'

    completed_stages = []
    if has_gen:
        completed_stages.append('generate')
    if user_approved or has_split:
        completed_stages.append('user_review')
    if has_split:
        completed_stages.append('split')
    if has_ultra4k:
        completed_stages.append('qa')
    if has_psd:
        completed_stages.append('psd')
    if has_rig:
        completed_stages.append('rig')
    if has_verify:
        completed_stages.append('verify')

    return {
        'exists': True,
        'attempt': split_att,
        'has_gen': has_gen,
        'gen_image': str(gen_img) if has_gen else None,
        'user_approved': user_approved,
        'waiting_user_approval': waiting_approval,
        'has_split': has_split,
        'split_dir': str(split_root) if has_split else None,
        'has_ultra4k': has_ultra4k,
        'hires_dir': str(hires_dir) if has_ultra4k else None,
        'has_psd': has_psd,
        'psd_path': str(psd_path) if psd_path else None,
        'materials_path': str(materials_path) if has_psd else None,
        'has_rig': has_rig,
        'final_cmo3': str(final_cmo3) if final_cmo3 else None,
        'model3_path': str(model3_path) if model3_path else None,
        'has_verify': has_verify,
        'verify_sheet': str(verify_sheet) if verify_sheet else None,
        'completed_stages': completed_stages,
        'next_stage': next_stage,
        'next_stage_label': next_label,
        'can_resume': next_stage != 'completed',
    }


def get_project_status(project: str) -> dict:
    run = _safe_project_dir(project)
    plan_path = run / 'raw/config/plan.json'
    if not plan_path.is_file():
        return {'project': project, 'exists': False}
    plan = json.loads(plan_path.read_text(encoding='utf-8-sig'))
    review_path = run / 'processed/config/review.json'
    reviews = json.loads(review_path.read_text(encoding='utf-8-sig')) if review_path.is_file() else {}
    base_job = next((j for j in plan.get('jobs', []) if j.get('kind') == 'base'), None) or {}
    vid = base_job.get('id', 'base_open')
    cur_attempt = int(base_job.get('attempt', 1))

    attempts = []
    gen_root = run / 'raw/generated' / vid
    if gen_root.is_dir():
        for adir in sorted(gen_root.glob('a*')):
            png = adir / 'qwen.png'
            meta_f = adir / 'qwen.json'
            if png.is_file():
                rec = json.loads(meta_f.read_text(encoding='utf-8-sig')) if meta_f.is_file() else {}
                attempts.append({
                    'attempt': int(adir.name[1:]) if adir.name[1:].isdigit() else 0,
                    'dir': adir.name,
                    'image_rel': png.relative_to(WORKSPACE).as_posix(),
                    'sha256': rec.get('output_sha256'),
                    'backend': rec.get('backend'),
                    'canvas': rec.get('canvas'),
                    'finished_utc': rec.get('finished_utc'),
                })

    ref_png = run / 'raw/config/qwen_reference.png'
    rev = reviews.get(vid, {})
    split_receipt = run / 'raw/splited' / vid / f'a{cur_attempt:02d}' / 'execution-receipt.json'
    audit_file = run / 'processed/config/auto_pipeline_audit.json'
    audit = json.loads(audit_file.read_text(encoding='utf-8-sig')) if audit_file.is_file() else None
    job_state_file = run / 'processed/config/job_state.json'
    job_state = None
    if job_state_file.is_file():
        try:
            job_state = json.loads(job_state_file.read_text(encoding='utf-8-sig'))
        except Exception:
            job_state = None
    tok_usage = read_project_token_usage(run)
    latest_sha = attempts[-1]['sha256'] if attempts else None
    user_approved = bool(rev.get('user_approved') and latest_sha and rev.get('user_approved_sha256') == latest_sha)
    waiting_approval = bool(plan.get('require_user_approval') and attempts and not user_approved)

    ckpt = detect_project_checkpoints(run)
    return {
        'project': project,
        'exists': True,
        'gen_mode': plan.get('gen_mode', 'default'),
        'provider': (plan.get('provider') or {}).get('name') or (plan.get('provider') or {}).get('type', 'qwen-default'),
        'require_user_approval': bool(plan.get('require_user_approval', False)),
        'waiting_user_approval': waiting_approval,
        'user_approved': user_approved,
        'current_attempt': cur_attempt,
        'prompt': base_job.get('prompt', ''),
        'canvas': plan.get('generation_canvas'),
        'reference_rel': ref_png.relative_to(WORKSPACE).as_posix() if ref_png.is_file() else None,
        'attempts': attempts,
        'latest_image_rel': attempts[-1]['image_rel'] if attempts else None,
        'review': rev,
        'split_completed': split_receipt.is_file() or bool(ckpt.get('has_split')),
        'pipeline_audit': audit,
        'job_state': job_state,
        'token_usage': tok_usage,
        'checkpoints': ckpt,
    }


def list_projects() -> list[dict]:
    if not WORKSPACE.is_dir():
        return []
    items = []
    for child in sorted(WORKSPACE.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if child.is_dir() and (child / 'raw/config/plan.json').is_file():
            try:
                st = get_project_status(child.name)
                items.append({
                    'project': st['project'],
                    'gen_mode': st['gen_mode'],
                    'provider': st['provider'],
                    'current_attempt': st['current_attempt'],
                    'waiting_user_approval': st['waiting_user_approval'],
                    'user_approved': st['user_approved'],
                    'split_completed': st['split_completed'],
                    'latest_image_rel': st['latest_image_rel'],
                    'total_tokens': int((st.get('token_usage') or {}).get('total_tokens') or 0),
                })
            except Exception:
                continue
    return items[:40]


def discover_models(extra_model: Path | None = None) -> list[dict]:
    """Return ONLY the latest verified final runtime model per project (no intermediate/failed clutter)."""
    candidates: list[tuple[float, str, Path, bool]] = []

    def _is_valid_runtime(m3: Path) -> bool:
        try:
            if not m3.is_file():
                return False
            data = json.loads(m3.read_text(encoding='utf-8'))
            refs = data.get('FileReferences') or {}
            moc = refs.get('Moc')
            texs = refs.get('Textures') or []
            if not moc or not (m3.parent / moc).is_file():
                return False
            if not texs or not (m3.parent / texs[0]).is_file():
                return False
            return True
        except Exception:
            return False

    # 1. Workspace projects: strictly inspect rigging/final_*/runtime/*.model3.json (skip intermediate sdk_face/hair_turn/eyelids/mouth_v2)
    if WORKSPACE.is_dir():
        for proj_dir in WORKSPACE.iterdir():
            if not proj_dir.is_dir():
                continue
            rig_dir = proj_dir / 'rigging'
            if not rig_dir.is_dir():
                continue
            best_m3: Path | None = None
            best_verified = False
            best_mtime = -1.0
            for fd in rig_dir.iterdir():
                if not fd.is_dir() or not fd.name.startswith('final_'):
                    continue
                rt_dir = fd / 'runtime'
                if not rt_dir.is_dir():
                    continue
                for m3 in rt_dir.glob('*.model3.json'):
                    if not _is_valid_runtime(m3):
                        continue
                    verified = any(
                        (vd / fname).is_file()
                        for vd in fd.glob("sdk*verify*")
                        if vd.is_dir()
                        for fname in ("sdk_verify_sheet.png", "summary.json", "probe_receipt.json")
                    )
                    mt = m3.stat().st_mtime
                    # Prefer verified final submissions; among verified (or unverified fallback), pick strictly newest
                    if (verified and not best_verified) or (verified == best_verified and mt > best_mtime):
                        best_m3 = m3.resolve()
                        best_verified = verified
                        best_mtime = mt
            if best_m3 is not None:
                candidates.append((best_mtime, proj_dir.name, best_m3, best_verified))

    # 2. Optional extra_model explicitly loaded by user/agent
    seen_paths: set[str] = set()
    found: list[dict] = []
    if extra_model and Path(extra_model).is_file():
        ep = Path(extra_model).resolve()
        try:
            rel = ep.relative_to(ROOT).as_posix()
        except ValueError:
            rel = str(ep)
        proj_name = ep.stem.replace('.model3', '')
        found.append({'id': str(ep), 'label': proj_name, 'rel': rel, 'path': str(ep), 'verified': True})
        seen_paths.add(str(ep))

    # Deduplicate by project name (newest final submission first); strictly show verified successes when available
    any_verified = any(v for _, _, _, v in candidates)
    seen_projects: set[str] = {f['label'] for f in found}
    for _mt, proj_name, m3, verified in sorted(candidates, key=lambda x: x[0], reverse=True):
        if any_verified and not verified:
            continue
        sp = str(m3)
        if sp in seen_paths or proj_name in seen_projects:
            continue
        seen_paths.add(sp)
        seen_projects.add(proj_name)
        try:
            rel = m3.relative_to(ROOT).as_posix()
        except ValueError:
            rel = sp
        found.append({'id': sp, 'label': proj_name, 'rel': rel, 'path': sp, 'verified': verified})
    return found[:30]


def _inspect_and_autofix_split(run: Path, attempt: int, log_fn) -> dict:
    """Embedded autonomous layer QA & rework decision step (DSH-free):
      - Verifies essential semantic layers (face, front hair, back hair, eyewhite, irides, eyelash, mouth)
      - Automatically detects and trims face.png scalp overpaint via tools/fix_face_scalp.py
      - Checks headwear/hat crop completeness and flags whether custom head-box refine is recommended
    """
    from PIL import Image
    import numpy as np

    split_dir = run / 'raw/splited/base_open' / f'a{attempt:02d}/qwen'
    if not split_dir.is_dir():
        return {'status': 'missing_split_dir', 'dir': str(split_dir)}

    essential = ['face', 'front hair', 'back hair', 'eyewhite', 'irides', 'eyelash', 'mouth', 'topwear']
    layer_stats = {}
    missing_essential = []
    for tag in essential + ['headwear', 'eyebrow', 'nose', 'neck', 'bottomwear', 'legwear']:
        p = split_dir / f'{tag}.png'
        if not p.is_file():
            layer_stats[tag] = {'present': False, 'px': 0}
            if tag in essential:
                missing_essential.append(tag)
            continue
        arr = np.array(Image.open(p).convert('RGBA'))
        nz = int((arr[..., 3] > 16).sum())
        layer_stats[tag] = {'present': nz > 0, 'px': nz}
        if nz == 0 and tag in essential:
            missing_essential.append(tag)

    log_fn(f'[AutoAgent QA] 拆层检查：必选层缺失={missing_essential or "无"}，headwear_px={layer_stats.get("headwear", {}).get("px", 0)}')

    # Auto-fix face.png exposed scalp overpaint if present
    scalp_result = None
    face_p = split_dir / 'face.png'
    fh_p = split_dir / 'front hair.png'
    bh_p = split_dir / 'back hair.png'
    if face_p.is_file() and fh_p.is_file() and bh_p.is_file():
        fixed_face = split_dir.parent / 'face_trimmed_auto.png'
        preview_face = split_dir.parent / 'face_scalp_preview.png'
        cmd = [
            str(PYTHON_EXE), '-B', str(ROOT / 'tools/fix_face_scalp.py'),
            '--face', str(face_p), '--front-hair', str(fh_p), '--back-hair', str(bh_p),
            '--output', str(fixed_face), '--preview', str(preview_face),
        ]
        if (split_dir / 'eyebrow.png').is_file():
            cmd += ['--eyebrow', str(split_dir / 'eyebrow.png')]
        if (split_dir / 'eyewhite.png').is_file():
            cmd += ['--eyewhite', str(split_dir / 'eyewhite.png')]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                scalp_result = json.loads(proc.stdout.strip().splitlines()[-1])
                log_fn(
                    f"[AutoAgent QA] 头皮越界检测: before={scalp_result.get('exposed_scalp_before_px')}px -> "
                    f"after={scalp_result.get('exposed_scalp_after_px')}px"
                )
            except Exception:
                scalp_result = {'raw': proc.stdout.strip()[-300:]}

    audit = {
        'status': 'needs_rework' if missing_essential else 'qa_passed',
        'attempt': attempt,
        'missing_essential': missing_essential,
        'layers': layer_stats,
        'scalp_check': scalp_result,
        'checked_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    audit_path = run / 'processed/config/auto_pipeline_audit.json'
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return audit


def describe_compute_backend(hf_backend: str | None) -> dict:
    """Return accurate, user-facing labels & billing flags for the chosen compute backend."""
    raw = (hf_backend or 'local').strip().lower()
    if raw in ('local', 'comfy', 'comfyui', 'off', 'none', '0', 'false', ''):
        return {
            'mode': 'local',
            'short_label': 'local',
            'display_label': '本机显卡 (Local GPU · 免费)',
            'pause_note': '',
            'is_local': True,
            'is_kaggle': False,
            'is_hf': False,
            'is_zerogpu': False,
            'is_paid_dedicated': False,
        }
    if raw in ('kaggle', 'kaggle_t4x2', 'kaggle-t4x2'):
        return {
            'mode': 'kaggle',
            'short_label': 'Kaggle-T4x2',
            'display_label': 'Kaggle Dual-T4 GPU (免费云端)',
            'pause_note': '',
            'is_local': False,
            'is_kaggle': True,
            'is_hf': False,
            'is_zerogpu': False,
            'is_paid_dedicated': False,
        }
    if raw in ('hf_zerogpu', 'zerogpu', 'zero-a10g'):
        return {
            'mode': 'hf_zerogpu',
            'short_label': 'HF-ZeroGPU',
            'display_label': 'HF ZeroGPU (免费每日共享额度，无独享卡计费)',
            'pause_note': '（使用 ZeroGPU 免费额度，不产生独享卡计费）',
            'is_local': False,
            'is_kaggle': False,
            'is_hf': True,
            'is_zerogpu': True,
            'is_paid_dedicated': False,
        }
    if raw in ('hf_a10g', 'a10g', 'a10g-large'):
        return {
            'mode': 'hf_a10g',
            'short_label': 'HF-A10G',
            'display_label': 'HF 专享 A10G Large (24GB · 付费按分钟)',
            'pause_note': '（完成后自动暂停 HF A10G 停止计费）',
            'is_local': False,
            'is_kaggle': False,
            'is_hf': True,
            'is_zerogpu': False,
            'is_paid_dedicated': True,
        }
    if raw in ('hf_a100', 'a100', 'a100-large'):
        return {
            'mode': 'hf_a100',
            'short_label': 'HF-A100',
            'display_label': 'HF 专享 A100 Large (80GB · 付费按分钟)',
            'pause_note': '（完成后自动暂停 HF A100 停止计费）',
            'is_local': False,
            'is_kaggle': False,
            'is_hf': True,
            'is_zerogpu': False,
            'is_paid_dedicated': True,
        }
    return {
        'mode': 'hf_l40s',
        'short_label': 'HF-L40S',
        'display_label': 'HF 专享 L40S (48GB · 付费按分钟)',
        'pause_note': '（完成后自动暂停 HF L40S 停止计费）',
        'is_local': False,
        'is_kaggle': False,
        'is_hf': True,
        'is_zerogpu': False,
        'is_paid_dedicated': True,
    }


def query_local_gpu_vram_gb() -> dict:
    """Query local NVIDIA GPU free/total VRAM via nvidia-smi without initializing CUDA/torch."""
    try:
        proc = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.free,memory.total,name', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=6,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {'ok': False, 'free_gb': 0.0, 'total_gb': 0.0, 'name': '', 'error': proc.stderr.strip() or 'nvidia-smi unavailable'}
        line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(',')]
        free_mb = float(parts[0])
        total_mb = float(parts[1])
        gpu_name = parts[2] if len(parts) > 2 else 'NVIDIA GPU'
        return {
            'ok': True,
            'free_gb': round(free_mb / 1024.0, 2),
            'total_gb': round(total_mb / 1024.0, 2),
            'name': gpu_name,
        }
    except Exception as exc:
        return {'ok': False, 'free_gb': 0.0, 'total_gb': 0.0, 'name': '', 'error': str(exc)}


def build_agent_system_prompt(hf_backend: str | None = 'local') -> str:
    binfo = describe_compute_backend(hf_backend)
    backend_desc = binfo['display_label']
    pause_tail = f"，并在 /refine_head 完成后立即暂停 {binfo['short_label']} 停止计费" if binfo['is_paid_dedicated'] else (
        "，使用 HF ZeroGPU 免费共享额度且无独享卡计费" if binfo['is_zerogpu'] else f"，当前使用 {backend_desc}"
    )
    return (
        "你是内置在 Live2D Web Studio 的自动制作 Agent，负责将已确认的角色立绘全自动完成为最高画质（Ultra-4K 3840×3840）可播放的 Live2D 模型。\n"
        f"本次任务所选推理算力后端为：**{backend_desc}**。请务必在日志与汇报中如实表述当前所选后端，严禁把 ZeroGPU 或本机显卡误写成付费 L40S。\n"
        "请严格按以下闭环依次调用工具，禁止凭空编造结果：\n"
        f"1. 调用 run_seethrough_split 完成原生分层（当前后端：{backend_desc}；如已拆层则直接检查）。\n"
        "2. 调用 inspect_split_layers 读取所有部件像素统计、头皮越界、头饰/帽/耳罩裁切以及 reconstruction_mismatch（原图 vs SeeThrough 重建差异），并目视检查返回的 8 格拆层对照图（重点对比第 1 格原图、第 2 格 reconstruction、第 3 格红色漏件热力图与第 8 格 bottomwear，核对是否存在 SeeThrough 漏拆不对称外裙/外套/披肩/大围裙的问题）。\n"
        "3. 依据实测数据自主决策升级与修复：\n"
        "   - 若 reconstruction_mismatch.missing_garment_warning 为 true，或在 8 格图第 2–3 格中肉眼可见大块外裙/外套/围裙被 SeeThrough 漏拆丢失，必须在汇报与总结中明确指出具体漏拆部位（例如外层深色裙摆被模型吞掉），提醒用户可微调立绘对比度或改用单层裙型立绘重拆；\n"
        f"   - 【默认必跑最高画质升级】调用 upgrade_split_to_ultra4k 执行方案 1（保留原生 1280×1280 Group 1 raw_head + 纯 CPU RealESRGAN Voronoi RGB / 平滑 Lanczos Alpha 升级至 3840×3840{pause_tail}）：\n"
        "     * 若角色有明显帽子/猫耳帽/耳罩/大头饰且默认 headwear 缺失或被裁切，同时传入 suggested_head_crop_xyxy 与简洁英文 headwear_prompt（以 headwear, 开头）；\n"
        "     * 若默认 headwear 已完整或角色无帽，传入 headwear_prompt=\"\"（空字符串，严禁瞎编头饰词防幻觉）以无损获取 1280×1280 raw_head。\n"
        "   - 若 scalp_check.recommend_trim 为 true（露头皮 >= 80px），在 build_psd_and_materials 中将 use_trimmed_face 设为 true（自动在 3840×3840 同步修剪越界头皮）。\n"
        "   - 若核心必选层（face/eyewhite/irides/eyelash/mouth/front hair/back hair）严重缺失，停止并说明返工原因。\n"
        "4. 调用 build_psd_and_materials 封装验证 Ultra-4K PSD（含原生 Marigold 围巾前后拆分与肤色匹配单点鼻）并生成 auto_materials.json。\n"
        "5. 调用 run_cubism_native_rigging 执行 Cubism 5.3.04 原生全身/面部转向 + 2-Bone 腿部 IK 与锁地鞋底 + 前后发紧密包围盒 + 无残线眨眼 + v9 圆润嘴部 + 3 节点稳态欠阻尼多摆头发/衣摆原生物理(.physics3.json) + 无损 4096×4096 多页图集导出。\n"
        "6. 调用 verify_runtime_sdk 在官方 Cubism WebGL2 SDK 中实播校验（nonfinite==0, flipped==0, load_errors==[]），并仔细目视检查返回的 9 格实拍图：先核对左侧 full_body_neutral 全身图是否双臂、双手（严格清点左右各 5 根自然手指！）、上衣、围巾与脖子（围巾后缘在颈后、脖子在中间、围巾前折在颈前）、裙子、袜子、脚与鞋子（鞋面必须完整覆盖脚背/袜口，双鞋齐平对称，绝不能把脚/袜画在鞋面上方！）全部完整无缺失，且背景四周无任何漂浮色块/杂块/幻觉块；再核对右侧 8 组头部近景（左右/上下转头、无残线闭眼、v9 笑口、Z 轴倾斜、围巾颈部过渡、额顶无露头皮、头饰跟随）。\n"
        "7. 仅当数值与视觉实拍均通过后，调用 finish_and_load_preview 将最终 .model3.json 自动载入网页预览并汇报精简验收结论。"
    )


AGENT_SYSTEM_PROMPT = build_agent_system_prompt('local')

AGENT_TOOLS = [
    {
        'type': 'function',
        'function': {
            'name': 'run_seethrough_split',
            'description': '对当前项目已通过的立绘执行 SeeThrough 原生拆层（自动使用当前所选推理 GPU 后端）。',
            'parameters': {'type': 'object', 'properties': {}, 'required': []},
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'inspect_split_layers',
            'description': '检查当前拆层产物的所有语义部件像素数、包围盒、头皮越界数值与建议头框坐标。',
            'parameters': {'type': 'object', 'properties': {}, 'required': []},
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'run_fix_face_scalp',
            'description': '运行 fix_face_scalp.py 修剪 face.png 额顶/太阳穴越界头皮，保留真实额头与眼下脸颊。',
            'parameters': {'type': 'object', 'properties': {}, 'required': []},
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'run_refine_head_hat',
            'description': '当默认拆层的帽子/耳罩/大头饰缺失或被裁切时，使用自定义大头框重新补拆原生 Group 1 头饰层。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'crop_xyxy': {
                        'type': 'array',
                        'items': {'type': 'integer'},
                        'description': '原图 qwen.png 上的头框 [x0, y0, x1, y1]，可参考 inspect_split_layers 返回的 suggested_head_crop_xyxy',
                    },
                    'headwear_prompt': {
                        'type': 'string',
                        'description': '英文帽型或头饰描述，以 headwear, 开头，如 headwear, fluffy white earmuffs with ribbon',
                    },
                    'split_lining': {
                        'type': 'boolean',
                        'description': '宽檐帽/深帽需要按深度拆分前帽面与后帽衬时设为 true；耳罩/发饰设为 false',
                    },
                },
                'required': ['crop_xyxy', 'headwear_prompt'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'upgrade_split_to_ultra4k',
            'description': '【默认最高画质步骤】方案1 Ultra-4K (3840×3840) 升级：先在当前所选 GPU 后端获取未缩水原生 1280×1280 raw_head（兼顾大头饰/帽子补拆；若使用付费独享 HF 卡则完成后立即暂停），再纯 CPU 执行 RealESRGAN Voronoi RGB + 平滑 Lanczos Alpha 升至 3840×3840。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'crop_xyxy': {
                        'type': 'array',
                        'items': {'type': 'integer'},
                        'description': '原图 qwen.png 上的头框 [x0, y0, x1, y1]，默认可用 inspect_split_layers 的 suggested_head_crop_xyxy',
                    },
                    'headwear_prompt': {
                        'type': 'string',
                        'description': '仅当帽子/大头饰被裁切或缺失时填写以 headwear, 开头的英文描述；若无帽或默认 headwear 已完整请传空字符串 ""',
                    },
                    'split_lining': {
                        'type': 'boolean',
                        'description': '宽檐帽/深帽需要按深度拆分为前帽面与后帽衬时设为 true，否则 false',
                    },
                },
                'required': [],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'build_psd_and_materials',
            'description': '按正确前后层序封装验证 PSD 并生成 Cubism 原生绑定所需的 auto_materials.json。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'hair_layout': {'type': 'string', 'enum': ['rear_curtain', 'front_draped_twin_tails', 'mixed', 'other']},
                    'neckwear_kind': {'type': 'string', 'enum': ['none', 'choker', 'other']},
                    'use_trimmed_face': {'type': 'boolean', 'description': '若运行过 run_fix_face_scalp 则设为 true'},
                    'use_refined_headwear': {'type': 'boolean', 'description': '若运行过 run_refine_head_hat 则设为 true'},
                    'split_hat_lining': {'type': 'boolean', 'description': '若拆出了 hat_lining.png 则设为 true'},
                    'observation': {'type': 'string', 'description': '简短记录本次拆层观察'},
                },
                'required': ['hair_layout', 'neckwear_kind'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'run_cubism_native_rigging',
            'description': '执行完整的 Cubism 5.3.04 原生绑定（静态导入、全身变形器、AutoFace 单轴+四角、前发贴廓+后发负视差、无残线眨眼、v9 圆润嘴部、头饰/视线/眉/呼吸与正式导出运行包）。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'materials_path': {'type': 'string', 'description': 'build_psd_and_materials 返回的 materials 路径'},
                    'mouth_kind': {'type': 'string', 'enum': ['normal', 'canine', 'shark', 'vampire']},
                    'motion_level': {'type': 'integer', 'description': 'Cubism 原生面部转向幅度等级 1..10，默认 10'},
                },
                'required': ['materials_path'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'verify_runtime_sdk',
            'description': '在官方 Cubism WebGL2 SDK 中实播校验最终导出的 .model3.json，检查 nonfinite、flipped 与 8 姿态实拍。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'model3_path': {'type': 'string', 'description': 'run_cubism_native_rigging 返回的 model3 路径'},
                },
                'required': ['model3_path'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'finish_and_load_preview',
            'description': '完成全流程并将最终通过校验的 .model3.json 自动载入 Web Studio 实时预览标签页。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'model3_path': {'type': 'string', 'description': '最终 .model3.json 绝对路径'},
                    'summary': {'type': 'string', 'description': '面向用户的简洁完成总结'},
                },
                'required': ['model3_path', 'summary'],
            },
        },
    },
]


def _encode_image_data_url(img_path: Path, max_side: int = 896) -> str:
    from PIL import Image
    im = Image.open(img_path).convert('RGBA')
    bg = Image.new('RGBA', im.size, (230, 234, 240, 255))
    bg.alpha_composite(im)
    rgb = bg.convert('RGB')
    rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format='JPEG', quality=86)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def _get_agent_credentials() -> tuple[str, str, str]:
    file_vals = load_dotenv()
    api_base = os.environ.get('LIVE2D_AGENT_API_BASE') or file_vals.get('LIVE2D_AGENT_API_BASE') or 'https://api.deepseek.com/v1'
    model = os.environ.get('LIVE2D_AGENT_MODEL') or file_vals.get('LIVE2D_AGENT_MODEL') or 'deepseek-flash'
    api_key = (
        os.environ.get('LIVE2D_AGENT_API_KEY')
        or os.environ.get('DEEPSEEK_API_KEY')
        or os.environ.get('OPENAI_API_KEY')
        or file_vals.get('LIVE2D_AGENT_API_KEY')
        or ''
    ).strip()
    return api_base, api_key, model


def compose_qwen_prompt_with_ds(
    ref_image: Path | None,
    canvas: tuple[int, int] = (1376, 2368),
    user_notes: str = '',
    revision_notes: str = '',
    prev_image: Path | None = None,
    project: str | Path | None = None,
    edit_mode: bool = False,
) -> dict:
    """Have multimodal DeepSeek (deepseek-flash) look at the reference image and write a clean,
    character-accurate orthographic Live2D Qwen prompt with ZERO irrelevant accessory priming.
    When edit_mode=True and prev_image is provided, writes a concise surgical in-place image-edit prompt
    targeting prev_image directly so Qwen preserves pose/face/hair/background with minimal randomness.
    """
    api_base, api_key, model = _get_agent_credentials()
    if not api_key:
        return {'ok': False, 'error': 'LIVE2D_AGENT_API_KEY not set'}

    w, h = canvas
    if edit_mode and prev_image and prev_image.is_file():
        sys_msg = (
            "你是精准的 Qwen 图像局部编辑提示词专家。注意：Qwen 本次接收的**直接输入底图就是【待编辑的当前立绘】**，"
            "不是从头重新生成！请严格遵循【精准局部图像编辑】原则编写一段简短清晰的中文编辑指令（90～180字）：\n"
            "1. 开头必须固定锁死底图：“直接编辑这张正面全身立绘，严格保持当前画面中角色的脸型五官、眼睛、发型发饰、站姿构图、手势、画风光照与纯浅灰背景完全不变，只执行以下局部修改：”；\n"
            "2. 把用户的每一条修改意见精准、克制、正向地翻译成清晰的视觉局部修改指令（例如调整裙长到小腿一半、加大围裙覆盖面积、微调服装颜色与原参考图一致等）；\n"
            "3. 若用户提到了“颜色一致性/原图某细节”，你可对照【原始参考图】把具体准确的颜色或细节写清，但**绝不**改动用户未提及的部位，更**严禁**加入“重新生成/取消浴缸/头身比/泡泡袖/发箍/帽子”等重画型或负向诱导词；\n"
            f"4. 末尾固定：保持宽{w}高{h}像素（{w}x{h}）的完整正面全身立绘构图不变。\n"
            "5. 只输出最终中文编辑指令正文，不要任何 Markdown 或解释。"
        )
        user_content: list[dict] = [
            {'type': 'text', 'text': f'用户的局部修改要求：【{revision_notes or user_notes}】\n请针对下方【待编辑的当前立绘】编写精准的局部图像编辑提示词（可参考【原始参考图】核对原设颜色与细节）。'},
            {'type': 'text', 'text': '【待编辑的当前立绘（Qwen 直接在此图上做局部编辑）】'},
            {'type': 'image_url', 'image_url': {'url': _encode_image_data_url(prev_image, max_side=1024)}},
        ]
        if ref_image and ref_image.is_file():
            user_content.append({'type': 'text', 'text': '【原始参考图（仅用于核对原设配色/服装细节，不改变当前立绘站姿）】'})
            user_content.append({'type': 'image_url', 'image_url': {'url': _encode_image_data_url(ref_image, max_side=832)}})
        resp = _call_deepseek_chat(
            [{'role': 'system', 'content': sys_msg}, {'role': 'user', 'content': user_content}],
            tools=[],
            api_base=api_base,
            api_key=api_key,
            model=model,
            project=project,
            stage='compose_edit_prompt',
        )
        msg = ((resp.get('choices') or [{}])[0]).get('message') or {}
        prompt_text = (msg.get('content') or '').strip()
        if not prompt_text:
            return {'ok': False, 'error': 'API returned empty edit prompt'}
        return {'ok': True, 'model': model, 'prompt': prompt_text}
    sys_msg = (
        "你是 Live2D 图像编辑提示词专家。Qwen 图像编辑模型本身能直接看到高清参考图，你编写的中文提示词必须遵循"
        "【强锚定参考图 + 最小增量修改（Minimal-Delta）】原则：只写「需要改变的姿态/镜头/去背景/比例/五指」，"
        "绝不用文字重新描述或脑补角色衣着剪裁，防止文本幻觉覆盖参考图！\n\n"
        "硬性规则（必须全部遵守）：\n"
        "1. 【最高优先级 · 放在提示词最开头】强制校正参考图的歪头、侧脸、仰躺/坐姿或俯拍/仰拍透视："
        "明确写明“以参考图为唯一角色与服装真源，彻底取消参考图的歪头、侧身、坐姿/躺姿与透视视角，将角色重绘为标准正交正面平视全身站立立绘——"
        "头颈笔直竖立、头部完全扶正为0度水平，左右双眼瞳孔中心严格处于同一条水平线上（绝对等高，严禁任何向左或向右歪头），"
        "鼻尖、嘴心与下巴对齐同一条竖直中线，双肩绝对等高”；"
        "仔细观察参考图中的具体非角色杂物（如浴缸、水面、泡沫、蒸汽、座椅、长椅、饮料罐、手持物、背景墙砖、雪景光效等），"
        "仅针对参考图中实际存在的杂物写明移除，若原图是湿衣/坐姿/躺姿被遮挡，写明“保持原服装设计与配色不变、自然干燥垂落并完整补全站立裙摆、双腿袜子与双鞋”。\n"
        "2. 【强锚定原图 + 零负向词汇诱导（最关键！）】：\n"
        "   - **严禁**逐件枚举或改写袖型、领结、花边、扣子、发饰位置，**也严禁在最终提示词中出现“泡泡袖”“短袖”“发箍”“帽子”“手套”“鸡爪”“九头身/超模大长腿”等负向触发词**（扩散模型会因看到这些词而反向画出它们！）。\n"
        "   - 一律用**纯正向锚定句**直接锁死原图视觉真源：“100% 忠实沿用参考图原本的画风、五官、发色、发型长度、原本的单侧或不对称发饰位置、原本的袖长与袖口款式、面料透明度与质感、领口领巾、胸前纽扣、围裙与衣裙版型、袜子长度及鞋靴设计，保持原图全部原有设计与不对称性，不改动版型，不增添任何额外头饰或配饰。”\n"
        "   - 只有当参考图**确实戴了帽子**时，才加一句“完整保留参考图原有帽子与佩戴比例”；原图没戴帽子时，绝对不要在提示词里出现“帽”字，只写“保留原头顶发型与原有发饰，不增加额外头饰”。\n"
        "3. 【自然柔和的五指双手】双臂在身体两侧自然斜下垂落成低位 A 字站姿（微离躯干，空手不遮挡衣服）；"
        "双手自然完整伸出原有袖口之外，保持原图手部状态，每只手清晰自然地画出完整的五根手指（大拇指与四指柔和微拢、比例自然）。\n"
        "4. 【自然头身比与上下留白】严格保持参考图原本约 5～5.5 头身的娇小少女头身比与腿长比例，"
        "在画幅上下与四周留出充足的纯净空白边距（头顶与鞋底各留合理留白，不要把角色强行拉长撑满竖画幅）；双腿并排直立留自然腿缝，两只鞋左右对称、鞋底水平齐平落地并正朝镜头。\n"
        "5. 【表情与背景】双眼充分睁开直视镜头（完整呈现原虹膜与瞳孔），嘴自然闭合；彻底移除背景与光效杂物，使用干净纯近白浅灰单色背景，角色居中且头顶到鞋底完整入画。\n"
        f"6. 末尾固定画幅句：输出一张宽{w}高{h}像素（{w}x{h}）的完整正面全身立绘。\n"
        "7. 整段保持精炼（200～320 字最佳，避免冗长稀释参考图视觉权重），只输出可直接提交的中文提示词正文，不要任何 Markdown 标题或解释。"
    )
    user_content: list[dict] = []
    text_parts = ["请观察参考图，严格按【强锚定原图 + 最小增量修改】原则编写 Qwen 提示词（不要自行细写或脑补服装版型与发饰细节，只写需移除的杂物/姿态校正与强锚定规则）。"]
    if user_notes:
        text_parts.append(f"用户补充要求（优先保留）：{user_notes}")
    if revision_notes:
        text_parts.append(
            f"这是一次由用户亲自指导的修图返工。用户给出的明确修改意见是：【{revision_notes}】。\n"
            f"最高优先级要求：必须把用户的每一条修改意见放在提示词最开头清晰落实（例如用户要求改变裙长/围裙面积/身材比例/保留当前某部位优点时，100% 严格按用户意见写），"
            f"彻底重写一份干净、内部完全无矛盾的新提示词（严禁保留旧版里与用户意见冲突的句子），其余用户未要求改动的部分继续强锚定原始参考图，严禁擅自脑补用户没提的新服装改动。"
        )
    user_content.append({'type': 'text', 'text': '\n'.join(text_parts)})
    if ref_image and ref_image.is_file():
        user_content.append({'type': 'image_url', 'image_url': {'url': _encode_image_data_url(ref_image, max_side=1024)}})
    if prev_image and prev_image.is_file():
        user_content.append({'type': 'text', 'text': '下方是上一版生成的结果图，请直接对照上面的原始参考图指出被改偏之处并在新提示词开头修正：'})
        user_content.append({'type': 'image_url', 'image_url': {'url': _encode_image_data_url(prev_image, max_side=832)}})

    resp = _call_deepseek_chat(
        [{'role': 'system', 'content': sys_msg}, {'role': 'user', 'content': user_content}],
        tools=[],
        api_base=api_base,
        api_key=api_key,
        model=model,
        project=project,
        stage='compose_prompt',
    )
    msg = ((resp.get('choices') or [{}])[0]).get('message') or {}
    prompt_text = (msg.get('content') or '').strip()
    if not prompt_text:
        return {'ok': False, 'error': 'DeepSeek returned empty prompt'}
    return {'ok': True, 'model': model, 'prompt': prompt_text}


def _extract_json_object(raw: str) -> dict:
    txt = (raw or '').strip()
    if txt.startswith('```'):
        lines = txt.splitlines()
        if lines and lines[0].startswith('```'):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith('```'):
            lines = lines[:-1]
        txt = '\n'.join(lines).strip()
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    s = txt.find('{')
    e = txt.rfind('}')
    if s >= 0 and e > s:
        try:
            obj = json.loads(txt[s:e + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


def _build_qwen_qa_zoom_sheet(gen_image: Path) -> Path:
    """Build a 3-panel zoomed QA inspection sheet (Face with 0-deg cyan horizontal reference grid +
    Viewer-Left Hand 4x zoom + Viewer-Right Hand 4x zoom) so multimodal deepseek-flash can reliably
    spot head tilt (>3 deg) and deformed/4-finger/claw hands before SeeThrough split.
    """
    from PIL import Image, ImageDraw
    import numpy as np

    im = Image.open(gen_image).convert('RGB')
    arr = np.asarray(im, dtype=np.int16)
    h, w = arr.shape[:2]
    # Estimate background color from image corners
    corners = np.concatenate([
        arr[:12, :12].reshape(-1, 3),
        arr[:12, -12:].reshape(-1, 3),
        arr[-12:, :12].reshape(-1, 3),
        arr[-12:, -12:].reshape(-1, 3),
    ], axis=0)
    bg = np.median(corners, axis=0)
    fg = np.max(np.abs(arr - bg[None, None, :]), axis=2) > 14
    ys, xs = np.where(fg)
    if xs.size < 100:
        x0, y0, x1, y1 = int(w * 0.15), int(h * 0.05), int(w * 0.85), int(h * 0.95)
    else:
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    char_h = max(120, y1 - y0)
    cx = (x0 + x1) // 2

    def _safe_square_crop(center_x: int, center_y: int, side: int) -> Image.Image:
        side = max(96, min(side, min(w, h)))
        cx0 = max(0, min(w - side, center_x - side // 2))
        cy0 = max(0, min(h - side, center_y - side // 2))
        return im.crop((cx0, cy0, cx0 + side, cy0 + side))

    # 1. Face zoom (top ~28% of character) with cyan horizontal level grid + red vertical centerline
    face_side = max(180, int(char_h * 0.27))
    face_cy = y0 + int(char_h * 0.14)
    face_crop = _safe_square_crop(cx, face_cy, face_side).resize((384, 384), Image.Resampling.LANCZOS)
    f_draw = ImageDraw.Draw(face_crop)
    for gy in range(16, 384, 16):
        f_draw.line([(0, gy), (383, gy)], fill=(0, 195, 220), width=1)
    f_draw.line([(192, 0), (192, 383)], fill=(230, 50, 50), width=1)

    # 2 & 3. Viewer-left and viewer-right hand crops: focus on y in [0.42..0.68] and shift center slightly down
    # so wide coat cuffs never push the hanging 5 fingertips below the crop frame!
    band_y0 = max(0, y0 + int(char_h * 0.42))
    band_y1 = min(h, y0 + int(char_h * 0.68))
    band_fg = fg[band_y0:band_y1, :]
    hand_side = max(160, int(char_h * 0.16))

    def _hand_crop(is_left: bool) -> Image.Image:
        sub = band_fg[:, :cx] if is_left else band_fg[:, cx:]
        hy, hx = np.where(sub)
        if hx.size < 20:
            hx_c = x0 + int((cx - x0) * 0.25) if is_left else x1 - int((x1 - cx) * 0.25)
            hy_c = y0 + int(char_h * 0.56)
        else:
            if is_left:
                thresh_x = np.percentile(hx, 5)
                tip_mask = hx <= thresh_x + 16
                hx_c = int(np.median(hx[tip_mask])) + int(hand_side * 0.12)
                hy_c = band_y0 + int(np.percentile(hy[tip_mask], 70)) + int(hand_side * 0.08)
            else:
                thresh_x = np.percentile(hx, 95)
                tip_mask = hx >= thresh_x - 16
                hx_c = cx + int(np.median(hx[tip_mask])) - int(hand_side * 0.12)
                hy_c = band_y0 + int(np.percentile(hy[tip_mask], 70)) + int(hand_side * 0.08)
        return _safe_square_crop(hx_c, hy_c, hand_side).resize((384, 384), Image.Resampling.LANCZOS)

    left_hand = _hand_crop(True)
    right_hand = _hand_crop(False)

    # 4. Feet & Shoes zoom (bottom ~22% of character) to verify shoe symmetry, level soles & ankle transitions
    feet_side = max(180, int(char_h * 0.22))
    feet_cy = y1 - int(feet_side * 0.44)
    feet_crop = _safe_square_crop(cx, feet_cy, feet_side).resize((384, 384), Image.Resampling.LANCZOS)

    hdr = 28
    sheet = Image.new('RGB', (384 * 4, 384 + hdr), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    panels = [
        ('1. FACE_ZOOM (cyan=0deg, red=center)', face_crop),
        ('2. LEFT_HAND_ZOOM (count 5 fingers!)', left_hand),
        ('3. RIGHT_HAND_ZOOM (count 5 fingers!)', right_hand),
        ('4. FEET_SHOES_ZOOM (soles & symmetry)', feet_crop),
    ]
    for idx, (label, pim) in enumerate(panels):
        px = idx * 384
        draw.rectangle([px, 0, px + 383, hdr - 1], fill=(12, 14, 18))
        draw.text((px + 8, 7), label, fill=(236, 240, 248))
        sheet.paste(pim, (px, hdr))
    out_p = gen_image.with_name('qwen_qa_zoom.png')
    sheet.save(out_p)
    return out_p


def review_qwen_image_with_ds(
    ref_image: Path | None,
    gen_image: Path,
    current_prompt: str = '',
    canvas: tuple[int, int] = (1376, 2368),
    project: str | Path | None = None,
) -> dict:
    """Have multimodal DeepSeek (deepseek-flash) visually compare the generated qwen.png AND its
    high-res face horizontal-grid + 4x left/right hand zoom sheet against the reference image BEFORE
    SeeThrough split, strictly catching head tilt, finger deformities, elongated legs, missing socks,
    or hallucinated hats.
    """
    api_base, api_key, model = _get_agent_credentials()
    if not api_key:
        return {'ok': False, 'error': 'LIVE2D_AGENT_API_KEY not set'}
    if not gen_image.is_file():
        return {'ok': False, 'error': f'generated image not found: {gen_image}'}

    zoom_sheet = _build_qwen_qa_zoom_sheet(gen_image)

    w, h = canvas
    sys_msg = (
        "你是极其严谨的 Live2D 原画质检总监。你会同时看到：\n"
        "- 【图1】用户上传的原始角色参考图\n"
        "- 【图2】本次 Qwen 生成的正面全身立绘候选图\n"
        "- 【图3】图2 的 4 格高清特写（格1：带青色 0° 水平参考线与红色垂直中线的面部放大图；格2：画面左手 4x 特写；格3：画面右手 4x 特写；格4：双脚与双鞋特写）\n\n"
        "必须逐项严查以下 7 条硬标准（任意一条不通过则 passed 必须为 false）：\n"
        "1. head_level（看图3格1的青色水平网格线！）：左右两只眼睛的瞳孔中心必须基本落在**同一条青色水平线上**（倾斜 ≤ 3°），"
        "头颈笔直不歪斜、下巴大致落在红色中线附近。如果明显一高一低（沿用了原图的歪头，两眼高低差达到或超过半个网格/眼高的一半），"
        "一律判 head_level=false, pose_frontal=false, passed=false！绝不能因为觉得可爱就放过歪头！\n"
        "2. hands_visible（看图3格2与格3的左右手 4x 放大特写！）：必须**逐根数清楚每一只手的手指数量**！两只手必须完整伸出袖口外，"
        "且**左手恰好 5 根手指、右手恰好 5 根手指**（大拇指+4指，比例自然柔和微拢）。凡出现缺手/藏袖、只有 4 根手指、6 根多指、"
        "手指细长僵硬岔开像鸡爪/蜘蛛爪、断指、融合糊成圆团，一律判 hands_visible=false, passed=false！同时注意区分围巾末端的装饰与手套，参考图裸手时不得强行套手套。\n"
        "3. feet_shoes_ok（看图3格4的双脚与双鞋特写！）：双脚与双鞋必须完整入画、鞋型左右对称匹配原图（靴子/乐福鞋/皮鞋不畸形不漏底）、"
        "两只鞋鞋底齐平于同一水平地面、双脚脚踝与袜口过渡自然无断脚或严重内八/外八畸变；否则判 feet_shoes_ok=false, passed=false！\n"
        "4. proportions_ok：对照图1的二次元头身比与腿长！只要在 5～6.2 头身自然协调范围内即判 true；"
        "仅当双腿明显异常拉长（>=6.5 头身大长腿超模化、上下身失调）才判 proportions_ok=false, passed=false。\n"
        "5. pose_frontal：必须是正交正面平视全身站姿（头颈笔直、双肩等高、双眼全睁直视镜头、嘴自然闭合、双臂低位A字自然垂于两侧、"
        "双腿并排直立留自然腿缝、两鞋平齐正朝镜头、头顶到鞋底完整无裁切）。\n"
        "6. outfit_faithful（逐项对照图1原始参考图！）：必须严格核对图2是否忠实还原图1的发型、发色、头饰位置与不对称设计"
        "（原图无帽/无发箍时图2凭空多出帽子或发箍必须判 false；原图单侧发饰被强行改成左右对称必须判 false；原图戴帽则必须保留原帽！）、"
        "**袖长与袖型（原图长袖/半透明袖被篡改成短袖/泡泡袖+护腕必须判 false！）**、领口/领巾/纽扣/围裙/外套版型/裙子、"
        "袜子（如图1穿袜但图2漏画光腿必须判 false！）与鞋靴；同时遮挡身体的浴缸/座椅/饮料罐/手持包/杂物须已清除。\n"
        "7. no_artifacts：背景干净纯近白浅灰，无多余肢体、无双嘴/怪脸、无明显裁切或脏块。\n\n"
        "请只输出一个合法 JSON 对象（不要用 Markdown 代码块包裹，不要输出额外解释），字段严格如下：\n"
        "{\n"
        '  "passed": true或false,\n'
        '  "head_level": true或false,\n'
        '  "hands_visible": true或false,\n'
        '  "left_hand_fingers": 整数(画面左手实测手指数),\n'
        '  "right_hand_fingers": 整数(画面右手实测手指数),\n'
        '  "feet_shoes_ok": true或false,\n'
        '  "proportions_ok": true或false,\n'
        '  "pose_frontal": true或false,\n'
        '  "outfit_faithful": true或false,\n'
        '  "no_artifacts": true或false,\n'
        '  "issues": ["若不通过，逐条写明具体缺陷（例如：左手实测4指、长袖被误改成短泡泡袖、单侧发饰被改对称或凭空加了发箍等）；通过则为空数组"],\n'
        f'  "revised_prompt": "若 passed 为 false，给出可直接提交给 Qwen 的精炼修订版中文提示词（200～320字，严格采用纯正向强锚定参考图+最小增量原则：把具体校正要求放在最开头，如加大画幅上下留白保持约5～5.5头身自然娇小比例、100%忠实沿用参考图原本袖长/单侧发饰/领口扣子与服装版型、双手自然伸出袖口各画清晰五指；严禁照抄旧提示词中的错误衣物描述，也严禁写入泡泡袖/发箍/帽子/超模长腿等负向触发词，末尾保留输出一张宽{w}高{h}像素（{w}x{h}）的完整正面全身立绘）；若 passed 为 true 则为空字符串"\n'
        "}"
    )

    user_content: list[dict] = []
    if ref_image and ref_image.is_file():
        user_content.append({'type': 'text', 'text': '【图1：用户上传的原始角色参考图（服装、袖长、头饰与发饰不对称设计的唯一真源）】'})
        user_content.append({'type': 'image_url', 'image_url': {'url': _encode_image_data_url(ref_image, max_side=1024)}})
    user_content.append({'type': 'text', 'text': '【图2：本次 Qwen 生成的正面全身立绘候选图】'})
    user_content.append({'type': 'image_url', 'image_url': {'url': _encode_image_data_url(gen_image, max_side=832)}})
    user_content.append({'type': 'text', 'text': '【图3：图2 面部青色0°水平网格放大图 + 画面左右手 4x 特写 + 双脚双鞋特写（请严格核对双瞳水平、每只手5根自然手指及双鞋齐平）】'})
    user_content.append({'type': 'image_url', 'image_url': {'url': _encode_image_data_url(zoom_sheet, max_side=1152)}})
    if current_prompt:
        user_content.append({'type': 'text', 'text': f'本次生成使用的提示词（注意排查其中是否有偏离图1的错误描述，revised_prompt 严禁照抄错误描述）：\n{current_prompt}\n\n请按 7 条硬标准严格视觉复核并只返回 JSON。'})
    else:
        user_content.append({'type': 'text', 'text': '请按 7 条硬标准严格视觉复核并只返回 JSON。'})

    resp = _call_deepseek_chat(
        [{'role': 'system', 'content': sys_msg}, {'role': 'user', 'content': user_content}],
        tools=[],
        api_base=api_base,
        api_key=api_key,
        model=model,
        project=project,
        stage='vision_qa',
    )
    msg = ((resp.get('choices') or [{}])[0]).get('message') or {}
    parsed = _extract_json_object(msg.get('content') or '')
    if not parsed or 'passed' not in parsed:
        return {'ok': False, 'error': f'DeepSeek visual review returned invalid JSON: {(msg.get("content") or "")[:300]}'}

    # Enforce logical consistency: if any of the 7 core booleans is explicitly False, or finger count != 5, passed must be False.
    core_flags = ['head_level', 'hands_visible', 'feet_shoes_ok', 'proportions_ok', 'pose_frontal', 'outfit_faithful', 'no_artifacts']
    lf = parsed.get('left_hand_fingers')
    rf = parsed.get('right_hand_fingers')
    fingers_ok = (lf in (None, 5)) and (rf in (None, 5))
    all_core_ok = all(parsed.get(k, True) is not False for k in core_flags) and fingers_ok
    passed = bool(parsed.get('passed')) and all_core_ok
    issues = [str(x).strip() for x in (parsed.get('issues') or []) if str(x).strip()]
    revised_prompt = (parsed.get('revised_prompt') or '').strip()
    if not passed and not revised_prompt:
        comp = compose_qwen_prompt_with_ds(
            ref_image=ref_image,
            canvas=canvas,
            revision_notes='；'.join(issues) or '彻底扶正头部使双瞳严格水平不歪头、双手自然微拢画好清晰5根手指不畸形、保持正常5头身比例',
            prev_image=gen_image,
            project=project,
        )
        if comp.get('ok'):
            revised_prompt = comp['prompt']

    return {
        'ok': True,
        'model': model,
        'passed': passed,
        'head_level': bool(parsed.get('head_level', True)),
        'hands_visible': bool(parsed.get('hands_visible', True)),
        'proportions_ok': bool(parsed.get('proportions_ok', True)),
        'pose_frontal': bool(parsed.get('pose_frontal', True)),
        'outfit_faithful': bool(parsed.get('outfit_faithful', True)),
        'no_artifacts': bool(parsed.get('no_artifacts', True)),
        'issues': issues,
        'revised_prompt': revised_prompt,
        'zoom_sheet': str(zoom_sheet),
    }


def select_best_qwen_attempt_with_ds(ref_image: Path | None, candidates: list[tuple[int, Path]], project: str | Path | None = None) -> dict:
    """When multiple Qwen attempts exist without an outright pass, let multimodal deepseek-flash
    visually compare them side-by-side against the reference and pick the objectively best attempt.
    """
    api_base, api_key, model = _get_agent_credentials()
    if not api_key or len(candidates) <= 1:
        return {'ok': False, 'best_attempt': candidates[-1][0] if candidates else 1}

    user_content: list[dict] = []
    if ref_image and ref_image.is_file():
        user_content.append({'type': 'text', 'text': '【原始参考图】'})
        user_content.append({'type': 'image_url', 'image_url': {'url': _encode_image_data_url(ref_image, max_side=640)}})
    for att, path in candidates:
        if path.is_file():
            user_content.append({'type': 'text', 'text': f'【候选版本 a{att:02d} 全身】'})
            user_content.append({'type': 'image_url', 'image_url': {'url': _encode_image_data_url(path, max_side=640)}})
            zp = path.with_name('qwen_qa_zoom.png')
            if not zp.is_file():
                try:
                    zp = _build_qwen_qa_zoom_sheet(path)
                except Exception:
                    zp = None
            if zp and zp.is_file():
                user_content.append({'type': 'text', 'text': f'【候选版本 a{att:02d} 面部0°水平网格+左右手4x特写】'})
                user_content.append({'type': 'image_url', 'image_url': {'url': _encode_image_data_url(zp, max_side=960)}})
    user_content.append({
        'type': 'text',
        'text': (
            '请综合对比以上所有候选版本与原始参考图（严格按优先级：1.头部笔直双瞳严格水平不歪头 > 2.双手五指自然清晰不畸形不少指 > 3.头身比自然不拉长腿 > 4.服装/袜靴/耳饰还原度），'
            '选出综合最适合送入 Live2D 拆层与绑定的最佳版本。只输出 JSON：{"best_attempt": 整数编号, "reason": "简短理由"}'
        ),
    })
    resp = _call_deepseek_chat(
        [
            {'role': 'system', 'content': '你是 Live2D 原画评审专家，只输出合法 JSON 对象。'},
            {'role': 'user', 'content': user_content},
        ],
        tools=[],
        api_base=api_base,
        api_key=api_key,
        model=model,
        project=project,
        stage='select_best',
    )
    msg = ((resp.get('choices') or [{}])[0]).get('message') or {}
    parsed = _extract_json_object(msg.get('content') or '')
    valid_atts = {att for att, _ in candidates}
    best = parsed.get('best_attempt')
    if isinstance(best, int) and best in valid_atts:
        return {'ok': True, 'best_attempt': best, 'reason': str(parsed.get('reason') or '')}
    return {'ok': False, 'best_attempt': candidates[-1][0]}


_TOKEN_LOCK = threading.Lock()
_LOCAL_GPU_LOCK = threading.Lock()


class _LocalGpuGuard:
    """Serialize local CUDA steps across projects so two local GPU workers never thrash 16GB VRAM."""

    def __init__(self, enabled: bool, rec: dict | None = None, log_fn=None):
        self.enabled = enabled
        self.rec = rec
        self.log_fn = log_fn
        self._acquired = False

    def __enter__(self):
        if not self.enabled:
            return self
        if not _LOCAL_GPU_LOCK.acquire(blocking=False):
            msg = '⏳ 另一项目正在占用本机显卡，自动排队等待显存释放（防止爆显存卡顿）…'
            if self.rec is not None:
                self.rec['step_detail'] = msg
            if self.log_fn:
                self.log_fn('[GPU Queue] ' + msg)
            _LOCAL_GPU_LOCK.acquire()
        self._acquired = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._acquired:
            _LOCAL_GPU_LOCK.release()
            self._acquired = False
        return False


def _default_token_usage() -> dict:
    ctx_limit = int(os.environ.get('LIVE2D_AGENT_CONTEXT_LIMIT', '128000') or 128000)
    return {
        'calls': 0,
        'model': '',
        'total_prompt_tokens': 0,
        'total_completion_tokens': 0,
        'total_tokens': 0,
        'total_cache_hit_tokens': 0,
        'total_cache_miss_tokens': 0,
        'cache_hit_rate_pct': 0.0,
        'last_prompt_tokens': 0,
        'last_completion_tokens': 0,
        'last_context_tokens': 0,
        'max_context_tokens': 0,
        'context_limit_tokens': ctx_limit,
        'context_pct': 0.0,
        'updated_utc': None,
        'history': [],
    }


def read_project_token_usage(project: str | Path) -> dict:
    run = project if isinstance(project, Path) else _safe_project_dir(str(project))
    p = run / 'processed/config/token_usage.json'
    if not p.is_file():
        return _default_token_usage()
    try:
        data = json.loads(p.read_text(encoding='utf-8-sig'))
        base = _default_token_usage()
        base.update(data)
        return base
    except Exception:
        return _default_token_usage()


def record_project_token_usage(project: str | Path | None, usage: dict | None, model: str = '', stage: str = 'chat') -> dict | None:
    if not project or not isinstance(usage, dict):
        return None
    run = project if isinstance(project, Path) else _safe_project_dir(str(project))
    p = run / 'processed/config/token_usage.json'
    prompt_t = int(usage.get('prompt_tokens') or 0)
    comp_t = int(usage.get('completion_tokens') or 0)
    total_t = int(usage.get('total_tokens') or (prompt_t + comp_t))
    cache_hit = usage.get('prompt_cache_hit_tokens')
    if cache_hit is None:
        cache_hit = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
    cache_hit = int(cache_hit or 0)
    cache_miss = usage.get('prompt_cache_miss_tokens')
    cache_miss = int(cache_miss) if cache_miss is not None else max(0, prompt_t - cache_hit)
    ctx_t = prompt_t + comp_t

    with _TOKEN_LOCK:
        st = read_project_token_usage(run)
        st['calls'] = int(st.get('calls') or 0) + 1
        if model:
            st['model'] = model
        st['total_prompt_tokens'] = int(st.get('total_prompt_tokens') or 0) + prompt_t
        st['total_completion_tokens'] = int(st.get('total_completion_tokens') or 0) + comp_t
        st['total_tokens'] = int(st.get('total_tokens') or 0) + total_t
        st['total_cache_hit_tokens'] = int(st.get('total_cache_hit_tokens') or 0) + cache_hit
        st['total_cache_miss_tokens'] = int(st.get('total_cache_miss_tokens') or 0) + cache_miss
        denom = max(1, st['total_prompt_tokens'])
        st['cache_hit_rate_pct'] = round(st['total_cache_hit_tokens'] / denom * 100.0, 1)
        st['last_prompt_tokens'] = prompt_t
        st['last_completion_tokens'] = comp_t
        st['last_context_tokens'] = ctx_t
        st['max_context_tokens'] = max(int(st.get('max_context_tokens') or 0), ctx_t)
        ctx_limit = int(st.get('context_limit_tokens') or 128000)
        st['context_pct'] = round(ctx_t / max(1, ctx_limit) * 100.0, 1)
        st['updated_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        hist = list(st.get('history') or [])[-49:]
        hist.append({
            'stage': stage,
            'prompt': prompt_t,
            'completion': comp_t,
            'cache_hit': cache_hit,
            'context': ctx_t,
            'utc': st['updated_utc'],
        })
        st['history'] = hist
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(st, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        return st


def _call_deepseek_chat(
    messages: list[dict],
    tools: list[dict],
    api_base: str,
    api_key: str,
    model: str,
    *,
    project: str | Path | None = None,
    stage: str = 'chat',
) -> dict:
    url = api_base.rstrip('/') + '/chat/completions'
    body: dict = {
        'model': model,
        'messages': messages,
        'max_tokens': 8192,
        'temperature': 0.1,
    }
    if tools:
        body['tools'] = tools
        body['tool_choice'] = 'auto'
    last_exc: Exception | None = None
    for attempt_idx in range(3):
        req = urllib.request.Request(
            url,
            data=json.dumps(body, ensure_ascii=False).encode('utf-8'),
            headers={
                'Content-Type': 'application/json',
                'Authorization': f'Bearer {api_key}',
            },
            method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode('utf-8'))
                if project and isinstance(data, dict) and data.get('usage'):
                    record_project_token_usage(project, data.get('usage'), model=model, stage=stage)
                return data
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode('utf-8', errors='replace')[:600]
            if exc.code >= 500 and attempt_idx < 2:
                last_exc = RuntimeError(f'LLM API HTTP {exc.code}: {err_body}')
                time.sleep(3 * (attempt_idx + 1))
                continue
            raise RuntimeError(f'LLM API HTTP {exc.code}: {err_body}') from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt_idx < 2:
                time.sleep(3 * (attempt_idx + 1))
                continue
            raise
    raise last_exc or RuntimeError('LLM API request failed')


def _kill_process_tree(pid: int) -> bool:
    """Force-kill a process AND its entire child/grandchild process tree (handles Windows venv stubs)."""
    if not pid or pid <= 0 or pid == os.getpid():
        return False
    try:
        if os.name == 'nt':
            r = subprocess.run(
                ['taskkill', '/F', '/T', '/PID', str(int(pid))],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
            return r.returncode == 0
        else:
            import signal
            os.kill(int(pid), signal.SIGKILL)
            return True
    except Exception:
        return False


def _kill_worker_descendants(target_projects: set[str] | None = None) -> list[int]:
    """Find and kill any worker subprocesses spawned by this server or belonging to target_projects."""
    killed: list[int] = []
    if os.name != 'nt':
        return killed
    my_pid = os.getpid()
    proj_list = [p for p in (target_projects or set()) if p]
    ps_script = (
        "$ErrorActionPreference='SilentlyContinue'; "
        f"$myPid={my_pid}; "
        "$tools='psd_workflow|hf_zerogpu|hf_gradio|refine_head_hat|upgrade_seethrough_hires|run_seethrough|cubism_|bind_|auto_rig_pipeline'; "
        "Get-CimInstance Win32_Process | ForEach-Object { "
        "  $pid0=$_.ProcessId; $ppid=$_.ParentProcessId; $cmd=$_.CommandLine; "
        "  if ($pid0 -eq $myPid -or $pid0 -eq $PID) { return } "
        "  if ($cmd -match 'web_preview\\.py|start\\.py') { return } "
        "  if ($ppid -eq $myPid -or ($cmd -match $tools)) { "
        "    Write-Output ($pid0.ToString() + '|' + ($cmd -replace '[\\r\\n]+',' ')) "
        "  } "
        "}"
    )
    try:
        r = subprocess.run(
            ['powershell', '-NoProfile', '-Command', ps_script],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=10,
        )
        for line in (r.stdout or '').splitlines():
            if '|' not in line:
                continue
            pid_s, cmd_s = line.split('|', 1)
            if not pid_s.strip().isdigit():
                continue
            pid_i = int(pid_s.strip())
            if pid_i == my_pid:
                continue
            # Always kill direct worker tool processes; if target_projects specified, allow matching project or direct children
            if proj_list:
                matches_proj = any(
                    (f'\\{p}\\' in cmd_s or f'/{p}/' in cmd_s or cmd_s.endswith(f'\\{p}') or cmd_s.endswith(f'/{p}') or f' {p} ' in cmd_s or f'"{p}"' in cmd_s)
                    for p in proj_list
                )
                is_direct_tool = any(tok in cmd_s for tok in ('psd_workflow', 'hf_zerogpu', 'hf_gradio', 'refine_head_hat', 'upgrade_seethrough_hires', 'run_seethrough', 'cubism_', 'bind_', 'auto_rig_pipeline'))
                if not (matches_proj or is_direct_tool):
                    continue
            if _kill_process_tree(pid_i):
                killed.append(pid_i)
    except Exception:
        pass
    return killed


class JobRunner:
    """Runs generation and DeepSeek-driven autonomous split -> QA/fix -> PSD -> Cubism rigging -> verify pipeline."""

    def __init__(self, on_model_ready=None):
        self._lock = threading.Lock()
        self.jobs: dict[str, dict] = {}
        self._active_procs: dict[str, subprocess.Popen] = {}
        self.on_model_ready = on_model_ready
        # Clear any stale 'running' job_state.json left behind by a previous Ctrl+C / crash
        try:
            if WORKSPACE.is_dir():
                for jp in WORKSPACE.glob('*/processed/config/job_state.json'):
                    try:
                        d = json.loads(jp.read_text(encoding='utf-8'))
                        if d.get('status') == 'running':
                            d['status'] = 'stopped'
                            d['step_detail'] = '⏹ 上次服务已停止，当前处于空闲状态。你可以自由选定版本放行或使用「✏️ 图像编辑」。'
                            d['updated_ts'] = time.time()
                            jp.write_text(json.dumps(d, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                    except Exception:
                        pass
        except Exception:
            pass

    def cancel_job(self, job_id: str | None = None, project: str | None = None) -> dict:
        """Stop the active running job cleanly, terminate its child subprocess, and pause HF Spaces."""
        stopped_ids: list[str] = []
        target_projects: set[str] = set()
        if project:
            target_projects.add(project)
        killed_pids: list[int] = []
        with self._lock:
            targets = []
            if job_id and job_id in self.jobs:
                targets.append(self.jobs[job_id])
            elif project:
                targets.extend(j for j in self.jobs.values() if j.get('project') == project and j.get('status') == 'running')
            else:
                targets.extend(j for j in self.jobs.values() if j.get('status') == 'running')
            for rec in targets:
                jid = rec.get('job_id') or ''
                rec['cancelled'] = True
                rec['status'] = 'stopped'
                rec['step_detail'] = '⏹ 已由用户暂停/停止当前步骤，正在终止子进程树…'
                rec['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
                rec['logs'].append('[Studio] ⏹ 用户点击停止按钮，正在强杀任务子进程树…')
                for s in (rec.get('steps') or []):
                    if s.get('status') == 'running':
                        s['status'] = 'pending'
                stopped_ids.append(jid)
                if rec.get('project'):
                    target_projects.add(rec['project'])
                proc = self._active_procs.pop(jid, None)
                if proc is not None and proc.poll() is None:
                    if _kill_process_tree(proc.pid):
                        killed_pids.append(proc.pid)
                    try:
                        proc.kill()
                    except Exception:
                        pass

        # Also sweep any child/grandchild worker processes spawned inside auto_rig_pipeline / venv stubs
        extra_killed = _kill_worker_descendants(target_projects)
        for pid_i in extra_killed:
            if pid_i not in killed_pids:
                killed_pids.append(pid_i)
        if killed_pids:
            with self._lock:
                for jid in stopped_ids:
                    if jid in self.jobs:
                        self.jobs[jid]['logs'].append(f'[Studio] 已终止关联进程树 PID: {killed_pids}')

        # Persist stopped status to disk so page refresh won't re-enter zombie polling
        for proj in target_projects:
            try:
                jp = _safe_project_dir(proj) / 'processed/config/job_state.json'
                if jp.is_file():
                    d = json.loads(jp.read_text(encoding='utf-8'))
                    d['status'] = 'stopped'
                    d['step_detail'] = '⏹ 已由用户暂停/停止当前步骤。你可以切换历史版本重新放行或使用「✏️ 图像编辑」。'
                    d['updated_ts'] = time.time()
                    for s in (d.get('steps') or []):
                        if s.get('status') == 'running':
                            s['status'] = 'pending'
                    jp.write_text(json.dumps(d, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            except Exception:
                pass

        # Pause any running HF Spaces asynchronously so billing stops immediately without blocking the button
        def _pause_hf_bg():
            try:
                from hf_l40s_manager import QWEN_SPACE_ID, SEETHROUGH_SPACE_ID, get_hf_token, pause_space_now
                from huggingface_hub import HfApi
                api = HfApi(token=get_hf_token())
                for sp in (QWEN_SPACE_ID, SEETHROUGH_SPACE_ID):
                    try:
                        rt = api.get_space_runtime(sp)
                        if rt.stage not in ('PAUSED', 'SLEEPING', 'STOPPED'):
                            pause_space_now(sp)
                    except Exception:
                        pass
            except Exception:
                pass

        threading.Thread(target=_pause_hf_bg, daemon=True).start()
        return {'ok': True, 'stopped_jobs': stopped_ids, 'killed_pids': killed_pids, 'projects': sorted(target_projects)}

    def run_sync(self, args: list[str], extra_env: dict | None = None) -> dict:
        env = os.environ.copy()
        if extra_env:
            env.update({k: str(v) for k, v in extra_env.items() if v is not None})
        proc = subprocess.run(
            [str(PYTHON_EXE), '-B', str(ROOT / 'tools/psd_workflow.py'), *args],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
        )
        return {
            'ok': proc.returncode == 0,
            'returncode': proc.returncode,
            'stdout': proc.stdout.strip(),
            'stderr': proc.stderr.strip(),
        }

    def _run_subprocess_streaming(self, argv: list[str], env: dict, rec: dict) -> int:
        if rec.get('cancelled'):
            return -1
        proc = subprocess.Popen(
            argv,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            errors='replace',
        )
        jid = rec.get('job_id') or ''
        with self._lock:
            self._active_procs[jid] = proc
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                if rec.get('cancelled'):
                    break
                rec['logs'].append(line.rstrip('\r\n'))
            return proc.wait()
        finally:
            with self._lock:
                self._active_procs.pop(jid, None)

    def start_async(
        self,
        kind: str,
        project: str,
        commands: list[list[str]],
        extra_env: dict | None = None,
        auto_chain_pipeline: bool = False,
        compose_prompt_opts: dict | None = None,
    ) -> dict:
        job_id = f'{kind}_{int(time.time())}_{len(self.jobs) + 1}'
        is_direct_mode = False
        try:
            _pp = _safe_project_dir(project) / 'raw/config/plan.json'
            if _pp.is_file():
                is_direct_mode = (json.loads(_pp.read_text(encoding='utf-8-sig')).get('gen_mode') == 'direct')
        except Exception:
            is_direct_mode = False
        init_steps: list[dict] = []
        if kind == 'generate':
            init_steps = [
                {'id': 'prompt', 'label': '1. 检查导入立绘' if is_direct_mode else '1. 准备生图提示词', 'status': 'pending'},
                {'id': 'generate', 'label': '2. 导入正面立绘' if is_direct_mode else '2. 生成正面立绘', 'status': 'pending'},
                {'id': 'user_review', 'label': '3. 用户确认立绘', 'status': 'pending'},
            ]
            if auto_chain_pipeline:
                init_steps.extend([
                    {'id': 'split', 'label': '4. SeeThrough 拆层', 'status': 'pending'},
                    {'id': 'qa', 'label': '5. Ultra-4K 升清修补', 'status': 'pending'},
                    {'id': 'psd', 'label': '6. 封装 4K PSD', 'status': 'pending'},
                    {'id': 'rig', 'label': '7. Cubism 原生绑定', 'status': 'pending'},
                    {'id': 'verify', 'label': '8. SDK 验收与预览', 'status': 'pending'},
                ])
        rec = {
            'job_id': job_id,
            'kind': kind,
            'project': project,
            'status': 'running',
            'phase': 'prompt' if compose_prompt_opts else kind,
            'steps': init_steps,
            'step_detail': '正在初始化任务环境，请稍候…',
            'logs': [],
            'started_ts': time.time(),
            'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'finished_utc': None,
            'error': None,
        }
        with self._lock:
            self.jobs[job_id] = rec

        def _persist():
            try:
                p = _safe_project_dir(project) / 'processed/config/job_state.json'
                p.parent.mkdir(parents=True, exist_ok=True)
                snap = {
                    'job_id': rec.get('job_id'),
                    'project': project,
                    'status': rec.get('status'),
                    'phase': rec.get('phase'),
                    'step_detail': rec.get('step_detail'),
                    'steps': rec.get('steps') or [],
                    'started_ts': rec.get('started_ts'),
                    'updated_ts': time.time(),
                    'logs': (rec.get('logs') or [])[-120:],
                    'error': rec.get('error'),
                }
                p.write_text(json.dumps(snap, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            except Exception:
                pass

        def set_step(sid: str, status: str, detail: str | None = None):
            for s in rec['steps']:
                if s['id'] == sid:
                    s['status'] = status
            if detail:
                rec['step_detail'] = detail
            _persist()

        def worker():
            env = os.environ.copy()
            if extra_env:
                env.update({k: str(v) for k, v in extra_env.items() if v is not None})
            hf_mode = (env.get('LIVE2D_HF_BACKEND') or os.environ.get('LIVE2D_HF_BACKEND') or 'local').strip().lower()
            binfo = describe_compute_backend(hf_mode)
            use_kaggle = binfo['is_kaggle']
            use_hf = binfo['is_hf']
            try:
                if kind == 'generate' and compose_prompt_opts:
                    rec['phase'] = 'prompt'
                    user_notes = (compose_prompt_opts.get('user_notes') or '').strip()
                    rev_notes = (compose_prompt_opts.get('revision_notes') or '').strip()
                    _, api_key, api_model = _get_agent_credentials()
                    if api_key:
                        mode_hint = '提示词留空，正由已配置的 API Key 模型看图自动编写正面化提示词' if (not user_notes and not rev_notes) else '正由已配置的 API Key 模型结合你的补充意见看图润色提示词'
                        set_step('prompt', 'running', f'第 1 步：{mode_hint} ({api_model})…')
                        rec['logs'].append(f'[Prompt] {mode_hint} ({api_model})…')
                        run_dir = _safe_project_dir(project)
                        plan_p = run_dir / 'raw/config/plan.json'
                        if plan_p.is_file():
                            plan_d = json.loads(plan_p.read_text(encoding='utf-8-sig'))
                            ref_img = run_dir / 'raw/config/qwen_reference.png'
                            prev_img = Path(compose_prompt_opts['prev_image']) if compose_prompt_opts.get('prev_image') else None
                            cw, ch = plan_d.get('generation_canvas') or [1376, 2368]
                            ds_p = compose_qwen_prompt_with_ds(
                                ref_image=ref_img if ref_img.is_file() else (Path(compose_prompt_opts['input_path']) if compose_prompt_opts.get('input_path') else None),
                                canvas=(int(cw), int(ch)),
                                user_notes=user_notes,
                                revision_notes=rev_notes,
                                prev_image=prev_img if (prev_img and prev_img.is_file()) else None,
                                project=run_dir,
                                edit_mode=bool(compose_prompt_opts.get('edit_mode')),
                            )
                            if ds_p.get('ok') and ds_p.get('prompt'):
                                plan_d['jobs'][0]['prompt'] = ds_p['prompt']
                                plan_d['prompt_source'] = f"api-vision:{ds_p.get('model')}"
                                plan_p.write_text(json.dumps(plan_d, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                                (run_dir / 'raw/config/base_open_prompt.txt').write_text(ds_p['prompt'], encoding='utf-8')
                                rec['logs'].append(f'[Prompt] 已自动生成角色正面化提示词 ({len(ds_p["prompt"])} 字)。')
                            else:
                                rec['logs'].append(f'[Prompt] 自动看图写词跳过，使用内置模板 ({ds_p.get("error")})')
                        set_step('prompt', 'done')
                    else:
                        rec['logs'].append('[Prompt] 未配置 API Key，使用内置默认正面化提示词模板。')
                        set_step('prompt', 'done')
                elif kind == 'generate':
                    set_step('prompt', 'done')

                if kind == 'generate':
                    rec['phase'] = 'generate'
                    if is_direct_mode:
                        set_step('generate', 'running', '第 2 步：正在导入正面立绘（直导模式，不调用生图模型）…')
                    else:
                        gpu_hint = f'使用 {binfo["display_label"]} 生成高分辨率正面立绘{binfo["pause_note"]}'
                        set_step('generate', 'running', f'第 2 步：{gpu_hint}，请耐心等待…')
                for cmd in commands:
                    rec['logs'].append('$ psd_workflow.py ' + ' '.join(cmd))
                    with _LocalGpuGuard(not use_hf and not use_kaggle, rec, lambda m: rec['logs'].append(m)):
                        rc = self._run_subprocess_streaming(
                            [str(PYTHON_EXE), '-B', str(ROOT / 'tools/psd_workflow.py'), *cmd], env, rec
                        )
                    if rc != 0:
                        if rec.get('cancelled'):
                            rec['status'] = 'stopped'
                            return
                        if kind == 'generate':
                            set_step('generate', 'failed', '导入立绘失败，请查看下方日志。' if is_direct_mode else '生图步骤执行失败，请查看下方日志。')
                        rec['status'] = 'failed'
                        rec['error'] = rec['logs'][-1] if rec['logs'] else f'exit code {rc}'
                        return
                if rec.get('cancelled'):
                    rec['status'] = 'stopped'
                    return
                if kind == 'generate':
                    set_step('generate', 'done')
                    rec['phase'] = 'user_review'
                    if is_direct_mode:
                        set_step('user_review', 'pending', '✅ 正面立绘已导入完成：请检查画面无误后点击「✅ 满意，放行并自动完成拆层与绑定」。')
                        rec['logs'].append('[Studio] 正面立绘已导入完成，等待用户确认放行进入拆层。')
                    else:
                        set_step('user_review', 'pending', '✅ 正面立绘已生成：请检查画面，满意请点「✅ 满意，放行并自动完成拆层与绑定」；如需局部调整请填写修改意见后点击「✏️ 图像编辑」。')
                        rec['logs'].append('[Studio] 正面立绘已生成，等待用户人工确认放行或提出修改意见。')
                    rec['status'] = 'completed'
                    return
                if auto_chain_pipeline:
                    st = get_project_status(project)
                    if not st.get('waiting_user_approval'):
                        rec['logs'].append('[AutoAgent] 正面立绘已就绪，自动移交后台 Agent 接管拆层、Ultra-4K 升级与完整绑定…')
                        self._run_deepseek_autonomous_pipeline(project, rec, env)
                        return
                rec['step_detail'] = '✅ 立绘已就绪，请在上方确认画面后点击放行或使用「✏️ 图像编辑」。'
                rec['status'] = 'completed'
            except Exception as exc:
                rec['status'] = 'failed'
                rec['error'] = str(exc)
                rec['step_detail'] = f'任务异常中断：{exc}'
                rec['logs'].append(f'ERROR: {exc}')
            finally:
                if kind == 'generate' and use_hf and hf_mode not in ('hf_zerogpu', 'zerogpu', 'zero-a10g'):
                    try:
                        from hf_l40s_manager import QWEN_SPACE_ID, pause_space_now
                        pause_space_now(QWEN_SPACE_ID, log_fn=lambda m: rec['logs'].append(m))
                    except Exception:
                        pass
                rec['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
                _persist()

        threading.Thread(target=worker, daemon=True).start()
        return rec

    def _run_qwen_visual_qa_gate(self, project: str, rec: dict, env: dict, allow_auto_revise: bool = False, max_auto_revisions: int = 3):
        """After Qwen generates base_open, have multimodal deepseek-flash visually compare qwen.png
        against qwen_reference.png. If defects exist (missing hands, elongated legs, missing socks,
        hallucinated hat, non-frontal pose) and allow_auto_revise=True, automatically revise the
        prompt and regenerate up to max_auto_revisions times before entering SeeThrough split!
        """
        _, api_key, model = _get_agent_credentials()
        if not api_key:
            return
        run = _safe_project_dir(project)
        plan_p = run / 'raw/config/plan.json'
        if not plan_p.is_file():
            return
        plan_d = json.loads(plan_p.read_text(encoding='utf-8-sig'))
        if plan_d.get('gen_mode') == 'direct':
            return
        ref_img = run / 'raw/config/qwen_reference.png'
        cw, ch = plan_d.get('generation_canvas') or [960, 1664]
        rev_p = run / 'processed/config/review.json'
        rev_p.parent.mkdir(parents=True, exist_ok=True)
        revs = json.loads(rev_p.read_text(encoding='utf-8-sig')) if rev_p.is_file() else {}
        qa_history: list[dict] = list((revs.get('base_open') or {}).get('ds_qa_history') or [])

        rounds = (max_auto_revisions + 1) if allow_auto_revise else 1
        for r_idx in range(rounds):
            plan_d = json.loads(plan_p.read_text(encoding='utf-8-sig'))
            base_job = plan_d['jobs'][0]
            attempt = int(base_job.get('attempt', 1))
            gen_dir = run / 'raw/generated/base_open' / f'a{attempt:02d}'
            gen_img = gen_dir / 'qwen.png'
            qjson = gen_dir / 'qwen.json'
            if not gen_img.is_file():
                break
            qrec = json.loads(qjson.read_text(encoding='utf-8-sig')) if qjson.is_file() else {}
            rec['phase'] = 'qwen_qa'
            rec['logs'].append(f'[DeepSeek Vision QA] 正在对照参考图目视复核立绘 a{attempt:02d}/qwen.png (model={model})…')
            qa = review_qwen_image_with_ds(
                ref_image=ref_img if ref_img.is_file() else None,
                gen_image=gen_img,
                current_prompt=base_job.get('prompt', ''),
                canvas=(int(cw), int(ch)),
                project=run,
            )
            if not qa.get('ok'):
                rec['logs'].append(f'[DeepSeek Vision QA] 视觉复核调用异常（跳过自动返工）: {qa.get("error")}')
                break

            qa_entry = {
                'attempt': attempt,
                'sha256': qrec.get('output_sha256'),
                'passed': qa['passed'],
                'head_level': qa.get('head_level', True),
                'hands_visible': qa['hands_visible'],
                'proportions_ok': qa['proportions_ok'],
                'pose_frontal': qa['pose_frontal'],
                'outfit_faithful': qa['outfit_faithful'],
                'no_artifacts': qa['no_artifacts'],
                'issues': qa['issues'],
                'zoom_sheet': qa.get('zoom_sheet'),
                'reviewed_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            }
            qa_history.append(qa_entry)
            rec['logs'].append(
                f"[DeepSeek Vision QA] a{attempt:02d} 判定: passed={qa['passed']} | "
                f"head_level={qa.get('head_level')} hands={qa['hands_visible']} proportions={qa['proportions_ok']} "
                f"pose={qa['pose_frontal']} outfit={qa['outfit_faithful']} | "
                f"issues={qa['issues'] or '无'}"
            )
            revs['base_open'] = {
                **(revs.get('base_open') or {}),
                'status': 'accept' if qa['passed'] else ('accept' if (r_idx == rounds - 1 and allow_auto_revise) else 'reject'),
                'attempt': attempt,
                'image': str(gen_img.resolve()),
                'sha256': qrec.get('output_sha256'),
                'source': f'deepseek-vision-qa:{model}',
                'notes': 'DeepSeek 视觉复核通过' if qa['passed'] else ('自动返工上限后择优继续：' + '；'.join(qa['issues']) if (r_idx == rounds - 1 and allow_auto_revise) else '；'.join(qa['issues'])),
                'ds_visual_review': qa_entry,
                'ds_qa_history': qa_history,
                'reviewed_utc': qa_entry['reviewed_utc'],
            }
            rev_p.write_text(json.dumps(revs, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

            if qa['passed'] or not allow_auto_revise:
                break
            if r_idx >= rounds - 1:
                # Multiple attempts generated without an outright pass: let DS visually compare ALL attempts side-by-side and select the best one!
                cand_list = []
                for adir in sorted((run / 'raw/generated/base_open').glob('a*')):
                    if adir.name[1:].isdigit() and (adir / 'qwen.png').is_file():
                        cand_list.append((int(adir.name[1:]), adir / 'qwen.png'))
                if len(cand_list) > 1:
                    rec['logs'].append(f'[DeepSeek Vision QA] 已达自动返工轮次，将 {[f"a{a:02d}" for a, _ in cand_list]} 并排交给 {model} 择优评选…')
                    pick = select_best_qwen_attempt_with_ds(ref_img if ref_img.is_file() else None, cand_list, project=run)
                    best_att = int(pick.get('best_attempt') or attempt)
                    rec['logs'].append(f'[DeepSeek Vision QA] 最终择优结果: a{best_att:02d} ({pick.get("reason") or "综合最优"})')
                    if best_att != attempt:
                        plan_d['jobs'][0]['attempt'] = best_att
                        plan_p.write_text(json.dumps(plan_d, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                    best_dir = run / 'raw/generated/base_open' / f'a{best_att:02d}'
                    best_qjson = best_dir / 'qwen.json'
                    best_qrec = json.loads(best_qjson.read_text(encoding='utf-8-sig')) if best_qjson.is_file() else {}
                    revs['base_open'].update({
                        'status': 'accept',
                        'attempt': best_att,
                        'image': str((best_dir / 'qwen.png').resolve()),
                        'sha256': best_qrec.get('output_sha256'),
                        'notes': f'DeepSeek 并排择优选定 a{best_att:02d}：{pick.get("reason") or "综合最优"}',
                        'best_attempt_selection': pick,
                    })
                    rev_p.write_text(json.dumps(revs, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                break

            # Automatically revise prompt & regenerate next attempt via active backend
            issue_notes = '；'.join(qa['issues']) or '修正手部可见性、正常头身比与服饰还原'
            rec['step_detail'] = f'第 3 步：质检发现瑕疵（{issue_notes[:42]}…），自动修订提示词并重画 a{attempt + 1:02d}…'
            rec['logs'].append(f'[DeepSeek Vision QA] a{attempt:02d} 未达标（{issue_notes}），自动调用 revise-image 并重画 a{attempt + 1:02d}…')
            rc_rev = self._run_subprocess_streaming(
                [str(PYTHON_EXE), '-B', str(ROOT / 'tools/psd_workflow.py'), 'revise-image', '--run', str(run), '--notes', issue_notes],
                env,
                rec,
            )
            if rc_rev != 0:
                rec['logs'].append(f'[DeepSeek Vision QA] revise-image 失败 (rc={rc_rev})，保留当前立绘继续')
                break
            if qa.get('revised_prompt'):
                plan_d2 = json.loads(plan_p.read_text(encoding='utf-8-sig'))
                plan_d2['jobs'][0]['prompt'] = qa['revised_prompt']
                plan_d2['prompt_source'] = f'deepseek-vision-revise:{model}:a{attempt + 1:02d}'
                plan_p.write_text(json.dumps(plan_d2, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                (run / 'raw/config/base_open_prompt.txt').write_text(qa['revised_prompt'], encoding='utf-8')
                rec['logs'].append(f'[DeepSeek Vision QA] 已写入 DS 修订提示词 ({len(qa["revised_prompt"])} 字)，启动重新生图…')
            rec['phase'] = 'generate'
            rc_gen = self._run_subprocess_streaming(
                [str(PYTHON_EXE), '-B', str(ROOT / 'tools/psd_workflow.py'), 'generate', '--run', str(run), '--stage', 'base'],
                env,
                rec,
            )
            if rc_gen != 0:
                rec['logs'].append(f'[DeepSeek Vision QA] 重新生图失败 (rc={rc_gen})')
                raise RuntimeError(f'Auto-revision generation failed with exit code {rc_gen}')

    def _run_deepseek_autonomous_pipeline(
        self,
        project: str,
        rec: dict,
        env: dict,
        resume_from_checkpoints: bool = False,
    ):
        import importlib
        import auto_rig_pipeline as arp
        arp = importlib.reload(arp)

        run = _safe_project_dir(project)
        rec['kind'] = 'autopipe'
        if not any(s.get('id') == 'split' for s in (rec.get('steps') or [])):
            rec['steps'] = [
                {'id': 'split', 'label': 'SeeThrough 拆层', 'status': 'pending'},
                {'id': 'qa', 'label': 'Ultra-4K 升清修补', 'status': 'pending'},
                {'id': 'psd', 'label': '封装 4K PSD', 'status': 'pending'},
                {'id': 'rig', 'label': 'Cubism 原生绑定', 'status': 'pending'},
                {'id': 'verify', 'label': 'SDK 验收与预览', 'status': 'pending'},
            ]

        def _persist():
            try:
                p = _safe_project_dir(project) / 'processed/config/job_state.json'
                p.parent.mkdir(parents=True, exist_ok=True)
                snap = {
                    'job_id': rec.get('job_id'),
                    'project': project,
                    'kind': rec.get('kind'),
                    'status': rec.get('status'),
                    'phase': rec.get('phase'),
                    'step_detail': rec.get('step_detail'),
                    'steps': rec.get('steps') or [],
                    'started_ts': rec.get('started_ts'),
                    'updated_ts': time.time(),
                    'logs': (rec.get('logs') or [])[-120:],
                    'error': rec.get('error'),
                }
                p.write_text(json.dumps(snap, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            except Exception:
                pass

        def set_step(sid: str, status: str, detail: str | None = None):
            for s in rec['steps']:
                if s['id'] == sid:
                    s['status'] = status
            if detail:
                rec['step_detail'] = detail
            _persist()

        def log(msg: str):
            rec['logs'].append(msg)

        ckpt = detect_project_checkpoints(run)
        st = get_project_status(project)
        attempt = int(ckpt.get('attempt') or st.get('current_attempt', 1))
        hf_mode = (env.get('LIVE2D_HF_BACKEND') or os.environ.get('LIVE2D_HF_BACKEND') or 'local').strip().lower()
        binfo = describe_compute_backend(hf_mode)
        use_kaggle = binfo['is_kaggle']
        use_hf = binfo['is_hf']
        refine_backend = 'kaggle' if use_kaggle else ('hf' if use_hf else 'local')

        if resume_from_checkpoints:
            if ckpt.get('has_split'):
                set_step('split', 'done')
            if ckpt.get('has_ultra4k'):
                set_step('qa', 'done')
            if ckpt.get('has_psd'):
                set_step('psd', 'done')
            if ckpt.get('has_rig'):
                set_step('rig', 'done')
            if ckpt.get('has_verify'):
                set_step('verify', 'done')
            log(f'[Resume] 检测到断点状态：已完成={ckpt.get("completed_stages")}，将从「{ckpt.get("next_stage_label")}」继续…')

            # Fast deterministic resume for post-PSD / post-Rig checkpoints (zero redundant GPU/LLM work)
            if ckpt.get('has_rig') and ckpt.get('model3_path'):
                m3 = Path(ckpt['model3_path']).resolve()
                if not ckpt.get('has_verify'):
                    rec['phase'] = 'verify'
                    set_step('verify', 'running', '已复用已有绑定导出包，正在官方 Cubism WebGL2 SDK 中补做实拍验收…')
                    vres = arp.verify_runtime_sdk(m3, m3.parent.parent / 'sdk_verify_ds', log_fn=log)
                    if not vres.get('ok'):
                        set_step('verify', 'failed', f'SDK 验收未通过：{vres.get("load_errors") or vres.get("error")}')
                        rec['status'] = 'failed'
                        rec['error'] = str(vres.get('load_errors') or vres.get('error') or 'SDK verify failed')
                        return
                if self.on_model_ready:
                    self.on_model_ready(m3)
                rec['model3'] = str(m3)
                set_step('verify', 'done', '✅ 已从断点完成 SDK 验收并自动载入 Live2D 预览！')
                log(f'[Resume] 已载入最终模型: {m3.name}')
                rec['status'] = 'completed'
                return

            if ckpt.get('has_psd') and ckpt.get('materials_path'):
                mat_p = Path(ckpt['materials_path']).resolve()
                rec['phase'] = 'rig'
                set_step('rig', 'running', f'已复用断点 4K PSD ({mat_p.name})，正在直接从 Cubism 原生自动绑定继续…')
                rres = arp.run_cubism_native_rigging(run, mat_p, mouth_kind='normal', motion_level=10, log_fn=log)
                if rec.get('cancelled'):
                    rec['status'] = 'stopped'
                    return
                if not rres.get('ok') or not rres.get('model3'):
                    set_step('rig', 'failed', f'Cubism 绑定失败：{rres.get("error") or rres.get("stage")}')
                    rec['status'] = 'failed'
                    rec['error'] = str(rres.get('error') or rres.get('stage') or 'rigging failed')
                    return
                set_step('rig', 'done')
                m3 = Path(rres['model3']).resolve()
                rec['phase'] = 'verify'
                set_step('verify', 'running', '正在官方 Cubism WebGL2 SDK 中实播校验 8 组核心姿态…')
                vres = arp.verify_runtime_sdk(m3, m3.parent.parent / 'sdk_verify_ds', log_fn=log)
                if rec.get('cancelled'):
                    rec['status'] = 'stopped'
                    return
                if not vres.get('ok'):
                    set_step('verify', 'failed', f'SDK 验收未通过：{vres.get("load_errors") or vres.get("error")}')
                    rec['status'] = 'failed'
                    rec['error'] = str(vres.get('load_errors') or vres.get('error') or 'SDK verify failed')
                    return
                if self.on_model_ready:
                    self.on_model_ready(m3)
                rec['model3'] = str(m3)
                set_step('verify', 'done', '✅ 已从断点完成 Cubism 绑定与 SDK 验收，模型已自动载入预览！')
                log(f'[Resume] 断点续跑全部完成，已载入预览: {m3.name}')
                rec['status'] = 'completed'
                return

        api_base, api_key, model = _get_agent_credentials()
        if not api_key:
            rec['status'] = 'failed'
            rec['error'] = '未配置 LIVE2D_AGENT_API_KEY：请先在左侧「0. 环境配置 (.env)」填写 DeepSeek API Key 并保存后重试。'
            log('[DeepSeek Agent] ' + rec['error'])
            return

        log(f'[DeepSeek Agent] 启动 Ultra-4K 全自动制作闭环 (model={model}, project={project}, attempt=a{attempt:02d}, backend={binfo["short_label"]} [{binfo["display_label"]}], resume={resume_from_checkpoints})')

        ckpt_hint = ''
        if resume_from_checkpoints and ckpt.get('completed_stages'):
            ckpt_hint = (
                f"\n【断点续跑状态】磁盘已存在以下已完成产物，严禁重跑已完成步骤，请直接从「{ckpt.get('next_stage_label')}」继续："
                f" has_split={ckpt.get('has_split')}, has_ultra4k={ckpt.get('has_ultra4k')},"
                f" has_psd={ckpt.get('has_psd')} (materials={ckpt.get('materials_path')}),"
                f" has_rig={ckpt.get('has_rig')} (model3={ckpt.get('model3_path')})。"
            )

        messages: list[dict] = [
            {'role': 'system', 'content': build_agent_system_prompt(hf_mode)},
            {
                'role': 'user',
                'content': (
                    f"项目名称：{project}，当前立绘版本：a{attempt:02d}，推理后端：{binfo['display_label']}，"
                    f"是否已拆层：{bool(ckpt.get('has_split') or st.get('split_completed'))}，是否已 Ultra-4K 升清：{bool(ckpt.get('has_ultra4k'))}。"
                    f"{ckpt_hint}\n"
                    f"请自主调用工具完成剩余步骤（拆层、质检与方案1 Ultra-4K 3840×3840 升级、封装 PSD、Cubism 原生完整绑定、官方 SDK 校验并载入预览）。"
                ),
            },
        ]
        trace: list[dict] = []
        finished_preview = False

        try:
            for turn in range(1, 20):
                if rec.get('cancelled'):
                    rec['status'] = 'stopped'
                    return
                log(f'[DeepSeek Agent] Turn {turn}: 请求 {model} 决策…')
                resp = _call_deepseek_chat(messages, AGENT_TOOLS, api_base, api_key, model, project=run, stage=f'agent_turn_{turn}')
                choice = (resp.get('choices') or [{}])[0]
                msg = choice.get('message') or {}
                content = (msg.get('content') or '').strip()
                tool_calls = msg.get('tool_calls') or []
                if content:
                    log(f'[DeepSeek] {content}')
                messages.append(msg)
                trace.append({'turn': turn, 'assistant': content, 'tool_calls': tool_calls})

                if not tool_calls:
                    if finished_preview:
                        rec['status'] = 'completed'
                    else:
                        rec['status'] = 'failed'
                        rec['error'] = content or 'DeepSeek Agent 提前结束但未完成预览载入'
                    break

                pending_visuals: list[tuple[str, Path]] = []
                for tc in tool_calls:
                    fn_name = (tc.get('function') or {}).get('name', '')
                    raw_args = (tc.get('function') or {}).get('arguments') or '{}'
                    try:
                        fn_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except Exception:
                        fn_args = {}
                    log(f'[DeepSeek -> Tool] {fn_name}({json.dumps(fn_args, ensure_ascii=False)})')

                    try:
                        if fn_name == 'run_seethrough_split':
                            split_check = detect_project_checkpoints(run)
                            if resume_from_checkpoints and split_check.get('has_split'):
                                log('[Resume] 检测到 SeeThrough 拆层产物已存在，直接跳过重跑并复用断点！')
                                set_step('split', 'done')
                                tool_res = {'ok': True, 'attempt': attempt, 'split_completed': True, 'reused_checkpoint': True}
                            else:
                                rec['phase'] = 'split'
                                set_step('split', 'running', '正在启动 GPU 执行 SeeThrough 原生全身拆层…')
                                plan_p = run / 'raw/config/plan.json'
                                plan_d = json.loads(plan_p.read_text(encoding='utf-8-sig'))
                                if not plan_d.get('require_user_approval', False):
                                    qjson = run / 'raw/generated/base_open' / f'a{attempt:02d}/qwen.json'
                                    if qjson.is_file():
                                        qrec = json.loads(qjson.read_text(encoding='utf-8-sig'))
                                        rev_p = run / 'processed/config/review.json'
                                        rev_p.parent.mkdir(parents=True, exist_ok=True)
                                        revs = json.loads(rev_p.read_text(encoding='utf-8-sig')) if rev_p.is_file() else {}
                                        cur_r = revs.get('base_open') or {}
                                        if cur_r.get('status') != 'accept' or cur_r.get('sha256') != qrec.get('output_sha256'):
                                            revs['base_open'] = {
                                                'status': 'accept',
                                                'attempt': attempt,
                                                'image': str((run / 'raw/generated/base_open' / f'a{attempt:02d}/qwen.png').resolve()),
                                                'sha256': qrec.get('output_sha256'),
                                                'source': 'web_studio_default_mode',
                                                'notes': '小白默认单图直通模式自动放行进入 SeeThrough 拆层',
                                                'reviewed_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                            }
                                            rev_p.write_text(json.dumps(revs, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                                split_env = dict(env)
                                if use_hf:
                                    # Keep L40S warm across split -> upgrade_split_to_ultra4k (/refine_head), then pause immediately!
                                    split_env['LIVE2D_HF_KEEP_WARM'] = '1'
                                with _LocalGpuGuard(not use_hf and not use_kaggle, rec, log):
                                    rc = self._run_subprocess_streaming(
                                        [str(PYTHON_EXE), '-B', str(ROOT / 'tools/psd_workflow.py'), 'split', '--run', str(run)],
                                        split_env,
                                        rec,
                                    )
                                if rc == 0:
                                    set_step('split', 'done')
                                    tool_res = {'ok': True, 'attempt': attempt, 'split_completed': True}
                                else:
                                    set_step('split', 'failed')
                                    tool_res = {'ok': False, 'error': rec['logs'][-1] if rec['logs'] else f'split exit {rc}'}

                        elif fn_name == 'inspect_split_layers':
                            rec['phase'] = 'qa'
                            set_step('split', 'done')
                            set_step('qa', 'running', '正在检查拆层完整性、头皮越界与帽子/头饰裁切情况…')
                            tool_res = arp.inspect_split_layers(run, attempt)
                            if tool_res.get('qa_sheet') and Path(tool_res['qa_sheet']).is_file():
                                pending_visuals.append(('拆层 8 格视觉对照图（请亲眼对比第 1 格原图、第 2 格 reconstruction、第 3 格漏件热力图以及 face、前后发、headwear、bottomwear）', Path(tool_res['qa_sheet'])))

                        elif fn_name == 'run_fix_face_scalp':
                            rec['phase'] = 'qa'
                            set_step('qa', 'running')
                            tool_res = arp.run_fix_face_scalp(run, attempt, log_fn=log)

                        elif fn_name == 'run_refine_head_hat':
                            rec['phase'] = 'qa'
                            set_step('qa', 'running')
                            with _LocalGpuGuard(refine_backend == 'local', rec, log):
                                tool_res = arp.run_refine_head_hat(
                                    run,
                                    attempt,
                                    crop_xyxy=fn_args.get('crop_xyxy') or [0, 0, 1376, 960],
                                    headwear_prompt=fn_args.get('headwear_prompt', ''),
                                    split_lining=bool(fn_args.get('split_lining', False)),
                                    backend=refine_backend,
                                    env=env,
                                    log_fn=log,
                                )

                        elif fn_name == 'upgrade_split_to_ultra4k':
                            u4k_check = detect_project_checkpoints(run)
                            if resume_from_checkpoints and u4k_check.get('has_ultra4k') and not (fn_args.get('headwear_prompt') or '').strip():
                                log('[Resume] 检测到 3840×3840 Ultra-4K 升清产物已存在，直接复用断点！')
                                set_step('qa', 'done')
                                tool_res = {'ok': True, 'out_dir': u4k_check.get('hires_dir'), 'reused_checkpoint': True}
                            else:
                                rec['phase'] = 'qa'
                                set_step('qa', 'running', f'正在使用 {binfo["short_label"]} 提取原生 1280 头部并执行纯 CPU Ultra-4K (3840×3840) 升清{binfo["pause_note"]}…')
                                keep_hf_warm = bool(env.get('LIVE2D_BATCH_KEEP_WARM') == '1')
                                with _LocalGpuGuard(refine_backend == 'local', rec, log):
                                    tool_res = arp.upgrade_split_ultra4k(
                                        run,
                                        attempt,
                                        crop_xyxy=fn_args.get('crop_xyxy'),
                                        headwear_prompt=fn_args.get('headwear_prompt', ''),
                                        split_lining=bool(fn_args.get('split_lining', False)),
                                        canvas_size=3840,
                                        backend=refine_backend,
                                        device=os.environ.get('LIVE2D_HIRES_DEVICE', 'cpu'),
                                        pause_hf_after_refine=(binfo['is_paid_dedicated'] and not keep_hf_warm),
                                        env=env,
                                        log_fn=log,
                                    )

                        elif fn_name == 'build_psd_and_materials':
                            rec['phase'] = 'psd'
                            if binfo['is_paid_dedicated'] and env.get('LIVE2D_BATCH_KEEP_WARM') != '1':
                                try:
                                    from hf_l40s_manager import SEETHROUGH_SPACE_ID, pause_space_now
                                    pause_space_now(SEETHROUGH_SPACE_ID, log_fn=log)
                                except Exception:
                                    pass
                            set_step('qa', 'done')
                            set_step('psd', 'running', '正在封装 4K 分层 PSD（自动补齐完整椭圆眼球、按深度拆分围巾与鞋袜前后缘）…')
                            tool_res = arp.build_psd_and_materials(
                                run,
                                attempt,
                                hair_layout=fn_args.get('hair_layout', 'rear_curtain'),
                                neckwear_kind=fn_args.get('neckwear_kind', 'none'),
                                use_trimmed_face=bool(fn_args.get('use_trimmed_face', True)),
                                use_refined_headwear=bool(fn_args.get('use_refined_headwear', False)),
                                split_hat_lining=bool(fn_args.get('split_hat_lining', False)),
                                observation=fn_args.get('observation', ''),
                                log_fn=log,
                            )
                            if tool_res.get('ok'):
                                set_step('psd', 'done')
                            else:
                                set_step('psd', 'failed')

                        elif fn_name == 'run_cubism_native_rigging':
                            rec['phase'] = 'rig'
                            set_step('rig', 'running', '正在本机 Cubism 5.3 执行全流程原生绑定（面部九点转向、眨眼、嘴部、2-Bone 腿部 IK 与 3 节点物理）…')
                            mat_p = Path(fn_args['materials_path'])
                            tool_res = arp.run_cubism_native_rigging(
                                run,
                                mat_p,
                                mouth_kind=fn_args.get('mouth_kind', 'normal'),
                                motion_level=int(fn_args.get('motion_level', 10)),
                                log_fn=log,
                            )
                            if tool_res.get('ok'):
                                set_step('rig', 'done')
                            else:
                                set_step('rig', 'failed')

                        elif fn_name == 'verify_runtime_sdk':
                            rec['phase'] = 'verify'
                            set_step('verify', 'running', '正在官方 Cubism WebGL2 SDK 中实播校验 8 组核心姿态并视觉复核…')
                            m3 = Path(fn_args['model3_path'])
                            tool_res = arp.verify_runtime_sdk(m3, m3.parent.parent / 'sdk_verify_ds', log_fn=log)
                            if tool_res.get('verify_sheet') and Path(tool_res['verify_sheet']).is_file():
                                pending_visuals.append(('官方 Cubism WebGL2 SDK 8 姿态实拍图（请亲眼验收转头、眨眼、张嘴与头饰/头发）', Path(tool_res['verify_sheet'])))

                        elif fn_name == 'finish_and_load_preview':
                            m3 = Path(fn_args['model3_path']).resolve()
                            if not m3.is_file():
                                tool_res = {'ok': False, 'error': f'model3 not found: {m3}'}
                            else:
                                if self.on_model_ready:
                                    self.on_model_ready(m3)
                                set_step('verify', 'done', '✅ 全流程完成！Ultra-4K Live2D 模型已自动载入预览页，可前往体验。')
                                finished_preview = True
                                rec['model3'] = str(m3)
                                rec['summary'] = fn_args.get('summary', '')
                                log(f'[DeepSeek Agent] 已自动载入预览模型: {m3.name}')
                                tool_res = {'ok': True, 'loaded_in_preview': str(m3)}
                        else:
                            tool_res = {'ok': False, 'error': f'Unknown tool: {fn_name}'}
                    except Exception as exc:
                        tool_res = {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
                        log(f'[Tool Error] {fn_name}: {tool_res["error"]}')

                    res_str = json.dumps(tool_res, ensure_ascii=False)
                    if len(res_str) > 6000:
                        res_str = res_str[:6000] + '...(truncated)'
                    messages.append({
                        'role': 'tool',
                        'tool_call_id': tc['id'],
                        'name': fn_name,
                        'content': res_str,
                    })
                    trace.append({'turn': turn, 'tool': fn_name, 'result': tool_res})

                # Feed visual contact sheets directly to multimodal deepseek-flash right after tool responses!
                if pending_visuals and not finished_preview:
                    v_content: list[dict] = []
                    for caption, vpath in pending_visuals:
                        v_content.append({'type': 'text', 'text': caption})
                        v_content.append({'type': 'image_url', 'image_url': {'url': _encode_image_data_url(vpath, max_side=896)}})
                        log(f'[DeepSeek Vision] 已将实拍图发送给 {model} 视觉复核: {vpath.name}')
                    messages.append({'role': 'user', 'content': v_content})

                # Persist trace after every turn
                trace_path = run / 'processed/config/ds_agent_trace.json'
                trace_path.parent.mkdir(parents=True, exist_ok=True)
                trace_path.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

                if finished_preview:
                    rec['status'] = 'completed'
                    break
        finally:
            if binfo['is_paid_dedicated'] and env.get('LIVE2D_BATCH_KEEP_WARM') != '1':
                try:
                    from hf_l40s_manager import QWEN_SPACE_ID, SEETHROUGH_SPACE_ID, pause_space_now
                    pause_space_now(SEETHROUGH_SPACE_ID, log_fn=log)
                    pause_space_now(QWEN_SPACE_ID, log_fn=log)
                except Exception:
                    pass

        if rec['status'] == 'running':
            rec['status'] = 'completed' if finished_preview else 'failed'
            if not finished_preview:
                rec['error'] = 'DeepSeek Agent 达到最大轮次仍未完成最终预览载入'

    def _persist_job_state(self, project: str, rec: dict) -> None:
        try:
            p = _safe_project_dir(project) / 'processed/config/job_state.json'
            p.parent.mkdir(parents=True, exist_ok=True)
            snap = {
                'job_id': rec.get('job_id'),
                'project': project,
                'kind': rec.get('kind'),
                'status': rec.get('status'),
                'phase': rec.get('phase'),
                'step_detail': rec.get('step_detail'),
                'steps': rec.get('steps') or [],
                'started_ts': rec.get('started_ts'),
                'updated_ts': time.time(),
                'logs': (rec.get('logs') or [])[-120:],
                'error': rec.get('error'),
            }
            p.write_text(json.dumps(snap, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        except Exception:
            pass

    def start_autonomous_pipeline(
        self,
        project: str,
        extra_env: dict | None = None,
        resume_from_checkpoints: bool = False,
    ) -> dict:
        """Triggered automatically right after user approves the generated image (or resumed from checkpoints)."""
        existing = self.get_active_job_for_project(project)
        if existing:
            return existing
        job_id = f'autopipe_{int(time.time())}_{len(self.jobs) + 1}'
        ckpt = detect_project_checkpoints(project) if resume_from_checkpoints else {}
        init_steps = [
            {'id': 'split', 'label': 'SeeThrough 原生拆层', 'status': 'done' if ckpt.get('has_split') else 'pending'},
            {'id': 'qa', 'label': 'Ultra-4K 升清与质检修补', 'status': 'done' if ckpt.get('has_ultra4k') else 'pending'},
            {'id': 'psd', 'label': '封装 4K PSD 与材料表', 'status': 'done' if ckpt.get('has_psd') else 'pending'},
            {'id': 'rig', 'label': 'Cubism 原生全流程绑定', 'status': 'done' if ckpt.get('has_rig') else 'pending'},
            {'id': 'verify', 'label': '官方 SDK 验收与载入预览', 'status': 'done' if ckpt.get('has_verify') else 'pending'},
        ]
        detail_msg = (
            f'正在从断点「{ckpt.get("next_stage_label")}」继续执行（已自动跳过已完成步骤）…'
            if resume_from_checkpoints and ckpt.get('next_stage_label')
            else '正在启动后台自动拆层、Ultra-4K 升清与 Cubism 绑定闭环…'
        )
        rec = {
            'job_id': job_id,
            'kind': 'autopipe',
            'project': project,
            'status': 'running',
            'phase': ckpt.get('next_stage') if resume_from_checkpoints else 'split',
            'step_detail': detail_msg,
            'steps': init_steps,
            'logs': [],
            'started_ts': time.time(),
            'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'finished_utc': None,
            'error': None,
        }
        with self._lock:
            self.jobs[job_id] = rec
        self._persist_job_state(project, rec)

        def worker():
            env = os.environ.copy()
            if extra_env:
                env.update({k: str(v) for k, v in extra_env.items() if v is not None})
            try:
                self._run_deepseek_autonomous_pipeline(project, rec, env, resume_from_checkpoints=resume_from_checkpoints)
            except Exception as exc:
                rec['status'] = 'failed'
                rec['error'] = str(exc)
                rec['logs'].append(f'ERROR: {exc}')
            finally:
                rec['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
                self._persist_job_state(project, rec)

        threading.Thread(target=worker, daemon=True).start()
        return rec

    def get_active_job_for_project(self, project: str) -> dict | None:
        with self._lock:
            for j in reversed(list(self.jobs.values())):
                if j.get('project') == project and j.get('status') == 'running':
                    out = dict(j)
                    out['logs'] = list(j['logs'][-200:])
                    return out
        return None

    def list_jobs(self, project: str | None = None, active_only: bool = False) -> list[dict]:
        with self._lock:
            items = []
            for j in reversed(list(self.jobs.values())):
                if project and j.get('project') != project:
                    continue
                if active_only and j.get('status') != 'running':
                    continue
                items.append({
                    'job_id': j.get('job_id'),
                    'project': j.get('project'),
                    'kind': j.get('kind'),
                    'status': j.get('status'),
                    'phase': j.get('phase'),
                    'step_detail': j.get('step_detail'),
                    'steps': j.get('steps') or [],
                    'started_ts': j.get('started_ts'),
                    'finished_utc': j.get('finished_utc'),
                    'error': j.get('error'),
                })
        return items[:30]

    def start_resume_pipeline(
        self,
        project: str,
        extra_env: dict | None = None,
        attempt: int | None = None,
    ) -> dict:
        """Resume a project seamlessly: re-attach if still running, or continue from exact disk checkpoint."""
        existing = self.get_active_job_for_project(project)
        if existing:
            return {'ok': True, 'reattached': True, 'project': project, 'job_id': existing['job_id'], 'job': existing}

        run = _safe_project_dir(project)
        ckpt = detect_project_checkpoints(run)
        if not ckpt.get('exists'):
            return {'ok': False, 'error': f'项目不存在或缺少 plan.json: {project}'}

        nxt = ckpt.get('next_stage')
        if nxt == 'completed':
            m3 = ckpt.get('model3_path')
            if m3 and Path(m3).is_file() and self.on_model_ready:
                self.on_model_ready(Path(m3))
            return {
                'ok': True,
                'already_completed': True,
                'project': project,
                'model3': m3,
                'checkpoints': ckpt,
            }

        if nxt == 'generate':
            plan_d = json.loads((run / 'raw/config/plan.json').read_text(encoding='utf-8-sig'))
            gen_mode = plan_d.get('gen_mode') or 'default'
            cur_prompt = ((plan_d.get('jobs') or [{}])[0].get('prompt') or '')
            compose_opts = None
            if gen_mode != 'direct' and not plan_d.get('prompt_source') and '角色自定义设计要求：' not in cur_prompt:
                ref_img = run / 'raw/config/qwen_reference.png'
                compose_opts = {'input_path': str(ref_img) if ref_img.is_file() else '', 'user_notes': ''}
            job = self.start_async(
                'generate',
                project,
                [['generate', '--run', str(run), '--stage', 'base']],
                extra_env=extra_env,
                auto_chain_pipeline=False,
                compose_prompt_opts=compose_opts,
            )
            return {'ok': True, 'project': project, 'job_id': job['job_id'], 'resumed_from': nxt, 'checkpoints': ckpt}

        if nxt == 'user_review':
            app_args = ['approve-image', '--run', str(run), '--notes', '用户从断点继续，确认放行进入拆层']
            use_att = attempt or ckpt.get('attempt')
            if use_att:
                app_args += ['--attempt', str(int(use_att))]
            r = self.run_sync(app_args)
            if not r['ok']:
                return {'ok': False, 'error': r['stderr'] or r['stdout']}

        job = self.start_autonomous_pipeline(project, extra_env=extra_env, resume_from_checkpoints=True)
        return {'ok': True, 'project': project, 'job_id': job['job_id'], 'resumed_from': nxt, 'checkpoints': ckpt}

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            j = self.jobs.get(job_id)
            if not j:
                return None
            out = dict(j)
            out['logs'] = list(j['logs'][-200:])
        try:
            if out.get('project'):
                out['token_usage'] = read_project_token_usage(out['project'])
        except Exception:
            pass
        return out


class BatchQueueManager:
    """Serial multi-character direct-import queue with auto-approve and compute fallback policy."""

    VALID_POLICIES = (
        'zerogpu_fallback_local',
        'zerogpu_wait_reset',
        'local_only',
        'hf_l40s_batch',
        'kaggle_only',
    )

    def __init__(self, runner: JobRunner, on_model_ready=None):
        self.runner = runner
        self.on_model_ready = on_model_ready
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.state: dict = self._empty_state()

    @staticmethod
    def _empty_state() -> dict:
        return {
            'active': False,
            'batch_id': None,
            'status': 'idle',
            'policy': 'zerogpu_fallback_local',
            'auto_approve': True,
            'vram_min_gb': 8.0,
            'total': 0,
            'done': 0,
            'failed': 0,
            'current_index': -1,
            'active_backend': None,
            'active_backend_label': '',
            'waiting_reason': '',
            'fallback_events': [],
            'items': [],
            'logs': [],
            'started_ts': None,
            'finished_ts': None,
        }

    def _log(self, msg: str) -> None:
        ts = time.strftime('%H:%M:%S')
        with self._lock:
            self.state['logs'].append(f'[{ts}] {msg}')
            if len(self.state['logs']) > 300:
                self.state['logs'] = self.state['logs'][-300:]

    def _allocate_project_name(self, raw_name: str, index: int) -> str:
        import re as _re
        stem = Path(raw_name).stem if raw_name else f'batch_{index + 1:02d}'
        safe_base = _re.sub(r'[^A-Za-z0-9_-]+', '_', stem).strip('_-')[:44] or f'batch_{index + 1:02d}'
        cand = safe_base
        if (WORKSPACE / cand).exists():
            for idx in range(2, 200):
                c2 = f'{safe_base}_{idx:02d}'
                if not (WORKSPACE / c2).exists():
                    return c2
            return f'{safe_base}_{time.strftime("%H%M%S")}'
        return cand

    def _check_zerogpu_available(self) -> tuple[bool, str]:
        try:
            from hf_l40s_manager import get_zerogpu_quota
            q = get_zerogpu_quota()
            if not q.get('ok'):
                return False, str(q.get('error') or 'ZeroGPU 额度查询失败')
            if q.get('is_exhausted') or float(q.get('current_minutes') or 0) <= 0.5:
                reset_s = q.get('resets_at') or ''
                return False, f"ZeroGPU 剩余额度不足 ({q.get('current_minutes', 0)}m){(' · 重置 ' + reset_s) if reset_s else ''}"
            return True, f"ZeroGPU 剩余 {q.get('current_minutes')} / {q.get('base_minutes')} 分钟"
        except Exception as exc:
            return False, f'ZeroGPU 额度检测异常: {exc}'

    def _select_backend_for_item(self, policy: str, vram_min_gb: float, item_label: str) -> str | None:
        """Choose backend per policy, sleeping cleanly if waiting for VRAM or ZeroGPU quota reset."""
        if policy == 'hf_l40s_batch':
            return 'hf_l40s'
        if policy == 'kaggle_only':
            return 'kaggle'

        while not self._cancel_event.is_set():
            if policy == 'local_only':
                gpu = query_local_gpu_vram_gb()
                if not gpu.get('ok') or gpu['free_gb'] >= vram_min_gb:
                    with self._lock:
                        self.state['waiting_reason'] = ''
                    return 'local'
                reason = f"本机显存不足 ({gpu['free_gb']:.1f}GB / 需 {vram_min_gb:.1f}GB)，等待释放后处理 {item_label}…"
                with self._lock:
                    self.state['waiting_reason'] = reason
                self._log(f'[显存门禁] {reason}')
                self._cancel_event.wait(20)
                continue

            # ZeroGPU primary policies
            zg_ok, zg_msg = self._check_zerogpu_available()
            if zg_ok:
                with self._lock:
                    self.state['waiting_reason'] = ''
                self._log(f'[算力策略] 选用 HF ZeroGPU ({zg_msg})')
                return 'hf_zerogpu'

            if policy == 'zerogpu_fallback_local':
                gpu = query_local_gpu_vram_gb()
                if gpu.get('ok') and gpu['free_gb'] >= vram_min_gb:
                    ev = f'{item_label}: {zg_msg} → 自动回退本机 GPU ({gpu["name"]}, 空闲 {gpu["free_gb"]:.1f}GB)'
                    with self._lock:
                        self.state['waiting_reason'] = ''
                        self.state['fallback_events'].append(ev)
                    self._log(f'[自动回退] {ev}')
                    return 'local'
                gpu_info = f'{gpu["free_gb"]:.1f}GB / 需 {vram_min_gb:.1f}GB' if gpu.get('ok') else '无可用本机 NVIDIA GPU'
                reason = f'{zg_msg} 且本机显存门禁未通过 ({gpu_info})，休眠 30s 后重试…'
                with self._lock:
                    self.state['waiting_reason'] = reason
                self._log(f'[休眠等待] {reason}')
                self._cancel_event.wait(30)
                continue

            if policy == 'zerogpu_wait_reset':
                reason = f'{zg_msg}，策略为休眠等待配额重置，30s 后复检…'
                with self._lock:
                    self.state['waiting_reason'] = reason
                self._log(f'[休眠等待] {reason}')
                self._cancel_event.wait(30)
                continue

            return 'local'
        return None

    def start_batch(
        self,
        items: list[dict],
        *,
        auto_approve: bool = True,
        compute_policy: str = 'zerogpu_fallback_local',
        vram_min_gb: float = 8.0,
    ) -> dict:
        if not items:
            return {'ok': False, 'error': '请至少添加 1 张正面立绘再启动批量队列'}
        policy = compute_policy if compute_policy in self.VALID_POLICIES else 'zerogpu_fallback_local'
        vram_gb = max(0.0, float(vram_min_gb or 0.0))

        with self._lock:
            if self.state.get('active'):
                return {'ok': False, 'error': '当前已有批量队列正在运行，请先等待完成或停止后再新建'}
            batch_id = f'batch_{time.strftime("%Y%m%d_%H%M%S")}'
            queue_items = []
            for idx, it in enumerate(items):
                fpath = str(it.get('path') or '').strip()
                fname = str(it.get('filename') or Path(fpath).name or f'char_{idx + 1:02d}.png')
                if not fpath or not Path(fpath).is_file():
                    return {'ok': False, 'error': f'找不到已上传文件: {fname}'}
                proj = self._allocate_project_name(str(it.get('project') or fname), idx)
                queue_items.append({
                    'index': idx,
                    'filename': fname,
                    'input_path': fpath,
                    'project': proj,
                    'status': 'queued',
                    'phase': 'queued',
                    'backend': None,
                    'job_id': None,
                    'model3': None,
                    'error': None,
                    'detail': '等待排队执行',
                })
            self._cancel_event.clear()
            self.state = {
                'active': True,
                'batch_id': batch_id,
                'status': 'running',
                'policy': policy,
                'auto_approve': bool(auto_approve),
                'vram_min_gb': vram_gb,
                'total': len(queue_items),
                'done': 0,
                'failed': 0,
                'current_index': 0,
                'active_backend': None,
                'active_backend_label': '',
                'waiting_reason': '',
                'fallback_events': [],
                'items': queue_items,
                'logs': [],
                'started_ts': time.time(),
                'finished_ts': None,
            }

        self._log(
            f'启动批量直导队列 {batch_id}：共 {len(queue_items)} 张立绘 · '
            f'自动放行={"开启" if auto_approve else "关闭(仅导入)"} · 算力策略={policy} · 显存门禁={vram_gb:.1f}GB'
        )
        t = threading.Thread(target=self._run_worker, daemon=True)
        self._thread = t
        t.start()
        return {'ok': True, 'batch_id': batch_id, 'status': self.get_status()}

    def _wait_job(self, job_id: str, item: dict) -> dict | None:
        while not self._cancel_event.is_set():
            j = self.runner.get(job_id)
            if not j:
                return None
            with self._lock:
                item['phase'] = j.get('phase') or item['phase']
                if j.get('step_detail'):
                    item['detail'] = j['step_detail']
            if j.get('status') != 'running':
                return j
            self._cancel_event.wait(1.5)
        self.runner.cancel_job(job_id=job_id, project=item.get('project'))
        return self.runner.get(job_id)

    def _run_worker(self) -> None:
        policy = self.state['policy']
        auto_approve = self.state['auto_approve']
        vram_min_gb = float(self.state['vram_min_gb'])
        try:
            items = self.state['items']
            for idx, item in enumerate(items):
                if self._cancel_event.is_set():
                    with self._lock:
                        item['status'] = 'cancelled'
                        item['detail'] = '队列已取消'
                    continue

                with self._lock:
                    self.state['current_index'] = idx
                    item['status'] = 'running'
                    item['phase'] = 'create'
                    item['detail'] = '正在创建直导项目…'

                proj = item['project']
                self._log(f'[{idx + 1}/{len(items)}] 开始处理 {item["filename"]} -> 项目 {proj}')

                # Step 1: Create project in direct mode
                create_args = [
                    'new',
                    '--project', proj,
                    '--gen-mode', 'direct',
                    '--provider', 'direct',
                    '--provider-config', str(active_providers_file()),
                    '--input', item['input_path'],
                ]
                create_args.append('--no-user-approval' if auto_approve else '--require-user-approval')
                r_new = self.runner.run_sync(create_args)
                if not r_new['ok']:
                    err = r_new['stderr'] or r_new['stdout'] or '创建项目失败'
                    with self._lock:
                        item['status'] = 'failed'
                        item['error'] = err
                        item['detail'] = f'创建失败: {err[:120]}'
                        self.state['failed'] += 1
                    self._log(f'[{idx + 1}/{len(items)}] ❌ 创建项目失败: {err}')
                    continue

                # Step 2: Import direct front portrait into a01/qwen.png
                with self._lock:
                    item['phase'] = 'import'
                    item['detail'] = '正在导入正面立绘…'
                r_imp = self.runner.run_sync(['generate', '--run', str(WORKSPACE / proj), '--stage', 'base'])
                if not r_imp['ok']:
                    err = r_imp['stderr'] or r_imp['stdout'] or '导入立绘失败'
                    with self._lock:
                        item['status'] = 'failed'
                        item['error'] = err
                        item['detail'] = f'导入失败: {err[:120]}'
                        self.state['failed'] += 1
                    self._log(f'[{idx + 1}/{len(items)}] ❌ 导入立绘失败: {err}')
                    continue

                if not auto_approve:
                    with self._lock:
                        item['status'] = 'done'
                        item['phase'] = 'user_review'
                        item['detail'] = '✅ 已导入待人工确认（可在工作台切换该项目放行）'
                        self.state['done'] += 1
                    self._log(f'[{idx + 1}/{len(items)}] ✅ 已导入 {proj}（自动放行已关闭，等待人工确认）')
                    continue

                # Step 3: Auto-approve and run full pipeline with compute fallback retry
                r_app = self.runner.run_sync([
                    'approve-image',
                    '--run', str(WORKSPACE / proj),
                    '--notes', '批量直导队列自动放行进入拆层与绑定',
                ])
                if not r_app['ok']:
                    err = r_app['stderr'] or r_app['stdout'] or '自动放行失败'
                    with self._lock:
                        item['status'] = 'failed'
                        item['error'] = err
                        item['detail'] = f'放行失败: {err[:120]}'
                        self.state['failed'] += 1
                    self._log(f'[{idx + 1}/{len(items)}] ❌ 自动放行失败: {err}')
                    continue

                # Up to 2 attempts if ZeroGPU quota expires mid-run and policy allows local fallback
                success = False
                last_err = ''
                for attempt_try in range(2):
                    if self._cancel_event.is_set():
                        break
                    backend = self._select_backend_for_item(policy, vram_min_gb, proj)
                    if not backend:
                        break
                    binfo = describe_compute_backend(backend)
                    with self._lock:
                        self.state['active_backend'] = backend
                        self.state['active_backend_label'] = binfo['short_label']
                        item['backend'] = binfo['short_label']
                        item['detail'] = f'使用 {binfo["short_label"]} 执行拆层、Ultra-4K 升清与 Cubism 自动绑定…'

                    extra_env = {'LIVE2D_HF_BACKEND': backend}
                    if policy == 'hf_l40s_batch':
                        extra_env['LIVE2D_BATCH_KEEP_WARM'] = '1'
                    job = self.runner.start_autonomous_pipeline(
                        proj,
                        extra_env=extra_env,
                        resume_from_checkpoints=(attempt_try > 0),
                    )
                    with self._lock:
                        item['job_id'] = job['job_id']
                    final_j = self._wait_job(job['job_id'], item)
                    if self._cancel_event.is_set():
                        break
                    if final_j and final_j.get('status') == 'completed':
                        m3 = final_j.get('model3') or (detect_project_checkpoints(proj).get('model3_path'))
                        with self._lock:
                            item['status'] = 'done'
                            item['phase'] = 'completed'
                            item['model3'] = m3
                            item['detail'] = f'✅ 已完成 ({binfo["short_label"]})'
                            self.state['done'] += 1
                        self._log(f'[{idx + 1}/{len(items)}] ✅ {proj} 全流程完成 ({binfo["short_label"]})')
                        success = True
                        break

                    last_err = (final_j or {}).get('error') or '管线执行失败'
                    err_low = last_err.lower()
                    is_zg_quota = (
                        backend == 'hf_zerogpu'
                        and any(k in err_low for k in ('quota', 'zerogpu', 'exceeded', 'gpu duration', '429', 'rate limit'))
                    )
                    if is_zg_quota and policy == 'zerogpu_fallback_local' and attempt_try == 0:
                        self._log(f'[{idx + 1}/{len(items)}] ⚠️ {proj} 触发 ZeroGPU 限额 ({last_err[:100]})，准备检查本机显存门禁并回退续跑…')
                        continue
                    break

                if not success and not self._cancel_event.is_set():
                    with self._lock:
                        item['status'] = 'failed'
                        item['error'] = last_err
                        item['detail'] = f'❌ 失败: {last_err[:120]}'
                        self.state['failed'] += 1
                    self._log(f'[{idx + 1}/{len(items)}] ❌ {proj} 失败: {last_err}')

            with self._lock:
                self.state['status'] = 'cancelled' if self._cancel_event.is_set() else 'completed'
                self.state['waiting_reason'] = ''
                self.state['active'] = False
                self.state['finished_ts'] = time.time()
            self._log(
                f'批量队列结束：状态={self.state["status"]} · 成功 {self.state["done"]}/{self.state["total"]} · 失败 {self.state["failed"]}'
            )
        except Exception as exc:
            with self._lock:
                self.state['status'] = 'failed'
                self.state['active'] = False
                self.state['finished_ts'] = time.time()
            self._log(f'批量队列异常终止: {exc}')
        finally:
            if policy == 'hf_l40s_batch':
                try:
                    from hf_l40s_manager import QWEN_SPACE_ID, SEETHROUGH_SPACE_ID, pause_space_now
                    self._log('[Batch L40S] 批量队列已收尾，统一暂停 HF L40S Space 停止计费…')
                    pause_space_now(SEETHROUGH_SPACE_ID, log_fn=self._log)
                    pause_space_now(QWEN_SPACE_ID, log_fn=self._log)
                except Exception:
                    pass

    def cancel(self) -> dict:
        self._cancel_event.set()
        active_job_id = None
        active_proj = None
        with self._lock:
            for it in self.state.get('items') or []:
                if it.get('status') == 'running':
                    active_job_id = it.get('job_id')
                    active_proj = it.get('project')
                    break
            self.state['waiting_reason'] = '正在安全停止队列…'
        if active_job_id or active_proj:
            self.runner.cancel_job(job_id=active_job_id, project=active_proj)
        self._log('⏹ 用户请求停止批量队列。')
        return {'ok': True, 'status': self.get_status()}

    def get_status(self) -> dict:
        with self._lock:
            snap = json.loads(json.dumps(self.state, ensure_ascii=False))
        snap['local_gpu'] = query_local_gpu_vram_gb()
        return snap
