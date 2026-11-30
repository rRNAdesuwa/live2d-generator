"""Pluggable image generation providers (local or HuggingFace, img2img or text2img/design, or direct import).

Supports:
  - qwen-default    : Built-in zero-config beginner default (HF ZeroGPU Qwen Space or local ComfyUI Qwen 2.1)
  - hf-gradio       : Any HuggingFace Space / Gradio app with customizable api_name & args_template
  - hf-inference    : Any HuggingFace Hub model via HF Inference API / Router
  - local-diffusers : Any local HuggingFace Diffusers checkpoint/repo (GPU or CPU)
  - comfyui         : Any local or remote ComfyUI workflow JSON template (Flux/SDXL/Illustrious/Qwen/etc.)
  - openai-compat   : Any OpenAI-compatible Images API (/v1/images/generations or /v1/images/edits)
  - custom-cmd      : Any user-supplied CLI/Python script
  - direct          : Bring your own frontal character PNG (bypass image generation)
"""
from io import BytesIO
from pathlib import Path
import base64
import hashlib
import json
import mimetypes
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid

from PIL import Image, ImageOps


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_png(raw_bytes: bytes, output: Path) -> list[int]:
    output.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im)
        rgba_or_rgb = im.convert('RGBA') if im.mode in ('RGBA', 'LA', 'PA') else im.convert('RGB')
        rgba_or_rgb.save(output, format='PNG')
        return list(rgba_or_rgb.size)


def _normalize_image_file(src: Path, output: Path) -> list[int]:
    output.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)
        converted = im.convert('RGBA') if im.mode in ('RGBA', 'LA', 'PA') else im.convert('RGB')
        converted.save(output, format='PNG')
        return list(converted.size)


def load_provider_spec(provider_name: str | None, config_path: Path | None) -> dict:
    """Resolve provider configuration from --provider-config JSON, LIVE2D_GEN_CONFIG, or builtin defaults."""
    cfg_file = config_path
    if cfg_file is None and os.getenv('LIVE2D_GEN_CONFIG', '').strip():
        cfg_file = Path(os.getenv('LIVE2D_GEN_CONFIG').strip())

    profiles = {}
    if cfg_file is not None:
        cfg_file = Path(cfg_file).resolve()
        if not cfg_file.is_file():
            raise FileNotFoundError(f'Provider config not found: {cfg_file}')
        raw = json.loads(cfg_file.read_text(encoding='utf-8-sig'))
        if isinstance(raw, dict) and 'providers' in raw and isinstance(raw['providers'], dict):
            profiles = raw['providers']
            default_name = raw.get('default_provider')
        elif isinstance(raw, dict) and 'type' in raw:
            return raw
        else:
            raise ValueError('Provider config must contain either {"type": ...} or {"providers": {...}}')
    else:
        default_name = None

    name = provider_name or os.getenv('LIVE2D_GEN_PROVIDER', '').strip() or default_name or 'qwen-default'
    if name in profiles:
        spec = dict(profiles[name])
        spec.setdefault('name', name)
        return spec

    builtin_types = {
        'qwen-default', 'hf-gradio', 'hf-inference', 'local-diffusers',
        'comfyui', 'openai-compat', 'custom-cmd', 'direct',
    }
    if name in builtin_types:
        return {'name': name, 'type': name}
    raise ValueError(
        f"Unknown provider '{name}'. Use a builtin type ({', '.join(sorted(builtin_types))}) "
        f"or define it in --provider-config."
    )


def _substitute_placeholders(obj, mapping: dict):
    if isinstance(obj, str):
        if obj in mapping:
            return mapping[obj]
        out = obj
        for k, v in mapping.items():
            if isinstance(v, (str, int, float)):
                out = out.replace(k, str(v))
        return out
    if isinstance(obj, list):
        return [_substitute_placeholders(x, mapping) for x in obj]
    if isinstance(obj, dict):
        return {k: _substitute_placeholders(v, mapping) for k, v in obj.items()}
    return obj


def _run_direct(reference: Path | None, output: Path) -> dict:
    if reference is None or not Path(reference).is_file():
        raise ValueError('direct mode requires an existing --input frontal character image')
    canvas = _normalize_image_file(Path(reference), output)
    return {
        'backend': 'direct-import',
        'source_input': str(Path(reference).resolve()),
        'canvas': canvas,
        'output_sha256': _sha256(output),
    }


def _run_hf_gradio(spec: dict, *, gen_mode: str, reference: Path | None, prompt: str,
                   negative_prompt: str, width: int, height: int, steps: int, seed: int,
                   cfg: float, output: Path) -> dict:
    import requests
    from huggingface_hub import get_token
    from urllib.parse import quote

    space_url = (spec.get('url') or os.getenv('LIVE2D_HF_CUSTOM_SPACE', '')).strip().rstrip('/')
    if not space_url:
        raise ValueError('hf-gradio provider requires "url" in provider config or LIVE2D_HF_CUSTOM_SPACE')
    api_name = str(spec.get('api_name') or ('img2img' if gen_mode == 'img2img' else 'infer')).lstrip('/')
    base = space_url + '/gradio_api'
    token = os.getenv(spec.get('token_env', 'HF_TOKEN'), '').strip() or get_token() or ''
    session = requests.Session()
    if token:
        session.headers['Authorization'] = f'Bearer {token}'
    timeout = (45, int(spec.get('timeout_seconds', 300)))

    uploaded_ref = None
    if reference is not None and gen_mode == 'img2img':
        with Path(reference).open('rb') as f:
            files = {'files': (reference.name, f, mimetypes.guess_type(reference.name)[0] or 'image/png')}
            r = session.post(base + '/upload', files=files, timeout=timeout)
            r.raise_for_status()
            remote_path = r.json()[0]
        uploaded_ref = {'path': remote_path, 'orig_name': reference.name, 'meta': {'_type': 'gradio.FileData'}}

    placeholders = {
        '{image}': uploaded_ref,
        '{prompt}': prompt,
        '{negative_prompt}': negative_prompt,
        '{width}': width,
        '{height}': height,
        '{steps}': steps,
        '{seed}': seed,
        '{cfg}': cfg,
        '{denoise}': float(spec.get('denoise', 0.85)),
    }
    template = spec.get('args_template')
    if template is None:
        template = ['{image}', '{prompt}', '{steps}', '{seed}'] if gen_mode == 'img2img' else ['{prompt}', '{width}', '{height}', '{steps}', '{seed}']
    data = _substitute_placeholders(template, placeholders)

    submit = session.post(f'{base}/call/{api_name}', json={'data': data}, timeout=timeout)
    submit.raise_for_status()
    event_id = submit.json()['event_id']

    result_data = None
    with session.get(f'{base}/call/{api_name}/{quote(event_id, safe="")}', stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        event = ''
        for line in resp.iter_lines(chunk_size=1, decode_unicode=True):
            if line.startswith('event:'):
                event = line[6:].strip()
            elif line.startswith('data:') and event in ('complete', 'error'):
                payload = json.loads(line[5:])
                if event == 'error':
                    raise RuntimeError(f'hf-gradio error (event {event_id}): {payload}')
                result_data = payload
                break
    if not result_data:
        raise RuntimeError(f'hf-gradio closed stream without output (event {event_id})')

    out_idx = int(spec.get('output_index', 0))
    item = result_data[out_idx]
    if isinstance(item, dict) and item.get('url'):
        dl_url = item['url']
    elif isinstance(item, dict) and item.get('path'):
        dl_url = base + '/file=' + quote(item['path'], safe='/')
    elif isinstance(item, str) and item.startswith('http'):
        dl_url = item
    else:
        raise ValueError(f'Unsupported hf-gradio image output item: {item!r}')

    img_resp = session.get(dl_url, timeout=timeout)
    img_resp.raise_for_status()
    canvas = _save_png(img_resp.content, output)
    return {
        'backend': 'hf-gradio-custom',
        'space_url': space_url,
        'api_name': api_name,
        'event_id': event_id,
        'canvas': canvas,
        'output_sha256': _sha256(output),
    }


def _run_hf_inference(spec: dict, *, gen_mode: str, reference: Path | None, prompt: str,
                      negative_prompt: str, width: int, height: int, steps: int, seed: int,
                      cfg: float, output: Path) -> dict:
    import requests
    from huggingface_hub import get_token

    model_id = (spec.get('model_id') or os.getenv('LIVE2D_HF_MODEL_ID', '')).strip()
    if not model_id:
        raise ValueError('hf-inference provider requires "model_id" or LIVE2D_HF_MODEL_ID')
    endpoint = (spec.get('endpoint') or f'https://router.huggingface.co/hf-inference/models/{model_id}').rstrip('/')
    token = os.getenv(spec.get('token_env', 'HF_TOKEN'), '').strip() or get_token() or ''
    headers = {'Accept': 'image/png'}
    if token:
        headers['Authorization'] = f'Bearer {token}'
    timeout = (45, int(spec.get('timeout_seconds', 300)))

    params = {
        'num_inference_steps': steps,
        'guidance_scale': cfg,
        'width': width,
        'height': height,
        'seed': seed,
    }
    if negative_prompt:
        params['negative_prompt'] = negative_prompt

    if gen_mode == 'img2img' and reference is not None:
        img_b64 = base64.b64encode(Path(reference).read_bytes()).decode('ascii')
        payload = {'inputs': img_b64, 'parameters': {**params, 'prompt': prompt, 'strength': float(spec.get('denoise', 0.75))}}
    else:
        payload = {'inputs': prompt, 'parameters': params}

    resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    canvas = _save_png(resp.content, output)
    return {
        'backend': 'hf-inference',
        'model_id': model_id,
        'endpoint': endpoint,
        'canvas': canvas,
        'output_sha256': _sha256(output),
    }


def _run_local_diffusers(spec: dict, *, gen_mode: str, reference: Path | None, prompt: str,
                         negative_prompt: str, width: int, height: int, steps: int, seed: int,
                         cfg: float, output: Path) -> dict:
    import torch
    from diffusers import AutoPipelineForImage2Image, AutoPipelineForText2Image

    model_path = (spec.get('model_path') or os.getenv('LIVE2D_LOCAL_DIFFUSERS_MODEL', '')).strip()
    if not model_path:
        raise ValueError('local-diffusers provider requires "model_path" or LIVE2D_LOCAL_DIFFUSERS_MODEL')

    dtype_name = str(spec.get('dtype', 'bfloat16')).lower()
    dtype_map = {'bfloat16': torch.bfloat16, 'bf16': torch.bfloat16, 'float16': torch.float16, 'fp16': torch.float16, 'float32': torch.float32}
    torch_dtype = dtype_map.get(dtype_name, torch.bfloat16)
    device = spec.get('device') or ('cuda' if torch.cuda.is_available() else 'cpu')
    if device == 'cpu':
        torch_dtype = torch.float32

    use_i2i = (gen_mode == 'img2img' and reference is not None)
    pipe_cls = AutoPipelineForImage2Image if use_i2i else AutoPipelineForText2Image
    pipe = pipe_cls.from_pretrained(model_path, torch_dtype=torch_dtype)
    if spec.get('lora_path'):
        pipe.load_lora_weights(spec['lora_path'])
    if device == 'cuda' and spec.get('cpu_offload', True):
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(device)

    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    kwargs = {
        'prompt': prompt,
        'num_inference_steps': int(steps),
        'guidance_scale': float(cfg),
        'generator': gen,
    }
    if negative_prompt:
        kwargs['negative_prompt'] = negative_prompt
    if use_i2i:
        ref_img = ImageOps.exif_transpose(Image.open(reference)).convert('RGB').resize((width, height), Image.Resampling.LANCZOS)
        kwargs['image'] = ref_img
        kwargs['strength'] = float(spec.get('denoise', 0.75))
    else:
        kwargs['width'] = int(width)
        kwargs['height'] = int(height)

    image = pipe(**kwargs).images[0]
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, format='PNG')
    return {
        'backend': 'local-diffusers',
        'model_path': model_path,
        'device': device,
        'canvas': list(image.size),
        'output_sha256': _sha256(output),
    }


def _run_comfyui(spec: dict, *, gen_mode: str, reference: Path | None, prompt: str,
                 negative_prompt: str, width: int, height: int, steps: int, seed: int,
                 cfg: float, output: Path) -> dict:
    import requests

    base_url = (spec.get('url') or os.getenv('LIVE2D_COMFYUI_URL', 'http://127.0.0.1:8188')).rstrip('/')
    wf_path = spec.get('workflow_template')
    if not wf_path:
        raise ValueError('comfyui provider requires "workflow_template" pointing to a ComfyUI API workflow JSON')
    workflow = json.loads(Path(wf_path).read_text(encoding='utf-8-sig'))

    uploaded_name = ''
    if gen_mode == 'img2img' and reference is not None:
        with Path(reference).open('rb') as f:
            r = requests.post(
                f'{base_url}/upload/image',
                files={'image': (reference.name, f, 'image/png')},
                data={'overwrite': 'true'},
                timeout=60,
            )
            r.raise_for_status()
            uploaded_name = r.json().get('name', reference.name)

    prefix = f'live2d_custom_{uuid.uuid4().hex[:8]}'
    mapping = {
        '{{PROMPT}}': prompt,
        '{{NEGATIVE_PROMPT}}': negative_prompt,
        '{{IMAGE}}': uploaded_name,
        '{{WIDTH}}': int(width),
        '{{HEIGHT}}': int(height),
        '{{STEPS}}': int(steps),
        '{{SEED}}': int(seed),
        '{{CFG}}': float(cfg),
        '{{DENOISE}}': float(spec.get('denoise', 0.85)),
        '{{PREFIX}}': prefix,
    }
    graph = _substitute_placeholders(workflow, mapping)
    sub = requests.post(f'{base_url}/prompt', json={'prompt': graph, 'client_id': str(uuid.uuid4())}, timeout=60)
    sub.raise_for_status()
    prompt_id = sub.json()['prompt_id']

    deadline = time.monotonic() + int(spec.get('timeout_seconds', 1800))
    entry = None
    while time.monotonic() < deadline:
        hist = requests.get(f'{base_url}/history/{prompt_id}', timeout=30)
        hist.raise_for_status()
        entry = hist.json().get(prompt_id)
        if entry and entry.get('status', {}).get('completed'):
            break
        if entry and entry.get('status', {}).get('status_str') == 'error':
            raise RuntimeError(f'ComfyUI workflow error for prompt_id={prompt_id}')
        time.sleep(2)
    if not entry:
        raise TimeoutError(f'ComfyUI prompt_id={prompt_id} timed out')

    save_node = str(spec.get('output_node_id') or '')
    outputs = entry.get('outputs', {})
    images = []
    if save_node and save_node in outputs:
        images = outputs[save_node].get('images', [])
    else:
        for node_out in outputs.values():
            if node_out.get('images'):
                images = node_out['images']
                break
    if not images:
        raise RuntimeError(f'ComfyUI returned no image outputs for prompt_id={prompt_id}')

    info = images[0]
    view = requests.get(
        f'{base_url}/view',
        params={'filename': info['filename'], 'subfolder': info.get('subfolder', ''), 'type': info.get('type', 'output')},
        timeout=60,
    )
    view.raise_for_status()
    canvas = _save_png(view.content, output)
    return {
        'backend': 'comfyui-custom',
        'url': base_url,
        'prompt_id': prompt_id,
        'workflow_template': str(wf_path),
        'canvas': canvas,
        'output_sha256': _sha256(output),
    }


def _run_openai_compat(spec: dict, *, gen_mode: str, reference: Path | None, prompt: str,
                       width: int, height: int, output: Path) -> dict:
    import requests

    base_url = (spec.get('base_url') or os.getenv('LIVE2D_OPENAI_IMAGE_URL', 'https://api.openai.com/v1')).rstrip('/')
    api_key = os.getenv(spec.get('api_key_env', 'OPENAI_API_KEY'), '').strip() or spec.get('api_key', '').strip()
    model = spec.get('model') or os.getenv('LIVE2D_OPENAI_IMAGE_MODEL', 'gpt-image-1')
    size = spec.get('size') or f'{width}x{height}'
    headers = {'Authorization': f'Bearer {api_key}'} if api_key else {}
    timeout = (45, int(spec.get('timeout_seconds', 300)))

    if gen_mode == 'img2img' and reference is not None:
        with Path(reference).open('rb') as f:
            resp = requests.post(
                f'{base_url}/images/edits',
                headers=headers,
                data={'model': model, 'prompt': prompt, 'size': size},
                files={'image': (reference.name, f, 'image/png')},
                timeout=timeout,
            )
    else:
        resp = requests.post(
            f'{base_url}/images/generations',
            headers={**headers, 'Content-Type': 'application/json'},
            json={'model': model, 'prompt': prompt, 'size': size, 'response_format': spec.get('response_format', 'b64_json')},
            timeout=timeout,
        )
    resp.raise_for_status()
    data = resp.json()['data'][0]
    if data.get('b64_json'):
        raw = base64.b64decode(data['b64_json'])
    elif data.get('url'):
        dl = requests.get(data['url'], timeout=timeout)
        dl.raise_for_status()
        raw = dl.content
    else:
        raise ValueError('OpenAI-compatible image response lacked b64_json or url')
    canvas = _save_png(raw, output)
    return {
        'backend': 'openai-compat',
        'base_url': base_url,
        'model': model,
        'canvas': canvas,
        'output_sha256': _sha256(output),
    }


def _run_custom_cmd(spec: dict, *, gen_mode: str, reference: Path | None, prompt_file: Path,
                    width: int, height: int, steps: int, seed: int, output: Path) -> dict:
    cmd_tpl = spec.get('command')
    if not isinstance(cmd_tpl, list) or not cmd_tpl:
        raise ValueError('custom-cmd provider requires a non-empty "command" argument list')
    mapping = {
        '{gen_mode}': gen_mode,
        '{prompt_file}': str(prompt_file),
        '{reference}': str(reference) if reference else '',
        '{output}': str(output),
        '{width}': str(width),
        '{height}': str(height),
        '{steps}': str(steps),
        '{seed}': str(seed),
        '{python}': sys.executable,
    }
    argv = [str(_substitute_placeholders(arg, mapping)) for arg in cmd_tpl]
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=int(spec.get('timeout_seconds', 1800)))
    if proc.returncode != 0:
        raise RuntimeError(f'custom-cmd exited {proc.returncode}: {proc.stderr[-800:]}')
    if not output.is_file():
        raise FileNotFoundError(f'custom-cmd finished without creating {output}')
    canvas = _normalize_image_file(output, output)
    return {
        'backend': 'custom-cmd',
        'command': argv,
        'canvas': canvas,
        'output_sha256': _sha256(output),
    }


def generate_with_provider(
    spec: dict,
    *,
    gen_mode: str,
    reference: Path | None,
    prompt: str,
    prompt_file: Path,
    output: Path,
    width: int,
    height: int,
    steps: int,
    seed: int,
    negative_prompt: str = '',
    cfg: float | None = None,
) -> dict:
    """Dispatch image generation to the selected pluggable provider."""
    ptype = (spec.get('type') or 'qwen-default').strip().lower()
    effective_cfg = float(cfg if cfg is not None else spec.get('cfg', 4.5))
    effective_neg = negative_prompt or str(spec.get('negative_prompt', ''))

    if gen_mode == 'direct' or ptype == 'direct':
        return _run_direct(reference, output)
    if ptype == 'hf-gradio':
        return _run_hf_gradio(
            spec, gen_mode=gen_mode, reference=reference, prompt=prompt,
            negative_prompt=effective_neg, width=width, height=height,
            steps=steps, seed=seed, cfg=effective_cfg, output=output,
        )
    if ptype == 'hf-inference':
        return _run_hf_inference(
            spec, gen_mode=gen_mode, reference=reference, prompt=prompt,
            negative_prompt=effective_neg, width=width, height=height,
            steps=steps, seed=seed, cfg=effective_cfg, output=output,
        )
    if ptype == 'local-diffusers':
        return _run_local_diffusers(
            spec, gen_mode=gen_mode, reference=reference, prompt=prompt,
            negative_prompt=effective_neg, width=width, height=height,
            steps=steps, seed=seed, cfg=effective_cfg, output=output,
        )
    if ptype == 'comfyui':
        return _run_comfyui(
            spec, gen_mode=gen_mode, reference=reference, prompt=prompt,
            negative_prompt=effective_neg, width=width, height=height,
            steps=steps, seed=seed, cfg=effective_cfg, output=output,
        )
    if ptype == 'openai-compat':
        return _run_openai_compat(
            spec, gen_mode=gen_mode, reference=reference, prompt=prompt,
            width=width, height=height, output=output,
        )
    if ptype == 'custom-cmd':
        return _run_custom_cmd(
            spec, gen_mode=gen_mode, reference=reference, prompt_file=prompt_file,
            width=width, height=height, steps=steps, seed=seed, output=output,
        )
    raise ValueError(f'Unsupported provider type for custom dispatch: {ptype}')
