"""Small local batch helper. No LLM calls; no model calls unless qwen/split is selected.
Qwen graph follows the locally verified native Comfy Qwen2.1 nodes.
SeeThrough is invoked as a separate pinned program; no inference code is copied.
"""
from pathlib import Path
from io import BytesIO
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time, uuid
import urllib.request, urllib.error
from frozen_docs import verify_frozen_docs, generation_policy
from project_stage import DIRECTION_SWAP, NATIVE_FRONT, create_launchers, tool_hashes
import hf_spaces

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'workspace'
URL = 'http://127.0.0.1:47844'
RAW_TAGS = {'front hair','back hair','headwear','face','irides','eyebrow','eyewhite','eyelash','eyewear','ears','earwear','nose','mouth','neck','neckwear','topwear','handwear','bottomwear','legwear','footwear','tail','wings','objects'}
MODELS = {'unet':'qwen_image_2.1_int8_convrot.safetensors','clip':'qwen3vl_8b_w4a8.safetensors','vae':'qwen_image_2.1_vae_bf16.safetensors'}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p, obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); os.replace(temp,p)
def under(p,root):
    p=Path(p).resolve(); root=Path(root).resolve()
    if p==root or not p.is_relative_to(root): raise ValueError(f'Path outside allowed directory: {p}')
    return p
def frozen():
    return verify_frozen_docs(ROOT)['bundle_sha256']
def validate_st(plan,rec,expected_input):
    if rec.get('status')!='completed' or rec.get('returncode')!=0 or rec.get('input_sha256')!=expected_input or rec.get('source_commit')!='df019de5129d6c4b406587a14c3501669441a783': raise ValueError('SeeThrough execution identity/status mismatch')
    if 'argv' in rec:
        argv=rec.get('argv',[])
        for flag,value in [('--resolution',plan['st_resolution']),('--inference_steps',plan['st_steps']),('--seed',plan['seed'])]:
            if flag not in argv or argv.index(flag)+1>=len(argv) or argv[argv.index(flag)+1]!=str(value): raise ValueError('Mixed or stale SeeThrough inference settings')
    else:
        if (rec.get('resolution'), rec.get('steps'), rec.get('seed')) != (plan['st_resolution'], plan['st_steps'], plan['seed']):
            raise ValueError('Mixed or stale SeeThrough inference settings')
def preflight():
    h=frozen()
    routes={stage:hf_spaces.endpoint(stage) or 'local' for stage in hf_spaces.SPACE_SETTINGS}
    needed=[]
    if routes['seethrough']=='local':
        needed += [ROOT/'.local/see-through-env/Scripts/python.exe',ROOT/'vendor/see-through/inference/scripts/inference_psd.py',ROOT/'models/see-through/layerdiff',ROOT/'models/see-through/depth']
    if routes['qwen']=='local' and not os.getenv('LIVE2D_GEN_PROVIDER','').strip() and not os.getenv('LIVE2D_GEN_CONFIG','').strip():
        needed += [ROOT/'.local/comfy-qwen21-env/Scripts/python.exe',ROOT/'vendor/ComfyUI_qwen21_restored/main.py']
        needed += [ROOT/'models'/folder/name for folder,name in [('diffusion_models',MODELS['unet']),('text_encoders',MODELS['clip']),('vae',MODELS['vae'])]]
    missing=[str(p) for p in needed if not p.exists()]
    if missing: raise ValueError('Missing runtime paths: '+json.dumps(missing,ensure_ascii=False))
    print(json.dumps({'status':'ready_files_only','backends':routes,'frozen_sha256':h,'network_called':False,'inference_started':False},ensure_ascii=False))

def route_grid(route, grid):
    if route == NATIVE_FRONT:
        if grid is not None:
            raise ValueError('native-front uses Cubism keyforms. --grid requires --route direction-swap.')
        return None
    if route != DIRECTION_SWAP:
        raise ValueError('Unknown generation route: ' + str(route))
    if grid is None:
        return 9
    if type(grid) is not int or grid not in (9, 25):
        raise ValueError('direction-swap supports a 9- or 25-view grid.')
    return grid

def load_run(path):
    run=under(path,RUNS); plan=read(run/'raw/config/plan.json')
    if plan.get('schema')!='psd-project-run/2': raise ValueError('Legacy run requires explicit migration; never silently reuse old prompts')
    if plan['frozen_sha256']!=frozen(): raise ValueError('Frozen requirements changed since this run started')
    route_grid(plan['route'], plan['grid'])
    cur_tools = tool_hashes(plan['route'])
    if plan.get('tool_sha256') != cur_tools:
        hist = list(plan.get('tool_sha256_history') or [])
        if plan.get('tool_sha256'):
            hist.append({'recorded_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'tool_sha256': plan['tool_sha256']})
        plan['tool_sha256_history'] = hist[-10:]
        plan['tool_sha256'] = cur_tools
        write(run / 'raw/config/plan.json', plan)
    if plan['route'] == NATIVE_FRONT and any(
            job['kind'] not in ('base', 'expression', 'special_eye', 'special_hand')
            or job.get('yaw', 0) != 0 or job.get('pitch', 0) != 0 for job in plan['jobs']):
        raise ValueError('A native-front plan can contain only the front base and named front states.')
    return run,plan
def job_dir(run,item):
    if type(item['attempt']) is not int or item['attempt'] < 1:
        raise ValueError('Attempt number must be a positive integer')
    if not item['id'] or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in item['id']): raise ValueError('Unsafe variant id')
    return under(run/'raw/generated'/item['id']/f"a{item['attempt']:02d}",run)

def split_dir(run,item):
    job_dir(run,item)  # Validate identifiers and attempts in the same way.
    return under(run/'raw/splited'/item['id']/f"a{item['attempt']:02d}",run)

def review_dir(run): return run/'processed/config'

def motion_prompt(m):
    return (f"躯干偏离正面最多：左右转{m['torso_yaw_max_deg']}度、俯仰{m['torso_pitch_max_deg']}度、纸面内倾斜{m['torso_roll_max_deg']}度。"
            f"四肢额外朝向或背离镜头的转动不超过{m['limb_extra_out_of_plane_max_deg']}度，含躯干与父级拖带的总偏转不超过{m['limb_total_out_of_plane_max_deg']}度；"
            f"纸面内手臂摆动不超过{m['arm_in_plane_max_deg']}度、腿不超过{m['leg_in_plane_max_deg']}度，身体跟随可为零；这些只约束身体四肢，不限制本项要求的头部真实方向。")

def resolution_prompt(width,height):
    # LAYER §3: every generated image must use the same resolution, estimated from the input.
    return (f"所有输出统一画幅：宽{width}像素、高{height}像素（{width}x{height}），与本批其他差分完全一致；"
            "不得改变画幅比例，不得缩放或移动角色在画幅中的位置与大小。")

MAX_CANVAS_AREA_PIXELS = 3260000
CANVAS_MARGIN = 1.06

def _m32(value):
    return max(32,int(round(value/32.0))*32)

def estimate_canvas(source):
    """Estimate the single-view generation canvas from the input image (LAYER §3: estimate the needed resolution from the input)."""
    import numpy as np
    from PIL import Image, ImageOps
    from scipy import ndimage
    image=ImageOps.exif_transpose(Image.open(source)).convert('RGBA')
    pixels=np.array(image); step=4; small=pixels[::step,::step]
    if pixels[...,3].min()<250:
        foreground=small[...,3]>8; mask='alpha'
    else:
        rgb=small[...,:3].astype(np.int16)
        foreground=(rgb.min(axis=2)<240)|(rgb.max(axis=2)-rgb.min(axis=2)>12); mask='color-near-white'
    labeled,count=ndimage.label(foreground)
    if count==0: raise ValueError('Input image has no measurable character foreground')
    areas=ndimage.sum(foreground,labeled,range(1,count+1)); boxes=ndimage.find_objects(labeled)
    order=np.argsort(areas)[::-1]; limit=float(areas[order[0]])
    if limit<=0: raise ValueError('Input image has no measurable character foreground')
    views=[]
    for index in order:
        area=float(areas[index])
        if area<0.05*limit: break
        box=boxes[int(index)]
        height=box[0].stop-box[0].start; width=box[1].stop-box[1].start
        if min(height,width)<8: continue  # panel rules and text, not a character view
        views.append([box[1].start,box[0].start,box[1].stop,box[0].stop])
    if not views: raise ValueError('No character view detected in the input image')
    views.sort(); gap=max(2,int(0.02*small.shape[1])); groups=[]
    for view in views:
        if groups and view[0]-groups[-1][2]<=gap:
            group=groups[-1]; group[1]=min(group[1],view[1]); group[2]=max(group[2],view[2]); group[3]=max(group[3],view[3])
        else: groups.append(list(view))
    x0,y0,x1,y1=groups[0]  # leftmost detected view is the front view
    width=(x1-x0)*step; height=(y1-y0)*step
    area_scale=min(3.0,(MAX_CANVAS_AREA_PIXELS/(width*height*CANVAS_MARGIN*CANVAS_MARGIN))**0.5)
    canvas=[_m32(width*CANVAS_MARGIN*area_scale),_m32(height*CANVAS_MARGIN*area_scale)]
    evidence={'input_size':list(image.size),'foreground_mask':mask,'downsample_step':step,
              'detected_views_px':[[v[0]*step,v[1]*step,v[2]*step,v[3]*step] for v in groups],
              'front_view_bbox_px':[x0*step,y0*step,x1*step,y1*step],
              'front_view_size_px':[width,height],'margin_factor':CANVAS_MARGIN,
              'max_canvas_area_pixels':MAX_CANVAS_AREA_PIXELS,'area_scale':round(area_scale,4),
              'canvas':canvas,'canvas_aspect':round(canvas[0]/canvas[1],4)}
    return canvas,evidence

def sanitize_id(text):
    return re.sub(r'[^a-z0-9_-]+','_',str(text).lower()).strip('_')

def special_jobs():
    """LAYER §3: 圈圈眼/眯眯眼 special expressions take only the eyes; gesture variants take only the hand and elbow."""
    entries=[('special_eye_spiral','special_eye','眼部','单张全身正面立绘，只把双眼改成圈圈眼：瞳孔变成同心圈或螺旋圈的眩晕眼，眼形与眼白仍属于同一角色；脸型、眉毛、嘴线、头发、身体、衣物与站姿完全不变。'),
             ('special_eye_squint','special_eye','眼部','单张全身正面立绘，只把双眼改成眯眯眼：上下眼睑弯成细而明亮的月牙形笑眼，不露出完整虹膜；脸型、眉毛、嘴线、头发、身体、衣物与站姿完全不变。'),
             ('special_hand_wave','special_hand','手与肘','单张全身正面立绘，只有角色自身右手（画面左侧那只手）从肘部弯起、前臂在画面平面内抬起做挥手动作，手掌张开；肩、上臂、脸、身体和衣物保持基准不变。'),
             ('special_hand_point','special_hand','手与肘','单张全身正面立绘，只有角色自身右手（画面左侧那只手）从肘部略抬、食指单独伸出指向前方，其余手指收拢；肩、上臂、脸、身体和衣物保持基准不变。'),
             ('special_hand_open','special_hand','手与肘','单张全身正面立绘，只有角色自身右手（画面左侧那只手）从肘部略抬、手掌摊开、五指自然张开；肩、上臂、脸、身体和衣物保持基准不变。'),
             ('special_hand_v','special_hand','手与肘','单张全身正面立绘，只有角色自身右手（画面左侧那只手）从肘部略抬、食指与中指伸出成V字比耶手势；肩、上臂、脸、身体和衣物保持基准不变。')]
    return [{'id':ident,'kind':kind,'take':take,'prompt':text,'source':'LAYER.md §3 圈圈眼/眯眯眼只取眼部，挥手/伸出食指/摊手/比耶只取手与肘'}
            for ident,kind,take,text in entries]

def project_path(name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',name) or name.upper() in {'CON','PRN','AUX','NUL',*[f'{p}{n}' for p in ['COM','LPT'] for n in range(1,10)]}: raise ValueError('Use a new project name: ASCII letters, digits, _ or -, maximum 64 characters')
    return under(RUNS/name,RUNS)

def require_uninitialized(run):
    from project_stage import STAGES
    allowed={folder+'/'+filename for folder,filename,_,_ in STAGES.values()}
    allowed.update({'raw/config/project_config.json','raw/config/motion_policy.json','raw/config/freeze_snapshot.json','raw/splited/config/split_config.json','rigging/config/motion_policy.json'})
    if run.exists():
        unknown=[p.relative_to(run).as_posix() for p in run.rglob('*') if p.is_file() and p.relative_to(run).as_posix() not in allowed]
        if unknown: raise ValueError('Project already contains plans/assets or other files; choose a new name. Never overwrite: '+', '.join(unknown[:5]))

def scaffold(name):
    policy=generation_policy(ROOT); run=project_path(name); require_uninitialized(run)
    run.mkdir(parents=True,exist_ok=True); create_launchers(run)
    write(run/'raw/config/project_config.json',{'status':'awaiting_explicit_input_and_new_plan','project':str(run),'tool_sha256':tool_hashes(),'inference_started':False})
    write(run/'raw/config/motion_policy.json',policy['motion']); write(run/'raw/config/freeze_snapshot.json',policy['freeze'])
    write(run/'raw/splited/config/split_config.json',{'resolution':1280,'steps':30,'seed':42,'source_commit':'df019de5129d6c4b406587a14c3501669441a783'})
    write(run/'rigging/config/motion_policy.json',{'status':'required_not_proof_of_applied_keyforms','policy':policy['motion'],'frozen_bundle_sha256':policy['freeze']['bundle_sha256']})
    print(json.dumps({'project':str(run),'status':'stage_configs_created_no_input_selected','inference_started':False},ensure_ascii=False))
    return run
def front_state_jobs(policy, common):
    jobs = []
    used_ids={'base_open'}
    for key,prompt in policy['expressions'].items():
        ident=sanitize_id(key) or 'expression'; base_ident=ident; n=2
        while ident in used_ids: ident=f'{base_ident}_{n}'; n+=1
        used_ids.add(ident)
        jobs.append({'id':ident,'kind':'expression','prompt_key':key,'attempt':1,'prompt':common+prompt+'头身仍朝正前，身体与其他部位不变。'})
    for item in special_jobs():
        jobs.append({'id':item['id'],'kind':item['kind'],'take':item['take'],'prompt_source':item['source'],'attempt':1,
                     'prompt':common+item['prompt']+'本项只取'+item['take']+'使用，其余部位保持基准不变。'})
    return jobs

def direction_jobs(policy, common, grid):
    jobs = []
    yaws=policy['motion'][f'head_yaw_grid_{grid}']; pitches=policy['motion'][f'head_pitch_grid_{grid}']
    if len(yaws)*len(pitches)!=grid or 0 not in yaws or 0 not in pitches: raise ValueError('LAYER head grid is inconsistent')
    # LAYER §3: describe head direction with 低头/抬头/左看/右看 plus 大幅/小幅, never with exact angles.
    yaw_max=max(abs(v) for v in yaws); pitch_max=max(abs(v) for v in pitches)
    magnitude=lambda value,peak:'大幅' if abs(value)>=abs(peak) else '小幅'
    sign=lambda n:('p' if n>=0 else 'm')+str(abs(n))
    for yaw in yaws:
        for pitch in pitches:
            if yaw==pitch==0: continue
            parts=[]
            if yaw:
                side='自身右侧' if yaw>0 else '自身左侧'
                parts.append(f'只有头部向{side}{magnitude(yaw,yaw_max)}转动（{side}方向看），鼻子、脸颊外轮廓和双耳因此出现真实透视差异，一眼能看出头确实在转。')
            else: parts.append('头部不左右转动。')
            if pitch: parts.append(f"头部{'向上抬起' if pitch>0 else '向下低垂'}，幅度{magnitude(pitch,pitch_max)}，鼻尖与下颌线出现真实透视差异。")
            else: parts.append('头部不抬高也不低垂。')
            parts.append(common)
            parts.append(policy['direction'])
            if yaw: parts.append('左右看时身体也要微微偏转，但幅度不能过大。')
            parts.append('不能只移动眼球，也不能平移、拉伸或复制参考图来冒充头部方向。')
            jobs.append({'id':f'yaw_{sign(yaw)}_pitch_{sign(pitch)}','kind':'pose','yaw':yaw,'pitch':pitch,'attempt':1,'prompt':''.join(parts)})
    return jobs

def generation_jobs(policy, common, grid, states):
    jobs = [{'id': 'base_open', 'kind': 'base', 'yaw': 0, 'pitch': 0,
             'attempt': 1, 'prompt': common + policy['base']}]
    if states is not None or grid is not None:
        candidates = front_state_jobs(policy, common)
        if states is not None:
            if not isinstance(states, (tuple, list)) or not all(isinstance(s, str) for s in states):
                raise ValueError('states must be a list of front-state IDs.')
            selected = set(states)
            unknown = selected - {job['id'] for job in candidates}
            if unknown or len(states) != len(selected):
                raise ValueError('Use distinct known front-state IDs. Available: ' + ', '.join(j['id'] for j in candidates))
            candidates = [job for job in candidates if job['id'] in selected]
        jobs.extend(candidates)
    if grid is not None:
        jobs.extend(direction_jobs(policy, common, grid))
    return jobs

def parse_canvas_arg(spec):
    if not spec:
        return [1376, 2368]
    m = re.fullmatch(r'(\d+)\s*[xX×,]\s*(\d+)', str(spec).strip())
    if not m:
        raise ValueError('Canvas must look like 1376x2368')
    w, h = _m32(int(m.group(1))), _m32(int(m.group(2)))
    return [w, h]


def new_run(
    source=None,
    grid=None,
    project=None,
    *,
    route=NATIVE_FRONT,
    states=None,
    gen_mode='default',
    provider=None,
    provider_config=None,
    design_prompt=None,
    design_prompt_file=None,
    canvas_spec=None,
    max_attempts=0,
    require_user_approval=None,
):
    from PIL import Image, ImageOps
    from custom_image_gen import load_provider_spec

    policy = generation_policy(ROOT)
    h = policy['freeze']['bundle_sha256']
    grid = route_grid(route, grid)

    if gen_mode not in ('default', 'img2img', 'text2img', 'direct'):
        raise ValueError('Unknown --gen-mode: ' + str(gen_mode))

    provider_spec = load_provider_spec(
        'direct' if gen_mode == 'direct' else provider,
        Path(provider_config) if provider_config else None,
    )
    if gen_mode == 'text2img' and provider_spec.get('type') == 'qwen-default':
        raise ValueError(
            'text2img (自行设计) requires selecting a custom text2img provider via --provider / --provider-config '
            '(e.g. hf-gradio, hf-inference, local-diffusers, comfyui, openai-compat, custom-cmd). '
            'For beginner single-image default, pass --input <image> with --gen-mode default.'
        )

    custom_design = ''
    if design_prompt_file:
        custom_design = Path(design_prompt_file).read_text(encoding='utf-8-sig').strip()
    elif design_prompt:
        custom_design = str(design_prompt).strip()

    if gen_mode in ('default', 'img2img', 'direct'):
        if not source:
            raise ValueError(f'--gen-mode {gen_mode} requires --input <image>')
        source = Path(source).resolve()
        if not source.is_file():
            raise ValueError('Input image missing: ' + str(source))
    else:
        source = Path(source).resolve() if source else None
        if not custom_design:
            raise ValueError('--gen-mode text2img requires --design-prompt or --design-prompt-file')

    name = project or time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '_' + uuid.uuid4().hex[:8]
    run = project_path(name)
    require_uninitialized(run)
    config = run / 'raw/config'
    reviews = review_dir(run)

    reference = None
    reference_sha = None
    if gen_mode == 'text2img':
        canvas_size = parse_canvas_arg(canvas_spec)
        width, height = canvas_size
        canvas_evidence = {'mode': 'text2img_user_canvas', 'canvas': canvas_size}
        ref_source_meta = {'kind': 'none_text2img', 'note': 'Self-designed character from prompt without reference image.'}
    elif gen_mode == 'direct':
        original = ImageOps.exif_transpose(Image.open(source)).convert('RGBA')
        canvas_size = list(original.size)
        width, height = canvas_size
        canvas_evidence = {'mode': 'direct_frontal_import', 'input_size': canvas_size, 'canvas': canvas_size}
        buf = BytesIO()
        original.save(buf, format='PNG')
        reference = buf.getvalue()
        reference_sha = hashlib.sha256(reference).hexdigest()
        ref_source_meta = {'kind': 'direct_frontal_artwork', 'input': str(source), 'note': 'User-provided frontal artwork; generation bypassed.'}
    else:
        if canvas_spec:
            canvas_size = parse_canvas_arg(canvas_spec)
            _, canvas_evidence = estimate_canvas(source)
            canvas_evidence['override_canvas'] = canvas_size
        else:
            canvas_size, canvas_evidence = estimate_canvas(source)
        width, height = canvas_size
        original = ImageOps.exif_transpose(Image.open(source)).convert('RGBA')
        ref = original.crop(tuple(canvas_evidence['front_view_bbox_px']))
        ref = ImageOps.contain(ref, (int(width * 0.92), int(height * 0.92)), method=Image.Resampling.LANCZOS)
        canvas = Image.new('RGBA', (width, height), 'white')
        canvas.alpha_composite(ref, ((width - ref.width) // 2, (height - ref.height) // 2))
        buffer = BytesIO()
        canvas.convert('RGB').save(buffer, format='PNG')
        reference = buffer.getvalue()
        reference_sha = hashlib.sha256(reference).hexdigest()
        ref_source_meta = {
            'kind': 'detected_front_view_crop',
            'input_crop_box': canvas_evidence['front_view_bbox_px'],
            'note': 'Condition on the detected front view to avoid copying a multi-view sheet layout.',
        }

    size_text = resolution_prompt(width, height)
    common = policy['common'] + motion_prompt(policy['motion']) + size_text
    if custom_design:
        common = f'角色自定义设计要求：{custom_design}\n' + common
    jobs = generation_jobs(policy, common, grid, states)
    is_custom_gen = (gen_mode != 'default') or ((provider_spec.get('type') or 'qwen-default').strip().lower() != 'qwen-default')
    gate_user_approval = bool(is_custom_gen) if require_user_approval is None else bool(require_user_approval)
    plan = {
        'schema': 'psd-project-run/2',
        'run_id': run.name,
        'route': route,
        'grid': grid,
        'gen_mode': gen_mode,
        'provider': provider_spec,
        'require_user_approval': gate_user_approval,
        'max_attempts': int(max_attempts or 0),
        'input': str(source) if source else None,
        'input_sha256': sha(source) if source else None,
        'reference_sha256': reference_sha,
        'frozen_sha256': h,
        'frozen_docs': policy['freeze']['files'],
        'prompt_source': 'LAYER.md marked blocks + MOTION_POLICY + selected states + custom design/provider',
        'motion_policy': policy['motion'],
        'generation_canvas': canvas_size,
        'canvas_evidence': canvas_evidence,
        'resolution_prompt': size_text,
        'reference_source': ref_source_meta,
        'qwen_steps': int(provider_spec.get('steps', 28)),
        'seed': int(provider_spec.get('seed', 42)),
        'st_resolution': 1280,
        'st_steps': 30,
        'jobs': jobs,
        'user_acceptance': False,
    }
    plan['tool_sha256'] = tool_hashes(route)
    if route == NATIVE_FRONT:
        plan['rigging_handoff_schema'] = 'front-rigging-handoff/1'
    create_launchers(run, route)
    if reference is not None:
        (config / 'qwen_reference.png').write_bytes(reference)
    write(config / 'plan.json', plan)
    write(config / 'motion_policy.json', policy['motion'])
    write(config / 'freeze_snapshot.json', policy['freeze'])
    write(run / 'raw/splited/config/split_config.json', {'resolution': 1280, 'steps': 30, 'seed': 42, 'source_commit': 'df019de5129d6c4b406587a14c3501669441a783', 'input_source': 'raw/generated/<variant>/aNN/qwen.png'})
    write(reviews / 'review.json', {})
    write(reviews / 'parts_review.json', {})
    write(reviews / 'mapping.json', {'variants': {}})
    for item in jobs:
        (config / (item['id'] + '_prompt.txt')).write_text(item['prompt'], encoding='utf-8')
    print(json.dumps({
        'run': str(run),
        'route': route,
        'gen_mode': gen_mode,
        'provider': provider_spec.get('name', provider_spec.get('type')),
        'require_user_approval': gate_user_approval,
        'generation_canvas': canvas_size,
        'direction_count': sum(j['kind'] == 'pose' for j in jobs),
        'expression_count': sum(j['kind'] == 'expression' for j in jobs),
        'special_job_count': sum(j['kind'] in ('special_eye', 'special_hand') for j in jobs),
        'images_total': len(jobs),
        'inference_started': False,
    }, ensure_ascii=False))
    return run
def graph(reference,prompt,steps,seed,prefix):
    return {'1':{'class_type':'UNETLoader','inputs':{'unet_name':MODELS['unet'],'weight_dtype':'default'}},'2':{'class_type':'QwenImage21Cache','inputs':{'model':['1',0],'device':'auto','dtype':'int8'}},'3':{'class_type':'CLIPLoader','inputs':{'clip_name':MODELS['clip'],'type':'qwen_image'}},'4':{'class_type':'VAELoader','inputs':{'vae_name':MODELS['vae']}},'5':{'class_type':'LoadImage','inputs':{'image':reference}},'10':{'class_type':'JoinImageWithAlpha','inputs':{'image':['5',0],'alpha':['5',1]}},'6':{'class_type':'TextEncodeQwenImage21','inputs':{'clip':['3',0],'prompt':prompt,'negative_prompt':'','vae':['4',0],'resolution':0,'images.image_1':['10',0]}},'7':{'class_type':'KSampler','inputs':{'model':['2',0],'seed':seed,'steps':steps,'cfg':1.0,'sampler_name':'euler','scheduler':'simple','positive':['6',0],'negative':['6',1],'latent_image':['6',2],'denoise':1.0}},'8':{'class_type':'VAEDecode','inputs':{'samples':['7',0],'vae':['4',0]}},'9':{'class_type':'SaveImage','inputs':{'images':['8',0],'filename_prefix':prefix}}}
def request(path,data=None):
    payload=None if data is None else json.dumps(data).encode()
    req=urllib.request.Request(URL+path,data=payload,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=60) as response: return json.load(response)
def completed_qwen(run,item):
    d=job_dir(run,item); rec=read(d/'qwen.json')
    if rec.get('status')!='completed' or sha(d/'qwen.png')!=rec['output_sha256']: raise ValueError(item['id']+': Qwen not completed or changed')
    return d,rec
def approved(run,item,plan=None):
    d,rec=completed_qwen(run,item); review=read(review_dir(run)/'review.json').get(item['id'],{})
    if plan is None:
        plan = read(run/'raw/config/plan.json')
    if plan.get('require_user_approval'):
        if (review.get('status')!='accept' or review.get('user_approved') is not True
                or review.get('user_approved_sha256')!=rec['output_sha256']
                or review.get('sha256')!=rec['output_sha256'] or not review.get('notes')):
            raise ValueError(
                f"{item['id']}: 自定义模式已拦截拆分，请先查看生成图 {d/'qwen.png'} 并等待用户确认。"
                f" 满意放行请执行: psd_workflow.py approve-image --run \"{run}\" --variant {item['id']} --notes \"用户确认通过\"；"
                f" 需继续修图请执行: psd_workflow.py revise-image --run \"{run}\" --variant {item['id']} --notes \"<修改意见>\" --prefix \"<补充提示词>\""
            )
    elif review.get('status')!='accept' or review.get('sha256')!=rec['output_sha256'] or not review.get('notes'):
        raise ValueError(item['id']+': DS visual review missing, rejected or stale')
    return d,rec


def approve_image(runpath, variant='base_open', notes='用户确认通过，放行进入拆层', attempt=None):
    run, plan = load_run(runpath)
    item = next((j for j in plan['jobs'] if j['id'] == variant), None)
    if item is None:
        raise ValueError(f'Unknown variant: {variant}')
    plan_changed = False
    if attempt is not None:
        target_att = int(attempt)
        if item.get('attempt') != target_att:
            item['attempt'] = target_att
            plan_changed = True
    try:
        d, rec = completed_qwen(run, item)
    except Exception:
        # Fallback: if current attempt (e.g. interrupted revision a04) has no completed qwen.png,
        # automatically pick the latest completed attempt aNN that actually exists!
        vdir = run / 'raw/generated' / variant
        candidates = []
        if vdir.is_dir():
            for adir in sorted(vdir.glob('a*'), reverse=True):
                if adir.is_dir() and adir.name[1:].isdigit() and (adir / 'qwen.png').is_file() and (adir / 'qwen.json').is_file():
                    candidates.append(int(adir.name[1:]))
        if not candidates:
            raise
        item['attempt'] = candidates[0]
        plan_changed = True
        d, rec = completed_qwen(run, item)
    if plan_changed:
        write(run / 'raw/config/plan.json', plan)
    rpath = review_dir(run) / 'review.json'
    reviews = read(rpath) if rpath.is_file() else {}
    now_utc = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    entry = dict(reviews.get(variant, {}))
    entry.update({
        'status': 'accept',
        'attempt': item['attempt'],
        'image': str(d / 'qwen.png'),
        'sha256': rec['output_sha256'],
        'user_approved': True,
        'user_approved_sha256': rec['output_sha256'],
        'user_approved_utc': now_utc,
        'notes': notes or '用户确认通过，放行进入拆层',
    })
    reviews[variant] = entry
    write(rpath, reviews)
    print(json.dumps({
        'status': 'user_approved_for_split',
        'run': str(run),
        'variant': variant,
        'attempt': item['attempt'],
        'image': str(d / 'qwen.png'),
        'sha256': rec['output_sha256'],
        'next': f'psd_workflow.py split --run "{run}"',
    }, ensure_ascii=False))
    return entry


def revise_image(
    runpath,
    variant='base_open',
    notes='',
    *,
    prefix='',
    append='',
    prompt=None,
    seed=None,
    new_input=None,
    base_attempt=None,
    edit_mode=True,
    edit_steps=20,
):
    from copy import deepcopy
    from PIL import Image, ImageOps

    run, plan = load_run(runpath)
    if not (notes or '').strip():
        raise ValueError('revise-image requires --notes explaining what to refine')
    item_idx = next((idx for idx, j in enumerate(plan['jobs']) if j['id'] == variant), None)
    if item_idx is None:
        raise ValueError(f'Unknown variant: {variant}')
    old_item = plan['jobs'][item_idx]
    old_dir = job_dir(run, old_item)
    old_png = old_dir / 'qwen.png'
    old_sha = sha(old_png) if old_png.is_file() else None

    # Resolve the exact completed attempt to edit in place when edit_mode=True
    edit_src_png = None
    edit_src_att = None
    vdir = run / 'raw/generated' / variant
    if edit_mode and not new_input and vdir.is_dir():
        if base_attempt is not None:
            cand = vdir / f'a{int(base_attempt):02d}/qwen.png'
            if cand.is_file():
                edit_src_png = cand
                edit_src_att = int(base_attempt)
        if edit_src_png is None:
            for adir in sorted(vdir.glob('a*'), reverse=True):
                if adir.is_dir() and adir.name[1:].isdigit() and (adir / 'qwen.png').is_file():
                    edit_src_png = adir / 'qwen.png'
                    edit_src_att = int(adir.name[1:])
                    break

    rpath = review_dir(run) / 'review.json'
    reviews = read(rpath) if rpath.is_file() else {}
    history_rejects = list(reviews.get(variant, {}).get('rejected_attempts', []))
    if old_sha:
        history_rejects.append({
            'attempt': old_item['attempt'],
            'image': str(old_png),
            'sha256': old_sha,
            'notes': notes.strip(),
            'rejected_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        })
    reviews[variant] = {
        'status': 'reject',
        'attempt': old_item['attempt'],
        'image': str(old_png) if old_png.is_file() else None,
        'sha256': old_sha,
        'user_approved': False,
        'user_approved_sha256': None,
        'notes': notes.strip(),
        'rejected_attempts': history_rejects,
    }
    write(rpath, reviews)

    plan_path = run / 'raw/config/plan.json'
    old_plan_sha = sha(plan_path)
    rev_dir = run / 'raw/config/plan_revisions' / f"{old_plan_sha[:12]}_a{old_item['attempt']:02d}"
    rev_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(plan_path, rev_dir / 'plan.json')
    ref_path = run / 'raw/config/qwen_reference.png'
    if ref_path.is_file():
        shutil.copyfile(ref_path, rev_dir / 'qwen_reference.png')

    draft = deepcopy(plan)
    job = draft['jobs'][item_idx]
    if (
        (old_dir / 'qwen.json').exists()
        or old_png.is_file()
        or (old_dir / 'qwen.png.request.json').exists()
        or (old_dir / 'prompt.txt').exists()
    ):
        job['attempt'] += 1
        limit = _max_attempts_limit(draft)
        if limit > 0 and job['attempt'] > limit:
            raise ValueError(f'Generation attempt limit reached (max_attempts={limit}).')
    cw, ch = draft.get('generation_canvas') or [1376, 2368]
    if edit_src_png is not None:
        job['edit_source'] = edit_src_png.relative_to(run).as_posix()
        job['edit_source_sha256'] = sha(edit_src_png)
        job['edit_source_attempt'] = edit_src_att
        job['edit_steps'] = int(edit_steps or 20)
        job['edit_seed'] = int(seed) if seed is not None else int(draft.get('seed', 42))
        if prompt is not None:
            job['prompt'] = (prefix or '') + prompt + (append or '')
        elif prefix or append:
            job['prompt'] = (
                f"{prefix or ''}以当前这张正面全身立绘为编辑底图，严格保持画面中角色的脸型五官、发型发饰、站姿、构图、画风与纯浅灰背景完全不变，"
                f"只执行以下局部修改：{notes.strip()}。{append or ''}输出一张宽{cw}高{ch}像素（{cw}x{ch}）的完整正面全身立绘。"
            )
        else:
            job['prompt'] = (
                f"以当前这张正面全身立绘为编辑底图，严格保持画面中角色的脸型五官、发型发饰、站姿、构图、画风与纯浅灰背景完全不变，"
                f"只执行以下局部修改：{notes.strip()}。输出一张宽{cw}高{ch}像素（{cw}x{ch}）的完整正面全身立绘。"
            )
    else:
        job.pop('edit_source', None)
        job.pop('edit_source_sha256', None)
        job.pop('edit_source_attempt', None)
        job.pop('edit_steps', None)
        job.pop('edit_seed', None)
        base_prompt = prompt if prompt is not None else job['prompt']
        job['prompt'] = (prefix or '') + base_prompt + (append or '')
    if seed is not None:
        draft['seed'] = int(seed)
    if new_input:
        src = Path(new_input).resolve()
        if not src.is_file():
            raise ValueError(f'Replacement --input not found: {src}')
        im = ImageOps.exif_transpose(Image.open(src)).convert('RGBA')
        if draft.get('gen_mode') == 'direct':
            im.save(ref_path, format='PNG')
            draft['generation_canvas'] = list(im.size)
        else:
            w, h = draft['generation_canvas']
            im.thumbnail((int(w * 0.92), int(h * 0.92)), Image.Resampling.LANCZOS)
            canvas = Image.new('RGBA', (w, h), 'white')
            canvas.alpha_composite(im, ((w - im.width) // 2, (h - im.height) // 2))
            canvas.convert('RGB').save(ref_path, format='PNG')
        draft['input'] = str(src)
        draft['input_sha256'] = sha(src)
        draft['reference_sha256'] = sha(ref_path)

    draft.setdefault('plan_revisions', []).append({
        'source_plan_sha256': old_plan_sha,
        'variant': variant,
        'new_attempt': job['attempt'],
        'notes': notes.strip(),
        'backup': str(rev_dir),
    })
    write(plan_path, draft)
    (run / 'raw/config' / f"{variant}_prompt.txt").write_text(job['prompt'], encoding='utf-8')
    stage = 'base' if job['kind'] == 'base' else 'variants'
    print(json.dumps({
        'status': 'revision_ready_for_regeneration',
        'run': str(run),
        'variant': variant,
        'new_attempt': job['attempt'],
        'notes': notes.strip(),
        'next': f'psd_workflow.py generate --run "{run}" --stage {stage}',
    }, ensure_ascii=False))
    return draft
def _use_kaggle():
    return os.getenv('LIVE2D_HF_BACKEND', '').strip().lower() in ('kaggle', 'kaggle_t4x2', 'kaggle-t4x2')


def _use_hf_zerogpu(stage):
    """Default to local GPU (free) unless LIVE2D_HF_BACKEND explicitly selects an HF GPU backend."""
    backend = os.getenv('LIVE2D_HF_BACKEND', '').strip().lower()
    if backend in ('', 'local', 'comfy', 'comfyui', 'off', 'none', '0', 'false', 'kaggle', 'kaggle_t4x2', 'kaggle-t4x2'):
        return False
    if backend in ('hf_l40s', 'l40s', 'l40sx1', 'hf_a10g', 'a10g', 'a10g-large', 'hf_a100', 'a100', 'a100-large', 'hf_zerogpu', 'zerogpu', 'zero-a10g', 'hf', 'gradio', 'hf-space'):
        return True
    return False


def _max_attempts_limit(plan):
    env_val = os.getenv('LIVE2D_MAX_GEN_ATTEMPTS', '').strip()
    if env_val:
        try:
            return max(0, int(env_val))
        except ValueError:
            pass
    return max(0, int(plan.get('max_attempts', 0) or 0))


def _enforce_qwen_cap(run, plan, item, target_dir):
    limit = _max_attempts_limit(plan)
    if limit <= 0:
        return
    gen = run / 'raw/generated'
    seen = set()
    if gen.is_dir():
        for pattern in ('*/a*/qwen.json', '*/a*/qwen.png.request.json'):
            for p in gen.glob(pattern):
                parent = p.parent.resolve()
                if parent != target_dir.resolve():
                    seen.add(parent)
    if item['attempt'] > limit or len(seen) >= limit:
        raise ValueError(f"Generation attempt limit reached for {item['id']}: configured max_attempts={limit}.")


def qwen_batch(runpath,stage,only=None):
    run,plan=load_run(runpath); base=plan['jobs'][0]
    if stage not in ('base', 'variants'):
        raise ValueError('Choose the base or variants stage.')
    gen_mode = plan.get('gen_mode', 'default')
    provider_spec = plan.get('provider') or {'name': 'qwen-default', 'type': 'qwen-default'}
    ptype = (provider_spec.get('type') or 'qwen-default').strip().lower()

    if gen_mode == 'direct' or ptype != 'qwen-default':
        from custom_image_gen import generate_with_provider
        selected = [i for i in plan['jobs'] if (i['kind'] == 'base') == (stage == 'base')]
        if only:
            wanted = [item.strip() for item in only.split(',') if item.strip()]
            unknown = [item for item in wanted if item not in {i['id'] for i in selected}]
            if unknown:
                raise ValueError('--only names unknown or wrong-stage jobs: ' + ','.join(unknown))
            selected = [i for i in selected if i['id'] in wanted]
        if not selected:
            print('No images planned for this stage.', flush=True)
            return 0
        reference = None
        if stage == 'variants':
            reference = approved(run, base)[0] / 'qwen.png'
        elif gen_mode in ('default', 'img2img', 'direct'):
            reference = run / 'raw/config/qwen_reference.png'
            if plan.get('reference_sha256') and sha(reference) != plan['reference_sha256']:
                raise ValueError('Conditioning reference changed')
        width, height = plan['generation_canvas']
        for item in selected:
            if frozen() != plan['frozen_sha256']:
                raise ValueError('Requirements changed during this generation batch')
            d = job_dir(run, item)
            d.mkdir(parents=True, exist_ok=True)
            rp = d / 'qwen.json'
            if rp.exists():
                rec = read(rp)
                if rec.get('status') == 'completed' and (d / 'qwen.png').is_file() and sha(d / 'qwen.png') == rec.get('output_sha256'):
                    print(item['id'] + ': reused verified custom generation result', flush=True)
                    continue
                raise ValueError(item['id'] + ': existing attempt is incomplete; inspect it and use a new attempt')
            _enforce_qwen_cap(run, plan, item, d)
            prompt_file = d / 'prompt.txt'
            prompt_file.write_text(item['prompt'], encoding='utf-8')
            started = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            seed = plan['seed'] + (item['attempt'] - 1) * 10000
            eff_mode = 'img2img' if (stage == 'variants' and gen_mode == 'text2img') else ('img2img' if gen_mode == 'default' else gen_mode)
            res = generate_with_provider(
                provider_spec,
                gen_mode=eff_mode,
                reference=reference,
                prompt=item['prompt'],
                prompt_file=prompt_file,
                output=d / 'qwen.png',
                width=width,
                height=height,
                steps=plan['qwen_steps'],
                seed=seed,
            )
            rec = {
                'status': 'completed',
                'gen_mode': eff_mode,
                'provider': provider_spec.get('name', ptype),
                'reference_sha256': sha(reference) if reference and reference.is_file() else None,
                'prompt_sha256': sha(prompt_file),
                'steps': plan['qwen_steps'],
                'seed': seed,
                'started_utc': started,
                'finished_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                **res,
            }
            write(rp, rec)
            print(f"{item['id']}: {rec['backend']} complete canvas={rec['canvas']} sha={rec['output_sha256'][:12]}; visual review pending", flush=True)
            if plan.get('require_user_approval'):
                print(
                    f"[USER GATE] 自定义模式已暂停在拆层之前，请先确认生成图：{d / 'qwen.png'}\n"
                    f"  - 确认满意并放行拆层：psd_workflow.py approve-image --run \"{run}\" --variant {item['id']} --notes \"用户确认通过\"\n"
                    f"  - 不满意继续修图：psd_workflow.py revise-image --run \"{run}\" --variant {item['id']} --notes \"<修改意见>\" --prefix \"<补充提示词>\"",
                    flush=True,
                )
        return len(selected)

    if stage == 'base' and _use_kaggle():
        import kaggle_gpu_backend
        kaggle_gpu_backend.run_project_base(run)
        return 1
    if stage == 'base' and _use_hf_zerogpu('qwen'):
        import hf_gradio_stage
        hf_gradio_stage.base(run)
        return 1
    selected=[i for i in plan['jobs'] if (i['kind']=='base')==(stage=='base')]
    if only:
        wanted=[item.strip() for item in only.split(',') if item.strip()]
        unknown=[item for item in wanted if item not in {i['id'] for i in selected}]
        if unknown: raise ValueError('--only names unknown or wrong-stage jobs: '+','.join(unknown))
        selected=[i for i in selected if i['id'] in wanted]
        print('pilot selection: '+','.join(i['id'] for i in selected),flush=True)
    if not selected:
        print('No images planned for this stage.', flush=True)
        return 0
    reference=run/'raw/config/qwen_reference.png' if stage=='base' else approved(run,base)[0]/'qwen.png'
    if stage=='base' and sha(reference)!=plan['reference_sha256']: raise ValueError('Conditioning reference changed')
    space=hf_spaces.Space('qwen') if hf_spaces.endpoint('qwen') else None
    ref_name=f"psd_{run.name}_{sha(reference)[:16]}.png"
    if space is None:
        inputdir=ROOT/'.local/comfy-runtime/input'; inputdir.mkdir(parents=True,exist_ok=True)
        ref_dest=inputdir/ref_name
        if ref_dest.exists() and sha(ref_dest)!=sha(reference): raise ValueError('Reference filename collision')
        if not ref_dest.exists(): shutil.copy2(reference,ref_dest)
    for item in selected:
        if frozen()!=plan['frozen_sha256']: raise ValueError('Requirements changed during this generation batch')
        d=job_dir(run,item); d.mkdir(parents=True,exist_ok=True); rp=d/'qwen.json'
        if not (rp.exists() and read(rp).get('status') == 'completed'):
            _enforce_qwen_cap(run, plan, item, d)
        item_ref = reference
        item_steps = int(item.get('edit_steps') or plan['qwen_steps'])
        item_seed = int(item.get('edit_seed')) if item.get('edit_seed') is not None else (plan['seed']+(item['attempt']-1)*10000)
        if stage == 'base' and item.get('edit_source'):
            cand_ref = under(run / item['edit_source'], run)
            if not cand_ref.is_file():
                raise ValueError(f"Edit source image missing: {cand_ref}")
            if item.get('edit_source_sha256') and sha(cand_ref) != item['edit_source_sha256']:
                raise ValueError('Edit source image SHA mismatch')
            item_ref = cand_ref
        item_ref_name = f"psd_{run.name}_{sha(item_ref)[:16]}.png"
        if space is None:
            inputdir=ROOT/'.local/comfy-runtime/input'; inputdir.mkdir(parents=True,exist_ok=True)
            item_ref_dest=inputdir/item_ref_name
            if item_ref_dest.exists() and sha(item_ref_dest)!=sha(item_ref): raise ValueError('Reference filename collision')
            if not item_ref_dest.exists(): shutil.copy2(item_ref,item_ref_dest)
        g=graph(item_ref_name,item['prompt'],item_steps,item_seed,f"psd_{run.name}_{item['id']}_a{item['attempt']}")
        gh=hashlib.sha256(json.dumps(g,sort_keys=True).encode()).hexdigest()
        if space is not None:
            hf_spaces.remote_qwen(space,d,g,gh,item_ref,MODELS)
            print(item['id']+': Qwen complete; visual review pending',flush=True)
            continue
        if rp.exists():
            rec=read(rp)
            if rec['graph_sha256']!=gh or rec['reference_sha256']!=sha(item_ref): raise ValueError(item['id']+': changed request; increment attempt, preserve old files')
            if rec['status']=='completed': completed_qwen(run,item); print(item['id']+': reused verified Qwen result',flush=True); continue
            if rec.get('space_url'): raise ValueError('Resume Qwen with the recorded Hugging Face Space')
            if not rec.get('prompt_id'): raise ValueError(item['id']+': unknown/rejected submission; inspect server before creating a new attempt')
        else:
            rec={'status':'submission_unknown','graph_sha256':gh,'reference_sha256':sha(item_ref),'edit_source':item.get('edit_source'),'steps':item_steps,'seed':item_seed,'models':MODELS,'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
            write(d/'workflow.json',g); write(rp,rec)
            result=request('/prompt',{'prompt':g,'client_id':str(uuid.uuid4())})
            if not result.get('prompt_id'): raise ValueError('Comfy rejected request: '+json.dumps(result))
            rec.update(prompt_id=result['prompt_id'],status='submitted'); write(rp,rec)
        start=time.monotonic()
        while True:
            entry=request('/history/'+rec['prompt_id']).get(rec['prompt_id'])
            if entry and entry.get('status',{}).get('completed'): break
            if entry and entry.get('status',{}).get('status_str')=='error': write(d/'history.json',entry); raise ValueError(item['id']+': Comfy error; inspect existing request')
            if time.monotonic()-start>3600: raise TimeoutError('Saved prompt_id timed out; resume by querying it, never resubmit')
            time.sleep(3)
        images=entry.get('outputs',{}).get('9',{}).get('images',[])
        if len(images)!=1 or images[0].get('type')!='output': raise ValueError('Expected one actual SaveImage output')
        info=images[0]; src=under(ROOT/'.local/comfy-runtime/output'/info.get('subfolder','')/info['filename'],ROOT/'.local/comfy-runtime/output')
        target=d/'qwen.png'
        if target.exists() and sha(target)!=sha(src): raise ValueError('Attempt output exists with different content')
        if not target.exists(): shutil.copy2(src,target)
        write(d/'history.json',entry); rec.update(status='completed',output_sha256=sha(target),actual_output=info); write(rp,rec)
        print(item['id']+': Qwen complete; visual review pending',flush=True)
    return len(selected)

def split_batch(runpath):
    from PIL import Image
    run,plan=load_run(runpath)
    if _use_kaggle():
        import kaggle_gpu_backend
        kaggle_gpu_backend.run_project_split(run)
        return
    if _use_hf_zerogpu('seethrough'):
        import hf_gradio_stage
        hf_gradio_stage.split(run)
        return
    if plan.get('st_head_condition_xyxy') is not None:
        raise ValueError('This run requires an explicit head-conditioning adapter; refusing the old default crop entry point')
    space=hf_spaces.Space('seethrough') if hf_spaces.endpoint('seethrough') else None
    for item in plan['jobs']:
        if frozen()!=plan['frozen_sha256']: raise ValueError('Requirements changed during this split batch')
        d,q=approved(run,item); dest=split_dir(run,item); receipt=dest/'execution-receipt.json'; registry=dest/'raw-parts.json'
        if receipt.exists():
            rec=read(receipt)
            if rec['status']!='completed' or rec['input_sha256']!=q['output_sha256']: raise ValueError(item['id']+': partial/failed/stale SeeThrough run; inspect and use a new attempt')
        elif space is not None:
            hf_spaces.remote_split(space,d/'qwen.png',dest,plan,verify_frozen_docs(ROOT),validate_st,RAW_TAGS)
        else:
            if (dest.parent/('.'+dest.name+'.hf-job.json')).exists():
                raise ValueError('Resume SeeThrough with the recorded Hugging Face Space')
            cmd=[sys.executable,str(ROOT/'tools/run_seethrough.py'),'--input',str(d/'qwen.png'),'--output',str(dest),'--resolution',str(plan['st_resolution']),'--steps',str(plan['st_steps']),'--seed',str(plan['seed'])]
            with (d/'split-launch.log').open('w',encoding='utf-8') as log: rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
            if rc: raise ValueError(item['id']+': SeeThrough failed; see split-launch.log')
        if frozen()!=plan['frozen_sha256']: raise ValueError('Requirements changed while SeeThrough was running')
        rec=read(receipt)
        validate_st(plan,rec,sha(d/'qwen.png'))
        if registry.exists():
            for part in read(registry)['parts']:
                if sha(dest/'qwen'/part['source'])!=part['sha256']: raise ValueError('Raw output changed after completion')
            print(item['id']+': reused verified raw split',flush=True); continue
        parts=[]
        for tag in sorted(RAW_TAGS):
            p=dest/'qwen'/(tag+'.png')
            if p.exists():
                im=Image.open(p)
                if im.mode!='RGBA': raise ValueError('Raw part is not RGBA: '+str(p))
                parts.append({'source':p.name,'sha256':sha(p),'canvas':list(im.size),'nonempty':im.getchannel('A').getbbox() is not None})
        if not parts: raise ValueError('No raw generated parts')
        write(registry,{'variant':item['id'],'qwen_sha256':q['output_sha256'],'seethrough_receipt_sha256':sha(receipt),'parts':parts})
        print(item['id']+': raw split registered; part review pending',flush=True)
def load_derived(split,item,table):
    """Registered exact partitions of a cloth piece (structural split, then occlusion split).

    Each registry must be an exact partition of its own parent: children alpha union reproduces
    the parent alpha and every child pixel is the parent's own pixel (no repaint, no invention).
    The occlusion registry splits an already derived piece into the part in front of the legs
    and the part behind them, measured against the same direction's leg parts and src_img.
    """
    import numpy as np
    from PIL import Image
    ddir=split/'derived'
    if not ddir.is_dir(): return None
    regs=[('derived-parts.json','structural-part-subdivision/1'),('occlusion/occlusion-parts.json','occlusion-part-split/1')]
    children={}; masks={}; found=False
    for rel,schema in regs:
        rp=ddir/rel
        if not rp.is_file(): continue
        found=True
        reg=read(rp)
        if reg.get('schema')!=schema: raise ValueError('Unknown subdivision registry schema: '+rel)
        if reg.get('variant')!=item['id']: raise ValueError('Subdivision registry belongs to another variant')
        if reg.get('native_clustering_claim') is not False: raise ValueError('A partition registry must not claim native clustering')
        parents=[]
        if schema=='structural-part-subdivision/1':
            for parent in reg['parents']:
                parents.append({'parent':parent['source'],'root':split/'qwen','parent_sha':parent['sha256'],'maskdir':ddir,
                                'raw':True,'mask':parent['mask'],'mask_sha':parent['mask_sha256'],
                                'children':[(c['file'],c['sha256']) for c in parent['children'] if not c.get('empty')]})
        else:
            p=reg['parent']
            parents.append({'parent':p['source'],'root':ddir,'parent_sha':p['sha256'],'raw':False,'maskdir':ddir/'occlusion',
                            'mask':reg['mask'],'mask_sha':reg['mask_sha256'],
                            'children':[('occlusion/'+o['source'],o['sha256']) for o in reg['outputs']]})
        for rec in parents:
            pp=under(rec['root']/rec['parent'],rec['root'])
            if not pp.is_file(): raise ValueError('Subdivision parent missing: '+rec['parent'])
            if sha(pp)!=rec['parent_sha']: raise ValueError('Subdivision parent hash changed: '+rec['parent'])
            if rec['raw']:
                if rec['parent'] not in table: raise ValueError('Derived parent is not a registered raw part')
                if table[rec['parent']]['sha256']!=rec['parent_sha']: raise ValueError('Derived parent registration mismatch')
            mp=under(rec['maskdir']/rec['mask'],ddir)
            if sha(mp)!=rec['mask_sha']: raise ValueError('Subdivision mask changed')
            masks[rec['parent']]={'file':rec['mask'],'sha256':rec['mask_sha']}
            parent_img=np.array(Image.open(pp).convert('RGBA')); pa=parent_img[:,:,3]
            union=np.zeros_like(pa); kept=[]
            for name,digest in rec['children']:
                cp=under(ddir/name,ddir)
                if not cp.is_file(): raise ValueError('Derived child missing: '+name)
                if sha(cp)!=digest: raise ValueError('Derived child hash changed: '+name)
                a=np.array(Image.open(cp).convert('RGBA'))
                if a.shape!=parent_img.shape: raise ValueError('Derived child canvas differs from its parent')
                union=np.maximum(union,a[:,:,3]); kept.append((name,digest,a))
            if not np.array_equal(union,pa): raise ValueError('Derived children do not reproduce the parent alpha exactly')
            for name,digest,a in kept:
                m=a[:,:,3]>0
                if not np.array_equal(a[m],parent_img[m]): raise ValueError('Derived pixels differ from the parent pixels')
                children[name]={'parent':rec['parent'],'parent_sha256':rec['parent_sha'],
                                'sha256':digest,'mask':rec['mask'],'mask_sha256':rec['mask_sha'],'registry':rel}
    if not found: return None
    return {'children':children,'masks':masks,'method':'registered exact partition (structural and/or occlusion)','params':{}}
def load_native_subdivision(split,item,table):
    """Registered native depth/LaMa subdivision outputs of a raw cloth part.

    SeeThrough's receipt proves the parent part hash, pinned upstream commit, the exact
    unmodified native call and the bundled LaMa weight hash. The admitted layer is one of
    those native outputs (a complete back plane with neural completion), so it is NOT a
    visible-pixel fragment and no pixel was painted outside the native backend.
    """
    base=split/'subdivision'
    if not base.is_dir(): return None
    out={}
    for part in ['bottomwear','topwear','handwear','back hair']:
        rec_path=base/part/'execution-receipt.json'
        if not rec_path.is_file(): continue
        rec=read(rec_path)
        if rec.get('schema')!='native-part-subdivision/1': raise ValueError('Unknown native subdivision schema')
        if rec.get('status')!='native_candidates_generated_needs_visual_review': raise ValueError('Native subdivision was not completed: '+part)
        if rec.get('variant')!=item['id'] or rec.get('part')!=part: raise ValueError('Native subdivision receipt belongs to another variant/part')
        if rec.get('upstream_commit')!='df019de5129d6c4b406587a14c3501669441a783': raise ValueError('Native subdivision upstream changed')
        if part+'.png' not in table: raise ValueError('Native subdivision parent is not a registered raw part')
        if rec.get('parent_raw_sha256')!=table[part+'.png']['sha256']: raise ValueError('Native subdivision parent hash mismatch')
        weights=rec.get('neural_weights') or {}
        ckpt=ROOT/'.local/cache/see-through-torch/hub/checkpoints/lama_large_512px.ckpt'
        if not weights.get('sha256') or sha(ckpt)!=weights['sha256']: raise ValueError('Bundled LaMa weights changed')
        if rec.get('source_unchanged') is not True: raise ValueError('Native subdivision did not verify its unchanged source')
        clusters=set()
        for entry in rec.get('outputs',[]):
            rel='subdivision/'+part+'/cluster_'+str(entry['cluster'])+'_full.png'
            p=under(split/rel,split)
            if not p.is_file(): raise ValueError('Native subdivision output missing: '+rel)
            if sha(p)!=entry['full_sha256']: raise ValueError('Native subdivision output changed: '+rel)
            clusters.add(entry['cluster'])
            out[rel]={'part':part,'parent_sha256':rec['parent_raw_sha256'],'receipt_sha256':sha(rec_path),
                      'depth_median':entry.get('depth_median'),'upstream_commit':rec['upstream_commit'],
                      'weights_sha256':weights['sha256'],'operation':rec['operation'],'cluster':entry['cluster']}
        if len(clusters)<2: raise ValueError('Native subdivision produced a single cluster: '+part)
    return out or None
def export_psds(runpath):
    import numpy as np
    from PIL import Image, ImageCms
    from psd_tools import PSDImage
    from psd_tools.constants import Resource
    from psd_tools.psd.image_resources import ImageResource
    sys.path.insert(0,str(ROOT/'.local/psdkit')); from psd_builder import build_psd
    run,plan=load_run(runpath); mappings=read(review_dir(run)/'mapping.json')['variants']; reviews=read(review_dir(run)/'parts_review.json')
    # Validate the full batch before writing anything. No PNG repair, crop, scale or arbitrary source file is accepted.
    prepared=[]; batch_canvas=None
    for item in plan['jobs']:
        d,q=approved(run,item); split=split_dir(run,item); registry=read(split/'raw-parts.json'); rec=read(split/'execution-receipt.json')
        validate_st(plan,rec,q['output_sha256'])
        if rec['status']!='completed' or rec['input_sha256']!=q['output_sha256'] or registry['qwen_sha256']!=q['output_sha256'] or registry['seethrough_receipt_sha256']!=sha(split/'execution-receipt.json'): raise ValueError('Source chain changed')
        table={p['source']:p for p in registry['parts']}
        derived=load_derived(split,item,table)
        native=load_native_subdivision(split,item,table)
        # Optional prepared generic assets (frozen doc §0/§2): a registered, licence-carrying
        # library part may enter the PSD as a visible layer. Nothing else is relaxed.
        libreg=None; libtable={}
        library=run/'processed/library'/item['id']/f"a{item['attempt']:02d}"
        libp=library/'library-parts.json'
        if libp.exists():
            libreg=read(libp)
            if libreg.get('variant')!=item['id']: raise ValueError('Library registry belongs to another variant')
            if not libreg.get('asset_id') or not libreg.get('license'): raise ValueError('Library registry lacks asset id or licence')
            libtable={p['source']:p for p in libreg['parts']}
        mapping=mappings[item['id']]; pr=reviews[item['id']]
        layers=[]; names=set(); used=set(); order=[]; provenance=[]
        for entry in mapping['layers']:
            slot=entry['slot']; source=entry['source']; kind=entry.get('source_kind','seethrough_raw')
            if slot in names or source in used: raise ValueError('Duplicate slot/source')
            if any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in slot): raise ValueError('Use unique stable lowercase ASCII slot names')
            if kind=='library':
                if not libreg or source not in libtable: raise ValueError('Unregistered library source')
                lp=libtable[source]
                if entry['sha256']!=lp['sha256']: raise ValueError('Mapping uses stale library hash')
                if lp.get('asset_id')!=libreg['asset_id']: raise ValueError('Library layer asset id mismatch')
                p=under(library/'library_parts'/source,library/'library_parts')
                if sha(p)!=entry['sha256']: raise ValueError('Library part hash changed')
                provenance.append({'slot':slot,'source_kind':'library','asset_id':libreg['asset_id'],
                                   'asset_slug':libreg['asset_slug'],'asset_shape':libreg['shape'],
                                   'translation':libreg['translation'],'license':libreg['license'],
                                   'file_sha256':entry['sha256']})
            elif kind=='native_derived':
                if derived is None: raise ValueError('No subdivision registry for a native_derived layer')
                if source not in derived['children']: raise ValueError('Unregistered native-derived source')
                child=derived['children'][source]
                if entry['sha256']!=child['sha256']: raise ValueError('Mapping uses stale derived hash')
                if entry.get('parent')!=child['parent']: raise ValueError('Derived layer parent mismatch')
                mask=derived['masks'][child['parent']]
                if entry.get('subdivision_mask_sha256')!=mask['sha256']: raise ValueError('Derived layer mask record mismatch')
                p=under(split/'derived'/source,split/'derived')
                if sha(p)!=entry['sha256']: raise ValueError('Derived part hash changed')
                provenance.append({'slot':slot,'source_kind':'native_derived','source':source,
                                   'parent':child['parent'],'parent_sha256':child['parent_sha256'],
                                   'subdivision_mask':mask['file'],'subdivision_mask_sha256':mask['sha256'],
                                   'subdivision_method':derived['method'],'subdivision_params':derived['params'],
                                   'native_clustering_claim':False,'file_sha256':entry['sha256']})
            elif kind=='native_subdivision':
                if not native or source not in native: raise ValueError('Unregistered native subdivision source')
                n=native[source]
                p=under(split/source,split)
                if entry['sha256']!=sha(p): raise ValueError('Native subdivision layer hash changed')
                if entry.get('subdivision_receipt_sha256')!=n['receipt_sha256']: raise ValueError('Native subdivision receipt record mismatch')
                if entry.get('parent')!=n['part']+'.png' or entry.get('parent_sha256')!=n['parent_sha256']: raise ValueError('Native subdivision parent record mismatch')
                provenance.append({'slot':slot,'source_kind':'native_subdivision','source':source,
                                   'parent':n['part']+'.png','parent_sha256':n['parent_sha256'],
                                   'subdivision_receipt':n['part']+' receipt','subdivision_receipt_sha256':n['receipt_sha256'],
                                   'depth_median':n['depth_median'],'upstream_commit':n['upstream_commit'],
                                   'lama_weights_sha256':n['weights_sha256'],'operation':n['operation'],
                                   'file_sha256':entry['sha256']})
            else:
                if source not in table or Path(source).stem not in RAW_TAGS: raise ValueError('Duplicate slot/source or non-raw source')
                if entry['sha256']!=table[source]['sha256']: raise ValueError('Mapping uses stale source hash')
                p=under(split/'qwen'/source,split/'qwen')
                if sha(p)!=entry['sha256']: raise ValueError('Raw part hash changed')
                provenance.append({'slot':slot,'source_kind':'seethrough_raw','source':source,'file_sha256':entry['sha256']})
            review=pr.get(slot,{})
            if review.get('status')!='pass' or review.get('sha256')!=sha(p) or not review.get('notes'): raise ValueError('Each actual part needs current isolated/occlusion visual review')
            im=Image.open(p).convert('RGBA')
            if not im.getchannel('A').getbbox(): raise ValueError('Empty part cannot impersonate a present slot')
            if im.size!=(plan['st_resolution'],plan['st_resolution']): raise ValueError('Part canvas differs from the recorded inference resolution')
            anchors=review.get('anchors',[]); check=review.get('check_point',{})
            if len(anchors)<3 or review.get('transform')!='identity': raise ValueError('Record at least three measured anchors, one independent point and the identity transform')
            seen_points=set()
            for point in anchors+[check]:
                xy=point.get('xy',[])
                if not point.get('label') or len(xy)!=2 or not all(isinstance(v,int) for v in xy): raise ValueError('Measured point labels and integer canvas coordinates required')
                x,y=xy
                if tuple(xy) in seen_points or not (0<=x<im.width and 0<=y<im.height) or im.getpixel((x,y))[3]==0: raise ValueError('Anchor/check point duplicated, outside canvas or outside part content')
                seen_points.add(tuple(xy))
            if batch_canvas is None: batch_canvas=im.size
            if im.size!=batch_canvas: raise ValueError('Mixed inference canvases; do not stretch parts to fit')
            group=entry['group']
            if not isinstance(group,str) or not group: raise ValueError('A semantic group is required')
            layers.append({'name':slot,'group':group,'image':im,'visible':True}); order.append(slot); names.add(slot); used.add(source)
        if not layers: raise ValueError('No selected parts')
        missing=mapping.get('missing')
        if not isinstance(missing,list) or not mapping.get('visual_notes'): raise ValueError('Missing list and observed mapping notes are mandatory')
        handoff_data = None
        if plan['route']==NATIVE_FRONT and item['id']=='base_open':
            from rigging_handoff import make_handoff
            handoff_data = make_handoff(mapping, layers, split/'qwen/src_img.png', None, plan, item)
        prepared.append((item,mapping,layers,order,libreg,provenance,handoff_data))
    outroot=ROOT/'output/psd'/plan['run_id']; outroot.mkdir(parents=True,exist_ok=True)
    n=1
    while (outroot/f'export_{n:03d}').exists(): n+=1
    output=outroot/f'export_{n:03d}'; output.mkdir()
    results=[]
    for item,mapping,layers,order,libreg,provenance,handoff_data in prepared:
        incomplete=bool(mapping['missing']); name=item['id']+('_INCOMPLETE' if incomplete else '')+'.psd'; path=output/name
        result=build_psd(canvas_size=batch_canvas,layers=layers,out_path=path,keep_channels=True,overwrite=False)
        if result['reordered']: raise ValueError('Interleaved groups changed draw order; fix mapping in a new export')
        psd=PSDImage.open(path); psd.image_resources[Resource.ICC_PROFILE]=ImageResource(key=Resource.ICC_PROFILE,data=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes())
        # Preserve merged-image transparency as well as actual per-layer alpha.
        # A positive layer_count makes readers treat channel 4 as an auxiliary
        # channel and display RGB noise under transparent parts of the preview.
        from psd_tools.constants import Tag
        psd.tagged_blocks.set_data(Tag.SAVING_MERGED_TRANSPARENCY)
        psd.save(path)
        psd=PSDImage.open(path); actual=[l for l in psd.descendants() if not l.is_group()]
        if [l.name for l in actual]!=order or len(actual)!=len(layers): raise ValueError('PSD actual layer names/order mismatch')
        hashes=[]
        for layer,expected in zip(actual,layers):
            if not layer.visible or layer.has_mask(): raise ValueError('Unexpected hidden layer or unapplied mask')
            canvas=Image.new('RGBA',batch_canvas); canvas.paste(layer.topil().convert('RGBA'),(layer.left,layer.top))
            a=np.array(canvas); b=np.array(expected['image']); mask=(a[...,3]>0)|(b[...,3]>0)
            if not np.array_equal(a[...,3],b[...,3]) or not np.array_equal(a[...,:3][mask],b[...,:3][mask]): raise ValueError('PSD pixels/coordinates differ from verified source')
            part_record=reviews[item['id']][layer.name]
            hashes.append({'slot':layer.name,'rgba_pixel_sha256':hashlib.sha256(a.tobytes()).hexdigest(),'bbox':list(layer.bbox),'transform':'identity','anchors':part_record['anchors'],'check_point':part_record['check_point']})
        results.append({'variant':item['id'],'file':name,'sha256':sha(path),'incomplete':incomplete,
                        'missing':mapping['missing'],'layers':hashes,'psd_roundtrip_pass':True,
                        'library_asset': (None if not libreg else {'asset_id':libreg['asset_id'],'asset_slug':libreg['asset_slug'],'shape':libreg['shape'],'translation':libreg['translation'],'license':libreg['license']}),
                        'provenance':provenance})
        if handoff_data is not None:
            handoff = output/'rigging_handoff.json'
            write(handoff, {**handoff_data, 'psd_sha256':results[-1]['sha256']})
            results[-1]['rigging_handoff'] = {'file':handoff.name,'sha256':sha(handoff)}
    shutil.copy2(run/'raw/config/plan.json',output/'plan.json')
    for f in ['mapping.json','review.json','parts_review.json']: shutil.copy2(review_dir(run)/f,output/f)
    write(output/'manifest.json',{'schema':'psd-material-export/1','run_id':plan['run_id'],'canvas':list(batch_canvas),'user_acceptance':False,'cubism_motion_verified':False,'source_policy':'registered raw SeeThrough generated semantic parts, registered structural subdivisions of those parts (front/back skirt), plus registered prepared generic assets with recorded licence and class="library" provenance; no hidden references, no original-image pixels','files':results})
    write(run/'processed/export_manifest.json',{'output':str(output),'manifest_sha256':sha(output/'manifest.json'),'user_acceptance':False})
    print(json.dumps({'output':str(output),'psd_count':len(results),'incomplete_count':sum(r['incomplete'] for r in results),'user_acceptance':False},ensure_ascii=False))

def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='command',required=True)
    sub.add_parser('preflight')
    p=sub.add_parser('new')
    p.add_argument('--input', help='Input single character image (required for default/img2img/direct; optional for text2img)')
    p.add_argument('--route', choices=[NATIVE_FRONT, DIRECTION_SWAP], default=NATIVE_FRONT)
    p.add_argument('--grid', type=int, choices=[9, 25], help='Direction-swap source views including the front.')
    p.add_argument('--state', dest='states', action='append', help='Add a named front expression, eye or hand source. Repeat for additional states.')
    p.add_argument('--project')
    p.add_argument('--gen-mode', choices=['default', 'img2img', 'text2img', 'direct'], default='default',
                   help='default: beginner single-image -> Live2D; img2img: custom model img2img; text2img: self-design without input image; direct: bring your own frontal art')
    p.add_argument('--provider', help='Image generation provider name or builtin type (qwen-default, hf-gradio, hf-inference, local-diffusers, comfyui, openai-compat, custom-cmd, direct)')
    p.add_argument('--provider-config', help='JSON file defining custom local/HF generation providers (see config/gen_providers.example.json)')
    p.add_argument('--design-prompt', help='Custom character design prompt (required for --gen-mode text2img, optional for img2img)')
    p.add_argument('--design-prompt-file', help='Path to a text file containing the custom character design prompt')
    p.add_argument('--canvas', help='Optional explicit generation canvas WxH, e.g. 960x1664')
    p.add_argument('--max-attempts', type=int, default=0, help='Optional generation attempt cap (0 = unlimited)')
    p.add_argument('--require-user-approval', dest='require_user_approval', action='store_true', default=None,
                   help='Pause after generation and require explicit user approval before SeeThrough split (automatic for custom modes)')
    p.add_argument('--no-user-approval', dest='require_user_approval', action='store_false',
                   help='Disable the pre-split user approval pause (default for beginner single-image mode)')
    p=sub.add_parser('scaffold'); p.add_argument('--project',required=True)
    for gen_cmd in ('qwen', 'generate'):
        p=sub.add_parser(gen_cmd); p.add_argument('--run',required=True); p.add_argument('--stage',choices=['base','variants'],required=True)
        p.add_argument('--only',help='comma-separated job ids: pilot a subset of the selected stage; completed jobs are still verified and reused')
    for app_cmd in ('approve-image', 'approve-base'):
        p=sub.add_parser(app_cmd)
        p.add_argument('--run', required=True)
        p.add_argument('--variant', default='base_open')
        p.add_argument('--attempt', type=int, default=None, help='可选：指定要放行的历史尝试编号（如 1/2/3）')
        p.add_argument('--notes', default='用户确认通过，放行进入拆层')
    for rev_cmd in ('revise-image', 'revise-base'):
        p=sub.add_parser(rev_cmd)
        p.add_argument('--run', required=True)
        p.add_argument('--variant', default='base_open')
        p.add_argument('--notes', required=True, help='Feedback explaining why the image needs refinement')
        p.add_argument('--prefix', default='', help='Text prepended to the generation prompt')
        p.add_argument('--append', default='', help='Text appended to the generation prompt')
        p.add_argument('--prompt', help='Optional full replacement prompt')
        p.add_argument('--seed', type=int, help='Optional new random seed')
        p.add_argument('--base-attempt', type=int, default=None, help='Optional attempt number to edit in-place')
        p.add_argument('--from-scratch', action='store_true', help='Regenerate from raw reference instead of direct image editing')
        p.add_argument('--input', dest='new_input', help='Optional replacement reference/direct image')
    for c in ['split','export']: p=sub.add_parser(c); p.add_argument('--run',required=True)
    a=ap.parse_args()
    if a.command=='preflight': preflight()
    elif a.command=='new':
        new_run(
            a.input, a.grid, a.project,
            route=a.route, states=a.states, gen_mode=a.gen_mode,
            provider=a.provider, provider_config=a.provider_config,
            design_prompt=a.design_prompt, design_prompt_file=a.design_prompt_file,
            canvas_spec=a.canvas, max_attempts=a.max_attempts,
            require_user_approval=a.require_user_approval,
        )
    elif a.command=='scaffold': scaffold(a.project)
    elif a.command in ('qwen', 'generate'): qwen_batch(a.run,a.stage,a.only)
    elif a.command in ('approve-image', 'approve-base'): approve_image(a.run, a.variant, a.notes, attempt=a.attempt)
    elif a.command in ('revise-image', 'revise-base'):
        revise_image(
            a.run, a.variant, a.notes,
            prefix=a.prefix, append=a.append, prompt=a.prompt, seed=a.seed, new_input=a.new_input,
            base_attempt=a.base_attempt, edit_mode=not a.from_scratch,
        )
    elif a.command=='split': split_batch(a.run)
    elif a.command=='export': export_psds(a.run)
if __name__=='__main__':
    try: main()
    except Exception as exc: print('STOP: '+str(exc),file=sys.stderr); sys.exit(1)
