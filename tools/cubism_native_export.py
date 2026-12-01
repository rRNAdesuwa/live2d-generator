"""Version-scoped native SDK export from a saved, user-owned CMO3.

Uses the installed 5.3.04 converter and SDK packager in an isolated JVM, with the
same serialization-filter initialization as native model saving. No installed
code or licensing state is changed. The original CMO3 is never saved by the JVM.
"""
from pathlib import Path
import argparse,hashlib,json,math,os,re,subprocess,sys,time,traceback

ROOT=Path(__file__).resolve().parents[1]
JAR_SHA='c9bb3e9960bf49908a531b7010421c393a8dd5f9376745eb6fdb273f41a1cf5d'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def runtime_path():
    installed = Path('C:/Program Files/Live2D Cubism 5.3/app')
    for candidate in (installed, ROOT/'.local/cache/cubism-5.3.04/app'):
        jar = candidate/'lib/Live2D_Cubism.jar'
        if jar.is_file() and sha(jar) == JAR_SHA:
            return candidate
    return installed

APP = runtime_path()

def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--pixels-per-unit',type=float,required=True)
    p.add_argument('--origin',type=float,nargs=2,metavar=('X_PIXELS','Y_PIXELS'))
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--heap-gb',type=int,choices=[2,4,8,12,16],default=2)
    p.add_argument('--timeout-seconds',type=int,default=120)
    p.add_argument('--no-preview-bundle',action='store_true',help='Skip generating .preview.motion3.json and .preview_presets.json')
    return p.parse_args()

def finish_stage(name, started):
    finished = time.perf_counter()
    print(f'[export timing] {name} {finished - started:.6f} s', flush=True)
    return finished

def read_stage_timings(log_path):
    timings = {}
    try:
        with log_path.open(encoding='utf-8', errors='replace') as log:
            for line in log:
                match = re.fullmatch(r'\[export timing\] ([a-z_]+) (\d+\.\d+) s', line.rstrip())
                if match:
                    timings[match[1]] = float(match[2])
    except OSError:
        pass  # Timing diagnostics must not mask a worker error or timeout.
    return timings

def worker(a):
    sys.path.insert(0,str(ROOT/'.local/cubism_api/python'))
    import jpype as j
    started = time.perf_counter()
    j.startJVM('-Djava.awt.headless=true',f'-Xmx{a.heap_gb}g',
        '-DlogsFilePath='+str(a.output_dir),
        '-DlogFilename='+str(a.output_dir/'native.log'),
        '-Djava.library.path='+str(APP/'lib'),
        jvmpath=str(APP/'jre/bin/server/jvm.dll'),
        classpath=[str(p) for p in (APP/'lib').rglob('*.jar')],convertStrings=False)
    started = finish_stage('jvm_startup', started)
    prefix='com.live2d.cubism.doc.model.'
    S=prefix+'CModelSource';T=prefix+'exporter.CMocExportSetting'

    def invoke(owner,name,types,args):
        types=[j.JClass(t).class_ if isinstance(t,str) else t for t in types]
        method=owner.getClass().getDeclaredMethod(name,*types)
        method.setAccessible(True)
        return method.invoke(owner,*args)

    def companion(cls):return cls.class_.getField('a').get(None)

    j.JClass('com.live2d.graphics.filter.CubismStaticFilterLibrary').INSTANCE.initFilter()
    C=j.JClass(S);C.Companion.c();File=j.JClass('java.io.File')
    started = finish_stage('cubism_init', started)
    source=C.Companion.a(File(str(a.source)),False)
    started = finish_stage('model_read', started)
    canvas=source.getCanvas()
    width,height=int(canvas.getPixelWidth()),int(canvas.getPixelHeight())
    origin=a.origin or [width/2,height/2]
    if not source.getTextureManager().checkTextureAtlasForExport(False,False,False,False):
        raise ValueError('Native texture-atlas export validation failed; fix and save the atlas in Editor')
    getattr(C,'verify$default')(source,True,None,2,None)
    W=j.JClass(prefix+'exporter.w');converter=W()
    setting=j.JClass(T)()
    setting.setExportFormat(j.JClass(prefix+'exporter.CMocExportFormat').V5_03_00)
    setting.setOriginX(origin[0]);setting.setOriginY(origin[1])
    setting.setPixelsPerUnit(a.pixels_per_unit);setting.setEnableExtendEdgeColor(True)
    invoke(converter,'a',[T],[setting])
    Progress='com.live2d.util.a.a'
    result=invoke(converter,'a',[S,Progress],[source,j.JObject(None,j.JClass(Progress))])
    started = finish_stage('model_convert', started)
    B=j.JClass(prefix+'exporter.b');package=companion(B)
    method=next(m for m in package.getClass().getDeclaredMethods()
        if str(m.getName())=='a' and len(m.getParameterTypes())==13 and not m.isSynthetic())
    method.setAccessible(True)
    Format=j.JClass(prefix+'exporter.CModelJsonFormat')
    export_type=method.getParameterTypes()[-1].getEnumConstants()[0]
    files=method.invoke(package,j.JString(a.source.stem),source,result,Format.valueOf('V3'),j.JInt(1),
        j.JBoolean(True),j.JBoolean(False),j.JBoolean(False),j.JBoolean(True),
        j.JBoolean(True),j.JBoolean(False),j.JBoolean(True),export_type)
    started = finish_stage('runtime_package', started)
    for pair in files:
        path=a.output_dir/str(pair.component1())
        if not path.resolve().is_relative_to(a.output_dir):raise ValueError('Unsafe native output path')
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as handle:handle.write(bytes(memoryview(pair.component2())))
    (a.output_dir/'native_settings.json').write_text(json.dumps({
        'canvas':[width,height],'origin_pixels':origin,'pixels_per_unit':a.pixels_per_unit,
        'sdk':'5.3','edge_color_extension':True,'texture_reduction':1,
        'export_invisible_parts':False,'export_invisible_artmeshes':False,
        'physics_export':'native packaging enabled; one-input/one-output fixture verified; production physics still requires dynamic QA',
        'motion_sync_export':False
    },ensure_ascii=False,indent=2),encoding='utf-8')
    finish_stage('write_files', started)
    return 0

def main(a):
    a.source=a.source.resolve();a.output_dir=a.output_dir.resolve()
    if a.source.suffix.lower()!='.cmo3' or not a.source.is_file():raise ValueError('Expected an existing CMO3')
    if not math.isfinite(a.pixels_per_unit) or a.pixels_per_unit<=0:raise ValueError('Positive finite pixels-per-unit required')
    if a.origin and not all(math.isfinite(v) for v in a.origin):raise ValueError('Origin must be finite pixel coordinates')
    if sha(APP/'lib/Live2D_Cubism.jar')!=JAR_SHA:raise ValueError('Installed Cubism artifact differs from the verified version')
    from cubism_doc_api import ModelDocument
    ModelDocument(a.source) # Schema and graph-reference checks before starting Java.
    before=sha(a.source)
    a.output_dir.mkdir(parents=True,exist_ok=False)
    started=time.time();receipt={'status':'running','source':str(a.source),'source_sha256':before,
        'installed_jar_sha256':JAR_SHA,'backend':'installed_native_CMocExporter_and_SDK_packager',
        'limitations':'Verified on the current mouth rigs and hierarchy diagnostic; not a blanket Editor feature-compatibility claim.'}
    record=a.output_dir/'export_receipt.json'
    record.write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    cmd=[sys.executable,'-B',str(Path(__file__).resolve()),str(a.source),'--output-dir',str(a.output_dir),
        '--pixels-per-unit',str(a.pixels_per_unit),'--worker','--heap-gb',str(a.heap_gb)]
    if a.origin:cmd+=['--origin',*[str(v) for v in a.origin]]
    log_path = a.output_dir/'export.log'
    try:
        with log_path.open('w',encoding='utf-8') as log:
            run=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout_seconds)
        if run.returncode:raise RuntimeError('Native export worker failed; see export.log')
        if sha(a.source)!=before:raise RuntimeError('Source changed during export; reject this result')
        preview_bundle = None
        if not a.no_preview_bundle:
            model3_files = sorted(a.output_dir.glob('*.model3.json'))
            if model3_files:
                from build_preview_bundle import generate_preview_bundle
                preview_bundle = generate_preview_bundle(model3_files[0], register_in_model3=True)
        files=[p for p in a.output_dir.rglob('*') if p.is_file() and p.suffix not in ['.log'] and p!=record]
        receipt.update(status='generated_needs_runtime_and_visual_qa',elapsed_seconds=time.time()-started,
            source_unchanged=True,preview_bundle=preview_bundle,
            outputs=[{'path':p.relative_to(a.output_dir).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files])
    except Exception as e:
        receipt.update(status='failed',elapsed_seconds=time.time()-started,error=str(e))
        raise
    finally:
        receipt['worker_timings_seconds'] = read_stage_timings(log_path)
        record.write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':receipt['status'],'output_dir':str(a.output_dir)},ensure_ascii=False))
    return 0

if __name__=='__main__':
    args=arguments()
    if args.worker:
        try:exit_code=worker(args)
        except BaseException:traceback.print_exc();exit_code=1
        # Headless AWT/resource timers can keep JVM shutdown alive. This process
        # owns only this conversion JVM; flush and exit it after the native work.
        sys.stdout.flush();sys.stderr.flush();os._exit(exit_code)
    sys.exit(main(args))
