"""Import validated physics3 settings through the installed Cubism 5.3.04 API.

Native import replaces the physics settings collection. Only a new CMO3 is
published, with explicit replacement required if the source already has physics.
"""
from pathlib import Path
import argparse,json,math,os,subprocess,sys,tempfile,time,traceback
from cubism_native_export import ROOT,APP,JAR_SHA,sha

def reject_constant(value):raise ValueError('Non-finite JSON number: '+value)

def validate(data,parameters):
    def number(v):
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v):raise ValueError('Finite number required')
        return v
    def vector(v):
        number(v['X']);number(v['Y'])
    def weight(v):
        if not 0<=number(v)<=100:raise ValueError('Weight must be 0..100')
    def integer(v):
        if type(v) is not int:raise ValueError('Integer required')
        return v
    if data['Version']!=3:raise ValueError('Only physics3 Version 3 is admitted')
    settings=data['PhysicsSettings'];meta=data['Meta']
    if not settings:raise ValueError('Use a separate explicit operation to clear physics')
    ids=[s['Id'] for s in settings]
    if any(not isinstance(s,str) or not s for s in ids) or len(set(ids))!=len(ids):raise ValueError('Unique setting IDs required')
    dictionary=meta['PhysicsDictionary']
    if len(dictionary)!=len(settings) or {d['Id'] for d in dictionary}!=set(ids):raise ValueError('PhysicsDictionary must match settings')
    if any(not isinstance(d['Name'],str) or not d['Name'] for d in dictionary):raise ValueError('Setting names required')
    vector(meta['EffectiveForces']['Gravity']);vector(meta['EffectiveForces']['Wind'])
    if number(meta['Fps'])<=0:raise ValueError('Positive Fps required')
    for s in settings:
        vertices=s['Vertices']
        if len(vertices)<2:raise ValueError('At least root and one moving vertex required')
        for i,v in enumerate(vertices):
            vector(v['Position'])
            if not 0<=number(v['Mobility'])<=1:raise ValueError('Mobility must be 0..1')
            if any(number(v[k])<0 for k in ['Delay','Acceleration','Radius']):raise ValueError('Negative particle property')
            if i and v['Radius']<=0:raise ValueError('Moving particle radius must be positive')
        for name in ['Position','Angle']:
            n=s['Normalization'][name]
            lo,de,hi=[number(n[k]) for k in ['Minimum','Default','Maximum']]
            if not lo<=de<=hi or lo==hi:raise ValueError('Invalid normalization range')
        for kind,field in [('Input','Source'),('Output','Destination')]:
            if not s[kind]:raise ValueError('Input and output must be nonempty')
            for entry in s[kind]:
                ref=entry[field]
                if ref['Target']!='Parameter' or ref['Id'] not in parameters:raise ValueError('Unknown parameter: '+str(ref))
                weight(entry['Weight'])
                if entry['Type'] not in ['X','Y','Angle'] or type(entry['Reflect']) is not bool:raise ValueError('Invalid physics channel')
                if kind=='Output':
                    if not 1<=integer(entry['VertexIndex'])<len(vertices):raise ValueError('Invalid output vertex')
                    number(entry['Scale'])
    expected={'PhysicsSettingCount':len(settings),'TotalInputCount':sum(len(s['Input']) for s in settings),
        'TotalOutputCount':sum(len(s['Output']) for s in settings),'VertexCount':sum(len(s['Vertices']) for s in settings)}
    if any(integer(meta[k])!=v for k,v in expected.items()):raise ValueError('Physics Meta counts disagree')

def worker(a):
    sys.path.insert(0,str(ROOT/'.local/cubism_api/python'));import jpype as j
    j.startJVM('-Djava.awt.headless=true',f'-Xmx{a.heap_gb}g','-DlogsFilePath='+str(a.output.parent),
        '-DlogFilename='+str(a.output.with_suffix('.native.log')),
        jvmpath=str(APP/'jre/bin/server/jvm.dll'),classpath=[str(p) for p in (APP/'lib').rglob('*.jar')])
    j.JClass('com.live2d.graphics.filter.CubismStaticFilterLibrary').INSTANCE.initFilter()
    C=j.JClass('com.live2d.cubism.doc.model.CModelSource');C.Companion.c()
    File=j.JClass('java.io.File');model=C.Companion.a(File(str(a.source)),False)
    existing=len(model.getPhysicsSettingsSourceSet().getSources())
    if existing and not a.replace_existing:raise ValueError('Source has physics; --replace-existing is required')
    warnings=[]
    class Callback:
        def a(self,*values):
            warnings.append([str(v) for v in values])
            return False if len(values)==3 else None
    iface=j.JClass('com.live2d.cubism.doc.modeling.ui.viewerForOriginalWorkflow.b.a')
    callback=j.JProxy(iface,inst=Callback())
    Loader=j.JClass('com.live2d.cubism.doc.gameData.importer.CPhysicsJsonLoader');loader=Loader()
    method=Loader.class_.getDeclaredMethod('a',C.class_,File.class_,iface.class_)
    ok=method.invoke(loader,model,File(str(a.physics)),callback)
    missing=Loader.class_.getDeclaredMethod('a').invoke(loader)
    output_warnings=Loader.class_.getDeclaredMethod('b').invoke(loader)
    if not ok or warnings or len(missing) or len(output_warnings):
        raise ValueError('Native importer warning/error: '+str([warnings,str(missing),str(output_warnings)]))
    getattr(C,'verify$default')(model,True,None,2,None)
    if a.output.exists():raise FileExistsError(a.output)
    if not model.saveModel(File(str(a.output)),False):raise RuntimeError('Native saveModel failed')
    print(json.dumps({'physics_settings':len(model.getPhysicsSettingsSourceSet().getSources()),'previous_count':existing,'native_warnings':[]}),flush=True)
    return 0

def main(a):
    from cubism_doc_api import ModelDocument
    a.source=a.source.resolve();a.physics=a.physics.resolve();a.output=a.output.resolve()
    if a.output.exists():raise FileExistsError(a.output)
    if a.source.suffix.lower()!='.cmo3' or a.output.suffix.lower()!='.cmo3':raise ValueError('Input and output must be CMO3')
    if sha(APP/'lib/Live2D_Cubism.jar')!=JAR_SHA:raise ValueError('Installed Cubism version differs')
    doc=ModelDocument(a.source)
    data=json.loads(a.physics.read_text(encoding='utf-8-sig'),parse_constant=reject_constant)
    validate(data,doc.parameters)
    before=sha(a.source);physics_sha=sha(a.physics)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    # Native save may overwrite; give it a private new path, then publish with xb.
    with tempfile.TemporaryDirectory(prefix='cubism_physics_',dir=a.output.parent) as scratch:
        scratch_path=Path(scratch).resolve()
        if scratch_path.parent!=a.output.parent or not scratch_path.name.startswith('cubism_physics_'):
            raise ValueError('Unexpected temporary cleanup target')
        temporary=scratch_path/'result.cmo3';log_path=a.output.with_suffix('.physics_import.log')
        if log_path.exists():raise FileExistsError(log_path)
        cmd=[sys.executable,'-B',str(Path(__file__).resolve()),str(a.source),'--physics',str(a.physics),'--output',str(temporary),'--worker','--heap-gb',str(a.heap_gb)]
        if a.replace_existing:cmd+=['--replace-existing']
        with log_path.open('x',encoding='utf-8') as log:
            run=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout_seconds)
        if run.returncode:raise RuntimeError('Native physics import failed; see '+str(log_path))
        ModelDocument(temporary)
        if sha(a.source)!=before or sha(a.physics)!=physics_sha:raise RuntimeError('An input changed during import')
        with a.output.open('xb') as handle:handle.write(temporary.read_bytes())
    receipt={'status':'generated_needs_editor_and_dynamic_qa','source':str(a.source),'source_sha256':before,
        'physics':str(a.physics),'physics_sha256':physics_sha,'output':str(a.output),'output_sha256':sha(a.output),
        'source_unchanged':True,'installed_jar_sha256':JAR_SHA,'operation':'native_import_replaces_physics_collection',
        'replace_existing':a.replace_existing,'settings':len(data['PhysicsSettings']),'native_warnings':[]}
    a.output.with_suffix('.physics_import.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(receipt,ensure_ascii=False))
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path)
    p.add_argument('--physics',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--replace-existing',action='store_true');p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--heap-gb',type=int,choices=[2,4,8,12,16],default=2)
    p.add_argument('--timeout-seconds',type=int,default=120)
    args=p.parse_args()
    if args.worker:
        try:code=worker(args)
        except BaseException:traceback.print_exc();code=1
        sys.stdout.flush();sys.stderr.flush();os._exit(code)
    sys.exit(main(args))
