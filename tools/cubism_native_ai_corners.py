"""Cubism 5.3.04 native six-part AI corners, using document/data APIs only.

This generates a review candidate from existing five cardinal shapes. It does
not author nine reference-based keyforms or run the full native XY slider UI.
"""
from pathlib import Path
import argparse,collections,hashlib,io,json,os,re,subprocess,sys,tempfile,traceback
import numpy as np
from PIL import Image
from cubism_native_export import ROOT,APP,JAR_SHA,sha
from cubism_doc_api import ModelDocument
from cubism_archive import read_archive

SEMANTICS=['FACE','LEFT_EYE','RIGHT_EYE','LEFT_BROW','RIGHT_BROW','LEFT_EAR','RIGHT_EAR','MOUTH','NOSE']
REQUIRED=['FACE','LEFT_EYE','RIGHT_EYE','LEFT_BROW','RIGHT_BROW','MOUTH']
MODEL_SHA='fab43bdf00abee3bf1d773284552db8d161f4aa39ab6f95e9f6dad8f89d0a6cb'

def preflight(source,spec):
    if set(spec)!={'purpose','axis_x','axis_y','targets'} or spec['purpose']!='baseline_only':
        raise ValueError('Explicit baseline_only purpose, axis_x, axis_y and targets are required')
    targets=spec['targets']
    if set(targets)-set(SEMANTICS) or not set(REQUIRED)<=set(targets) or len(set(targets.values()))!=len(targets):
        raise ValueError('Six distinct mandatory facial Warps and only known optional targets are required')
    doc=ModelDocument(source);axes=[spec['axis_x'],spec['axis_y']]
    if len(set(axes))!=2:raise ValueError('Use two distinct axes')
    for pid in axes:
        p=doc.parameters[pid]
        if [float(doc.field(p,n).text) for n in ['minValue','defaultValue','maxValue']]!=[-30,0,30]:
            raise ValueError('Native auto face requires both axes to use -30,0,+30; record reference-angle conversion explicitly')
    for target in targets.values():
        s=doc.source(target)
        if s.tag!='CWarpDeformerSource':raise ValueError('Each facial target must be a Warp: '+target)
        forms=doc.forms(s)
        if len(forms)!=9 or {tuple(k.get(p) for p in axes) for k,f in forms}!={(x,y) for x in [-30,0,30] for y in [-30,0,30]} or any(set(k)!=set(axes) for k,f in forms):
            raise ValueError('Prepare a complete two-axis 3x3 grid first, with actual five cardinal shapes: '+target)
    return doc

def worker(a):
    sys.path.insert(0,str(ROOT/'.local/cubism_api/python'));import jpype as j
    native_dirs=[APP/'dll64',APP/'dll64/windows-amd64']
    handles=[os.add_dll_directory(str(p)) for p in native_dirs if p.is_dir()]
    j.startJVM('-Djava.awt.headless=true','-Xmx2g','-Djava.library.path='+';'.join(str(p) for p in native_dirs),
        '-DlogsFilePath='+str(a.output.parent),'-DlogFilename='+str(a.output.with_suffix('.internal.log')),
        jvmpath=str(APP/'jre/bin/server/jvm.dll'),classpath=[str(p) for p in (APP/'lib').rglob('*.jar')])
    def invoke(owner,name,types,args):
        m=owner.getClass().getDeclaredMethod(name,*[j.JClass(t).class_ if isinstance(t,str) else t for t in types]);m.setAccessible(True)
        return m.invoke(owner,j.JArray(j.JClass('java.lang.Object'))(args))
    j.JClass('com.live2d.graphics.filter.CubismStaticFilterLibrary').INSTANCE.initFilter()
    C=j.JClass('com.live2d.cubism.doc.model.CModelSource');C.Companion.c();File=j.JClass('java.io.File')
    source=C.Companion.a(File(str(a.source)),False)
    fields={s:C.class_.getDeclaredField('_icon'+str(s)) for s in [16,32,64]}
    for f in fields.values():f.setAccessible(True)
    icons={s:f.get(source) for s,f in fields.items()}
    model=getattr(C,'createModelInstance$default')(source,None,1,None);source.setCurrentInstance(model)
    params={str(p.getId().getIdString()):p for p in model.getParameterSet().getParameters()}
    spec=json.loads(a.spec.read_text(encoding='utf-8-sig'));prefix='com.live2d.cubism.doc.model.deformer.autoface.'
    V=j.JClass(prefix+'V');values=list(V.values());mapping=j.JClass('java.util.LinkedHashMap')()
    guids={str(s.getId().getIdString()):s.getGuid() for s in source.getAllDeformers()}
    for semantic in SEMANTICS:
        if semantic in spec['targets']:mapping.put(values[SEMANTICS.index(semantic)],guids[spec['targets'][semantic]])
    T=j.JClass(prefix+'T');t=T(model,mapping,params[spec['axis_x']],params[spec['axis_y']])
    wanted=j.JClass('java.util.ArrayList')()
    for name in REQUIRED:wanted.add(values[SEMANTICS.index(name)])
    M=j.JClass(prefix+'M');f=M.class_.getDeclaredField('a');f.setAccessible(True)
    items=invoke(f.get(None),'a',[T.class_,'java.util.List'],[t,wanted])
    list_class=j.JClass('java.util.List').class_;size=list_class.getMethod('size');get=list_class.getMethod('get',j.JInt.class_)
    if int(size.invoke(items))!=24:raise ValueError('Native inference did not produce 24 corner operations')
    for i in range(24):
        item=get.invoke(items,j.JInt(i))
        invoke(item,'a',[j.JArray(V).class_],[j.JArray(V)([values[SEMANTICS.index(n)] for n in REQUIRED])])
    source.updateModelInstances()
    for s,f in fields.items():f.set(source,icons[s])
    getattr(C,'verify$default')(source,True,None,2,None)
    if a.output.exists():raise FileExistsError(a.output)
    if not source.saveModel(File(str(a.output)),False):raise RuntimeError('Native save failed')
    return 0

def png_pixels(path):
    found=collections.Counter()
    for e in read_archive(path).entries:
        if e.decoded.startswith(b'\x89PNG'):
            im=Image.open(io.BytesIO(e.decoded)).convert('RGBA');found[(im.size,hashlib.sha256(im.tobytes()).hexdigest())]+=1
    return found

def main(a):
    a.source=a.source.resolve();a.spec=a.spec.resolve();a.output=a.output.resolve()
    if a.output.exists() or a.output.suffix.lower()!='.cmo3':raise ValueError('Use a new CMO3 output path')
    if sha(APP/'lib/Live2D_Cubism.jar')!=JAR_SHA or sha(APP.parent/'data/AI/face_deformer_4corner.onnx')!=MODEL_SHA:
        raise ValueError('Installed native implementation/model version differs')
    spec=json.loads(a.spec.read_text(encoding='utf-8-sig'));before_doc=preflight(a.source,spec)
    before=sha(a.source);spec_sha=sha(a.spec);a.output.parent.mkdir(parents=True,exist_ok=True)
    receipt=a.output.with_suffix('.native_ai_corners.json');log=a.output.with_suffix('.native_ai_corners.log')
    if receipt.exists() or log.exists():raise FileExistsError('An earlier attempt record exists; choose a new output name')
    rec={'status':'running','source':str(a.source),'source_sha256':before,'spec_sha256':spec_sha,'ui_input_calls':0,
         'native_editor_context_created':False,'reference_coverage_credited':0,'purpose':'baseline_only',
         'installed_jar_sha256':JAR_SHA,'native_model_sha256':MODEL_SHA}
    receipt.write_text(json.dumps(rec,indent=2),encoding='utf-8')
    try:
        with tempfile.TemporaryDirectory(prefix='native_ai_corners_',dir=a.output.parent) as scratch:
            scratch=Path(scratch).resolve()
            if scratch.parent!=a.output.parent or not scratch.name.startswith('native_ai_corners_'):raise ValueError('Unexpected temporary path')
            temp=scratch/'candidate.cmo3'
            with log.open('x',encoding='utf-8') as f:
                run=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),str(a.source),'--spec',str(a.spec),'--output',str(temp),'--worker'],stdout=f,stderr=subprocess.STDOUT,timeout=90)
            rec['worker_returncode']=run.returncode
            if run.returncode or not temp.exists():raise RuntimeError('Native worker did not produce a valid candidate; see log')
            if re.search(r'(?m)^(?:Traceback|Caused by:|java\..*Exception)',log.read_text(encoding='utf-8',errors='replace')):raise RuntimeError('Native worker logged an exception')
            after_doc=preflight(temp,spec)
            if png_pixels(temp)!=png_pixels(a.source):raise ValueError('Embedded PNG pixels changed')
            cardinal_deltas=[]
            for target in spec['targets'].values():
                aforms=before_doc.forms(before_doc.source(target));bforms=after_doc.forms(after_doc.source(target))
                for (key,fa),(keyb,fb) in zip(aforms,bforms):
                    if key!=keyb:raise ValueError('Grid key order changed')
                    if key[spec['axis_x']]==0 or key[spec['axis_y']]==0:
                        aa=np.fromstring(before_doc.field(fa,'positions').text,sep=' ');bb=np.fromstring(after_doc.field(fb,'positions').text,sep=' ')
                        delta=float(np.max(abs(aa-bb)));cardinal_deltas.append(delta)
            if max(cardinal_deltas)>1e-5:raise ValueError('Native serialization changed cardinal positions beyond local-coordinate tolerance')
            if sha(a.source)!=before or sha(a.spec)!=spec_sha:raise ValueError('Input changed')
            with a.output.open('xb') as f:f.write(temp.read_bytes())
        rec.update(status='native_ai_corners_candidate_requires_Core_and_visual_comparison',output=str(a.output),output_sha256=sha(a.output),
            embedded_png_pixels_preserved=True,max_cardinal_local_coordinate_difference=max(cardinal_deltas),
            scope='Six face/eye/brow/mouth AI corner targets only; does not generate native XY movement, optional ear/nose auto-blend, hair or reference-driven acceptance.')
    except BaseException as e:rec.update(status='failed',error=str(e));raise
    finally:receipt.write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:rec[k] for k in ['status','output','reference_coverage_credited','ui_input_calls']},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS);a=p.parse_args()
    if a.worker:
        try:code=worker(a)
        except BaseException:traceback.print_exc();code=1
        sys.stdout.flush();sys.stderr.flush();os._exit(code)
    main(a)
