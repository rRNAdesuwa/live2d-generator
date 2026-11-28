"""Native creation and preserving reparenting, including rotation under warp.

Version scoped to installed Cubism 5.3.04. New parents must be unbound static
insertions below the previous parent. Native local-coordinate conversion is used
instead of assuming that a rotation and a warp share the same coordinate units.
"""
from pathlib import Path
import argparse,json,math,os,re,subprocess,sys,tempfile,traceback
from cubism_native_export import ROOT,APP,JAR_SHA,sha

def worker(a):
    sys.path.insert(0,str(ROOT/'.local/cubism_api/python'));import jpype as j
    j.startJVM('-Djava.awt.headless=true',f'-Xmx{a.heap_gb}g','-DlogsFilePath='+str(a.output.parent),
        '-DlogFilename='+str(a.output.with_suffix('.native.log')),jvmpath=str(APP/'jre/bin/server/jvm.dll'),
        classpath=[str(p) for p in (APP/'lib').rglob('*.jar')])
    def invoke(owner,name,types,args):
        method=owner.getClass().getDeclaredMethod(name,*[j.JClass(t).class_ if isinstance(t,str) else t for t in types])
        method.setAccessible(True);return method.invoke(owner,*args)
    def singleton(cls):return cls.class_.getField('a').get(None)
    j.JClass('com.live2d.graphics.filter.CubismStaticFilterLibrary').INSTANCE.initFilter()
    prefix='com.live2d.cubism.doc.model.';C=j.JClass(prefix+'CModelSource');C.Companion.c()
    File=j.JClass('java.io.File');source=C.Companion.a(File(str(a.source)),False)
    # Keep the already stored default-pose metadata icons. Preserving hierarchy
    # changes do not need a new OpenGL thumbnail render in this isolated JVM.
    icon_fields={size:C.class_.getDeclaredField('_icon'+str(size)) for size in [16,32,64]}
    for f in icon_fields.values():f.setAccessible(True)
    icons={size:f.get(source) for size,f in icon_fields.items()}
    if any(v is None for v in icons.values()):raise ValueError('Source must have saved thumbnails; bootstrap a valid source first')
    model=getattr(C,'createModelInstance$default')(source,None,1,None);source.setCurrentInstance(model)
    Helper=j.JClass(prefix+'deformer.j');helper=singleton(Helper)
    K=j.JClass(prefix+'deformer.k');parenting=singleton(K)
    Guid=j.JClass('com.live2d.type.CDeformerGuid');basic=invoke(Guid.Companion,'a',[],[])
    Vec=j.JClass('com.live2d.graphics3d.type.GVector2');Rect=j.JClass('com.live2d.graphics3d.type.GRectF')
    Undo=j.JClass('com.live2d.undo.GroupUndo');undo=invoke(Undo.Companion,'a',[],[])
    M=prefix+'CModel';Part=prefix+'parts.CPartSource';G='com.live2d.type.CDeformerGuid'
    operations=json.loads(a.spec.read_text(encoding='utf-8'))['operations'];results=[]
    def find(identifier):
        found=[s for s in source.getAllObjects() if str(s.getId().getIdString())==identifier]
        if identifier=='__RootPart__':return source.getRootPart()
        if len(found)!=1:raise ValueError('Expected unique object '+identifier)
        return found[0]
    def by_guid(guid):
        matches=[s for s in source.getAllDeformers() if s.getGuid().equals(guid)]
        if len(matches)!=1:raise ValueError('Unknown parent deformer')
        return matches[0]
    def check_static_insertion(target,parent):
        old=target.getTargetDeformerGuid();cursor=parent;seen=[]
        while not cursor.getGuid().equals(old):
            if cursor.getGuid().equals(target.getGuid()) or any(cursor.getGuid().equals(g) for g in seen):raise ValueError('Hierarchy cycle')
            seen.append(cursor.getGuid())
            if len(cursor.getKeyforms())!=1 or len(cursor.getKeyformGridSource().getKeyformBindings()):
                raise ValueError('Insert static parents first, author their animation afterwards')
            guid=cursor.getTargetDeformerGuid()
            if guid.equals(old):break
            if guid.equals(basic):raise ValueError('New parent is not an insertion below the previous parent')
            cursor=by_guid(guid)
    for op in operations:
        kind=op['op']
        allowed={
            'create_rotation':{'op','id','name','part','parent','origin','angle','scale'},
            'create_warp':{'op','id','name','part','parent','rect','bezier','divisions'},
            'reparent_preserve':{'op','target','parent'},
        }
        if kind not in allowed or set(op)-allowed[kind]:raise ValueError('Unsupported operation or unknown options: '+kind)
        if kind in ['create_rotation','create_warp']:
            identifier=op['id']
            if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',identifier):raise ValueError('Portable unique source ID required')
            if any(str(s.getId().getIdString())==identifier for s in source.getAllObjects()):raise ValueError('Duplicate source ID')
            part=find(op.get('part','__RootPart__'))
            parent=basic if op['parent']=='__BASIC__' else find(op['parent']).getGuid()
            if kind=='create_rotation':
                origin=op.get('origin',[0,0]);angle=float(op.get('angle',0));scale=float(op.get('scale',1))
                if len(origin)!=2 or not all(math.isfinite(float(v)) for v in [*origin,angle,scale]) or scale<=0:raise ValueError('Invalid rotation properties')
                result=invoke(helper,'a',[M,'java.lang.String',Part,j.JInt.class_,G,'java.lang.String',j.JFloat.class_,j.JFloat.class_,
                    'java.lang.Float','java.lang.Float','java.lang.Float',Vec.class_],
                    [model,j.JString(op.get('name',identifier)),part,j.JInt(0),parent,j.JString(identifier),j.JFloat(angle),j.JFloat(scale),None,None,None,Vec(*origin)]).component1()
            else:
                rect=op['rect'];bezier=op.get('bezier',[3,2]);divisions=op.get('divisions',[4*v for v in bezier])
                if len(rect)!=4 or not all(math.isfinite(float(v)) for v in rect) or min(rect[2:])<=0:raise ValueError('Invalid warp rectangle')
                if len(bezier)!=2 or any(type(v) is not int or not 1<=v<=8 for v in bezier) or divisions!=[4*v for v in bezier]:raise ValueError('Warp requires four fine subdivisions per Bezier division')
                result=invoke(helper,'a',[M,'java.lang.String',Part,j.JInt.class_,G,j.JInt.class_,j.JInt.class_,j.JInt.class_,j.JInt.class_,Rect.class_],
                    [model,j.JString(op.get('name',identifier)),part,j.JInt(0),parent,*[j.JInt(v) for v in [*divisions,*bezier]],Rect(*rect)]).component1()
                result.setId(j.JClass(prefix+'id.CDeformerId')(identifier));source.getDeformerSourceSet().updateMap()
            if str(result.getId().getIdString())!=identifier:raise ValueError('Native ID differs from requested unique ID')
            results.append({'op':kind,'id':identifier,'parent':op['parent']})
        elif kind=='reparent_preserve':
            target=find(op['target']);parent=find(op['parent']);check_static_insertion(target,parent)
            invoke(parenting,'a',[M,prefix+'ACParameterControllableSource',G,Undo.class_,j.JBoolean.class_,j.JBoolean.class_],
                [model,target,parent.getGuid(),undo,j.JBoolean(False),j.JBoolean(False)])
            if not target.getTargetDeformerGuid().equals(parent.getGuid()):raise ValueError('Native parent conversion was not applied')
            results.append({'op':kind,'target':op['target'],'parent':op['parent'],'keyforms':len(target.getKeyforms())})
        else:raise ValueError('Unsupported native hierarchy operation: '+kind)
        source.updateModelInstances()
    for size,f in icon_fields.items():f.set(source,icons[size])
    getattr(C,'verify$default')(source,True,None,2,None)
    if a.output.exists():raise FileExistsError(a.output)
    if not source.saveModel(File(str(a.output)),False):raise RuntimeError('Native save failed')
    print(json.dumps({'operations':results,'status':'native_source_saved'},ensure_ascii=False),flush=True)
    return 0

def main(a):
    from cubism_doc_api import ModelDocument
    a.source=a.source.resolve();a.spec=a.spec.resolve();a.output=a.output.resolve()
    if a.output.exists() or a.output.suffix.lower()!='.cmo3':raise ValueError('A new CMO3 output path is required')
    if sha(APP/'lib/Live2D_Cubism.jar')!=JAR_SHA:raise ValueError('Installed artifact version differs')
    ModelDocument(a.source);source_sha=sha(a.source);spec_sha=sha(a.spec)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    log=a.output.with_suffix('.native_hierarchy.log')
    with tempfile.TemporaryDirectory(prefix='cubism_hierarchy_',dir=a.output.parent) as scratch:
        scratch=Path(scratch).resolve()
        if scratch.parent!=a.output.parent or not scratch.name.startswith('cubism_hierarchy_'):raise ValueError('Unexpected cleanup path')
        temp=scratch/'result.cmo3'
        cmd=[sys.executable,'-B',str(Path(__file__).resolve()),str(a.source),'--spec',str(a.spec),'--output',str(temp),'--worker','--heap-gb',str(a.heap_gb)]
        with log.open('x',encoding='utf-8') as out:run=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,timeout=a.timeout_seconds)
        if run.returncode:raise RuntimeError('Native hierarchy failed; see '+str(log))
        if re.search(r'(?m)^(?:Caused by:|Traceback|error :|java\..*Exception)',log.read_text(encoding='utf-8',errors='replace')):
            raise RuntimeError('Native serializer logged an error despite returning success; see '+str(log))
        ModelDocument(temp)
        if sha(a.source)!=source_sha or sha(a.spec)!=spec_sha:raise ValueError('Input changed during native edit')
        with a.output.open('xb') as out:out.write(temp.read_bytes())
    report={'status':'generated_needs_editor_and_runtime_qa','source':str(a.source),'source_sha256':source_sha,
        'spec':str(a.spec),'spec_sha256':spec_sha,'output':str(a.output),'output_sha256':sha(a.output),'source_unchanged':True,
        'backend':'installed native deformer creation and preserving hierarchy converter','installed_jar_sha256':JAR_SHA}
    a.output.with_suffix('.native_hierarchy.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False));return 0

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path)
    p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--heap-gb',type=int,choices=[2,4,8,12,16],default=2)
    p.add_argument('--timeout-seconds',type=int,default=120)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS);args=p.parse_args()
    if args.worker:
        try:code=worker(args)
        except BaseException:traceback.print_exc();code=1
        sys.stdout.flush();sys.stderr.flush();os._exit(code)
    sys.exit(main(args))
