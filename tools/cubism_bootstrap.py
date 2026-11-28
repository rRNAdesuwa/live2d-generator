"""PSD -> native CMO3, initial meshes, root deformers and unit-scale atlases.

Creates a new directory. Optional template preserves its existing rig; only newly
imported meshes are generated. This prepares an editable model, not an approved
character rig. All source pixels, masks, mesh quality and motion still need QA.
"""
from pathlib import Path
import argparse,collections,hashlib,io,json,os,re,subprocess,sys,threading,traceback
from PIL import Image
from psd_tools import PSDImage
from psd_tools.constants import ColorMode
from cubism_native_export import ROOT,APP,JAR_SHA,sha

def preflight(a):
    psd=PSDImage.open(a.source)
    if psd.color_mode!=ColorMode.RGB or psd.depth!=8:raise ValueError('Expected 8-bit RGB PSD')
    records=[]
    for layer in psd.descendants():
        if layer.is_group():continue
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',layer.name):raise ValueError('Portable semantic layer name required: '+layer.name)
        if layer.has_mask() or layer.has_vector_mask():raise ValueError('Apply/resolve source masks before import; duplicate alpha masks are forbidden')
        if not layer.is_visible() or layer.opacity!=255:raise ValueError('Only visible full-opacity source layers are admitted')
        image=layer.topil().convert('RGBA')
        if not image.getbbox():raise ValueError('Empty source layer: '+layer.name)
        records.append({'slot':layer.name,'size':list(image.size),'position':[layer.left,layer.top],
            'rgba_sha256':hashlib.sha256(image.tobytes()).hexdigest(),'psd_clipping':layer.clipping})
    if not records or len({r['slot'] for r in records})!=len(records):raise ValueError('Nonempty unique semantic layers required')
    return psd,records

def worker(a):
    sys.path.insert(0,str(ROOT/'.local/cubism_api/python'));import jpype as j
    j.startJVM('-Djava.awt.headless=true',f'-Xmx{a.heap_gb}g','-DlogsFilePath='+str(a.output_dir),
        '-DlogFilename='+str(a.output_dir/'native.log'),jvmpath=str(APP/'jre/bin/server/jvm.dll'),
        classpath=[str(p) for p in (APP/'lib').rglob('*.jar')])
    def invoke(owner,name,types,args):
        method=owner.getClass().getDeclaredMethod(name,*[j.JClass(t).class_ if isinstance(t,str) else t for t in types])
        method.setAccessible(True);return method.invoke(owner,*args)
    def singleton(cls):return cls.class_.getField('a').get(None)
    prefix='com.live2d.cubism.doc.model.';S=prefix+'CModelSource';M=prefix+'CModel';Part=prefix+'parts.CPartSource';G='com.live2d.type.CDeformerGuid'
    j.JClass('com.live2d.graphics.filter.CubismStaticFilterLibrary').INSTANCE.initFilter()
    C=j.JClass(S);C.Companion.c();File=j.JClass('java.io.File');file=File(str(a.source))
    PSD=j.JClass('com.live2d.graphics.psd.CPsdDocument');parser=singleton(PSD)
    parsed=invoke(parser,'a',[File.class_,j.JBoolean.class_,j.JBoolean.class_],[file,j.JBoolean(False),j.JBoolean(False)])
    Layered=j.JClass('com.live2d.cubism.doc.resources.CLayeredImage');layered=Layered(parsed,file,a.source.stem)
    Import=j.JClass('com.live2d.cubism.process.psd.CEPsdImport_Import');importer=singleton(Import)
    Option=j.JClass('com.live2d.cubism.process.psd.CEPsdImport_Import$a');option=Option.values()[0]
    Undo=j.JClass('com.live2d.undo.GroupUndo');undo=invoke(Undo.Companion,'a',[],[])
    if a.template:
        source=C.Companion.a(File(str(a.template)),False)
        if [source.getCanvas().getPixelWidth(),source.getCanvas().getPixelHeight()]!=[layered.getWidth(),layered.getHeight()]:
            raise ValueError('Template and PSD canvas sizes must match; no implicit rescaling')
        before_ids={str(m.getGuid()) for m in source.getAllArtMeshes()}
        source.getTextureManager().changeModelTextureInput_toModelImage()
        invoke(importer,'a',[S,File.class_,Layered.class_,Option.class_,Undo.class_],[source,file,layered,option,undo])
        imported=[m for m in source.getAllArtMeshes() if str(m.getGuid()) not in before_ids]
    else:
        # The convenience overload asks a GUI preview-reduction question for
        # large PSDs. An API-only import must choose explicitly. Build the same
        # native source and import through the existing-model overload, keeping
        # preview reduction at 1 (all source pixels retained), without a dialog.
        source=C(j.JString(a.source.stem),j.JBoolean(False))
        source.getTextureManager().setPreviewReductionRatio(1)
        invoke(importer,'a',[S,File.class_,Layered.class_,Option.class_,Undo.class_],[source,file,layered,option,undo])
        imported=list(source.getAllArtMeshes())
    source.setup();model=getattr(C,'createModelInstance$default')(source,None,1,None);source.setCurrentInstance(model)
    counts=[];Mode=j.JClass('com.live2d.ui.event.z');mode=Mode.class_.getField('d').get(None)
    Swing=j.JClass('javax.swing.SwingUtilities');Extension=j.JClass(prefix+'extension.meshGenerator.CMeshGeneratorExtension')
    mesh_overrides=json.loads(a.mesh_settings.read_text(encoding='utf-8')) if a.mesh_settings else {}
    setters={
        'outer_density':('setPolygonOuterDensity',10,200),'inner_density':('setPolygonInnerDensity',10,200),
        'margin':('setPolygonMargin',0,50),'inner_margin':('setPolygonInnerMargin',0,50),
        'min_margin':('setPolygonMinMargin',1,10),'min_bounds_points':('setPolygonMinBoundsPt',3,20),
        'threshold_alpha':('setThresholdAlpha',0,254),
    }
    imported_ids={str(m.getId().getIdString()) for m in imported}
    if not isinstance(mesh_overrides,dict) or set(mesh_overrides)-imported_ids:raise ValueError('Mesh settings must target newly imported meshes only')
    skip_meshes=set(a.skip_auto_mesh or [])
    if skip_meshes-imported_ids:raise ValueError('Skip-auto-mesh IDs must name new PSD meshes only')
    for overrides in mesh_overrides.values():
        if not isinstance(overrides,dict) or set(overrides)-set(setters):raise ValueError('Unknown mesh generation setting')
        for key,value in overrides.items():
            _,lo,hi=setters[key]
            if type(value) is not int or not lo<=value<=hi:raise ValueError('Invalid mesh setting '+key)
    for mesh in imported:
        initial=len(mesh.getPositions())//2
        mesh_label=str(mesh.getLocalName());mesh_id=str(mesh.getId().getIdString())
        print('Native mesh: '+mesh_id+' / '+mesh_label,flush=True)
        if not a.no_auto_mesh and mesh_id not in skip_meshes:
            if len(mesh.getKeyforms())!=1:raise ValueError('Only new unbound meshes may be generated')
            extension=next(e for e in mesh.getExtensions() if Extension.class_.isInstance(e));settings=extension.getMeshGenerateSetting()
            settings.setPolygonOuterDensity(a.outer_density);settings.setPolygonInnerDensity(a.inner_density)
            for key,value in mesh_overrides.get(mesh_id,{}).items():getattr(settings,setters[key][0])(value)
            finished=threading.Event()
            callback=j.JProxy('kotlin.jvm.functions.Function0',dict(invoke=lambda:(finished.set(),j.JClass('kotlin.Unit').INSTANCE)[1]))
            extension.updateMesh(mode,callback)
            Swing.invokeAndWait(j.JProxy('java.lang.Runnable',dict(run=lambda:None)))
            if not finished.wait(15):raise TimeoutError('Native mesh completion callback missing')
        count=len(mesh.getPositions())//2
        if not count or not len(mesh.getIndices()):raise ValueError('Native mesh is empty: '+mesh_id+' / '+mesh_label)
        counts.append({'id':str(mesh.getId().getIdString()),'name':str(mesh.getLocalName()),'before':initial,'vertices':count,'triangles':len(mesh.getIndices())//3,
                       'settings_overrides':mesh_overrides.get(mesh_id,{})})
        counts[-1]['mesh_method']='native_import_geometry_retained' if a.no_auto_mesh or mesh_id in skip_meshes else 'native_auto_mesh'
    source.updateModelInstances()
    Guid=j.JClass(G);basic=invoke(Guid.Companion,'a',[],[])
    # Preserve existing template chains: move whole top-level deformers, not
    # their individual bound children. New PSD meshes initially target BASIC.
    top=[s for s in [*source.getAllDeformers(),*source.getAllArtMeshes()] if s.getTargetDeformerGuid().equals(basic)]
    if a.new_mesh_root_only:
        top=[s for s in imported if s.getTargetDeformerGuid().equals(basic)]
    Helper=j.JClass(prefix+'deformer.j');helper=singleton(Helper)
    root_id=a.root_prefix+'_Rotation';warp_id=a.root_prefix+'_Warp'
    ids={str(s.getId().getIdString()) for s in source.getAllObjects()}
    if root_id in ids or warp_id in ids:raise ValueError('Root IDs already exist; use another --root-prefix')
    Vec=j.JClass('com.live2d.graphics3d.type.GVector2');Rect=j.JClass('com.live2d.graphics3d.type.GRectF')
    rotation=invoke(helper,'a',[M,'java.lang.String',Part,j.JInt.class_,G,'java.lang.String',j.JFloat.class_,j.JFloat.class_,
        'java.lang.Float','java.lang.Float','java.lang.Float',Vec.class_],
        [model,j.JString(root_id),source.getRootPart(),j.JInt(0),basic,j.JString(root_id),j.JFloat(0),j.JFloat(1),None,None,None,Vec(0,0)]).component1()
    warp=invoke(helper,'a',[M,'java.lang.String',Part,j.JInt.class_,G,j.JInt.class_,j.JInt.class_,j.JInt.class_,j.JInt.class_,Rect.class_],
        [model,j.JString(warp_id),source.getRootPart(),j.JInt(1),rotation.getGuid(),j.JInt(12),j.JInt(8),j.JInt(3),j.JInt(2),Rect(0,0,layered.getWidth(),layered.getHeight())]).component1()
    warp.setId(j.JClass(prefix+'id.CDeformerId')(warp_id));source.getDeformerSourceSet().updateMap()
    K=j.JClass(prefix+'deformer.k');parenting=singleton(K)
    for obj in top:
        invoke(parenting,'a',[M,prefix+'ACParameterControllableSource',G,Undo.class_,j.JBoolean.class_,j.JBoolean.class_],
            [model,obj,warp.getGuid(),undo,j.JBoolean(False),j.JBoolean(False)])
    source.updateModelInstances()

    # All pages preserve source texel scale. Full source rectangles are used;
    # no alpha-threshold trimming or anatomical pixel segmentation is performed.
    manager=source.getTextureManager();manager.removeAllTextureAtlasAndTextureAtlasInput(False)
    Editor=j.JClass('com.live2d.cubism.doc.modeling.editor.Editor_Texture');editor=singleton(Editor)
    Insert=j.JClass('com.live2d.cubism.doc.modeling.editor.Editor_Texture$TextureAtlasAutoInsertType')
    Entry=j.JClass(prefix+'texture.textureAtlas.CTextureAtlas$ModelImageEntry');Transform=j.JClass('com.live2d.graphics3d.component.GTransform2')
    images=sorted(manager.getAllModelImages(),key=lambda im:(-int(im.getFilteredImage().getHeight()),str(im.getName())))
    atlas=None;x=y=8;shelf=0;pages=[];placements=[]
    for image in images:
        w,h=int(image.getFilteredImage().getWidth()),int(image.getFilteredImage().getHeight())
        if max(w,h)+16>a.atlas_size:raise ValueError('Source image larger than atlas; choose a larger --atlas-size')
        if x+w+8>a.atlas_size:x=8;y+=shelf+16;shelf=0
        if atlas is None or y+h+8>a.atlas_size:
            atlas=invoke(editor,'a',[S,'java.lang.String',j.JInt.class_,j.JInt.class_,Insert.class_],
                [source,j.JString('Atlas_'+str(len(pages)+1)),j.JInt(a.atlas_size),j.JInt(a.atlas_size),Insert.NONE])
            pages.append(atlas);x=y=8;shelf=0
        transform=Transform();transform.getPosition().setX(x);transform.getPosition().setY(y);transform.getScale().setX(1);transform.getScale().setY(1)
        atlas.getModelImages().add(Entry(atlas,image.getGuid(),transform.toAffine()))
        placements.append({'source':str(image.getName()),'page':len(pages)-1,'rect':[x,y,w,h],'scale':1})
        x+=w+16;shelf=max(shelf,h)
    for atlas in pages:
        invoke(editor,'a',[prefix+'texture.textureAtlas.CTextureAtlas',S],[atlas,source])
        getattr(atlas,'setupCacheImage$cubism')(False,None)
    manager.changeModelTextureInput_toAtlas();source.updateModelInstances()
    if not manager.checkTextureAtlasForExport(False,False,False,False):raise ValueError('Native atlas export validation failed')
    ImageIO=j.JClass('javax.imageio.ImageIO');Writable=j.JClass('com.live2d.graphics.CWritableImage')
    Icon=j.JClass('com.live2d.type.CImageIcon');Buffered=j.JClass('java.awt.image.BufferedImage')
    for size in [16,32,64]:
        original=ImageIO.read(File(str(a.output_dir/f'icon_{size}.png')))
        compatible=Buffered(size,size,Buffered.TYPE_INT_ARGB);graphics=compatible.createGraphics()
        graphics.drawImage(original,0,0,None);graphics.dispose()
        field=C.class_.getDeclaredField('_icon'+str(size));field.setAccessible(True);field.set(source,Icon(Writable(compatible)))
    getattr(C,'verify$default')(source,True,None,2,None)
    dest=a.output_dir/(a.name+('_native_import' if a.template else '')+'.cmo3')
    if dest.exists():raise FileExistsError(dest)
    if not source.saveModel(File(str(dest)),False):raise ValueError('Native save failed')
    (a.output_dir/'native_bootstrap.json').write_text(json.dumps({'status':'native_saved_needs_independent_qa',
        'imported_meshes':counts,'root_ids':[root_id,warp_id],'moved_top_level_objects':[str(s.getId().getIdString()) for s in top],
        'atlas_size':a.atlas_size,'atlas_pages':len(pages),'atlas_placements':placements,
        'preview_reduction_ratio':1,'preview_reduction_selection':'explicit native API; no resolution-choice dialog',
        'thumbnail_source':'Only PSD-composite-derived CPU metadata icons; no OpenGL preview or foreign template pixels.',
        'psd_clipping_requires_explicit_cubism_masks':True},ensure_ascii=False,indent=2),encoding='utf-8')
    return 0

def main(a):
    from cubism_doc_api import ModelDocument
    from cubism_archive import read_archive
    a.source=a.source.resolve();a.output_dir=a.output_dir.resolve()
    if a.template:a.template=a.template.resolve();ModelDocument(a.template)
    if a.new_mesh_root_only and not a.template:raise ValueError('New-mesh-only root requires a template')
    if a.mesh_settings:a.mesh_settings=a.mesh_settings.resolve()
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',a.root_prefix):raise ValueError('Portable root-prefix required')
    if Path(a.name).name!=a.name or a.name in ['.','..']:raise ValueError('Simple output file stem required')
    if sha(APP/'lib/Live2D_Cubism.jar')!=JAR_SHA:raise ValueError('Installed artifact differs')
    psd,layers=preflight(a);source_sha=sha(a.source);template_sha=sha(a.template) if a.template else None
    a.output_dir.mkdir(parents=True,exist_ok=False)
    record={'status':'running','source_psd':str(a.source),'source_sha256':source_sha,'source_layers':layers,
        'template':str(a.template) if a.template else None,'template_sha256':template_sha,'installed_jar_sha256':JAR_SHA,
        'mesh_settings':str(a.mesh_settings) if a.mesh_settings else None,'mesh_settings_sha256':sha(a.mesh_settings) if a.mesh_settings else None}
    receipt=a.output_dir/'bootstrap_receipt.json';receipt.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    try:
        composite=psd.composite(force=True).convert('RGBA');box=composite.getbbox()
        if not box:raise ValueError('Empty source composite')
        for size in [16,32,64]:
            image=composite.crop(box);image.thumbnail((size,size),Image.Resampling.LANCZOS)
            icon=Image.new('RGBA',(size,size));icon.alpha_composite(image,((size-image.width)//2,(size-image.height)//2))
            icon.save(a.output_dir/f'icon_{size}.png')
        cmd=[sys.executable,'-B',str(Path(__file__).resolve()),str(a.source),'--output-dir',str(a.output_dir),'--name',a.name,
            '--atlas-size',str(a.atlas_size),'--root-prefix',a.root_prefix,'--outer-density',str(a.outer_density),'--inner-density',str(a.inner_density),'--worker']
        cmd+=['--heap-gb',str(a.heap_gb),'--timeout-seconds',str(a.timeout_seconds)]
        if a.template:cmd+=['--template',str(a.template)]
        if a.new_mesh_root_only:cmd+=['--new-mesh-root-only']
        if a.mesh_settings:cmd+=['--mesh-settings',str(a.mesh_settings)]
        for identifier in a.skip_auto_mesh or []:cmd+=['--skip-auto-mesh',identifier]
        if a.no_auto_mesh:cmd+=['--no-auto-mesh']
        log=a.output_dir/'bootstrap.log'
        with log.open('w',encoding='utf-8') as out:run=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,timeout=a.timeout_seconds)
        if run.returncode:raise RuntimeError('Native bootstrap worker failed; see bootstrap.log')
        if re.search(r'(?m)^(?:Caused by:|Traceback|error :|java\..*Exception)',log.read_text(encoding='utf-8',errors='replace')):
            raise RuntimeError('Native serializer logged an error despite returning success')
        dest=a.output_dir/(a.name+'.cmo3')
        if a.template:
            from cubism_deduplicate_parameters import deduplicate
            dedup=deduplicate(a.output_dir/(a.name+'_native_import.cmo3'),a.template,dest)
            (a.output_dir/'parameter_dedup.json').write_text(json.dumps(dedup,indent=2),encoding='utf-8')
            record['parameter_deduplication']=str(a.output_dir/'parameter_dedup.json')
        doc=ModelDocument(dest)
        found=collections.Counter()
        for entry in read_archive(dest).entries:
            if entry.decoded.startswith(b'\x89PNG'):
                image=Image.open(io.BytesIO(entry.decoded)).convert('RGBA')
                found[(image.size,hashlib.sha256(image.tobytes()).hexdigest())]+=1
        expected=collections.Counter((tuple(r['size']),r['rgba_sha256']) for r in layers)
        if expected-found:raise ValueError('Native embedded source pixels differ from PSD')
        if sha(a.source)!=source_sha or (a.template and sha(a.template)!=template_sha):raise ValueError('Input changed during bootstrap')
        if a.mesh_settings and sha(a.mesh_settings)!=record['mesh_settings_sha256']:raise ValueError('Mesh settings changed during bootstrap')
        record.update(status='generated_needs_editor_and_dynamic_qa',cmo3=str(dest),cmo3_sha256=sha(dest),source_unchanged=True,
            new_source_rgba_checks='passed',new_source_layers=len(layers),native_operations=str(a.output_dir/'native_bootstrap.json'))
    except Exception as e:record.update(status='failed',error=str(e));raise
    finally:receipt.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':record['status'],'cmo3':record['cmo3'],'new_source_layers':len(layers)},ensure_ascii=False));return 0

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--output-dir',required=True,type=Path)
    p.add_argument('--template',type=Path);p.add_argument('--name',default='model');p.add_argument('--root-prefix',default='ModelRoot')
    p.add_argument('--atlas-size',type=int,choices=[1024,2048,4096,8192],default=2048)
    p.add_argument('--outer-density',type=int,default=20);p.add_argument('--inner-density',type=int,default=32)
    p.add_argument('--heap-gb',type=int,choices=[2,4,8,12,16],default=4)
    p.add_argument('--timeout-seconds',type=int,default=180)
    p.add_argument('--no-auto-mesh',action='store_true');p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--new-mesh-root-only',action='store_true',help='Insert a root for newly imported artwork while preserving all existing rig roots')
    p.add_argument('--mesh-settings',type=Path,help='Explicit per-new-mesh generation settings JSON; never affects template meshes')
    p.add_argument('--skip-auto-mesh',action='append',help='Retain native PSD import geometry for an explicitly named new mesh; repeatable')
    args=p.parse_args()
    if args.outer_density<=0 or args.inner_density<=0:p.error('Mesh densities must be positive')
    if args.worker:
        try:code=worker(args)
        except BaseException:traceback.print_exc();code=1
        sys.stdout.flush();sys.stderr.flush();os._exit(code)
    sys.exit(main(args))
