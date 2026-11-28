"""Rebuild native unit-scale texture atlases after a verified ModelImage replacement."""
from pathlib import Path
import argparse,json,os,subprocess,sys,traceback
from cubism_native_export import ROOT,APP,JAR_SHA,sha
from frozen_docs import verify_frozen_docs


def worker(a):
    sys.path.insert(0,str(ROOT/'.local/cubism_api/python'));import jpype as j
    j.startJVM('-Djava.awt.headless=true','-Xmx8g','-DlogsFilePath='+str(a.output.parent),
        '-DlogFilename='+str(a.output.with_suffix('.native.log')),jvmpath=str(APP/'jre/bin/server/jvm.dll'),
        classpath=[str(p) for p in (APP/'lib').rglob('*.jar')])
    def invoke(owner,name,types,args):
        m=owner.getClass().getDeclaredMethod(name,*[j.JClass(t).class_ if isinstance(t,str) else t for t in types]);m.setAccessible(True);return m.invoke(owner,*args)
    prefix='com.live2d.cubism.doc.model.';S=prefix+'CModelSource';C=j.JClass(S);File=j.JClass('java.io.File')
    j.JClass('com.live2d.graphics.filter.CubismStaticFilterLibrary').INSTANCE.initFilter();C.Companion.c()
    source=C.Companion.a(File(str(a.source)),False)
    model=getattr(C,'createModelInstance$default')(source,None,1,None);source.setCurrentInstance(model)
    manager=source.getTextureManager();manager.changeModelTextureInput_toModelImage();manager.removeAllTextureAtlasAndTextureAtlasInput(False)
    Editor=j.JClass('com.live2d.cubism.doc.modeling.editor.Editor_Texture');editor=Editor.class_.getField('a').get(None)
    Insert=j.JClass('com.live2d.cubism.doc.modeling.editor.Editor_Texture$TextureAtlasAutoInsertType')
    Entry=j.JClass(prefix+'texture.textureAtlas.CTextureAtlas$ModelImageEntry');Transform=j.JClass('com.live2d.graphics3d.component.GTransform2')
    images=sorted(manager.getAllModelImages(),key=lambda im:(-int(im.getFilteredImage().getHeight()),str(im.getName())))
    atlas=None;x=y=8;shelf=0;pages=[];placements=[]
    for im in images:
        w,h=int(im.getFilteredImage().getWidth()),int(im.getFilteredImage().getHeight())
        if max(w,h)+16>4096:raise ValueError('Unexpected source dimensions')
        if x+w+8>4096:x=8;y+=shelf+16;shelf=0
        if atlas is None or y+h+8>4096:
            atlas=invoke(editor,'a',[S,'java.lang.String',j.JInt.class_,j.JInt.class_,Insert.class_],[source,j.JString('Atlas_'+str(len(pages)+1)),j.JInt(4096),j.JInt(4096),Insert.NONE])
            pages.append(atlas);x=y=8;shelf=0
        transform=Transform();transform.getPosition().setX(x);transform.getPosition().setY(y);transform.getScale().setX(1);transform.getScale().setY(1)
        atlas.getModelImages().add(Entry(atlas,im.getGuid(),transform.toAffine()));placements.append({'source':str(im.getName()),'page':len(pages)-1,'rect':[x,y,w,h],'scale':1})
        x+=w+16;shelf=max(shelf,h)
    for atlas in pages:
        invoke(editor,'a',[prefix+'texture.textureAtlas.CTextureAtlas',S],[atlas,source]);getattr(atlas,'setupCacheImage$cubism')(False,None)
    manager.changeModelTextureInput_toAtlas();source.updateModelInstances()
    if not manager.checkTextureAtlasForExport(False,False,False,False):raise ValueError('Native atlas validation failed')
    if not source.saveModel(File(str(a.output)),False):raise RuntimeError('Native save failed')
    a.output.with_suffix('.atlas.json').write_text(json.dumps({'unit_scale':True,'pages':len(pages),'placements':placements},indent=2),encoding='utf-8')


def main(a):
    freeze=verify_frozen_docs();a.source=a.source.resolve();a.output=a.output.resolve()
    if not a.source.is_relative_to(ROOT/'workspace') or not a.output.is_relative_to(a.source.parent):raise ValueError('Separate workspace output required')
    if a.output.exists():raise FileExistsError(a.output)
    if sha(APP/'lib/Live2D_Cubism.jar')!=JAR_SHA:raise ValueError('Native version changed')
    with a.output.with_suffix('.refresh.log').open('x',encoding='utf-8') as stream:
        r=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),str(a.source),'--output',str(a.output),'--worker'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=900)
    if r.returncode:raise RuntimeError('Native atlas refresh failed; inspect refresh.log')
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen requirements changed')
    print(json.dumps({'model':str(a.output),'sha256':sha(a.output)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--worker',action='store_true');a=p.parse_args()
    if a.worker:
        try:worker(a);code=0
        except BaseException:traceback.print_exc();code=1
        sys.stdout.flush();sys.stderr.flush();os._exit(code)
    main(a)
