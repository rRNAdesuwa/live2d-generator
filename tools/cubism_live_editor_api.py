"""Start the installed, visible Cubism Editor with a local API bridge.

Uses normal Editor startup and licensing. No input simulation, installed-file
changes, agent attachment, test-mode flags, or authentication bypass. Native
document/view operations run on Swing's event thread. Version scoped to 5.3.04.
"""
from pathlib import Path
import argparse, hashlib, json, os, sys, threading, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from cubism_native_export import ROOT, APP, JAR_SHA as PIN

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=47849)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--source', type=Path)
    args = parser.parse_args()
    if args.source: args.source=args.source.resolve()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    assert hashlib.sha256((APP/'lib/Live2D_Cubism.jar').read_bytes()).hexdigest() == PIN
    sys.path.insert(0, str(ROOT/'.local/cubism_api/python'))
    import jpype as j
    os.environ['PATH'] = str(APP/'dll64') + os.pathsep + str(APP/'dll64/windows-amd64') + os.pathsep + os.environ['PATH']
    os.chdir(APP.parent)
    j.startJVM('-Xmx12g', '-Djava.awt.headless=false', '-Dsun.java2d.d3d=false',
               '-Djogamp.gluegen.UseTempJarCache=false', '-Duser.language=zh',
               '-Djava.locale.providers=COMPAT,SPI',
               '-Djava.library.path='+str(APP/'dll64')+';'+str(APP/'dll64/windows-amd64'),
               '-DlogsFilePath='+str(out), '-DlogFilename='+str(out/'native.log'),
               jvmpath=str(APP/'jre/bin/server/jvm.dll'),
               classpath=[str(p) for p in (APP/'lib').rglob('*.jar')], convertStrings=False)
    Swing=j.JClass('javax.swing.SwingUtilities'); File=j.JClass('java.io.File')
    Editor=j.JClass('com.live2d.cubism.CECubismEditorApp')
    loader=Editor.class_.getClassLoader()
    j.JClass('java.lang.Thread').currentThread().setContextClassLoader(loader)
    j.JClass('javax.swing.UIManager').getDefaults().put('ClassLoader',loader)
    Swing.invokeAndWait(j.JProxy('java.lang.Runnable',dict(run=lambda:j.JClass('java.lang.Thread').currentThread().setContextClassLoader(loader))))
    state={'pid':os.getpid(), 'installed_jar_sha256':PIN, 'ui_input_calls':0, 'startup':'running'}

    def edt(fn):
        if Swing.isEventDispatchThread(): return fn()
        result=[]; errors=[]
        def run():
            try: result.append(fn())
            except BaseException as e: errors.append(e)
        Swing.invokeAndWait(j.JProxy('java.lang.Runnable', dict(run=run)))
        if errors: raise errors[0]
        return result[0] if result else None

    def controller():
        instance=Editor.class_.getField('a').get(None)
        ctrl=instance.getClass().getDeclaredMethod('a').invoke(instance)
        if ctrl is None: raise RuntimeError('Editor controller not ready')
        return ctrl

    def doc_info(doc):
        info={'class':str(doc.getClass().getName()), 'file':str(doc.getFile()) if doc.getFile() else None}
        if hasattr(doc,'getModelSource'):
            src=doc.getModelSource()
            info.update(name=str(doc.getModelName()), meshes=len(src.getAllArtMeshes()), deformers=len(src.getAllDeformers()))
        return info

    def status():
        ctrl=controller()
        windows=[]
        def labels(c):
            result=[]
            if hasattr(c,'getText') and c.getText(): result.append(str(c.getText())[:500])
            if hasattr(c,'getComponents'):
                for child in c.getComponents(): result+=labels(child)
            return result[:30]
        for w in j.JClass('java.awt.Window').getWindows():
            if w.isShowing():
                windows.append({'class':str(w.getClass().getName()),'title':str(w.getTitle()) if hasattr(w,'getTitle') else '',
                                'width':w.getWidth(),'height':w.getHeight(),'modal':bool(w.isModal()) if hasattr(w,'isModal') else False,
                                'labels':labels(w) if hasattr(w,'isModal') and w.isModal() else []})
        return {**state,'documents':[doc_info(d) for d in ctrl.getAllDocs()],
                'current':doc_info(ctrl.getCurrentDoc()) if ctrl.getCurrentDoc() else None,'windows':windows}

    def operation(body):
        op=body['op']; ctrl=controller()
        if op=='status': return status()
        if op=='extension':
            # A fixed, workspace-owned implementation file lets development of
            # the bounded native API continue without restarting the Editor.
            import importlib.util
            path=ROOT/'tools/cubism_live_editor_ops.py'
            spec=importlib.util.spec_from_file_location('cubism_live_editor_ops',path)
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            return module.apply(j,ctrl,body,out)
        if op=='open':
            p=Path(body['file']).resolve()
            if not p.is_file() or p.suffix.lower()!='.cmo3' or not p.is_relative_to(ROOT): raise ValueError('Expected existing workspace CMO3')
            ctrl.command_open(File(str(p)), True)
            return {'requested_file':str(p),'method':'CEAppCtrl.command_open(File,true)'}
        if op=='methods':
            name=body.get('target','controller');doc=ctrl.getCurrentDoc()
            context=ctrl.getCurrentViewContext()
            model=context.getModel() if context and hasattr(context,'getModel') else None
            obj={'controller':ctrl,'document':doc,'context':context,
                 'source':doc.getModelSource() if doc and hasattr(doc,'getModelSource') else None,
                 'model':model,'parameters':model.getParameterSet() if model else None,
                 'renderer':context.getRenderSystem() if context else None,
                 'view':context.getViewArea() if context else None,
                 'camera':context.getCameraManager() if context else None}.get(name)
            if obj is None: raise ValueError('Target not ready')
            match=body.get('contains','').lower()
            return {'class':str(obj.getClass().getName()),'methods':[str(m.toGenericString()) for m in obj.getClass().getMethods() if match in str(m.getName()).lower()]}
        raise ValueError('Unsupported operation')

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                if self.path!='/api': raise ValueError('Unknown endpoint')
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<65536: raise ValueError('Invalid request size')
                body=json.loads(self.rfile.read(n)); result=edt(lambda: operation(body))
                payload=json.dumps({'ok':True,'result':result},ensure_ascii=False).encode('utf-8'); code=200
            except BaseException as e:
                payload=json.dumps({'ok':False,'error':str(e),'trace':traceback.format_exc()[-3500:]}).encode('utf-8');code=500
            self.send_response(code);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
        def log_message(self,*unused): pass

    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    def startup():
        try:
            j.JClass('java.lang.Thread').currentThread().setContextClassLoader(loader)
            Editor.main(j.JArray(j.JString)([str(args.source.resolve())] if args.source else ['']))
            state['startup']='main_returned'
        except BaseException:
            state['startup']='failed';state['error']=traceback.format_exc()
            (out/'startup_error.txt').write_text(state['error'],encoding='utf-8')
    threading.Thread(target=startup,daemon=True).start()
    (out/'bridge.json').write_text(json.dumps({**state,'port':args.port},indent=2),encoding='utf-8')
    print(json.dumps({'pid':os.getpid(),'port':args.port,'visible_editor':True}),flush=True)
    server.serve_forever()

if __name__=='__main__': main()
