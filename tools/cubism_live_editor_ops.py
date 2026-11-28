"""Bounded operations on the actual running Editor, called on its Swing EDT."""
from pathlib import Path
import hashlib, json, re
import math

def apply(j,ctrl,body,out):
    action=body['action'];ctx=ctrl.getCurrentViewContext();doc=ctrl.getCurrentDoc()
    if action in ('trial_welcome_state','continue_valid_trial'):
        rows=[]
        continued=[]
        def walk(c,items):
            item={'class':str(c.getClass().getName())}
            if hasattr(c,'getText') and c.getText() is not None:item['text']=str(c.getText())[:400]
            if hasattr(c,'getOptions'):item['options']=[str(v) for v in (c.getOptions() or [])]
            if 'text' in item or 'options' in item:items.append(item)
            if hasattr(c,'getComponents'):
                for child in c.getComponents():walk(child,items)
        for window in j.JClass('java.awt.Window').getWindows():
            if window.isShowing() and hasattr(window,'isModal') and window.isModal():
                items=[];walk(window,items)
                rows.append({'class':str(window.getClass().getName()),'title':str(window.getTitle()),'items':items})
                if action=='continue_valid_trial' and any('试用期剩余' in x.get('text','') for x in items):
                    def invoke_continue(c):
                        if hasattr(c,'getText') and str(c.getText())=='继续使用' and hasattr(c,'getActionListeners'):
                            event=j.JClass('java.awt.event.ActionEvent')(c,1001,c.getActionCommand())
                            for listener in c.getActionListeners():listener.actionPerformed(event)
                            continued.append('existing Continue trial action')
                        if hasattr(c,'getComponents'):
                            for child in c.getComponents():invoke_continue(child)
                    invoke_continue(window)
        return {'dialogs':rows,'continued':continued,'method':'existing native action callback; no mouse or keyboard simulation','license_state_modified':False}
    if not ctx or not doc or not hasattr(ctx,'getModel'):raise ValueError('A modeling view must be active')
    model=ctx.getModel();source=doc.getModelSource()
    if action=='native_body':
        import importlib.util
        path=Path(__file__).with_name('cubism_native_body_ops.py')
        spec=importlib.util.spec_from_file_location('cubism_native_body_ops',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module.apply(j,ctrl,body,out)
    if action=='native_autoface':
        import importlib.util
        path=Path(__file__).with_name('cubism_native_autoface_ops.py')
        spec=importlib.util.spec_from_file_location('cubism_native_autoface_ops',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module.apply(j,ctrl,body,out)
    if action=='close_home':
        for window in j.JClass('java.awt.Window').getWindows():
            if window.isShowing() and hasattr(window,'getTitle') and str(window.getTitle())=='主页':window.dispose()
        return {'closed':'nonmodal Home dialog','ui_input_calls':0}
    if action=='bindings':
        names={str(d.getGuid()):str(d.getId().getIdString()) for d in source.getAllDeformers()}
        rows=[{'id':str(m.getId().getIdString()),'parent':names.get(str(m.getTargetDeformerGuid()),str(m.getTargetDeformerGuid())),
               'visible':bool(m.isVisible()) if hasattr(m,'isVisible') else None,'keyforms':len(m.getKeyforms())}
              for m in source.getAllArtMeshes() if str(m.getId().getIdString()).startswith('V_')]
        result={'file':str(doc.getFile()),'sources':rows,'ui_input_calls':0}
        (out/'live_bindings.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        return result
    if action=='view_zoom':
        steps=min(max(int(body.get('steps',2)),-3),3)
        for unused in range(abs(steps)):
            if steps>0:ctrl.command_zoomIn()
            else:ctrl.command_zoomOut()
        return {'camera_scale':float(ctx.getCameraManager().getCameraScale()),'ui_input_calls':0}
    if action=='activate_open_model':
        path=Path(body['file']).resolve()
        workspace=Path(__file__).resolve().parents[1]/'workspace'
        if not path.is_file() or not path.is_relative_to(workspace) or path.suffix.lower()!='.cmo3':
            raise ValueError('Expected an existing workspace CMO3')
        if Path(str(doc.getFile())).resolve()==path:
            return {'file':str(path),'activated':True}
        for opened in ctrl.getAllDocs():
            if opened.getFile() and Path(str(opened.getFile())).resolve()==path and hasattr(opened,'getLastActiveViewContext'):
                view=opened.getLastActiveViewContext()
                if view:
                    ctrl.setCurrentViewContext(view)
                    ctrl.command_bringCurrentViewContextToFront()
                    active=ctrl.getCurrentDoc()
                    return {'file':str(active.getFile()),'activated':Path(str(active.getFile())).resolve()==path}
        return {'file':str(path),'activated':False}
    if action=='review_camera':
        path=Path(str(doc.getFile())).resolve()
        workspace=Path(__file__).resolve().parents[1]/'workspace'
        if (not path.is_relative_to(workspace) or len(path.relative_to(workspace).parts)!=4
                or not path.parent.name.startswith('native_autoface_') or Path(body['file']).resolve()!=path):
            raise ValueError('Activate the explicitly named native-face candidate first')
        camera=ctx.getCameraManager()
        position=camera.getCamera().getTransform().getPosition()
        look_at=camera.getCameraWrapper().getCameraLookAt()
        vector=lambda v: [float(v.getX()),float(v.getY()),float(v.getZ())]
        previous={'position':vector(position),'look_at':vector(look_at),'scale':float(camera.getCameraWrapper().getCameraScale())}
        size=camera.getDocumentSize()
        width,height=float(size.getWidth()),float(size.getHeight())
        if 'restore' in body:
            state=body['restore']
            if (len(state['position'])!=3 or len(state['look_at'])!=3
                    or not all(math.isfinite(v) and abs(v)<1e6 for v in [*state['position'],*state['look_at']])
                    or not 0<state['scale']<=100):
                raise ValueError('Invalid camera state')
        else:
            x,y=map(float,body['center'])
            span=float(body['height'])
            if not (0<=x<=width and 0<=y<=height and 80<=span<=2*height):
                raise ValueError('Invalid canvas center or visible height')
            wx,wy=x-width/2,height/2-y
            state={'position':[wx,wy,previous['position'][2]],'look_at':[wx,wy,previous['look_at'][2]],
                   'scale':span/float(camera.getBaseRectOnWorldWhenCameraScale1().getHeight())}
        position.set(*[j.JFloat(v) for v in state['position']])
        look_at.set(*[j.JFloat(v) for v in state['look_at']])
        camera.getCameraWrapper().setCameraScale(j.JFloat(state['scale']))
        camera.updateCamera(False);camera.repaintCanvas()
        getattr(ctrl,'forceRepaintCanvas$cubism')()
        return {'file':str(path),'previous':previous,'current':state,'ui_input_calls':0}
    if action=='instance_methods':
        mesh=model.getAllArtMeshes()[0]
        return {'class':str(mesh.getClass().getName()),'methods':[str(m.toGenericString()) for m in mesh.getClass().getMethods() if any(s in str(m.getName()).lower() for s in ['form','opacity','visible','deform','source'])]}
    if action=='toggle_conflict_overlay':
        ctrl.command_switchHighlightConflictPolygon()
        return {'method':'CEAppCtrl.command_switchHighlightConflictPolygon','model_geometry_changed':False,
                'notice':'Display overlay toggle only. Overlap diagnostics are retained in the first unmodified framebuffer capture.'}
    if action=='mesh_state':
        rows=[]
        for mesh in model.getAllArtMeshes():
            identifier=str(mesh.getSource().getId().getIdString())
            if identifier.startswith('V_'):
                form=mesh.getDeformedForm()
                rows.append({'id':identifier,'opacity':float(form.getOpacity()),
                             'geometry_sha256':hashlib.sha256(str(list(form.getPositions())).encode()).hexdigest()})
        return {'file':str(doc.getFile()),'meshes':rows,'last_updated_msec':int(model.getLastUpdatedTimeMSec())}
    if action=='parameters':
        params={str(p.getId().getIdString()):p for p in model.getParameterSet().getParameters()}
        values=body.get('values',{})
        if set(values)-set(params):raise ValueError('Unknown parameter IDs')
        for key,value in values.items():
            definition=params[key].getSource()
            if not float(definition.getMinValue())<=float(value)<=float(definition.getMaxValue()):
                raise ValueError('Parameter outside its actual native range: '+key)
        if body.get('reset',True):model.getParameterSet().setDefaultValues()
        for key,value in values.items():params[key].setValue(j.JFloat(value))
        model.getParameterSet().setUpdated()
        ctx.getCameraManager().repaintCanvas()
        getattr(ctrl,'forceRepaintCanvas$cubism')()
        if body.get('render_now'):
            ctx.repaintCanvas()
            panel_type=j.JClass('com.jogamp.opengl.awt.GLJPanel')
            def display_view(component):
                if panel_type.class_.isInstance(component) and component.isShowing():
                    component.display()
                elif hasattr(component,'getComponents'):
                    for child in component.getComponents():
                        display_view(child)
            for frame in j.JClass('java.awt.Frame').getFrames():
                if frame.isShowing() and str(frame.getTitle()).startswith('Live2D Cubism Editor'):
                    display_view(frame)
        return {'file':str(doc.getFile()),'values':{key:float(p.getValue()) for key,p in params.items()},'method':'CModel.getParameterSet().setValue; Editor repaintCanvas'}
    if action=='frame_size':
        w=int(body.get('width',1600));h=int(body.get('height',1000))
        if not 640<=w<=2000 or not 480<=h<=1400:raise ValueError('Frame size outside bounds')
        for frame in j.JClass('java.awt.Frame').getFrames():
            if frame.isShowing() and str(frame.getTitle()).startswith('Live2D Cubism Editor'):
                frame.setSize(w,h);frame.validate()
        return {'width':w,'height':h,'ui_input_calls':0}
    if action=='capture':
        name=body.get('name','frame')
        if not re.fullmatch('[A-Za-z0-9_]+',name):raise ValueError('Portable capture name required')
        panels=[];GLPanel=j.JClass('com.jogamp.opengl.awt.GLJPanel')
        def walk(c):
            if GLPanel.class_.isInstance(c) and c.isShowing():panels.append(c)
            if hasattr(c,'getComponents'):
                for child in c.getComponents():walk(child)
        for frame in j.JClass('java.awt.Frame').getFrames():
            if frame.isShowing():walk(frame)
        records=[]
        for index,panel in enumerate(panels):
            path=out/(name+'_'+str(index)+'.png')
            if path.exists():raise ValueError('Capture already exists')
            errors=[];info={}
            def read(drawable):
                try:
                    gl=drawable.getGL()
                    info.update(surface=[drawable.getSurfaceWidth(),drawable.getSurfaceHeight()],profile=str(gl.getGLProfile()))
                    width,height=drawable.getSurfaceWidth(),drawable.getSurfaceHeight()
                    buffer=j.JClass('java.nio.ByteBuffer').allocateDirect(width*height*4)
                    # The Editor's GLJPanel uses a multisample FBO. Resolve its
                    # actual color buffer into a temporary single-sample FBO.
                    # All application GL bindings are restored immediately.
                    def integer(key):
                        value=j.JArray(j.JInt)(1);gl.glGetIntegerv(key,value,0);return int(value[0])
                    old_read=integer(0x8CAA);old_draw=integer(0x8CA6);old_rb=integer(0x8CA7);old_pack=integer(0x0D05)
                    fbo=j.JArray(j.JInt)(1);rb=j.JArray(j.JInt)(1)
                    try:
                        gl.glGenFramebuffers(1,fbo,0);gl.glGenRenderbuffers(1,rb,0)
                        gl.glBindFramebuffer(0x8CA9,fbo[0]);gl.glBindRenderbuffer(0x8D41,rb[0])
                        gl.glRenderbufferStorage(0x8D41,0x8058,width,height)
                        gl.glFramebufferRenderbuffer(0x8CA9,0x8CE0,0x8D41,rb[0])
                        gl.glBlitFramebuffer(0,0,width,height,0,0,width,height,0x4000,0x2600)
                        gl.glBindFramebuffer(0x8CA8,fbo[0]);gl.glReadBuffer(0x8CE0)
                        gl.glPixelStorei(0x0D05,1)
                        gl.glReadPixels(0,0,width,height,0x1908,0x1401,buffer)
                        error=gl.glGetError()
                        if error:raise RuntimeError('Editor resolved glReadPixels failed '+str(error))
                    finally:
                        gl.glBindFramebuffer(0x8CA8,old_read);gl.glBindFramebuffer(0x8CA9,old_draw)
                        gl.glBindRenderbuffer(0x8D41,old_rb);gl.glPixelStorei(0x0D05,old_pack)
                        gl.glDeleteFramebuffers(1,fbo,0);gl.glDeleteRenderbuffers(1,rb,0)
                    data=j.JArray(j.JByte)(width*height*4);buffer.rewind();buffer.get(data)
                    import numpy as np
                    from PIL import Image
                    rgba=np.asarray(data,dtype=np.int8).view(np.uint8).reshape(height,width,4)
                    Image.fromarray(rgba[::-1].copy(),'RGBA').save(path)
                except BaseException as e:errors.append(e)
                return True
            panel.invoke(True,j.JProxy('com.jogamp.opengl.GLRunnable',dict(run=read)))
            if errors:raise errors[0]
            records.append({'path':str(path),'width':panel.getSurfaceWidth(),'height':panel.getSurfaceHeight(),
                            'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        if not records:raise RuntimeError('No actual Editor GLJPanel found')
        return {'file':str(doc.getFile()),'captures':records,'method':'Editor GLJPanel.invoke → native GL glReadPixels; no desktop input'}
    raise ValueError('Unsupported native operation')
