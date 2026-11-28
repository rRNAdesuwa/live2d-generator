"""File transport for a blind Cubism trial. The model supplies all art and motion decisions."""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from PIL import Image
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer
from psd_tools.constants import Compression

from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_text(encoding='utf-8-sig'))


def store(file, data):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix('.pending')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf8')
    tmp.replace(file)


class Trial:
    def __init__(self, room, evidence):
        self.room = room.resolve()
        self.base = self.room.parents[1]
        self.evidence = evidence.resolve()
        self.queue = self.room / 'operations'
        self.queue.mkdir(exist_ok=True)
        self.tools = Path(__file__).resolve().parent
        self.frozen = verify_frozen_docs()
        config = read(self.base / 'config/test_runtime.json')
        self.require_service_receipts = config.get('require_service_receipts', False)
        self.stages = None
        self.proofs = None
        if config.get('staged_binding'):
            from binding_delivery_proof import BindingProofs
            from binding_stage_flow import StageFlow
            self.proofs = BindingProofs(self.room, self.evidence, self.frozen)
            self.stages = StageFlow(self.room, self.evidence)
            self.require_service_receipts = True
        if self.frozen != read(self.room / 'rigging/config/standards.json'):
            raise ValueError('The trial has different requirements')
        sys.path.insert(0, str(self.base / 'service/math_runtime'))
        sys.path.append(str(self.room / 'toolkit'))
        from editor_client import native, open_model, call
        self.native, self.open_model, self.editor = native, open_model, call

    def path(self, name, new=False):
        if not isinstance(name, str) or not name:
            raise ValueError('Expected an assigned workspace path')
        path = (self.room / name).resolve()
        if not path.is_relative_to(self.room):
            raise ValueError('Outside this trial')
        if new:
            if path == self.room or path.relative_to(self.room).parts[0] not in ('rigging', 'submission', 'captures'):
                raise ValueError('Use rigging, submission or captures for generated files')
            if path.exists():
                raise FileExistsError(name)
            path.parent.mkdir(parents=True, exist_ok=True)
        elif not path.exists():
            raise FileNotFoundError(name)
        return path

    def run_tool(self, tool, args):
        process = subprocess.run([sys.executable, '-X', 'utf8', '-B', str(self.tools / tool), *map(str, args)],
                                 cwd=self.base/'.local/cache/cubism-5.3.04', capture_output=True,
                                 encoding='utf8', errors='replace', timeout=None if self.stages else 300)
        if process.returncode:
            message=(process.stderr or process.stdout)[-2600:].replace(str(self.tools), 'Cubism interface')
            raise RuntimeError(message)
        return process.stdout[-350:]

    def compose(self, job):
        source = self.path(job['source'])
        if source.suffix.lower() != '.psd':
            raise ValueError('Use a layered PSD as the base document')
        model = PSDImage.open(source)
        for item in job['layers']:
            ident = item['name']
            if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', ident):
                raise ValueError('Layer needs a portable name')
            img = Image.open(self.path(item['png'])).convert('RGBA')
            if item.get('trim_alpha'):
                img = img.crop(img.getbbox())
            x, y, w, h = map(int, item['rect'])
            if min(w, h) < 1 or max(w, h) > 4096:
                raise ValueError('Layer dimensions out of range')
            artwork=img.resize((w,h), Image.Resampling.LANCZOS)
            record,channels=PixelLayer._build_layer_record_and_channels(
                artwork,ident,x,y,Compression.RLE,version=model._record.header.version)
            node=PixelLayer(model,record,channels)
            model.append(node)
            if 'index' in item:
                model.remove(node)
                model.insert(int(item['index']), node)
        dest = self.path(job['output'], True)
        model.save(dest)
        return {'file':str(dest),'layers':len(list(PSDImage.open(dest).descendants()))}

    def inspect(self, doc, full=False):
        data = doc.inspect()
        for line in data['sources']:
            source = doc.source(line['id'])
            line['guid'] = doc.source_guid(source).get('uuid')
            forms = doc.forms(source)
            if forms:
                form = min(forms, key=lambda pair: sum(abs(value-float(doc.field(doc.parameters[axis], 'defaultValue').text)) for axis,value in pair[0].items()))[1]
                pos = doc.field(form,'positions')
                if pos is not None and pos.text:
                    points = [float(v) for v in pos.text.split()]
                    line['bbox_local'] = [min(points[::2]),min(points[1::2]),max(points[::2]),max(points[1::2])]
                    if full:
                        line['xy'] = points
                if full:
                    line['neutral'] = {k:form.get(k) for k in ('originX','originY','angle','scale') if form.get(k) is not None}
                    opacity=doc.field(form,'opacity')
                    line['opacity'] = float(opacity.text) if opacity is not None else float(form.get('opacity','1'))
                    line['position_space'] = 'immediate parent local; inspect the parent chain before using pixel distances'
        return data

    def operations(self, job, doc):
        if 'generator' not in job:
            return job.get('operations', [])
        import quickjs
        script = self.path(job['generator'])
        if script.suffix != '.js' or script.stat().st_size > 1500000:
            raise ValueError('Expected a JavaScript data generator')
        ctx = quickjs.Context()
        ctx.set_memory_limit(256*1024*1024)
        ctx.set_time_limit(25)
        data = self.inspect(doc, True)
        registry=self.room/'artwork/layers.json'
        if job.get('layers_registry'):
            registry=self.path(job['layers_registry'])
        data['layers'] = read(registry)['layers'] if registry.is_file() else []
        data['input'] = job.get('input', {})
        ctx.eval('const ctx = '+json.dumps(data, allow_nan=False)+';')
        ctx.eval(script.read_text(encoding='utf-8-sig'))
        # QuickJS has no file, process, network, native code or host callbacks.
        results = json.loads(ctx.eval('JSON.stringify(build(ctx))'))
        if not isinstance(results,list):
            raise ValueError('build(ctx) must return an array of native operations')
        return results

    def verified_attachment(self, model, phase, runtime=None):
        from native_rig_attachments import checked_audit
        stamp=self.evidence/'attachment_audits'/(phase+'_'+digest(model)+'.json')
        if not stamp.is_file():
            raise ValueError(f"Submit rig_attachments with action=audit and phase={phase} on this CMO3 and SDK to this project's operations service. It returns the actual failed poses or the verified report.")
        verified=read(stamp)
        result=checked_audit(self.room,model,phase,runtime)
        if result['sha256']!=verified['report_sha256'] or digest(Path(result['runtime']))!=verified['runtime_sha256']:
            raise ValueError('Model or SDK changed after the recorded playback; audit the new revision.')
        return result

    def corner_eye_review(self, model, submitted_runtime, receipt):
        from review_eye_attachment import audit_head
        self.proofs.require_registration()
        folder=self.room/'rigging'/'checkpoint_playback'/receipt.name
        folder.mkdir(parents=True,exist_ok=True)
        recorded=self.evidence/'corner_runtime'/(digest(model)+'.json')
        if recorded.is_file():
            runtime=self.path(read(recorded)['runtime'])
        elif submitted_runtime and (submitted_runtime.parent/'export_receipt.json').is_file():
            runtime=submitted_runtime
        else:
            sdk=folder/'native_export'
            self.run_tool('cubism_native_export.py',[model,'--output-dir',sdk,'--pixels-per-unit',
                                                    self.proofs.approved['canvas'][0]])
            runtime=self.proofs.record_export(model,sdk)
        self.proofs.exported_source(runtime,model)
        actual=audit_head(self.room,model,runtime,folder/'eyes')
        path=folder/'eyes/eye_attachment.json'
        if actual['failures']:
            raise ValueError(f"Inspect {path}: " + " | ".join(actual['failures'][:6]))
        return {'report':str(path),'sha256':digest(path),'status':actual['eye_attachment']['status']}

    def dispatch(self, j, receipt):
        if verify_frozen_docs() != self.frozen:
            raise ValueError('Requirements changed')
        if self.proofs:
            self.proofs.verify_software()
        op = j['op']
        if op == 'verify_frozen':
            return self.frozen
        if op == 'current_step' and self.stages:
            return self.stages.current()
        if op == 'compose_psd':
            return self.compose(j)
        if op=='prepare_front':
            source=self.path(j['materials'])
            dest=self.path(j['output'],True)
            config=read(source)
            config['layers']=[{**row,'source':str(self.path(row['source']))} for row in config['layers']]
            store(receipt/'materials_input.json',config)
            args = ['--materials',receipt/'materials_input.json','--output',dest]
            if self.stages:
                args.append('--indexed-expressions')
            self.run_tool('prepare_native_autoface.py',args)
            return {'model':str(dest/'NativeFrontPrepared.cmo3'),'layers':str(dest/'materials.json')}
        if op == 'bootstrap':
            unknown=set(j)-{'op','source','folder','name','atlas','outer_density','inner_density','mesh_settings','no_auto_mesh','skip_auto_mesh'}
            if unknown:
                raise ValueError('Unrecognized PSD import options: '+str(sorted(unknown)))
            src, target = self.path(j['source']), self.path(j['folder'], True)
            name = j.get('name','Source')
            if not re.fullmatch('[a-zA-Z_][a-zA-Z0-9_]*',name):
                raise ValueError('Portable new name required')
            args = [src,'--output-dir',target,'--name',name,'--atlas-size',int(j.get('atlas',4096))]
            for key in ('outer_density','inner_density'):
                if key in j:
                    args.extend(['--'+key.replace('_','-'),int(j[key])])
            if j.get('no_auto_mesh'):
                args.append('--no-auto-mesh')
            for ident in j.get('skip_auto_mesh',[]):
                args.extend(['--skip-auto-mesh',ident])
            if j.get('mesh_settings'):
                args.extend(['--mesh-settings',self.path(j['mesh_settings'])])
            reply = self.run_tool('cubism_bootstrap.py',args)
            return {'file':str(target/(name+'.cmo3')),'receipt':str(target/'bootstrap_receipt.json'),'result':reply}
        if op == 'copy':
            a,b=self.path(j['source']),self.path(j['output'],True)
            if a.suffix.lower() not in ('.png','.cmo3','.json','.moc3','.psd') or a.suffix.lower()!=b.suffix.lower():
                raise ValueError('Copy an image, document or native output with its own extension')
            shutil.copyfile(a,b)
            return {'file':str(b),'sha256':digest(b)}
        if op == 'export':
            src, target = self.path(j['source']), self.path(j['folder'],True)
            result = self.run_tool('cubism_native_export.py',[src,'--output-dir',target,'--pixels-per-unit',float(j['ppu'])])
            if self.proofs:
                runtime = self.proofs.record_export(src, target)
                store(self.evidence/'corner_runtime'/(digest(src)+'.json'),{'runtime':str(runtime)})
                return {'source':str(src),'runtime':str(runtime),'export_receipt':str(target/'export_receipt.json')}
            return result
        if op in ('inspect','edit','hierarchy'):
            doc = ModelDocument(self.path(j['source']))
            if op == 'inspect':
                info=self.inspect(doc,bool(j.get('full',False)))
                return info
            dest=self.path(j['output'],True)
            operations = self.operations(j,doc)
            if op=='edit':
                for item in operations:
                    doc.apply(item)
                doc.write_new(dest)
            else:
                spec=receipt/'native_hierarchy.json'
                store(spec,{'operations':operations})
                self.run_tool('cubism_native_hierarchy.py',[doc.path,'--output',dest,'--spec',spec])
            return {'file':str(dest),'sha256':digest(dest),'operations':len(operations)}
        if op=='native':
            if j['action'] not in ('native_autoface','native_body') or j['phase'] not in ('create','inspect','cardinals','corners','auto_deformers','rotate3d','create_branch'):
                raise ValueError('Choose a supported general native operation')
            options=dict(j.get('options',{}))
            if 'output_name' in options and not re.fullmatch(r'[A-Za-z0-9_]+\.cmo3',options['output_name']):
                raise ValueError('Simple output filename required')
            return self.native(self.path(j['source']),j['action'],j['phase'],options)
        if op=='sdk_probe':
            from cubism_sdk_probe import probe
            src,spec,dest=self.path(j['source']),self.path(j['spec']),self.path(j['output'],True)
            if self.proofs:
                editable = self.path(j['editable']) if j.get('editable') else None
                native = self.path(j['export_receipt']) if j.get('export_receipt') else None
                source_hash = self.proofs.exported_source(src, editable, native)
            result = probe(src,spec,dest)
            if self.proofs:
                self.proofs.playback(source_hash, src, dest)
            return result
        if op=='align_brows' and self.stages:
            from align_native_brows import align_brows
            source, runtime = self.path(j['source']), self.path(j['runtime'])
            out = self.path(j['output'], True)
            self.proofs.exported_source(runtime, source)
            self.proofs.require_registration()
            aligned = align_brows(self.room, source, runtime, out)
            model = self.path(aligned['model'])
            aligned_runtime = self.path(aligned['runtime'])
            report = self.path(aligned['receipt'])
            if read(report).get('status') != 'passed':
                raise ValueError("Inspect the original brow/forehead measurements in " + str(report))
            if model != source:
                self.proofs.record_export(model, aligned_runtime.parent)
            store(self.evidence/'corner_runtime'/(digest(model)+'.json'),{'runtime':str(aligned_runtime)})
            store(self.evidence/'corner_brows'/(digest(model)+'.json'),
                  {'report':str(report),'report_sha256':digest(report),'source_sha256':digest(source)})
            return {'model':str(model),'runtime':str(aligned_runtime),'receipt':str(report),'status':'passed'}
        if op=='bind_controls' and self.stages:
            source, dest = self.path(j['source']), self.path(j['output'], True)
            self.run_tool('bind_secondary_controls.py', ['--source', source, '--output', dest])
            return {'model': str(dest/'Controls.cmo3'), 'receipt': str(dest/'binding.json')}
        if op=='audit_controls' and self.stages:
            from audit_binding_controls import audit_controls
            source, runtime = self.path(j['source']), self.path(j['runtime'])
            out = self.path(j['output'], True)
            native = self.path(j['export_receipt']) if j.get('export_receipt') else None
            self.proofs.exported_source(runtime, source, native)
            self.proofs.require_registration()
            result = audit_controls(self.room, source, runtime, out, native)
            if result.get('status') != 'passed' or result.get('failures') != []:
                raise ValueError(f"{out/'controls.json'}: " + " | ".join(result.get('failures', [])))
            self.proofs.record_audit('controls', source, runtime, out/'controls.json')
            return {'report': str(out/'controls.json'), 'status': result['status']}
        if op=='rig_attachments':
            from native_rig_attachments import audit, bind
            from rigging_handoff import project_handoff, register_psd
            action = j['action']
            if action=='register':
                psd = (self.room/j['psd']).resolve()
                if not psd.is_relative_to(self.room):
                    pointer = read(self.room/'processed/export_manifest.json')
                    directory = Path(pointer['output']).resolve()
                    if (not directory.is_relative_to(self.base/'output/psd'/self.room.name)
                            or psd.parent!=directory or psd.suffix.lower()!='.psd'):
                        raise ValueError('Select this project’s working PSD or current PSD export')
                front = self.path(j['front'])
                declaration = read(self.path(j['declaration']))
                if self.proofs:
                    declaration = self.proofs.declaration(psd, front, declaration)
                handoff = register_psd(self.room, psd, front, declaration)
                if self.proofs:
                    self.proofs.remember_registration(handoff)
                return {'handoff': str(handoff)}
            if action=='route':
                return project_handoff(self.room)
            source,runtime,out=self.path(j['source']),self.path(j['runtime']),self.path(j['output'],True)
            native = self.path(j['export_receipt']) if j.get('export_receipt') else None
            if self.proofs:
                self.proofs.exported_source(runtime, source, native)
                self.proofs.require_registration()
            if action=='bind_tails':
                return {'model':str(bind(self.room,source,runtime,out,j.get('fringe_warp'),j.get('swing_degrees')))}
            if action!='audit' or j.get('phase','final') not in ('hair','final'):
                raise ValueError('Choose a supported attachment operation and phase')
            result=audit(self.room,source,runtime,out,j.get('phase','final'),native,
                         read(self.path(j['combined'])) if j.get('combined') else None)
            if result['failures']:
                raise ValueError(f"{out/'attachments.json'}: "+" | ".join(result['failures']))
            if self.proofs:
                self.proofs.record_audit(result['phase'], source, runtime, out/'attachments.json')
            store(self.evidence/'attachment_audits'/(result['phase']+'_'+digest(source)+'.json'),
                  {'report_sha256':digest(out/'attachments.json'),'runtime_sha256':digest(runtime)})
            return {'report':str(out/'attachments.json'),'status':result['status']}
        if op=='physics':
            src,spec,dest=self.path(j['source']),self.path(j['spec']),self.path(j['output'],True)
            return self.run_tool('cubism_physics_import.py',[src,'--physics',spec,'--output',dest])
        if op=='compact_mesh':
            src,spec,dest=self.path(j['source']),self.path(j['spec']),self.path(j['output'],True)
            return self.run_tool('cubism_compact_mesh.py',[src,'--spec',spec,'--output',dest])
        if op=='capture':
            source = self.path(j['source'])
            self.open_model(source)
            model_hash = digest(source)
            frames=[]
            observed = {}
            for label,values in j['poses'].items():
                if not re.fullmatch('[A-Za-z0-9_]+', label):
                    raise ValueError('Alphanumeric pose name required')
                actual = self.editor({'op':'extension','action':'parameters','reset':True,'values':values})
                name=receipt.name+'_'+label
                response=self.editor({'op':'extension','action':'capture','name':name})
                if self.proofs and (Path(actual['file']).resolve()!=source or Path(response['file']).resolve()!=source):
                    raise ValueError('The Editor switched documents before capture. Reopen this source and repeat capture.')
                root=(self.base/'service').resolve()
                sources={}
                for frame in response['captures']:
                    img=Path(frame['path']).resolve()
                    if (img.is_relative_to(root) and img.name.startswith(name+'_')
                            and img.suffix=='.png' and digest(img)==frame['sha256']):
                        sources[img] = frame['sha256']
                if not sources:
                    raise ValueError('No native Editor pixels returned')
                img=max(sources,key=lambda a:a.stat().st_size)
                out=self.path('captures/'+name+'.png',True)
                shutil.copyfile(img,out);frames.append(str(out))
                if self.proofs:
                    if digest(out) != sources[img]:
                        raise ValueError('The captured Editor pixels changed before copying.')
                    observed[out] = {'sha256': sources[img], 'kind': 'editor', 'label': label, 'parameters': actual['values']}
            if self.proofs:
                if digest(source) != model_hash:
                    raise ValueError('The editable model changed during capture.')
                self.proofs.remember_frames(model_hash, observed)
            return frames
        if op=='checkpoint':
            from editor_client import checkpoint
            stage = j['stage']
            if self.stages:
                self.stages.before_checkpoint(stage)
            source = self.path(j['source'])
            images = [self.path(s) for s in j['images']]
            runtime = self.path(j['runtime']) if j.get('runtime') else None
            details = {'runtime':str(runtime)} if runtime else {}
            if (self.stages and stage=='corners' and self.proofs.approved['materials'].get('brows')
                    and read(self.base/'config/test_runtime.json').get('require_corner_brow_review')):
                stamp=self.evidence/'corner_brows'/(digest(source)+'.json')
                if not stamp.is_file():
                    raise ValueError("Export the freshly generated corners, run align_brows, then capture the returned model's four corners.")
                brow=read(stamp)
                if digest(self.path(brow['report']))!=brow['report_sha256']:
                    raise ValueError("The recorded forehead and brow playback changed. Run align_brows on this revision.")
                details['brow_alignment']=brow
            if self.proofs:
                from binding_stage_flow import check_poses
                details['verified_frames'] = self.proofs.verified_frames(source, images)
                check_poses(stage, details['verified_frames'], source)
                if stage=='corners':
                    details['eye_attachment']=self.corner_eye_review(source,runtime,receipt)
            if self.require_service_receipts and j['stage'] in ('hair_body','final'):
                phase = 'final' if stage=='final' else 'hair'
                audit = self.verified_attachment(source, phase, runtime)
                if self.proofs:
                    self.proofs.checked_audit(phase, source, runtime or self.path(audit['runtime']))
            if self.proofs and stage in ('expressions','final'):
                if stage=='final' and runtime is None:
                    raise ValueError('Pass the delivered runtime to the final checkpoint.')
                details['controls'] = self.proofs.checked_audit('controls', source, runtime)
            result = checkpoint(stage, source, images, **details)
            if self.stages:
                self.stages.record_checkpoint(stage, source, images, result)
            return result
        if op=='verify_submission':
            manifest = self.path('submission/RESULT.json')
            manifest_bytes = manifest.read_bytes()
            result = json.loads(manifest_bytes.decode('utf-8-sig'))
            model=self.path(result['final_model'])
            runtime=self.path(result['final_sdk'])
            if (not all(p.is_relative_to(self.room/'submission') for p in (model,runtime))
                    or model.suffix.lower()!='.cmo3' or not runtime.name.lower().endswith('.model3.json')):
                raise ValueError('Deliver the actual editable model and SDK under submission.')
            verified=self.verified_attachment(model,'final',runtime)
            if digest(self.path(result['final_audit']))!=verified['sha256']:
                raise ValueError('RESULT.json must name the final SDK audit returned by the project service.')
            answer = {'status':'verified_submission','source_sha256':digest(model),'runtime_sha256':digest(runtime),
                      'final_audit_sha256':verified['sha256'],'visual_acceptance':False}
            if self.proofs:
                if not result.get('controls_audit') or not result.get('hair_audit'):
                    raise ValueError('RESULT.json must include controls_audit and hair_audit from this project service.')
                self.proofs.checked_audit('final', model, runtime, self.path(result['final_audit']))
                controls = self.proofs.checked_audit('controls', model, runtime, self.path(result['controls_audit']))
                self.proofs.check_hair_reference(self.path(result['hair_audit']))
                answer.update(controls_audit_sha256=controls['sha256'], result_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                              stages=self.stages.verify_ready(model, runtime))
                if (manifest.read_bytes()!=manifest_bytes or digest(model)!=answer['source_sha256']
                        or digest(runtime)!=answer['runtime_sha256']):
                    raise ValueError('The delivery changed during verification. Recheck the new revision.')
                store(self.proofs.directory/'verified_submission.json', answer)
            return answer
        if op=='publish_json':
            dest=self.path(j['output'],True)
            if not re.fullmatch(r'[\w .-]+\.(exp3|motion3|physics3|model3)\.json',dest.name):
                raise ValueError('Expected a normal Cubism runtime JSON filename')
            store(dest,j['data'])
            return str(dest)
        raise ValueError('Unknown trial operation: '+str(op))

    def serve(self):
        self.evidence.mkdir(parents=True,exist_ok=True)
        while not (self.evidence/'STOP').is_file():
            for path in sorted(self.queue.glob('*.json')):
                if not re.fullmatch(r'[A-Za-z0-9_]+\.json',path.name):
                    continue
                output=path.with_suffix('.result.json')
                if output.exists():
                    continue
                try:
                    j=read(path)
                except (OSError,ValueError):
                    continue
                ev=self.evidence/path.stem;ev.mkdir(exist_ok=True)
                stamp={'request_sha256':digest(path),'op':j.get('op'),'time':time.time()}
                try:
                    heavy = j.get('op') in ('native','prepare_front','bootstrap','capture','export','audit_controls','align_brows',
                                             'bind_controls','sdk_probe','hierarchy','physics','compact_mesh')
                    heavy = heavy or (j.get('op')=='rig_attachments' and j.get('action') in ('audit','bind_tails'))
                    heavy = heavy or (j.get('op')=='checkpoint' and j.get('stage')=='corners')
                    lock = nullcontext()
                    if self.stages and heavy:
                        from binding_stage_flow import render_slot
                        lock = render_slot()
                    with lock:
                        data=self.dispatch(j,ev)
                    stamp['status']='ok';answer={**stamp,'data':data}
                except Exception as exc:
                    stamp['status']='error';answer={**stamp,'error':type(exc).__name__+': '+str(exc)}
                store(output,answer);store(ev/'receipt.json',{**stamp,'response_sha256':digest(output)})
            time.sleep(.4)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('room',type=Path);parser.add_argument('evidence',type=Path)
    args=parser.parse_args()
    Trial(args.room,args.evidence).serve()
