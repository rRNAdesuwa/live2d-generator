"""Replace one reviewed same-character native face ModelImage and rebuild its atlas."""
from pathlib import Path
import argparse,io,json,subprocess,sys
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from cubism_doc_api import ModelDocument
from cubism_verify_source_layers import image_mapping
from deepseek_workflow_driver import ROOT,read,save,sha
from frozen_docs import verify_frozen_docs


def main(project,resume_verification=False,*,output=None,spec_path=None,source_folder=None):
    freeze=verify_frozen_docs();old=project/'rigging/native_autoface_fresh_v3' if source_folder is None else Path(source_folder).resolve();source=old/'FreshHeadBody.cmo3'
    if source_folder is not None and (old!=project/'rigging/native_autoface_fresh_complete_v3'
            or output is None or Path(output).resolve()!=project/'rigging/native_autoface_fresh_complete_v4' or resume_verification):
        raise ValueError('Only the new complete DS source lineage is supported here')
    repair=project/'raw/splited/base_open/a02/head_refine/r01/face_cleanup/a02';approval=read(repair/'codex_secondary_review.json');rec=read(repair/'execution-receipt.json')
    if not approval['pass_for_model'] or approval['output_sha256']!=rec['output_sha256'] or approval['frozen_snapshot']!=freeze:raise ValueError('Actual secondary approval required')
    if sha(rec['output'])!=rec['output_sha256'] or sha(rec['source'])!=rec['source_sha256']:raise ValueError('Repair provenance changed')
    binding=read(old/'binding.json')
    if sha(source)!=binding['model_sha256']:raise ValueError('Motion candidate changed')
    doc=ModelDocument(source);mapping=image_mapping(doc);entry=mapping['Native_face'];matrix=entry['placement']
    if matrix[:2]!=[1.,0.] or matrix[3:5]!=[0.,1.] or any(v!=round(v) for v in [matrix[2],matrix[5]]):raise ValueError('Only untranslated unit source crop is supported')
    x,y=int(matrix[2]),int(matrix[5]);w,h=entry['image'].size;box=(x,y,x+w,y+h)
    original=Image.open(rec['source']).convert('RGBA');replacement=Image.open(rec['output']).convert('RGBA')
    if not np.array_equal(np.asarray(original.crop(box)),np.asarray(entry['image'])):raise ValueError('Embedded face does not exactly match the recorded native source crop')
    if not np.array_equal(np.asarray(original)[:,:,3],np.asarray(replacement)[:,:,3]):raise ValueError('Replacement changed alpha')
    out=Path(output).resolve() if output is not None else project/'rigging/native_autoface_fresh_v4'
    spec_path=Path(spec_path).resolve() if spec_path is not None else project/'rigging/config/face_texture_replacement.json'
    if out.parent!=project/'rigging' or not out.name.startswith('native_autoface_fresh_'):raise ValueError('Output outside current character native face stage')
    if not spec_path.is_relative_to(project/'rigging/config'):raise ValueError('Plan must remain in this project rigging config')
    if spec_path.exists() and not resume_verification:raise FileExistsError('Preserve the original replacement plan: '+str(spec_path))
    out.mkdir(exist_ok=resume_verification)
    buf=io.BytesIO();replacement.crop(box).save(buf,format='PNG');image_bytes=buf.getvalue()
    resources=[v for v in doc.root.iter('CImageResource') if not v.get('xs.ref') and doc.field(v,'imageFileBuf') is not None and doc.field(v,'imageFileBuf').get('path')==entry['archive_entry']]
    if len(resources)!=1:raise ValueError('Ambiguous image resource')
    resources[0].set('imageFileBuf_size',str(len(image_bytes)))
    authored=out/'FaceReplacement_Authored.cmo3'
    if not resume_verification:
        doc.archive.write_new(authored,{'main.xml':doc.prefix+ET.tostring(doc.root,encoding='utf-8'),entry['archive_entry']:image_bytes})
    spec={'frozen_snapshot':freeze,'source':str(source),'source_sha256':sha(source),'repair_receipt':str(repair/'execution-receipt.json'),'repair_receipt_sha256':sha(repair/'execution-receipt.json'),
        'approval':str(repair/'codex_secondary_review.json'),'approval_sha256':sha(repair/'codex_secondary_review.json'),
        'changed_model_image':'Native_face','model_image_guid':entry['model_image_guid'],'embedded_crop':list(box),
        'operation':'Replace registered native neural-derived RGB in existing ModelImage, preserve alpha and all motion forms, rebuild native atlas at original texel scale',
        'tools':[{'path':str(ROOT/'tools'/n),'sha256':sha(ROOT/'tools'/n)} for n in ['replace_reviewed_native_face.py','cubism_refresh_native_atlas.py']],
        'raw_source_modified':False,'user_acceptance':False}
    if resume_verification:
        original_spec=read(spec_path)
        for key in ['source_sha256','repair_receipt_sha256','approval_sha256','model_image_guid','embedded_crop']:
            if original_spec[key]!=spec[key]:raise ValueError('Completed native result does not match current provenance')
        save(out/'verification_recovery.json',{'reason':'Existing unused Warp20 contains unchanged NaNs; array_equal without equal_nan incorrectly reported a change.',
             'native_regeneration_repeated':False,'updated_verifier_sha256':sha(__file__),'original_spec_sha256':sha(spec_path)})
        spec=original_spec
    else:save(spec_path,spec)
    final=out/'FreshHeadBody_CleanFace.cmo3'
    jobs=[] if resume_verification else [([ROOT/'tools/cubism_refresh_native_atlas.py',authored,'--output',final],out/'refresh_driver.log'),
                     ([ROOT/'tools/cubism_native_export.py',final,'--output-dir',out/'sdk','--pixels-per-unit',1280,'--heap-gb',8,'--timeout-seconds',900],out/'export_driver.log')]
    for args,log in jobs:
        with log.open('x',encoding='utf-8') as stream:r=subprocess.run([sys.executable,'-B',*[str(v) for v in args]],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError('Native step failed; inspect '+str(log))
    newdoc=ModelDocument(final);newmapping=image_mapping(newdoc);preserved=[]
    for ident,item in mapping.items():
        expected=replacement.crop(box) if ident=='Native_face' else item['image']
        if not np.array_equal(np.asarray(expected),np.asarray(newmapping[ident]['image'])):raise ValueError('Embedded source mismatch: '+ident)
        if item['placement']!=newmapping[ident]['placement'] or item['model_image_guid']!=newmapping[ident]['model_image_guid']:raise ValueError('Source identity/placement changed')
        preserved.append(ident)
    form_checks=[];unused_nonfinite=[]
    for old_source in doc.sources:
        ident=doc.source_id(old_source);new_source=newdoc.source(ident);forms0=doc.forms(old_source);forms1=newdoc.forms(new_source)
        if len(forms0)!=len(forms1):raise ValueError('Motion form count changed')
        for (p0,f0),(p1,f1) in zip(forms0,forms1):
            if p0!=p1 or f0.attrib!=f1.attrib:raise ValueError('Parameter or rotation form changed: '+ident)
            a,b=doc.field(f0,'positions'),newdoc.field(f1,'positions')
            if (a is None)!=(b is None):raise ValueError('Geometry availability changed')
            if a is not None:
                pa,pb=np.fromstring(a.text,sep=' '),np.fromstring(b.text,sep=' ')
                if not np.array_equal(pa,pb,equal_nan=True):raise ValueError('Motion geometry changed: '+ident)
                if not np.isfinite(pa).all():
                    guid=doc.source_guid(old_source).get('uuid')
                    children=[v for v in doc.inspect()['sources'] if v['parent_guid']==guid]
                    if children or old_source.tag=='CArtMeshSource' or len(forms0)!=1:raise ValueError('Nonfinite active geometry: '+ident)
                    unused_nonfinite.append(ident)
        form_checks.append({'id':ident,'forms':len(forms0),'exact':True})
    mats=read(old/'materials_motion.json');mats.update(model=str(final),model_sha256=sha(final))
    for row in mats['layers']:
        if row['artmesh_id']=='Native_face':
            row.update(source=rec['output'],image=rec['output'],image_sha256=rec['output_sha256'],source_kind='native_neural_lama_face_repair',
                native_repair_receipt=str(repair/'execution-receipt.json'),native_repair_receipt_sha256=sha(repair/'execution-receipt.json'),source_pixels_modified=True)
    save(out/'materials_motion.json',mats)
    binding.update(source=str(source),source_sha256=sha(source),model=str(final),model_sha256=sha(final),output=str(out),face_repair=spec,
        status='native_face_replaced_pending_actual_render',source_pixels_modified=True,raw_source_modified=False)
    save(out/'binding.json',binding);save(out/'preservation.json',dict(spec,model=str(final),model_sha256=sha(final),all_26_model_images_verified=True,forms=form_checks,
        all_motion_forms_exact=True,alpha_unchanged=True,source_texture_change_only='Native_face',unchanged_unused_nonfinite_leaf_deformers=unused_nonfinite))
    if verify_frozen_docs()!=freeze:raise ValueError('Frozen requirements changed')
    result={'model':str(final),'sha256':sha(final),'all_motion_forms_exact':True,'plan':str(spec_path),'preservation':str(out/'preservation.json')}
    print(json.dumps(result),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);p.add_argument('--resume-verification',action='store_true')
    p.add_argument('--output',type=Path);p.add_argument('--spec-path',type=Path)
    a=p.parse_args();main(a.project.resolve(),a.resume_verification,output=a.output,spec_path=a.spec_path)
