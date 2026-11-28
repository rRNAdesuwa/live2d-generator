"""Verify each drawable's actual ModelImage GUID and embedded RGBA, by slot.

This is stronger than a PNG multiset check. It is source verification only;
geometry, motion, artistic acceptance and historical inference provenance remain
separate checks. Restricted to this workflow's identity-placed body sources and
the exact images in an explicitly supplied mouth template.
"""
from pathlib import Path
import argparse,hashlib,io,json
import numpy as np
from PIL import Image
from cubism_doc_api import ModelDocument
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def affine(doc,obj,name):
 e=doc.field(obj,name)
 if e is None:e=doc.resolve(doc.named(obj,name,'CAffine'))
 if e is None:raise ValueError('Required placement affine not present: '+name)
 return [float(e.get(k)) for k in ['m00','m01','m02','m10','m11','m12']]
def image_mapping(doc):
 models={}
 for s in doc.root.iter('CModelImage'):
  if s.get('xs.ref'):continue
  guid=doc.field(s,'guid').get('uuid');resource=doc.field(s,'_filteredImage')
  path=doc.field(resource,'imageFileBuf').get('path')
  models[guid]={'name':doc.field(s,'name').text,'image':Image.open(io.BytesIO(doc.archive.get(path))).convert('RGBA'),
    'placement':affine(doc,s,'_materialLocalToCanvasTransform'),'archive_entry':path}
 result={}
 for s in doc.sources:
  if s.tag!='CArtMeshSource':continue
  extension=doc.resolve(next(s.iter('CTextureInputExtension')))
  inputs=[doc.resolve(n) for n in extension.iter('CTextureInput_ModelImage')]
  if len(inputs)!=1:raise ValueError('Exactly one ModelImage input per mesh required')
  i=inputs[0];guid=doc.field(i,'_modelImageGuid').get('uuid')
  result[doc.source_id(s)]={**models[guid],'model_image_guid':guid,'optional_placement':affine(doc,i,'optionalTransformOnCanvas')}
 return result
def main(a):
 before=sha(a.source);doc=ModelDocument(a.source);actual=image_mapping(doc);template=image_mapping(ModelDocument(a.template))
 manifest=json.loads(a.manifest.read_text('utf-8'));expected={r['slot']:r for r in manifest['layers_bottom_to_top']}
 if set(actual)!=set(expected)|set(template):raise ValueError('Unknown or missing drawable source slots')
 if set(expected)&set(template):raise ValueError('Template/source slot collision')
 identity=[1.,0.,0.,0.,1.,0.];rows=[]
 for slot,item in actual.items():
  if item['name']!=slot or item['optional_placement']!=identity:raise ValueError('ModelImage slot or optional transform differs: '+slot)
  if slot in expected:
   r=expected[slot];p=Path(r['source'])
   if sha(p)!=r['sha256']:raise ValueError('Source PNG changed: '+slot)
   im=Image.open(p).convert('RGBA');full=Image.new('RGBA',(1280,1280));full.paste(im,tuple(r['position']))
   if hashlib.sha256(full.tobytes()).hexdigest()!=r['full_canvas_rgba_sha256']:raise ValueError('Registered placement/pixels changed: '+slot)
   if item['placement']!=identity:raise ValueError('Body source registration changed: '+slot)
   basis='registered same-pose SeeThrough source';source=str(p)
  else:
   full=template[slot]['image']
   if item['placement']!=template[slot]['placement']:raise ValueError('Mouth template image placement changed: '+slot)
   basis='exact embedded image in specified verified mouth template';source=str(a.template)
  if item['image'].size!=full.size or not np.array_equal(np.asarray(item['image']),np.asarray(full)):raise ValueError('Embedded source RGBA mismatch: '+slot)
  rows.append({'slot':slot,'model_image_guid':item['model_image_guid'],'model_image_name':item['name'],
    'archive_entry':item['archive_entry'],'source':source,'basis':basis,'rgba_exact':True,'source_image_placement_exact':True})
 if sha(a.source)!=before:raise ValueError('Source changed during verification')
 result={'status':'per_drawable_source_guid_pixels_and_placement_verified_not_motion_or_art_acceptance',
  'cmo3':str(a.source.resolve()),'cmo3_sha256':before,'manifest_sha256':sha(a.manifest),'mouth_template_sha256':sha(a.template),
  'body_sources':len(expected),'mouth_sources':len(template),'drawables':len(rows),'checks':rows}
 with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
 print(json.dumps({k:result[k] for k in ['status','body_sources','mouth_sources','drawables']}))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--template',type=Path,required=True);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
