"""Explicit grid topology for fresh, unbound ArtMeshes in Cubism 5.3.04.

Source artwork stays untouched. This edits source/base geometry, its single
keyform, UVs and editable edges together. Only an affine original UV/parent
mapping is accepted. Native reopen/export and actual visual QA are mandatory.
"""
from pathlib import Path
import argparse,hashlib,json,math
import numpy as np
from cubism_doc_api import ModelDocument

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def array(doc,obj,name):return np.fromstring(doc.field(obj,name).text,sep=' ').reshape(-1,2)
def put(doc,obj,name,values,integer=False):
    node=doc.field(obj,name);values=np.asarray(values).ravel();node.set('count',str(len(values)))
    node.text=' '.join(str(int(v)) if integer else f'{v:.10g}' for v in values)
def apply(doc,op,*,parent_tolerance=2e-6,topology=None):
    if set(op)!={'target','rect','divisions'}:raise ValueError('Expected target, rect, divisions only')
    s=doc.source(op['target']);forms=doc.forms(s)
    if s.tag!='CArtMeshSource' or len(forms)!=1 or forms[0][0]:raise ValueError('Only unbound single-key ArtMesh sources are supported')
    rect=np.asarray(op['rect'],dtype=float);div=op['divisions']
    if rect.shape!=(4,) or not np.all(np.isfinite(rect)) or min(rect[2:])<=0:raise ValueError('Invalid explicit rectangle')
    if len(div)!=2 or any(type(v) is not int or not 1<=v<=32 for v in div):raise ValueError('Grid divisions must be integers 1..32')
    old=array(doc,s,'positions');uv=array(doc,s,'uvs');oldform=array(doc,forms[0][1],'positions')
    if old.shape!=uv.shape or old.shape!=oldform.shape:raise ValueError('Original geometry lengths differ')
    basis=np.c_[old,np.ones(len(old))]
    uv_affine=np.linalg.lstsq(basis,uv,rcond=None)[0];parent_affine=np.linalg.lstsq(basis,oldform,rcond=None)[0]
    uv_error=float(np.max(np.abs(basis@uv_affine-uv)));parent_error=float(np.max(np.abs(basis@parent_affine-oldform)))
    if not 0<parent_tolerance<=1e-5:raise ValueError('Parent fit tolerance is not bounded')
    if uv_error>2e-6 or parent_error>parent_tolerance:raise ValueError('Only affine original UV and parent placement are supported')
    left,top,w,h=rect;cols,rows=div
    if topology is None:
        points=np.array([[left+w*x/cols,top+h*y/rows] for y in range(rows+1) for x in range(cols+1)])
        triangles=[]
        for y in range(rows):
            for x in range(cols):
                a=y*(cols+1)+x;b=a+1;c=a+cols+2;d=c-1;triangles.extend([[a,b,c],[a,c,d]])
    else:
        points,triangles=map(np.asarray,topology)
        if (points.ndim!=2 or points.shape[1]!=2 or not np.isfinite(points).all()
                or triangles.ndim!=2 or triangles.shape[1]!=3 or not np.issubdtype(triangles.dtype,np.integer)
                or triangles.size==0 or triangles.min()<0 or triangles.max()>=len(points)):
            raise ValueError('Invalid explicit native topology')
    if np.any(points.min(axis=0)<old.min(axis=0)-1e-5) or np.any(points.max(axis=0)>old.max(axis=0)+1e-5):raise ValueError('New mesh extends beyond the admitted original geometry')
    triangles=np.array(triangles,dtype=int);mapped=np.c_[points,np.ones(len(points))]
    put(doc,s,'positions',points);put(doc,s,'uvs',mapped@uv_affine);put(doc,s,'indices',triangles,True)
    put(doc,forms[0][1],'positions',mapped@parent_affine)
    editable=next(s.iter('GEditableMesh2'),None)
    if editable is None:raise ValueError('Native editable mesh extension is required')
    editable.set('nextPointUid',str(len(points)));put(doc,editable,'point',points)
    put(doc,editable,'pointUid',np.arange(len(points)),True);put(doc,editable,'pointPriority',np.full(len(points),10),True)
    edges=sorted({tuple(sorted((int(a),int(b)))) for tri in triangles for a,b in zip(tri,np.roll(tri,-1))})
    put(doc,editable,'edge',edges,True);put(doc,editable,'edgePriority',np.full(len(edges),30),True)
    morph=doc.named(s,'keyformMorphTargetSet','KeyFormMorphTargetSet')
    if morph is not None and any(int(n.get('count','0')) for n in morph.iter('carray_list')):raise ValueError('Existing blend-shape deltas are not supported')
    return {'target':op['target'],'old_vertices':len(old),'vertices':len(points),'triangles':len(triangles),
            'rect':op['rect'],'divisions':div,'uv_affine_residual':uv_error,'parent_affine_residual':parent_error,
            'parent_fit_tolerance':parent_tolerance,'pixel_changes':False,'source_registration_changes':False}
def main(a):
    source=a.source.resolve();spec=a.spec.resolve();out=a.output.resolve()
    before=sha(source);doc=ModelDocument(source);ops=json.loads(spec.read_text(encoding='utf-8'))
    if set(ops)!={'meshes'} or not isinstance(ops['meshes'],list) or not ops['meshes']:raise ValueError('Nonempty meshes array required')
    if len({o['target'] for o in ops['meshes']})!=len(ops['meshes']):raise ValueError('Duplicate target')
    report=[apply(doc,o) for o in ops['meshes']];doc.write_new(out)
    if sha(source)!=before:raise ValueError('Input changed')
    record={'status':'topology_authored_needs_native_and_visual_qa','source':str(source),'source_sha256':before,
       'spec':str(spec),'spec_sha256':sha(spec),'output':str(out),'output_sha256':sha(out),'meshes':report}
    receipt=out.with_suffix('.compact_mesh.json')
    if receipt.exists():raise FileExistsError(receipt)
    receipt.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8');print(json.dumps({'output':str(out),'meshes':len(report)}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--spec',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    main(p.parse_args())
