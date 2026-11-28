"""Measure a projected attachment proxy and expose actual static neck mesh data.

Uses this character's registered native alpha and source transforms. No copied
character coordinates, anatomical 3D inference, or asset modifications.
"""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates, distance_transform_edt, label

from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs
from deepseek_workflow_driver import read, save, sha


def largest_overlap_point(mask,prefer_x):
    components,count=label(mask)
    if not count:raise ValueError('No opaque overlap; cannot invent a hidden attachment')
    sizes=np.bincount(components.ravel());sizes[0]=0;mask=components==sizes.argmax()
    distance=distance_transform_edt(mask)
    candidates=np.argwhere(distance>=distance.max()-.001)
    y,x=min(candidates.tolist(),key=lambda p:(abs(p[1]-prefer_x),p[0]))
    return [int(x),int(y)],float(distance[y,x]),int(mask.sum())


def main(folder, output=None):
    freeze=verify_frozen_docs();mp=folder/'materials.json';m=read(mp);model=Path(m['model'])
    if m['frozen_snapshot']!=freeze or sha(model)!=m['model_sha256']:raise ValueError('Prepared model changed')
    rows={r['artmesh_id']:r for r in m['layers']};w,h=m['canvas'];yy,xx=np.mgrid[:h,:w];masks={};provenance=[]
    for ident in ['Native_face','Native_neck','Native_topwear','Native_hair_front']:
        row=rows[ident];source=Path(row['source'])
        if sha(source)!=row['image_sha256']:raise ValueError('Native source changed')
        alpha=np.asarray(Image.open(source).convert('RGBA'))[:,:,3]/255.;tr=row['native_to_body'];s=tr['scale'];tx,ty=tr['translation']
        masks[ident]=map_coordinates(alpha,[(yy-ty)/s,(xx-tx)/s],order=1,mode='constant',cval=0)>=.8
        provenance.append({'id':ident,'source':str(source),'sha256':sha(source),'native_to_body':tr})
    neck_x=float(np.median(xx[masks['Native_neck']]))
    joint,clearance,area=largest_overlap_point(masks['Native_face']&masks['Native_neck'],neck_x)
    collar,collar_clearance,collar_area=largest_overlap_point(masks['Native_topwear']&masks['Native_neck'],neck_x)
    face_rows,face_columns=np.nonzero(masks['Native_face'])
    forehead_zone=yy<=(face_rows.min()+joint[1])/2
    hair_root,hair_clearance,_=largest_overlap_point(masks['Native_face']&masks['Native_hair_front']&forehead_zone,neck_x)
    doc=ModelDocument(model);neck=doc.source('Native_neck');forms=doc.forms(neck)
    if len(forms)!=1 or forms[0][0]:raise ValueError('This measurement is only for an unbound static neck')
    local=np.fromstring(doc.field(forms[0][1],'positions').text,sep=' ').reshape(-1,2)
    base=np.fromstring(doc.field(neck,'positions').text,sep=' ').reshape(-1,2)
    parent=doc.resolve(doc.named(neck,'targetDeformerGuid','CDeformerGuid'))
    top=local[np.isclose(local[:,1],local[:,1].min())];bottom=local[np.isclose(local[:,1],local[:,1].max())]
    face_mask=masks['Native_face']
    center=joint[0]
    radius=(face_columns.max()-face_columns.min())*.30
    lower_outline=[]
    for x in np.arange(np.ceil(center-radius),np.floor(center+radius)+1,2,dtype=int):
        hits=np.flatnonzero(face_mask[:,x])
        if hits.size:
            lower_outline.append([int(x),int(hits[-1])])
    if len(lower_outline)<3:
        raise ValueError('Unable to sample the opaque lower face contour')
    out=output or folder/'static_joint_measurement';out.mkdir(exist_ok=False)
    report={'schema':'native-static-attachment-proxy/1','frozen_snapshot':freeze,
            'model':str(model),'model_sha256':sha(model),'materials':str(mp),'materials_sha256':sha(mp),
            'joint_common_body_pixels':joint,'joint_opaque_clearance_px':clearance,'face_neck_overlap_pixels':area,
            'collar_common_body_pixels':collar,'collar_opaque_clearance_px':collar_clearance,'neck_collar_overlap_pixels':collar_area,
            'chin_outline_body_pixels':lower_outline,
            'forehead_hair_attachment_body_pixels':hair_root,'forehead_hair_clearance_px':hair_clearance,
            'method':'Largest inscribed disk in the actual opaque face/neck overlap; collar measured separately. Registered conditioning transforms define the common frame.',
            'anatomical_occiput_recovered':False,'actual_mesh':{'id':'Native_neck','vertex_count':len(local),
            'parent_guid':None if parent is None else parent.get('uuid'),'base_source_positions':base.tolist(),
            'keyform_parent_local_positions':local.tolist(),'upper_edge_parent_local':top.tolist(),'lower_edge_parent_local':bottom.tolist(),
            'coordinate_notice':'These are raw CMO3 source/keyform coordinates. Future deformer reparenting requires actual parent-to-common-frame transforms, not blind multiplication.'},
            'sources':provenance,'joint_motion_constraint_implemented':False,'source_pixels_modified':False,'user_acceptance':False}
    save(out/'measurement.json',report)
    bounds=np.argwhere(masks['Native_face']|masks['Native_neck']|masks['Native_topwear'])
    x0=max(0,int(bounds[:,1].min())-12);x1=min(w,int(bounds[:,1].max())+13)
    y0=max(0,int(bounds[:,0].min())-12);y1=min(h,collar[1]+40)
    image=Image.new('RGB',(w,h),'white');pixels=np.asarray(image).copy()
    for ident,color in [('Native_topwear',(170,200,220)),('Native_neck',(235,184,145)),('Native_face',(220,190,230))]:pixels[masks[ident]]=color
    image=Image.fromarray(pixels);draw=ImageDraw.Draw(image)
    for point,color in [(joint,'red'),(collar,'blue'),(hair_root,'purple')]:
        x,y=point;draw.line((x-5,y,x+5,y),fill=color,width=2);draw.line((x,y-5,x,y+5),fill=color,width=2)
    image.crop((x0,y0,x1,y1)).save(out/'overlap_geometry_qa.png')
    print({k:report[k] for k in ['joint_common_body_pixels','joint_opaque_clearance_px','collar_common_body_pixels','anatomical_occiput_recovered']},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    main(args.folder.resolve(),args.output.resolve() if args.output else None)
