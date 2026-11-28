"""Measure this saved character's actual arm frames and texture-based registration."""
from pathlib import Path
import argparse
import cv2
import numpy as np
from PIL import Image, ImageDraw
from cubism_doc_api import ModelDocument
from cubism_verify_source_layers import image_mapping
from bind_native_expressions import pts
from deepseek_workflow_driver import read, save, sha
from frozen_docs import verify_frozen_docs


def pair_axis(alpha):
    counts = (alpha >= 16).sum(axis=0)
    active = np.flatnonzero(counts)
    if not len(active):
        raise ValueError('No opaque arm pixels')
    zeros = counts == 0
    edges = np.diff(np.r_[False, zeros, False].astype(int))
    runs = zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    valid = [(a,b) for a,b in runs if counts[:a].sum() >= .15*counts.sum() and counts[b:].sum() >= .15*counts.sum()]
    if not valid:
        raise ValueError('No empty gap separating two native arms')
    a,b = max(valid, key=lambda r:r[1]-r[0])
    return int((a+b)//2), {'gap_columns_half_open':[int(a),int(b)],
                           'method':'Widest internal zero-alpha-support gap, each side at least 15% of visible support',
                           'pixels_modified':False, 'anatomical_measurement':False}


def parent_frame(d, mesh):
    source = d.source(mesh)
    guid = d.resolve(d.named(source, 'targetDeformerGuid', 'CDeformerGuid')).get('uuid')
    parent = next(s for s in d.sources if d.source_guid(s).get('uuid') == guid)
    if parent.tag != 'CRotationDeformerSource' or len(d.forms(parent)) != 1 or len(d.forms(source)) != 1:
        raise ValueError('Expected a static native shoulder rotation frame and unbound arm')
    native, local = pts(d, source), pts(d, d.forms(source)[0][1])
    basis = np.c_[native, np.ones(len(native))]
    matrix = np.linalg.lstsq(basis, local, rcond=None)[0]
    error = float(np.max(abs(basis @ matrix - local)))
    scales = np.linalg.svd(matrix[:2], compute_uv=False)
    if error > .001 or np.max(abs(scales-1)) > .001:
        raise ValueError('Actual source-to-parent arm transform is not a stable pixel frame')
    return d.source_id(parent), matrix, error


def measure(project):
    freeze = verify_frozen_docs()
    source = project / 'rigging/native_hair_fresh_v11/FreshHair.cmo3'
    material_path = source.parent / 'materials_motion.json'
    materials = read(material_path)
    if sha(source) != materials['model_sha256']:
        raise ValueError('Actual current source model changed')
    d = ModelDocument(source)
    images = image_mapping(d)
    layers = {r['artmesh_id']:r for r in materials['layers']}
    torso_path = Path(layers['Native_topwear']['source'])
    arm_path = Path(layers['Native_handwear_LEFT']['source'])
    for ident in ['Native_topwear','Native_handwear_LEFT','Native_handwear_RIGHT']:
        row = layers[ident]
        if sha(row['source']) != row['image_sha256']:
            raise ValueError('Native source changed')
        embedded = images[ident]
        a,b,tx,c,e,ty = embedded['placement']
        if [a,b,c,e] != [1.,0.,0.,1.] or embedded['optional_placement'] != [1.,0.,0.,0.,1.,0.] or tx != round(tx) or ty != round(ty):
            raise ValueError('Measurement requires actual identity-scale source placement')
        restored = Image.new('RGBA',(1280,1280))
        restored.paste(embedded['image'],(round(tx),round(ty)))
        actual = np.array(restored);expected = np.array(Image.open(row['source']).convert('RGBA'))
        visible = (actual[:,:,3]>0)|(expected[:,:,3]>0)
        if not np.array_equal(actual[:,:,3],expected[:,:,3]) or not np.array_equal(actual[:,:,:3][visible],expected[:,:,:3][visible]):
            raise ValueError('Embedded native visible pixels/alpha differ from measured source')
    torso = np.array(Image.open(torso_path).convert('RGBA'))
    arms = np.array(Image.open(arm_path).convert('RGBA'))
    axis, gap = pair_axis(arms[:,:,3])
    yy,xx = np.indices(arms.shape[:2])
    records = {}
    qa = Image.new('RGBA', (1280,1280), '#e5e7ec')
    qa.alpha_composite(Image.fromarray(torso));qa.alpha_composite(Image.fromarray(arms))
    draw = ImageDraw.Draw(qa)
    for side in ['LEFT','RIGHT']:
        ident = 'Native_handwear_' + side
        row = layers[ident]
        x,y,w,h = row['mesh_rect']
        mask = (arms[:,:,3] >= 128) & (xx >= x) & (xx <= x+w) & (yy >= y) & (yy <= y+h)
        rows,cols = np.where(mask)
        top = int(rows.min())
        cap_end = top + .18 * float(rows.max()-top)
        contact = mask & (torso[:,:,3] >= 128) & (yy <= cap_end)
        cy,cx = np.where(contact)
        if len(cx) < 20:
            raise ValueError('No measured current-character shoulder overlap: '+side)
        root = np.array([cx.mean(),cy.mean()])
        distances = np.linalg.norm(np.c_[cx,cy]-root,axis=1)
        pin = float(np.percentile(distances,95)+3)
        if not 8 < pin < 70:
            raise ValueError('Unusable attachment overlap radius')
        reach = float(np.linalg.norm(np.c_[cols,rows]-root,axis=1).max())
        full = pin + .20*reach
        parent,matrix,error = parent_frame(d,ident)
        form = d.forms(d.source(ident))[0][1]
        order = int(float(next(n.text for n in form.iter() if n.get('xs.n')=='drawOrder')))
        records[side] = {'mesh_id':ident,'parent':parent,'root_canvas':root.tolist(),
                         'root_kind':'Centroid of current native sleeve/torso opaque overlap in upper 18% of arm extent; attachment proxy, not anatomical joint.',
                         'overlap_pixels':int(len(cx)),'contact_bbox':[int(cx.min()),int(cy.min()),int(cx.max()+1),int(cy.max()+1)],
                         'root_pin_radius_px':pin,'full_motion_radius_px':full,'arm_reach_px':reach,
                         'source_to_parent_affine':matrix.tolist(),'parent_fit_max_error_px':error,'draw_order':order}
        rx,ry = root
        draw.ellipse((rx-pin,ry-pin,rx+pin,ry+pin),outline='red',width=2)
        draw.line((rx-5,ry,rx+5,ry),fill='red',width=2);draw.line((rx,ry-5,rx,ry+5),fill='red',width=2)
        draw.text((rx+8,ry), side, fill='red')
    out = project / 'rigging/pose_measurement_v1'
    out.mkdir(exist_ok=False)
    qa.crop((360,220,920,630)).convert('RGB').save(out/'shoulder_attachment_diagnostic.png')
    result={'schema':'fresh-measured-arm-frame/1','frozen_snapshot':freeze,'source_model':str(source),
            'source_model_sha256':sha(source),'materials':str(material_path),'materials_sha256':sha(material_path),
            'baseline_topwear':str(torso_path),'baseline_topwear_sha256':sha(torso_path),
            'baseline_handwear':str(arm_path),'baseline_handwear_sha256':sha(arm_path),
            'axis_x':axis,'axis_measurement':gap,'arms':records,'implementation_sha256':sha(__file__),
            'source_pixels_modified':False,'user_acceptance':False}
    save(out/'measurement.json',result)
    return result


def register_torso(base_path, source_path):
    base=np.array(Image.open(base_path).convert('RGBA'));source=np.array(Image.open(source_path).convert('RGBA'))
    mask=np.uint8(base[:,:,3]>=128)*255
    yy,xx=np.where(mask)
    mask[int(yy.min()+.50*(yy.max()-yy.min())):]=0
    mask=cv2.erode(mask,np.ones((7,7),np.uint8))
    src_mask=cv2.erode(np.uint8(source[:,:,3]>=128)*255,np.ones((7,7),np.uint8))
    sift=cv2.SIFT_create(nfeatures=4000,contrastThreshold=.01,edgeThreshold=12)
    kb,db=sift.detectAndCompute(cv2.cvtColor(base[:,:,:3],cv2.COLOR_RGB2GRAY),mask)
    ks,ds=sift.detectAndCompute(cv2.cvtColor(source[:,:,:3],cv2.COLOR_RGB2GRAY),src_mask)
    if db is None or ds is None: raise ValueError('No reliable torso texture features')
    matches=[]
    for candidates in cv2.BFMatcher().knnMatch(db,ds,k=2):
        if len(candidates)<2:continue
        a,b=candidates
        bp,sp=np.asarray(kb[a.queryIdx].pt),np.asarray(ks[a.trainIdx].pt)
        if a.distance<.72*b.distance and np.linalg.norm(bp-sp)<80 and not any(np.linalg.norm(bp-r[1])<3 for r in matches):
            matches.append((sp,bp,float(a.distance/b.distance)))
    if len(matches)<5:raise ValueError('Too few independent current-character torso ink features')
    src=np.array([r[0] for r in matches]);dst=np.array([r[1] for r in matches])
    cv2.setRNGSeed(42)
    _,inliers=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=2.5,maxIters=3000,confidence=.995)
    if inliers is None:raise ValueError('No consistent torso similarity')
    ids=np.flatnonzero(inliers[:,0]);src=src[ids];dst=dst[ids]
    if len(src)<5:raise ValueError('Too few torso inliers')
    distances=np.linalg.norm(src[:,None,:]-src[None,:,:],axis=2)
    first,second=np.unravel_index(np.argmax(distances),distances.shape)
    edge=src[second]-src[first]
    area=abs((src[:,0]-src[first,0])*edge[1]-(src[:,1]-src[first,1])*edge[0])
    third=int(np.argmax(area))
    if area[third]<300:raise ValueError('Measured torso anchors too collinear')
    fit=[int(first),int(second),third]
    remaining=[i for i in range(len(src)) if i not in fit]
    check=max(remaining,key=lambda i:min(distances[i,j] for j in fit))
    rows=[];rhs=[]
    for i in fit:
        x,y=src[i];rows.extend([[x,-y,1,0],[y,x,0,1]]);rhs.extend(dst[i])
    a,b,tx,ty=np.linalg.lstsq(rows,rhs,rcond=None)[0]
    matrix=np.array([[a,b],[-b,a],[tx,ty]])
    errors=np.linalg.norm(np.c_[src,np.ones(len(src))]@matrix-dst,axis=1)
    scale=float(np.hypot(a,b));angle=float(np.degrees(np.arctan2(b,a)))
    if not .95<=scale<=1.05 or abs(angle)>2 or errors[check]>3 or max(errors[fit])>3 or np.median(errors)>2.5:
        raise ValueError('Actual torso landmarks fail bounded uniform registration')
    landmarks=[{'source':src[i].tolist(),'target':dst[i].tolist(),'role':'fit_anchor' if i in fit else 'independent_check',
                'residual_px':float(errors[i]),'match_ratio':matches[int(ids[i])][2],
                'description':'Measured current native garment ink/texture feature, not anatomy or rectangle corners'} for i in fit+[check]]
    return {'source_to_base_body_affine':matrix.tolist(),'uniform_scale':scale,'rotation_deg':angle,
            'landmarks':landmarks,'inlier_count':int(len(src)),'median_inlier_residual_px':float(np.median(errors)),
            'source':str(source_path),'source_sha256':sha(source_path),'target':str(base_path),'target_sha256':sha(base_path),
            'pixels_modified':False,'scope':'Measured from this character current native torso layers only'}


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path)
    print(measure(p.parse_args().project.resolve()))
