"""Locate a reproducible 2D hidden joint from source alpha and actual Core coordinates.

Only analysis masks are sampled; no source texture is modified or re-used as new art.
The result is a projected attachment proxy, not an anatomical 3D occiput estimate.
"""
from pathlib import Path
import argparse, hashlib, json, sys
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, distance_transform_edt, label
from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs

ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

def points(doc, form):
    return np.fromstring(doc.field(form, 'positions').text, sep=' ').reshape(-1, 2)

def zero_form(doc, source):
    return next(f for p, f in doc.forms(source) if all(v == 0 for v in p.values()))

def measure(project, output):
    freeze = verify_frozen_docs()
    rig = project/'rigging'
    source = rig/'native_neck_body_v5/NeckBody_Coupled_05.cmo3'
    mats_path = rig/'native_neck_body_v5/materials_motion.json'
    geometry_path = rig/'native_autoface_full_v4/attachment_geometry/runtime_result.json'
    geometry = json.loads(geometry_path.read_text())
    if geometry['model_sha256'] != sha(rig/'native_autoface_full_v4/NativeHairOnly_04.cmo3'):
        raise ValueError('Rest geometry provenance mismatch')
    mats = json.loads(mats_path.read_text())
    layers = {v['artmesh_id']:v for v in mats['layers']}
    yy, xx = np.mgrid[:1280, :1280]
    coordinates = np.stack([xx, yy], -1)
    masks = {}
    for ident in ['Native_neck', 'Native_face', 'Native_topwear']:
        item = layers[ident]; path = Path(item['image'])
        if sha(path) != item['image_sha256']:
            raise ValueError('Source texture changed: '+ident)
        alpha = np.asarray(Image.open(path).convert('RGBA'))[...,3]/255.
        trans = item['native_to_body']; scale = trans['scale']; tx, ty = trans['translation']
        sampled = map_coordinates(alpha, [(yy-ty)/scale, (xx-tx)/scale], order=1, mode='constant', cval=0)
        masks[ident] = sampled >= .8
    overlap = masks['Native_neck'] & masks['Native_face']
    components, count = label(overlap)
    if not count:
        raise ValueError('No opaque face/neck overlap; source repair needed')
    sizes = np.bincount(components.ravel()); sizes[0] = 0
    overlap = components == sizes.argmax()
    clearance = distance_transform_edt(overlap)
    # The largest inscribed disk is insensitive to the face bounding box and hidden stray pixels.
    candidates = np.argwhere(clearance >= clearance.max()-.001)
    neck_center = float(np.median(xx[masks['Native_neck']]))
    joint_y, joint_x = min(candidates.tolist(), key=lambda p:(abs(p[1]-neck_center), p[0]))
    joint = np.array([joint_x, joint_y], dtype=float)
    collar = masks['Native_neck'] & masks['Native_topwear']
    collar_clearance = distance_transform_edt(collar)
    cy, cx = np.unravel_index(collar_clearance.argmax(), collar.shape)
    if collar_clearance[cy, cx] < 1:
        raise ValueError('No opaque neck/collar overlap')

    doc = ModelDocument(source)
    neck_mesh_local = points(doc, zero_form(doc, doc.source('Native_neck')))
    neck_grid = points(doc, zero_form(doc, doc.source('Warp5')))
    neck_parent_points = neck_grid.min(0)+neck_mesh_local*np.ptp(neck_grid,axis=0)
    rest = next(s for s in geometry['geometry'] if s['x'] == s['y'] == 0)
    core = np.array(rest['meshes']['Native_neck']).reshape(-1,2)
    world = (core*np.array([1,-1])+.5)*1280
    matrix = np.linalg.lstsq(np.c_[neck_parent_points,np.ones(len(core))], world, rcond=None)[0]
    residual = float(np.max(abs(np.c_[neck_parent_points,np.ones(len(core))]@matrix-world)))
    if residual > .002:
        raise ValueError('Rest neck parent is not the expected affine frame')
    joint_neck_parent = (joint-matrix[2])@np.linalg.inv(matrix[:2])
    rotation = doc.source('Rotation2'); rf = doc.forms(rotation)
    if len(rf) != 1 or rf[0][0]:
        raise ValueError('Head rotation frame must be static for this bounded solver')
    form = rf[0][1]
    if form.get('isReflectX') != 'false' or form.get('isReflectY') != 'false':
        raise ValueError('Reflected head frame is not supported')
    angle = np.deg2rad(float(form.get('angle'))); scale = float(form.get('scale'))
    rotation_matrix = scale*np.array([[np.cos(angle), -np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    origin = np.array([float(form.get('originX')),float(form.get('originY'))])
    joint_head_parent = np.linalg.solve(rotation_matrix,joint_neck_parent-origin)
    head_grid = points(doc, zero_form(doc, doc.source('NativeHeadXY')))
    uv = (joint_head_parent-head_grid.min(0))/np.ptp(head_grid,axis=0)
    neck_uv = (joint_neck_parent-neck_grid.min(0))/np.ptp(neck_grid,axis=0)
    if np.any(uv <= 0) or np.any(uv >= 1) or np.any(neck_uv<=0) or np.any(neck_uv>=1):
        raise ValueError('Joint is outside a participating deformer')
    output.mkdir(parents=True, exist_ok=False)
    report = {'schema':'head-neck-joint-measurement/1','frozen_snapshot':freeze,
        'source_model':str(source),'source_model_sha256':sha(source),
        'materials':str(mats_path),'materials_sha256':sha(mats_path),
        'rest_geometry':str(geometry_path),'rest_geometry_sha256':sha(geometry_path),
        'method':'Largest inscribed disk in opaque face/neck overlap; native transforms and measured Core rest frame',
        'anatomical_occiput_recovered':False,'limitation':'Single frontal art and 2D deformers do not uniquely encode anatomical skull-base depth.',
        'joint_canvas':joint.tolist(),'opaque_clearance_px':float(clearance[joint_y,joint_x]),
        'overlap_pixels':int(overlap.sum()),'neck_collar_joint_canvas':[int(cx),int(cy)],
        'neck_parent_to_canvas_affine':matrix.tolist(),'frame_fit_max_error_px':residual,
        'joint_in_neck_parent':joint_neck_parent.tolist(),'joint_in_head_parent':joint_head_parent.tolist(),
        'joint_in_head_warp_uv':uv.tolist(),'joint_in_neck_warp_uv':neck_uv.tolist(),
        'head_rotation_parent':{'matrix':rotation_matrix.tolist(),'origin':origin.tolist()},
        'source_pixels_modified':False,'user_acceptance':False}
    save(output/'measurement.json', report)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7,7))
    for ident,color in [('Native_face','#8e52c4'),('Native_neck','#b06b28'),('Native_topwear','#267da5')]:
        ax.contour(xx,yy,masks[ident],levels=[.5],colors=[color],linewidths=1.5)
        ax.plot([],[],color=color,label=ident.replace('Native_',''))
    ax.contourf(xx,yy,overlap,levels=[.5,1.5],colors=['#80d6b9'],alpha=.5)
    ax.scatter([joint_x,cx],[joint_y,cy],c=['#bd2342','#245daf'],s=55,zorder=5)
    ax.annotate(f'Head/neck joint ({joint_x}, {joint_y})',joint,xytext=(665,235),arrowprops={'arrowstyle':'->'})
    ax.annotate(f'Collar ({cx}, {cy})',(cx,cy),xytext=(670,285),arrowprops={'arrowstyle':'->'})
    ax.set(xlim=(550,730),ylim=(330,130),aspect='equal',xlabel='Canvas X (px)',ylabel='Canvas Y (px)',title='Measured 2D attachment proxy (not an anatomical 3D estimate)')
    ax.legend(loc='upper left');fig.tight_layout();fig.savefig(output/'joint_geometry.png',dpi=160);plt.close(fig)
    print(json.dumps({k:report[k] for k in ['joint_canvas','opaque_clearance_px','neck_collar_joint_canvas','joint_in_head_parent','joint_in_neck_parent','frame_fit_max_error_px']}))

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();measure(a.project.resolve(),a.output.resolve())
