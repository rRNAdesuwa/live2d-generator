"""Author transition geometry from corresponding generated-part silhouettes.

This fits geometry, never image pixels. Active node geometry remains the actual
same-view import. Invisible neighbouring keyforms follow the measured target
part outline, reducing double contours during texture interpolation. These
automatic contour samples are not hand-measured anatomical registration anchors.
"""
import numpy as np
from PIL import Image

FIT_MODES={'bounded_contour':0,'affine_fallback':0}

def profile(path, *, largest_component=False, transform=None):
    a=np.asarray(Image.open(path).convert('RGBA'))[:,:,3]
    mask=a>127
    if np.count_nonzero(mask)<16:mask=a>15
    if largest_component and mask.any():
        from scipy.ndimage import label

        components, _ = label(mask)
        areas = np.bincount(components.ravel())
        areas[0] = 0
        mask = components == areas.argmax()
    yy,xx=np.nonzero(mask)
    if not len(xx):return None
    y0,y1=int(yy.min()),int(yy.max())
    rows=np.arange(y0,y1+1);left=[];right=[];valid=[]
    for y in rows:
        xs=np.flatnonzero(mask[y])
        if len(xs):valid.append(y);left.append(xs[0]);right.append(xs[-1])
    t=np.linspace(y0,y1,65)
    l=np.interp(t,valid,left);r=np.interp(t,valid,right)
    # Smooth contour measurement, not raster filtering or source editing.
    for _ in range(3):
        l=np.convolve(np.pad(l,(2,2),mode='edge'),np.ones(5)/5,mode='valid')
        r=np.convolve(np.pad(r,(2,2),mode='edge'),np.ones(5)/5,mode='valid')
    scale=transform['scale'] if transform else 1
    tx,ty=transform['translation'] if transform else (0,0)
    return {'x0':float(xx.min()*scale+tx),'width_bbox':max(float((xx.max()-xx.min())*scale),1),
            'y0':y0*scale+ty,'height':max((y1-y0)*scale,1),'t':np.linspace(0,1,65),
            'center':(l+r)*scale/2+tx,'width':np.maximum((r-l)*scale,4)}

def fit(doc,source,source_profile,target_profile,*,source_transform=None):
    form=doc.forms(source)[0][1]
    original=np.fromstring(doc.field(source,'positions').text,sep=' ').reshape(-1,2)
    if source_transform is not None:
        original=original*source_transform['scale']+np.asarray(source_transform['translation'])
    local=np.fromstring(doc.field(form,'positions').text,sep=' ').reshape(-1,2)
    basis=np.c_[original,np.ones(len(original))]
    transform=np.linalg.lstsq(basis,local,rcond=None)[0]
    # Native float32 preserving reparenting introduces ~0.0002 document-pixel
    # residual on long limbs. This is below the 0.001 explicit fitting bound.
    if np.max(np.abs(basis@transform-local))>1e-3:
        raise ValueError('Transition fitting requires the native static affine parent frame')
    s,t=source_profile,target_profile
    v=(original[:,1]-s['y0'])/s['height']
    sc=np.interp(v,s['t'],s['center']);sw=np.interp(v,s['t'],s['width'])
    tc=np.interp(v,t['t'],t['center']);tw=np.interp(v,t['t'],t['width'])
    moved=original.copy()
    moved[:,0]=tc+(original[:,0]-sc)*tw/sw
    moved[:,1]=t['y0']+v*t['height']
    result=np.c_[moved,np.ones(len(moved))]@transform
    tri=np.fromstring(doc.field(source,'indices').text,sep=' ',dtype=int).reshape(-1,3)
    def area(points):
        a,b,c=points[tri[:,0]],points[tri[:,1]],points[tri[:,2]]
        return (b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0])
    before,after=area(local),area(result)
    outside=(moved[:,0].min()<t['x0']-48 or moved[:,0].max()>t['x0']+t['width_bbox']+48 or
             moved[:,1].min()<t['y0']-48 or moved[:,1].max()>t['y0']+t['height']+48)
    # Disconnected horns have rows only a few pixels wide. Mapping a rectangular
    # grid by the ratio of these widths can create huge spikes even while every
    # triangle retains its orientation. Use one positive affine transform for
    # headwear, and for any other fit that escapes the actual target bounds.
    use_affine=doc.source_id(source).endswith('_headwear') or outside or np.any(before*after<=0)
    if use_affine:
        # A positive affine fallback avoids folded triangles in sharply concave
        # or disconnected silhouettes; the target still belongs to this slot.
        sw=s['width_bbox'];tw=t['width_bbox']
        sc=s['x0']+sw/2;tc=t['x0']+tw/2
        moved[:,0]=tc+(original[:,0]-sc)*tw/sw
        result=np.c_[moved,np.ones(len(moved))]@transform
    if not np.isfinite(result).all():raise ValueError('Nonfinite transition geometry')
    FIT_MODES['affine_fallback' if use_affine else 'bounded_contour']+=1
    return result.tolist()
