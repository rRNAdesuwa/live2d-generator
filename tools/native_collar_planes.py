"""Recover detached rear-collar islands from a registered front/rear clothing pair.

Use connected nontransparent components, the native neck, chin, choker and the
complementary seam in the existing rear clothing. Never select pixels by color.
"""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, label

from psd_workflow import sha


SLOTS=("topwear","topwear_rear","neck","neckwear","face")
NEIGHBORS=np.ones((3,3),bool)


def interior_samples(mask,left,top,count=5):
    y,x=np.nonzero(mask)
    if not len(x):
        return []
    chosen=[]
    for u in np.linspace(.12,.88,count):
        column=np.quantile(x,u)
        nearby=abs(x-column)<=max(1,np.ptp(x)*.08)
        target=(column,np.median(y[nearby]))
        i=np.argmin((x-target[0])**2+(y-target[1])**2)
        point=[int(left+x[i]),int(top+y[i])]
        if point not in chosen:
            chosen.append(point)
    return chosen


def partition(images):
    if any(slot not in images for slot in SLOTS):
        return {},None
    alpha={s:np.asarray(images[s].getchannel("A")) for s in SLOTS}
    bands,n=label(alpha["neckwear"]>=128,NEIGHBORS)
    if not n:
        return {},None
    main=1+np.argmax(np.bincount(bands.ravel())[1:])
    by,bx=np.nonzero(bands==main)
    width=int(np.ptp(bx)+1)
    if width<8 or np.ptp(by)>width*.85:
        return {},None
    left=max(0,int(bx.min()-width*.55));right=min(images["neck"].width,int(bx.max()+width*.55)+1)
    top=max(0,int(by.min()-width*.65));bottom=min(images["neck"].height,int(by.max()+width*.50)+1)
    rect=np.s_[top:bottom,left:right]
    clipped={s:a[rect] for s,a in alpha.items()}
    band=(bands[rect]==main)
    main_columns=band.any(0)
    band_top=np.argmax(band,axis=0)
    components,n=label(clipped["topwear"]>0,NEIGHBORS)
    chosen=np.zeros(components.shape,bool)
    records=[]
    for number in range(1,n+1):
        mask=components==number
        y,x=np.nonzero(mask)
        # A clipped part of the coat body is never a separate island.
        if (len(x)<max(4,width*width*.003) or len(x)>width*width*.40 or
                min(x)==0 or max(x)==mask.shape[1]-1 or min(y)==0 or max(y)==mask.shape[0]-1):
            continue
        ring=binary_dilation(mask,NEIGHBORS)&~mask
        rear_neighbors=int(np.count_nonzero(ring&(clipped["topwear_rear"]>0)))
        if (not main_columns[x].all() or (y>=band_top[x]).any() or
                np.min(clipped["neck"][mask])<245 or clipped["topwear_rear"][mask].any() or
                np.mean(clipped["face"][mask]>=128)<.60 or rear_neighbors<ring.sum()*.7):
            continue
        chosen|=mask
        records.append({"box":[int(min(x)+left),int(min(y)+top),int(max(x)+left+1),int(max(y)+top+1)],
                        "pixels":len(x),"rear_seam_neighbors":rear_neighbors,"perimeter_neighbors":int(ring.sum()),
                        "skin_witnesses":interior_samples(mask,left,top,7)})
    if not records:
        return {},None
    front=np.array(images["topwear"].convert("RGBA"))
    rear=np.array(images["topwear_rear"].convert("RGBA"))
    rear[rect][chosen]=front[rect][chosen]
    front[rect][chosen]=0
    result={"topwear":Image.fromarray(front),"topwear_rear":Image.fromarray(rear)}
    # Visible front lapels overlapping neck material must keep priority.
    yy,xx=np.indices(chosen.shape)
    collar=((front[rect][:,:,3]>=242)&(clipped["neck"]>=128)&(clipped["face"]<8)&
            (clipped["neckwear"]<8)&(yy+top>by.max())&(abs(xx+left-np.median(bx))<width*.70))
    front_points=[]
    for sign in (-1,1):
        half=collar&((xx+left-np.median(bx))*sign>width*.18)
        front_points.extend(interior_samples(half,left,top,2))
    from rigging_handoff import material
    record={"schema":"registered-native-collar-planes/1","islands":records,"front_collar_witnesses":front_points,
            "source":{s:material(images[s]) for s in result},"result":{s:material(im) for s,im in result.items()}}
    return result,record


def for_rows(rows):
    selected={row["slot"]:row for row in rows if row.get("pose","center_level")=="center_level" and row["slot"] in SLOTS}
    if set(selected)!=set(SLOTS):
        return {},None
    if not selected["topwear_rear"]["draw_order"]<selected["neck"]["draw_order"]<selected["topwear"]["draw_order"]:
        return {},None
    images={}
    for slot,row in selected.items():
        source=Path(row["source"])
        if sha(source)!=row["image_sha256"]:
            raise ValueError("Changed registered collar material "+slot)
        with Image.open(source) as image:
            images[slot]=image.convert("RGBA")
    return partition(images)
