"""Measure colored iris centroids in explicit review ROIs, without editing assets.

This is a bounded image-analysis aid, not an anatomical landmark detector.
The caller must inspect the returned regions and identify their actual semantics.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label


MODES = ['red', 'blue', 'green', 'warm', 'saturated', 'neutral']


def measure(source, boxes, modes, output, tolerance=2.0):
    picture = Image.open(source).convert('RGB')
    pixels = np.asarray(picture).astype(float)
    width, height = picture.size
    records = []
    for name, box, mode in zip(['viewer_left', 'viewer_right'], boxes, modes):
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height and 8 <= x1-x0 <= width*.22 and 8 <= y1-y0 <= height*.12):
            raise ValueError('Select a bounded eye region inside the actual image')
        crop = pixels[y0:y1, x0:x1]
        r, g, b = crop.transpose(2, 0, 1)
        mean = np.mean(crop,axis=2)
        chroma = np.max(crop,axis=2)-np.min(crop,axis=2)
        weights = {'red': r-np.maximum(g,b), 'blue': b-np.maximum(r,g),
                   'green': g-np.maximum(r,b), 'warm': r-b,
                   'saturated': chroma, 'neutral': 220-mean}[mode]
        mask = ((mean>=75)&(mean<=210)&(chroma<=35)) if mode=='neutral' else ((weights >= 25) & (np.max(crop, axis=2) >= 75))
        components, count = label(mask)
        if not count:
            raise ValueError('No measurable colored feature in ' + name + '; do not infer a pupil')
        mass = np.bincount(components.ravel(), weights=np.maximum(weights,0).ravel())
        mass[0] = 0
        chosen = components == mass.argmax()
        yy, xx = np.where(chosen)
        if len(xx) < 20:
            raise ValueError('Insufficient colored feature pixels in ' + name)
        w = np.maximum(weights[chosen],0)
        center = [float(np.average(xx+x0+.5,weights=w)), float(np.average(yy+y0+.5,weights=w))]
        clipped = bool(xx.min()<2 or yy.min()<2 or xx.max()>x1-x0-3 or yy.max()>y1-y0-3)
        records.append({'name':name,'roi_xyxy':box,'mode':mode,'centroid_xy':center,
                        'component_pixels':len(xx),'component_may_be_cut_by_roi':clipped,
                        'component_bbox_xyxy':[int(xx.min()+x0),int(yy.min()+y0),int(xx.max()+x0+1),int(yy.max()+y0+1)]})
    left,right=[row['centroid_xy'] for row in records]
    dx,dy=right[0]-left[0],right[1]-left[1]
    if dx<=0:
        raise ValueError('Viewer-left/right regions reversed')
    angle=math.degrees(math.atan2(dy,dx))
    reliable=not any(row['component_may_be_cut_by_roi'] for row in records)
    output.mkdir(parents=True,exist_ok=False)
    bounds=[max(0,min(b[0] for b in boxes)-20),max(0,min(b[1] for b in boxes)-20),
            min(width,max(b[2] for b in boxes)+20),min(height,max(b[3] for b in boxes)+25)]
    crop=picture.crop(tuple(bounds));crop.save(output/'eyes_actual.png')
    marked=crop.copy();draw=ImageDraw.Draw(marked)
    local=lambda p:(p[0]-bounds[0],p[1]-bounds[1])
    draw.line([local(left),local(right)],fill='red',width=1)
    draw.line([(0,left[1]-bounds[1]),(marked.width,left[1]-bounds[1])],fill='blue',width=1)
    marked.save(output/'eye_axis_qa.png')
    report={'schema':'colored-eye-axis-measurement/1','source':str(source),
            'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'source_size':list(picture.size),
            'regions':records,'horizontal_separation_px':dx,'vertical_difference_px':dy,'axis_angle_deg':angle,
            'tolerance_degrees':tolerance,'component_bounds_reliable':reliable,
            'horizontal_axis_candidate':reliable and abs(angle)<=tolerance,
            'method':'Color modes: excess threshold 25 and brightest channel >=75. Neutral mode: mean brightness 75..210, channel spread <=35, weight 220-mean. Largest connected weighted feature.',
            'limitations':'Colored-feature mass centers inside caller-selected regions, not detected anatomical pupils. Region semantics require actual image inspection; this alone cannot approve a character or a frontal pose.',
            'source_pixels_modified':False,'asset_layers_created':False,
            'actual_crop':str(output/'eyes_actual.png'),'annotated_qa':str(output/'eye_axis_qa.png')}
    (output/'measurement.json').write_bytes((json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode())
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',required=True,type=Path)
    parser.add_argument('--left',required=True,nargs=4,type=int)
    parser.add_argument('--right',required=True,nargs=4,type=int)
    parser.add_argument('--modes',required=True,nargs=2,choices=MODES)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    result=measure(args.image.resolve(),[args.left,args.right],args.modes,args.output.resolve())
    print(json.dumps({k:result[k] for k in ['vertical_difference_px','axis_angle_deg','component_bounds_reliable','horizontal_axis_candidate']}))
