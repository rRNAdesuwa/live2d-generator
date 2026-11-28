"""Measure actual native ink features against the same pose's conditioning canvas."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from review_native_pose_layers import composite
from deepseek_workflow_driver import sha


def measure(arm_path, condition_path, side, axis_x):
    arm = Image.open(arm_path).convert('RGBA')
    rgba = np.array(arm)
    gray = cv2.cvtColor(np.array(composite(arm,'white')),cv2.COLOR_RGB2GRAY)
    condition = cv2.cvtColor(np.array(Image.open(condition_path).convert('RGB')),cv2.COLOR_RGB2GRAY)
    mask = np.uint8(rgba[:,:,3]>=128)*255
    if side=='LEFT':mask[:,:axis_x]=0
    elif side=='RIGHT':mask[:,axis_x:]=0
    else:raise ValueError('Unknown measured side')
    corners=cv2.goodFeaturesToTrack(gray,300,.01,7,mask=mask)
    if corners is None:raise ValueError('No actual native ink corners')
    matches=[]
    for point in corners[:,0]:
        x,y=np.rint(point).astype(int);radius,search=10,12
        if min(x,y)<radius+search or x+radius+search>=gray.shape[1] or y+radius+search>=gray.shape[0]:continue
        patch=gray[y-radius:y+radius+1,x-radius:x+radius+1]
        region=condition[y-radius-search:y+radius+search+1,x-radius-search:x+radius+search+1]
        if patch.std()<5:continue
        scores=cv2.matchTemplate(region,patch,cv2.TM_CCOEFF_NORMED)
        _,score,_,loc=cv2.minMaxLoc(scores)
        if score<.8:continue
        px,py=loc;other=scores.copy();other[max(0,py-3):py+4,max(0,px-3):px+4]=-1
        margin=float(score-other.max())
        if margin<.02 or np.hypot(px-search,py-search)>7:continue
        matches.append({'native':[int(x),int(y)],'condition':[int(x-search+px),int(y-search+py)],
                        'correlation':float(score),'peak_margin':margin})
    if len(matches)<5:raise ValueError('Too few distinct measured native arm features: '+side)
    source=np.asarray([r['native'] for r in matches],float);target=np.asarray([r['condition'] for r in matches],float)
    cv2.setRNGSeed(42)
    _,inliers=cv2.estimateAffinePartial2D(source,target,method=cv2.RANSAC,ransacReprojThreshold=2.5,maxIters=2000,confidence=.995)
    if inliers is None:raise ValueError('No consistent native arm correspondence')
    ids=np.flatnonzero(inliers[:,0]);source=source[ids];target=target[ids]
    if len(ids)<5:raise ValueError('Too few geometrically consistent native arm features')
    distances=np.linalg.norm(source[:,None,:]-source[None,:,:],axis=2)
    first,second=np.unravel_index(np.argmax(distances),distances.shape)
    edge=source[second]-source[first]
    area=abs((source[:,0]-source[first,0])*edge[1]-(source[:,1]-source[first,1])*edge[0])
    third=int(np.argmax(area))
    if area[third]<50:raise ValueError('Native ink features are nearly collinear')
    fit=[int(first),int(second),third]
    remaining=[i for i in range(len(source)) if i not in fit]
    check=max(remaining,key=lambda i:min(distances[i,j] for j in fit))
    rows=[];rhs=[]
    for i in fit:
        x,y=source[i];rows.extend([[x,-y,1,0],[y,x,0,1]]);rhs.extend(target[i])
    a,b,tx,ty=np.linalg.lstsq(rows,rhs,rcond=None)[0]
    transform=np.asarray([[a,b],[-b,a],[tx,ty]])
    errors=np.linalg.norm(np.c_[source,np.ones(len(source))]@transform-target,axis=1)
    if errors[check]>3 or max(errors[fit])>3:raise ValueError('Independent native arm feature failed')
    selected=[dict(matches[int(ids[i])],role='fit_anchor' if i in fit else 'independent_check',
                   residual_px=float(errors[i]),description='Actual ink/contour corner; not a guessed anatomical joint or bounding rectangle corner') for i in fit+[check]]
    return {'source':str(arm_path),'source_sha256':sha(arm_path),'condition':str(condition_path),
            'condition_sha256':sha(condition_path),'side':side,'axis_x':int(axis_x),'landmarks':selected,
            'distinct_matches':len(matches),'consistent_matches':len(ids),'independent_residual_px':float(errors[check]),
            'measured_source_to_condition_similarity':transform.tolist(),
            'method':'Shi-Tomasi native ink corners, normalized local patch correlation, uniqueness margin, RANSAC, three fit features plus independent fourth check',
            'used_for_binding_registration':False,'used_to_warp_pixels':False,
            'purpose':'Same-pose provenance/correspondence check; current garment landmarks register the shared body frame.'}
