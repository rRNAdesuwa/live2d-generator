"""Register same-frame paired parts, measured cloth folds and native head repairs."""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from frozen_docs import verify_frozen_docs
from prepare_front_rig_parts import front, registered_raw
from prepare_single_front_native import measured_pair_axis
from psd_workflow import ROOT, read, sha, under, write


def seam_from_alpha(alpha, band, center):
    """Follow a bounded registration seam between two parts which meet at a few pixels."""
    lo, hi = band
    if not 0 < lo <= center <= hi < alpha.shape[1] or hi-lo>100:
        raise ValueError('Invalid measured seam bounds')
    xs = np.arange(lo,hi+1)
    cost = alpha[:,lo:hi+1].astype(float)/255*8 + .012*np.abs(xs-center)
    previous = cost[0].copy()
    trace = np.zeros(cost.shape, np.int8)
    for y in range(1,len(cost)):
        steps=np.stack([np.r_[np.inf,previous[:-1]]+.15,previous,np.r_[previous[1:],np.inf]+.15])
        direction=np.argmin(steps,axis=0)
        previous=cost[y]+np.min(steps,axis=0)
        trace[y]=direction-1
    endpoint=int(np.argmin(previous))
    result=np.zeros(len(cost),dtype=np.int32)
    for y in range(len(cost)-1,-1,-1):
        result[y]=xs[endpoint]
        endpoint+=int(trace[y,endpoint])
    return result


def run(spec_path):
    cfg=read(spec_path)
    project,job,split,receipt=front(cfg['project'])
    if not spec_path.resolve().is_relative_to(project/'processed/config'):
        raise ValueError('Project-owned derivation specification required')
    if cfg['frozen_snapshot']!=verify_frozen_docs() or cfg['split_receipt_sha256']!=sha(receipt):
        raise ValueError('Parent split or requirements changed')
    raw=registered_raw(split,receipt,job)
    out=under(split/cfg['destination'],split)
    registry=out/'derivatives.json'
    if registry.exists():
        current=read(registry)
        if current['spec_sha256']!=sha(spec_path) or any(sha(split/r['source'])!=r['sha256'] for r in current['outputs']):
            raise ValueError('Past derivative differs')
        print(registry)
        return
    out.mkdir(parents=True,exist_ok=False)
    outputs=[]
    def record(path,parent,kind,**extra):
        row={'source':path.relative_to(split).as_posix(),'source_kind':kind,'sha256':sha(path),
             'parent_source':parent.relative_to(split).as_posix(),'parent_sha256':sha(parent),**extra}
        outputs.append(row)
        return row
    refinements={}
    for repair in cfg.get('head_refinements',[]):
        receipt_path=under(split/repair['receipt'],split/'head_refine')
        meta=read(receipt_path)
        if sha(receipt_path)!=repair['sha256'] or meta['status']!='completed' or meta['parent_split_receipt_sha256']!=sha(receipt) or meta['input_sha256']!=read(receipt)['input_sha256']:
            raise ValueError('Different native head refinement')
        group=next(g for g in meta['groups'] if g['group']==1)
        for tag in repair['select_tags']:
            part=next(r for r in group['parts'] if r['tag']==tag)
            native=under(part['native_path'],receipt_path.parent)
            image=under(part['normalized_path'],receipt_path.parent)
            if sha(native)!=part['native_sha256'] or sha(image)!=part['normalized_sha256']:
                raise ValueError('Refined native pixels changed')
            refinements[tag]=record(image,native,'seethrough_head_refinement',native_receipt=str(receipt_path),
                                    native_receipt_sha256=sha(receipt_path),registration=group['group_to_body'])
    for selection in cfg['partitions']:
        tag=selection['tag']
        if selection.get('refined'):
            parent=split/refinements[tag]['source']
        else:
            if tag+'.png' not in raw:
                raise ValueError('Unregistered raw part '+tag)
            parent=split/'qwen'/(tag+'.png')
        img=np.asarray(Image.open(parent).convert('RGBA'))
        alpha=img[:,:,3]
        height,width=alpha.shape
        if selection.get('source_sha256')!=sha(parent):
            raise ValueError('Coordinates or landmarks apply to a different parent')
        method=selection['method']
        meta={'method':method,'reason':selection['reason']}
        admitted=np.ones((height,width),dtype=bool)
        if method=='paired_native_regions':
            if 'seam_band' in selection:
                seam=seam_from_alpha(alpha,selection['seam_band'],selection['center'])
                samples=alpha[np.arange(height),seam]
                meta.update(band=selection['seam_band'],max_seam_alpha=int(samples.max()),rows_alpha_over_128=int(np.count_nonzero(samples>128)))
                if np.count_nonzero(samples>128)>selection.get('allowed_contact_rows',0):
                    raise ValueError('Apparent seam cuts a larger opaque area than the inspected contact')
            else:
                info=measured_pair_axis(alpha)
                seam=np.full(height,info['axis_x_native'])
                meta['native_alpha_gap']=info
            mask=np.arange(width)[None,:] < seam[:,None]
        elif method=='measured_fold':
            samples=selection['edge_xy']
            x,y=np.asarray(samples,dtype=float).T
            if np.any(np.diff(x)<=0) or np.any(x<0) or np.any(x>=width) or np.any(y<0) or np.any(y>=height):
                raise ValueError('Fold registration must be an ordered trace in native coordinates')
            depth=under(split/selection['depth'],split)
            if sha(depth)!=selection['depth_sha256']:
                raise ValueError('Depth reference changed')
            edge=np.interp(np.arange(width),x,y)
            radius=selection.get('depth_snap_px',0)
            if radius:
                if not 1<=radius<=6:
                    raise ValueError('Depth adjustment must stay near the measured fold')
                depths=np.asarray(Image.open(depth).convert('L'),dtype=float)
                columns=np.arange(width)
                offsets=np.arange(-radius,radius+1)[:,None]
                candidates=np.clip(np.rint(edge).astype(int)[None,:]+offsets,2,height-3)
                valid=(alpha[candidates-2,columns]>=32)&(alpha[candidates+2,columns]>=32)
                strength=np.where(valid,depths[candidates+2,columns]-depths[candidates-2,columns],0)
                best=np.argmax(strength-.65*np.abs(offsets),axis=0)
                edge=np.where(strength[best,columns]>=4,candidates[best,columns],edge)
                meta['snap_to_positive_native_depth_step_px']=radius
            mask=np.arange(height)[:,None] < edge[None,:]
            meta.update(edge_xy=samples,depth=str(depth),depth_sha256=sha(depth))
        elif method=='localized_depth_component':
            from scipy.ndimage import label
            depth_receipt=under(split/selection['depth_receipt'],split/'collar_refine')
            depth_meta=read(depth_receipt)
            depth_path=under(depth_meta['depth'],depth_receipt.parent)
            if (sha(depth_receipt)!=selection['depth_receipt_sha256'] or depth_meta['status']!='completed'
                    or depth_meta['parent_split_receipt_sha256']!=sha(receipt)
                    or depth_meta['conditioning'][tag+'.png']['source_sha256']!=sha(parent)
                    or sha(depth_path)!=depth_meta['depth_sha256']):
                raise ValueError('Localized native depth source changed')
            x0,y0,x1,y1=depth_meta['roi_xyxy']
            local=np.asarray(Image.open(depth_path).convert('L').resize((x1-x0,y1-y0),Image.Resampling.BOX))
            depth_field=np.zeros(alpha.shape,dtype=np.uint8)
            depth_field[y0:y1,x0:x1]=local
            a,b,c,d=selection['collar_roi']
            if not (x0<=a<c<=x1 and y0<=b<d<=y1):
                raise ValueError('Collar region falls outside registered depth')
            support=np.zeros(alpha.shape,dtype=bool)
            support[b:d,a:c]=(depth_field[b:d,a:c]>=selection['min_rear_depth'])&(alpha[b:d,a:c]>=selection['min_alpha'])
            regions,_=label(support,np.ones((3,3),np.uint8))
            x,y=selection['interior_xy']
            if regions[y,x]==0:
                raise ValueError('The chosen interior point is off the rear collar')
            mask=regions==regions[y,x]
            meta.update(depth=str(depth_path),depth_sha256=sha(depth_path),depth_receipt=str(depth_receipt),
                        depth_receipt_sha256=sha(depth_receipt),native_depth_body_transform=depth_meta['roi_xyxy'],
                        collar_roi=selection['collar_roi'],interior_xy=[x,y],min_rear_depth=selection['min_rear_depth'],
                        min_alpha=selection['min_alpha'],rear_pixels=int(mask.sum()))
        elif method=='native_depth_planes':
            from scipy.ndimage import label
            depth_receipt=under(split/selection['depth_receipt'],split/'head_refine')
            depth_meta=read(depth_receipt)
            depth_path=under(depth_meta['depth'],depth_receipt.parent)
            if (depth_meta['status']!='completed' or sha(depth_receipt)!=selection['depth_receipt_sha256']
                    or depth_meta['files'][tag]['sha256']!=sha(parent) or depth_meta['depth_sha256']!=sha(depth_path)):
                raise ValueError('Registered native part depth changed')
            depths=np.asarray(Image.open(depth_path).convert('L'))
            inside=(depths<=selection['maximum_depth'])&(alpha>=selection['alpha_support'])
            components,_=label(inside,np.ones((3,3),np.uint8))
            x,y=selection['interior_xy']
            component=components[y,x]
            if not component:
                raise ValueError('The measured interior point lies outside the part')
            admitted=components==component
            mask=depths<=selection['near_depth']
            matte=out/(selection['names'][0]+'_admitted_region.png')
            Image.fromarray((admitted*255).astype(np.uint8)).save(matte)
            meta.update(depth=str(depth_path),depth_sha256=sha(depth_path),depth_receipt=str(depth_receipt),
                        depth_receipt_sha256=sha(depth_receipt),maximum_depth=selection['maximum_depth'],
                        near_depth=selection['near_depth'],alpha_support=selection['alpha_support'],interior_xy=selection['interior_xy'],
                        admitted_mask=matte.relative_to(split).as_posix(),admitted_mask_sha256=sha(matte))
        elif method=='bounded_native_components':
            from scipy.ndimage import label
            labels,count=label(alpha>=selection['alpha_support'],structure=np.ones((3,3),int))
            selected=[]
            for x,y in selection['component_points']:
                ident=labels[y,x]
                if not ident:
                    raise ValueError('Component landmark outside selected native material')
                selected.append(int(ident))
            mask=np.isin(labels,selected)
            from scipy.ndimage import binary_dilation
            mask=binary_dilation(mask,iterations=2)
            meta.update(component_points=selection['component_points'],components=selected)
        else:
            raise ValueError('Unsupported native structural partition')
        proof=out/(selection['names'][0]+'_mask.png')
        Image.fromarray(np.where(mask,255,0).astype(np.uint8)).save(proof)
        for name,keep in zip(selection['names'],(mask,~mask)):
            keep=keep&admitted
            child=np.zeros_like(img)
            child[keep]=img[keep]
            if not np.any(child[:,:,3]>=15):
                raise ValueError('Empty selected child '+name)
            path=out/(name+'.png')
            Image.fromarray(child).save(path)
            record(path,parent,'same_frame_exact_partition',partition=meta,mask=proof.relative_to(split).as_posix(),
                   mask_sha256=sha(proof),pixels_from_parent=True)
    write(registry,{'schema':'front-rig-native-derivatives/1','frozen_snapshot':verify_frozen_docs(),
                    'spec_sha256':sha(spec_path),'split_receipt_sha256':sha(receipt),'outputs':outputs})
    print(registry)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    run(parser.parse_args().spec.resolve())

