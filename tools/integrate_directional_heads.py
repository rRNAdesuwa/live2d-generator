"""Integrate actual repaired head parts with retained same-view body sources.

No image generation here. The native LR function groups connected generated
parts. Its otherwise-unused depth field is an explicit zero-valued carrier, not
claimed to be measured depth. All visible RGBA must equal the generated parent.
"""
from pathlib import Path
import argparse,hashlib,json,os,sys
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(materials,heads,out,face_refinement=None):
    os.environ.update(CUDA_VISIBLE_DEVICES='-1',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    sys.path[:0]=[str(ROOT/'vendor/see-through/common'),str(ROOT/'vendor/see-through'),str(ROOT/'.local/psdkit')]
    import numpy as np
    from PIL import Image
    from utils.inference_utils import part_lr_split
    from psd_builder import build_psd
    m=read(materials);rec=read(heads/'execution-receipt.json')
    assert rec['status']=='all_nine_head_groups_generated_or_inherited_need_layer_integration'
    assert sha(ROOT/'FROZEN_TECH_PATH.md')==read(ROOT/'FROZEN_TECH_PATH.lock.json')['sha256']==rec['frozen_sha256']
    assert {r['id'] for r in rec['poses']}=={r['id'] for r in m['poses']}
    removed=[];kept=[]
    bases={'face','headwear','nose','eyewear','iris','eye_white','lash','brow','ear','ear_accessory'}
    for row in m['layers']:
        base=row['slot'].removesuffix('_L').removesuffix('_R')
        (removed if base in bases else kept).append(row)
    m['layers']=kept;out.mkdir(parents=True,exist_ok=False)
    orders={'headwear':440,'face':300,'nose':340,'eyewear':480,'iris':380,'eye_white':360,'lash':400,'brow':420,'ear':250,'ear_accessory':435}
    single={'headwear':'headwear','face':'face','nose':'nose','eyewear':'eyewear'}
    paired={'irides':'iris','eyewhite':'eye_white','eyelash':'lash','eyebrow':'brow','ears':'ear','earwear':'ear_accessory'}
    old_by_key={(r['pose'],r['slot']):r for r in removed};newrows=[]
    refinement=read(face_refinement) if face_refinement else None
    if refinement:
        assert refinement['status']=='admitted_for_face_background_only_not_user_art_acceptance'
        assert sha(refinement['output'])==refinement['output_sha256']
    for pose in rec['poses']:
        parentpose=next(p for p in m['poses'] if p['id']==pose['id']);assert parentpose['qwen_sha256']==pose['input_sha256']
        folder=out/pose['id'];folder.mkdir();sourceparts={r['tag']:r for r in pose['parts']}
        for tag,slot in {**single,**paired}.items():
            pr=sourceparts[tag];p=Path(pr['path']);assert sha(p)==pr['sha256']
            parent_raw=p
            if tag=='face' and refinement and refinement['pose']==pose['id']:
                assert refinement['parent_face_sha256']==sha(p) and refinement['generated_mask_source_sha256']==sourceparts['mouth']['sha256']
                p=Path(refinement['output'])
            arr=np.asarray(Image.open(p).convert('RGBA'));assert arr.shape==(1280,1280,4)
            if tag=='eyewear' and arr[:,:,3].max()<=15:continue
            if not arr[:,:,3].any():continue
            if tag in paired:
                children=part_lr_split(tag,{'img':arr.copy(),'mask':arr[:,:,3]>15,'xyxy':[0,0,1280,1280],'depth':np.zeros((1280,1280),np.float32)})
            else:children={tag:{'img':arr,'xyxy':[0,0,1280,1280]}}
            for key,value in children.items():
                suffix='_R' if key.endswith('-r') else ('_L' if key.endswith('-l') else '')
                name=slot+suffix;x,y,x1,y1=map(int,value['xyxy']);child=value['img'];nz=child[:,:,3]>0
                assert np.array_equal(child[nz],arr[y:y1,x:x1][nz])
                full=Image.new('RGBA',(1280,1280));full.paste(Image.fromarray(child),(x,y));path=folder/(name+'.png');full.save(path)
                row={'pose':pose['id'],'slot':name,'artmesh_id':'V_'+pose['id']+'_'+name,
                    'source':str(path) if tag in paired else str(p),'source_sha256':sha(path) if tag in paired else sha(p),'raw_parent':str(parent_raw),'raw_parent_sha256':sha(parent_raw),
                    'operation':'Native head V3 with expanded crop; native LR visible RGBA exact subset' if tag in paired else 'Native head V3 with expanded crop; identity placement',
                    'position':[x,y],'image':str(path),'image_sha256':sha(path),'draw_order':orders[slot],
                    'parameters':{'ParamAngleX':pose['yaw'],'ParamAngleY':pose['pitch']},
                    'head_generation_receipt':str(heads/pose['id']/'head-generation.json'),
                    'head_generation_receipt_sha256':sha(heads/pose['id']/'head-generation.json'),
                    'input_qwen_sha256':pose['input_sha256'],'head_source_commit':rec['source_commit']}
                if tag=='face' and refinement and refinement['pose']==pose['id']:
                    row.update(operation='Native SeeThrough head generation plus same-pose generated-feature-mask neural skin completion',face_refinement_receipt=str(face_refinement),face_refinement_receipt_sha256=sha(face_refinement))
                newrows.append(row)
    m['layers']+=newrows;m['source_branches']=len(m['layers']);m['repaired_head_integration']={'execution_receipt':str(heads/'execution-receipt.json'),'sha256':sha(heads/'execution-receipt.json'),'new_head_branches':len(newrows),'replaced_old_head_branches':len(removed),'raw_mouth_imported':False,'LR_depth_carrier':'zeros, not measured depth; native split depends on connected alpha components'}
    psd=out/'nine_views_repaired_heads_skirt.psd'
    build_psd(canvas_size=(1280,1280),layers=[{'name':r['artmesh_id'],'image':Image.open(r['image']).convert('RGBA')} for r in sorted(m['layers'],key=lambda r:(r['draw_order'],r['artmesh_id']))],out_path=str(psd),crop_to_content=False)
    m.update(psd=str(psd),psd_sha256=sha(psd));(out/'materials.json').write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({'materials':str(out/'materials.json'),'branches':len(m['layers']),'Qwen_calls':0}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--materials',required=True,type=Path);p.add_argument('--heads',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--face-refinement',type=Path);a=p.parse_args();main(a.materials.resolve(),a.heads.resolve(),a.output.resolve(),a.face_refinement.resolve() if a.face_refinement else None)
