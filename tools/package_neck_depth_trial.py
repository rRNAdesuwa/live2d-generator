"""Compare bounded depth candidates and preserve native coordinate evidence."""
from pathlib import Path
import argparse, hashlib, json, shutil
import numpy as np
from PIL import Image, ImageDraw
import imageio.v2 as imageio
from cubism_doc_api import ModelDocument
from package_head_motion_evidence import neutral

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def pts(d,f):return np.fromstring(d.field(f,'positions').text,sep=' ').reshape(-1,2)
def parents(d,s):
    n=d.resolve(d.named(s,'targetDeformerGuid','CDeformerGuid'));return n.get('uuid') if n is not None else None

def main(project):
    rig=project/'rigging';out=rig/'native_neck_depth_v15/body_relative/evidence';out.mkdir(exist_ok=False)
    folders=[rig/'native_eyes_v11',rig/'native_neck_depth_v15/body_relative',rig/'native_neck_depth_v16/body_relative']
    captures=[folders[0]/'neck_depth_baseline',folders[1]/'joint_audit',folders[2]/'joint_audit']
    base=ModelDocument(folders[0]/'Eyes_HeadBody_11.cmo3');runtime=[json.loads((p/'runtime_result.json').read_text()) for p in captures]
    for folder,data in zip(folders[1:],runtime[1:]):
        binding=json.loads((folder/'binding.json').read_text());d=ModelDocument(binding['model'])
        if data['model_sha256']!=sha(binding['model']):raise ValueError('Stale capture')
        unexpected=[];count=0
        for s in base.sources:
            ident=base.source_id(s)
            if ident in ['NativeHeadXY','Rotation2']:continue
            new=d.source(ident);fs=base.forms(s);gs=d.forms(new);count+=1
            if [p for p,f in fs]!=[p for p,f in gs]:unexpected.append([ident,'keys']);continue
            if parents(base,s)!=parents(d,new):unexpected.append([ident,'parent'])
            for (p,f),(q,g) in zip(fs,gs):
                if base.field(f,'positions') is not None:
                    if not np.allclose(pts(base,f),pts(d,g),rtol=0,atol=2e-6,equal_nan=True):unexpected.append([ident,'positions'])
                elif f.attrib!=g.attrib:unexpected.append([ident,'attributes'])
        unchanged_meshes=['Native_neck','Native_topwear','Native_footwear_LEFT','Native_footwear_RIGHT']
        unaffected=0.;default=0.;rows=[]
        for before,after in zip(runtime[0]['geometry'],data['geometry']):
            if before['values']!=after['values']:raise ValueError('State mismatch')
            for ident in unchanged_meshes:unaffected=max(unaffected,float(np.max(abs(np.array(before['meshes'][ident])-after['meshes'][ident]))*1280))
            if after['kind']=='xy_grid':
                deltas=np.concatenate([(np.array(after['meshes'][id]).reshape(-1,2)-np.array(before['meshes'][id]).reshape(-1,2))*[1280,-1280] for id in ['Native_face','Native_hair_front','Native_hair_back']])
                rows.append({'values':after['values'],'common_head_delta_canvas':deltas.mean(0).tolist(),'translation_spread_px':np.ptp(deltas,axis=0).tolist()})
                if all(v==0 for v in after['values'].values()):default=float(abs(deltas).max())
        report={'model_sha256':data['model_sha256'],'unaffected_sources_checked':count,'unexpected_local_changes':unexpected,
            'neck_body_feet_max_world_delta_from_baseline_px':unaffected,'neutral_head_max_world_delta_px':default,
            'states':data['states'],'nonfinite':data['nonfinite'],'flipped_triangles':data['flipped_triangles'],
            'head_hair_translation_by_state':rows,'user_acceptance':False,'anatomical_occiput_confirmed':False}
        save(folder/'coordinate_verification.json',report)
        # Preserve the previously implemented SDK blink registration and idle motion.
        old_sdk=folders[0]/'sdk';new_sdk=folder/'sdk'
        old_json=json.loads((old_sdk/'Eyes_HeadBody_11.model3.json').read_text());new_path=new_sdk/'HeadNeck_BodyRelative.model3.json';new_json=json.loads(new_path.read_text())
        new_json['Groups']=old_json['Groups'];new_json['FileReferences']['Motions']=old_json['FileReferences']['Motions']
        assets=[]
        for group in old_json['FileReferences']['Motions'].values():
            for entry in group:
                rel=Path(entry['File']);src=(old_sdk/rel).resolve();dst=(new_sdk/rel).resolve()
                if not src.is_relative_to(old_sdk.resolve()) or not dst.is_relative_to(new_sdk.resolve()):raise ValueError('Unexpected asset path')
                dst.parent.mkdir(parents=True,exist_ok=True)
                if dst.exists() and sha(dst)!=sha(src):raise ValueError('Do not overwrite motion')
                if not dst.exists():shutil.copyfile(src,dst)
                assets.append({'file':str(rel),'sha256':sha(dst)})
        save(new_path,new_json);save(folder/'sdk_auxiliary_receipt.json',{'source':str(old_sdk),'copied_unchanged':assets,'groups':new_json['Groups'],'model3_sha256':sha(new_path)})
    # Labels are shuffled within each pose for a blind comparison, with identity kept locally.
    selections=[(10,[1,0,2]),(14,[2,1,0]),(22,[0,2,1]),(27,[1,2,0])]
    images=[];truth=[];sheet=Image.new('RGB',(1152,4*408),(218,221,229));draw=ImageDraw.Draw(sheet)
    for row,(idx,order) in enumerate(selections):
        for col,candidate in enumerate(order):
            label=f'Pose {row+1} sample '+chr(65+col);pic=neutral(captures[candidate]/f'neck_{idx:03d}.png');dest=out/f'blind_{row}_{col}.png';pic.save(dest)
            images.append({'label':label,'path':str(dest),'sha256':sha(dest)});truth.append({'label':label,'candidate':[0,40,-40][candidate],'capture_index':idx,'path':str(captures[candidate]/f'neck_{idx:03d}.png')})
            sheet.paste(pic.resize((384,384),Image.Resampling.LANCZOS),(col*384,row*408));draw.text((col*384+7,row*408+388),label,fill=(20,20,30))
    sheet.save(out/'blind_comparison.png');save(out/'blind_identity.json',truth)
    spec={'model':'deepseek-flash','effort':'high','max_tokens':6500,'images':images,'prompt':'这里每组三张是同一控制姿势的不同绑定候选，标签已打乱。逐组三图只根据实际画面比较头颈连接：颈部是否斜扯或扭曲、是否在下颌后侧接入、是否像接在下巴尖、是否过长或过短、是否露出尖角空洞。每组选择最自然的A/B/C，或无法区分，并给可定位的画面依据和信心。不要猜哪个版本更新，不要认为连通就是自然，不要因所有图片同角色就当成一样。单帧不能确认连续运动或真正枕骨的三维位置，须明确未知。输出JSON含pose_comparisons:[{pose,best,reason,defects_by_sample,confidence}],remaining_problems,can_confirm_anatomical_occiput。'}
    save(out/'review_spec.json',spec)
    comparison=Image.new('RGB',(800,4*410),(218,221,229));draw=ImageDraw.Draw(comparison)
    for row,idx in enumerate([10,14,22,43]):
        for col,capture in enumerate(captures[:2]):
            pic=neutral(capture/f'neck_{idx:03d}.png');comparison.paste(pic.resize((400,400),Image.Resampling.LANCZOS),(col*400,row*410));draw.text((col*400+6,row*410+400),'Baseline' if col==0 else 'Neck-top pivot + depth 40',fill=(20,20,30))
    comparison.save(out/'baseline_vs_depth40.png')
    for candidate in [0,1]:
        name='baseline' if candidate==0 else 'depth40';frames=[captures[candidate]/f'neck_{i:03d}.png' for i in range(44,104)]
        with imageio.get_writer(out/f'{name}_motion.mp4',fps=15,codec='libx264',quality=9,macro_block_size=16) as writer:
            for p in frames:writer.append_data(np.asarray(neutral(p)))
    print(json.dumps({'evidence':str(out),'images_for_ds':len(images),'model_variants':2}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);a=p.parse_args();main(a.project.resolve())
