"""Preserve the actual neck candidate comparison and same-pose coordinate proof."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image,ImageDraw
import imageio.v2 as imageio
from cubism_doc_api import ModelDocument
from package_head_motion_evidence import neutral

ROOT=Path(__file__).resolve().parents[1]
RIG=ROOT/'workspace/single_front_native_20261113/rigging'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,j):p.write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pts(d,f):return np.fromstring(d.field(f,'positions').text,sep=' ').reshape(-1,2)

def main():
    out=RIG/'native_integrated_controls_v18';b=read(out/'binding.json');d=ModelDocument(b['model'])
    old=ModelDocument(RIG/'native_integrated_controls_v17/Integrated_HeadBody_17.cmo3')
    changed=[];checked=0
    for s in old.sources:
        ident=old.source_id(s)
        if ident=='NativeHeadXY':continue
        after=d.source(ident);before_forms=old.forms(s);after_forms=d.forms(after);checked+=1
        if [p for p,f in before_forms]!=[p for p,f in after_forms]:changed.append([ident,'keys']);continue
        for (p,f),(q,g) in zip(before_forms,after_forms):
            if old.field(f,'positions') is not None:
                if not np.allclose(pts(old,f),pts(d,g),rtol=0,atol=2e-6,equal_nan=True):changed.append([ident,'positions'])
            elif f.attrib!=g.attrib:changed.append([ident,'attributes'])
        def parent(doc,node):
            p=doc.resolve(doc.named(node,'targetDeformerGuid','CDeformerGuid'));return p.get('uuid') if p is not None else None
        if parent(old,s)!=parent(d,after):changed.append([ident,'parent'])
    paths=[RIG/'native_neck_depth_v15/body_relative/joint_audit',out/'joint_audit'];runs=[read(p/'runtime_result.json') for p in paths]
    if runs[1]['model_sha256']!=sha(b['model']):raise ValueError('Stale capture')
    body_delta=0.;rows=[]
    for prior,current in zip(runs[0]['geometry'],runs[1]['geometry']):
        if prior['values']!=current['values'] or prior['kind']!=current['kind']:raise ValueError('Different states')
        for mid in ['Native_neck','Native_topwear','Native_footwear_LEFT','Native_footwear_RIGHT']:
            body_delta=max(body_delta,float(abs(np.array(prior['meshes'][mid])-current['meshes'][mid]).max()*1280))
        delta=np.concatenate([(np.array(current['meshes'][mid]).reshape(-1,2)-np.array(prior['meshes'][mid]).reshape(-1,2))*[1280,-1280] for mid in ['Native_face','Native_hair_front','Native_hair_back']])
        rows.append({'state':current['name'],'values':current['values'],'head_hair_translation_px':delta.mean(0).tolist(),'translation_spread_px':np.ptp(delta,axis=0).tolist()})
    textures=[]
    for p in (out/'sdk').rglob('*.png'):
        same=RIG/'native_integrated_controls_v17/sdk'/p.relative_to(out/'sdk')
        # Atlas folder names include model names; match atlas page suffix instead.
        if not same.exists():
            same=next((RIG/'native_integrated_controls_v17/sdk').rglob(p.name))
        textures.append({'file':str(p),'sha256':sha(p),'same_as_v17':sha(p)==sha(same)})
    save(out/'coordinate_verification.json',{'model_sha256':b['model_sha256'],'unaffected_sources_checked':checked,'unexpected_changes':changed,
         'neck_body_feet_same_pose_delta_px':body_delta,'head_hair_translation_spread_max_px':max(max(r['translation_spread_px']) for r in rows),
         'states':104,'nonfinite':runs[1]['nonfinite'],'flipped_triangles':runs[1]['flipped_triangles'],'head_hair':rows,'native_atlas':textures,
         'control_verification_inherited_from_v17':'Local control keys, hierarchy and textures unchanged; only whole-head neck-exposure translation changed. Do not claim a fresh 399-state control run.',
         'user_acceptance':False})
    coordinates={}
    for ident in ['Native_neck','Warp5','Rotation2','NativeHeadXY']:
        s=d.source(ident);coordinates[ident]=[]
        for params,f in d.forms(s):
            coordinates[ident].append({'parameters':params,'positions':pts(d,f).tolist()} if d.field(f,'positions') is not None else {'parameters':params,'values':dict(f.attrib)})
    save(out/'skeletal_coordinates.json',{'model_sha256':b['model_sha256'],'space':'Actual CMO3 source parent-local; Rotation2 pivot in shared neck/body parent. World transforms and corrections in binding.json.',
         'projected_joint_canvas':b['joint_canvas'],'anatomical_occiput_measured':False,'deformers':coordinates})
    evidence=out/'evidence';evidence.mkdir(exist_ok=False);images=[];identity=[]
    # Neutral labels and alternating order avoid implying that the newest wins.
    comparisons=[(22,[1,0]),(27,[0,1]),(42,[1,0]),(43,[0,1])]
    sheet=Image.new('RGB',(800,4*420),(218,221,229));draw=ImageDraw.Draw(sheet)
    for row,(idx,order) in enumerate(comparisons):
        for col,candidate in enumerate(order):
            label=f'P{row+1}'+chr(65+col);pic=neutral(paths[candidate]/f'neck_{idx:03d}.png');dest=evidence/(label+'.png');pic.save(dest)
            images.append({'label':label,'path':str(dest),'sha256':sha(dest)});identity.append({'label':label,'version':15 if candidate==0 else 18,'source':str(paths[candidate]/f'neck_{idx:03d}.png'),'values':runs[candidate]['geometry'][idx]['values']})
            sheet.paste(pic.resize((400,400),Image.Resampling.LANCZOS),(col*400,row*420));draw.text((col*400+8,row*420+403),label,fill=(20,20,30))
    sheet.save(evidence/'neck_comparison.png')
    seq=Image.new('RGB',(4*512,2*536),(218,221,229));sd=ImageDraw.Draw(seq)
    for k,idx in enumerate([44,51,59,66,74,81,89,96]):
        r,c=divmod(k,4);seq.paste(neutral(paths[1]/f'neck_{idx:03d}.png').resize((512,512),Image.Resampling.LANCZOS),(c*512,r*536));sd.text((c*512+8,r*536+514),f'T{k}',fill=(20,20,30))
    seq.save(evidence/'sequence.png');images.append({'label':'T0 to T7 chronological samples','path':str(evidence/'sequence.png'),'sha256':sha(evidence/'sequence.png')})
    for suffix,name in [('', 'neck_motion'),('_full','whole_body_motion')]:
        with imageio.get_writer(evidence/(name+'.mp4'),fps=15,codec='libx264',quality=9,macro_block_size=16) as writer:
            for idx in range(44,104):writer.append_data(np.asarray(neutral(paths[1]/f'neck_{idx:03d}{suffix}.png')))
    save(evidence/'identity.json',identity)
    save(evidence/'review_spec.json',{'model':'deepseek-flash','effort':'high','max_tokens':18000,'images':images,
         'prompt':'请仅依据所附实际渲染比较头颈连接。P1至P4各有A/B两张同姿势候选，顺序打乱；P3/P4临时隐藏头发只是观察颈部轮廓，不作为缺头发的质量问题。分别判断可见颈段过长/压短、头在下颌后侧接入还是像直接插在下巴、倾斜扭曲、脱开/尖角/领口穿帮，选更自然者或same/uncertain，并给具体依据。T0到T7是其中一版连续运动的按序采样，检查前后不一致和新增双轮廓/模糊；这些是采样图不是视频，不能假称已看全部运动。不要把遮盖连通或网格有效当解剖正确，真正隐藏枕骨无法辨明时明确unknown。输出JSON：pairs:[{pose,preferred,reason,defects,confidence}],sequence:{observations,defects,confidence},anatomical_pivot_confirmed,remaining_concerns。'})
    print(json.dumps({'images':len(images),'unaffected_sources':checked,'unexpected_changes':changed,'body_delta_px':body_delta,'head_hair_spread_px':max(max(r['translation_spread_px']) for r in rows),'atlas_unchanged':all(t['same_as_v17'] for t in textures)},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
