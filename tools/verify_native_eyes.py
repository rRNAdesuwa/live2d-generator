"""Preserve measured geometry and package actual eye captures for double review."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from PIL import Image,ImageDraw
import imageio.v2 as imageio
from cubism_doc_api import ModelDocument
from package_head_motion_evidence import neutral

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def pts(d,f):return np.fromstring(d.field(f,'positions').text,sep=' ').reshape(-1,2)

def main(folder):
    data=json.loads((folder/'eye_audit/runtime_result.json').read_text());binding=json.loads((folder/'binding.json').read_text())
    if data['model_sha256']!=sha(binding['model']):raise ValueError('Capture model mismatch')
    before=ModelDocument(binding['source']);after=ModelDocument(binding['model'])
    changed={'Native_lash_LEFT','Native_lash_RIGHT','Native_eye_white_LEFT','Native_eye_white_RIGHT','Native_iris_LEFT','Native_iris_RIGHT','Warp9','Warp10'}
    differences=[];checked=0
    for s in before.sources:
        ident=before.source_id(s)
        if ident in changed:continue
        new=after.source(ident);bf=before.forms(s);af=after.forms(new);checked+=1
        if len(bf)!=len(af) or [p for p,f in bf]!=[p for p,f in af]:differences.append({'id':ident,'reason':'key structure'});continue
        for (bp,b),(ap,a) in zip(bf,af):
            if before.field(b,'positions') is not None:
                if not np.allclose(pts(before,b),pts(after,a),rtol=0,atol=2e-6,equal_nan=True):differences.append({'id':ident,'reason':'local positions'});break
            else:
                for key in ['angle','originX','originY','scale','isReflectX','isReflectY']:
                    if b.get(key)!=a.get(key):differences.append({'id':ident,'reason':key})
        old_node=before.resolve(before.named(s,'targetDeformerGuid','CDeformerGuid'));new_node=after.resolve(after.named(new,'targetDeformerGuid','CDeformerGuid'))
        old_parent=old_node.get('uuid') if old_node is not None else None;new_parent=new_node.get('uuid') if new_node is not None else None
        if old_parent!=new_parent:differences.append({'id':ident,'reason':'parent'})
    old_data=json.loads((folder.parent/'native_breath_cloth_v9/joint_audit_v2/runtime_result.json').read_text())
    preservation=[]
    for state in data['geometry']:
        if state['kind']!='preservation':continue
        old=next(s for s in old_data['geometry'] if s['kind']=='neutral_preservation' and s['x']==state['x'] and s['y']==state['y'])
        deltas={id:float(np.max(abs(np.array(v)-old['meshes'][id]))*1280) for id,v in state['meshes'].items() if id in old['meshes']}
        preservation.append({'name':state['name'],'x':state['x'],'y':state['y'],'max_delta_canvas_px':max(deltas.values()),'by_mesh':deltas})
    opened=next(s for s in data['geometry'] if s['kind']=='blink_symmetric' and s['values']['ParamEyeLOpen']==1)
    closed=[];iris_delta=0.;other_eye_delta=0.
    for state in data['geometry']:
        for side,short in [('LEFT','L'),('RIGHT','R')]:
            if state['values'].get('ParamEye'+short+'Open',1)==0:
                closed.append({'frame':state['name'],'side':side,'iris_opacity':state['opacities']['Native_iris_'+side],'white_opacity':state['opacities']['Native_eye_white_'+side]})
            if state['kind']=='blink_symmetric':iris_delta=max(iris_delta,float(np.max(abs(np.array(state['meshes']['Native_iris_'+side])-opened['meshes']['Native_iris_'+side]))*1280))
        if state['kind']=='wink':
            other='RIGHT' if 'ParamEyeLOpen' in state['values'] else 'LEFT'
            for kind in ['lash','eye_white','iris']:
                id='Native_'+kind+'_'+other;other_eye_delta=max(other_eye_delta,float(np.max(abs(np.array(state['meshes'][id])-opened['meshes'][id]))*1280))
    clipping=[]
    for side in ['LEFT','RIGHT']:
        s=after.source('Native_iris_'+side);owner=next(s.iter('ACDrawableSource'));m=after.field(owner,'clipGuidList');ids=[after.resolve(g).get('uuid') for g in m]
        clipping.append({'side':side,'mask_is_corresponding_white':ids==[after.source_guid(after.source('Native_eye_white_'+side)).get('uuid')]})
    result={'schema':'native-eye-control-verification/1','model_sha256':data['model_sha256'],'states':data['states'],'nonfinite':data['nonfinite'],'flipped_triangles':data['flipped_triangles'],'unaffected_sources_checked':checked,'unexpected_local_or_parent_changes':differences,'head_body_preservation':preservation,'max_default_head_body_delta_canvas_px':max(s['max_delta_canvas_px'] for s in preservation),'iris_geometry_delta_during_blink_canvas_px':iris_delta,'other_eye_delta_during_wink_canvas_px':other_eye_delta,'closed_eye_tests':closed,'all_closed_white_and_iris_opacities_zero':all(s['iris_opacity']==s['white_opacity']==0 for s in closed),'clipping':clipping,'automatic_blink_min':min(s['left'] for s in data['automatic_blink_values']),'automatic_blink_max':max(s['left'] for s in data['automatic_blink_values']),'user_acceptance':False,'visual_acceptance':False}
    save(folder/'eye_control_verification.json',result)
    out=folder/'evidence';out.mkdir(exist_ok=False)
    selected=[('A','eye_009'),('B','eye_012'),('C','eye_017'),('D','eye_019'),('E','eye_021'),('F','eye_030'),('G','eye_049'),('H','eye_050')]
    sheet=Image.new('RGB',(4*384,2*408),(218,221,229));draw=ImageDraw.Draw(sheet);images=[]
    for i,(label,name) in enumerate(selected):
        path=folder/'eye_audit'/(name+'_eyes.png');pic=neutral(path);dest=out/('review_'+label+'.png');pic.save(dest)
        row,col=divmod(i,4);sheet.paste(pic.resize((384,384),Image.Resampling.LANCZOS),(col*384,row*408));draw.text((col*384+8,row*408+386),label,fill=(20,20,30));images.append({'label':label,'path':str(dest),'sha256':sha(dest)})
    sheet.save(out/'eye_states.png')
    for view in ['eyes','head']:
        frames=[folder/'eye_audit'/('eye_motion_'+str(i).zfill(3)+'_'+view+'.png') for i in range(60)]
        with imageio.get_writer(out/('blink_'+view+'.mp4'),fps=30,codec='libx264',quality=9,macro_block_size=16) as writer:
            for path in frames:writer.append_data(np.asarray(neutral(path)))
        gif=[neutral(p).resize((512,512),Image.Resampling.LANCZOS) for p in frames[::2]]
        gif[0].save(out/('blink_'+view+'.gif'),save_all=True,append_images=gif[1:],duration=67,loop=0,optimize=False)
    spec={'model':'deepseek-flash','effort':'high','max_tokens':16000,'images':images,'prompt':'请独立审核这些实际Cubism渲染的眼睛状态，仅根据图片像素，不根据标签推断预期或通过。逐图判断：左右眼实际开合状态；闭眼处是否残留虹膜、眼白或重影；眼睑/睫毛曲线有无尖角、折线、破裂、双重描边或不自然厚度；半闭眼是否像上眼睑遮挡虹膜；转头后的眼形是否错位。区分原素材的柔和画风和新增运动模糊。给出可定位的缺陷和不确定性，不以文件存在或参数已绑定作为成功，不替用户验收。输出JSON：per_image:[{label,left_eye,right_eye,visible_defects,uncertainty}],blink_shapes_usable,smile_shape_usable,required_corrections。'}
    save(out/'review_spec.json',spec);save(out/'receipt.json',{'model_sha256':data['model_sha256'],'frames':60,'fps':30,'source':'Actual Core frames; neutral background and presentation resizing only','files':{p.name:sha(p) for p in out.iterdir() if p.suffix in ['.png','.mp4','.gif']},'user_acceptance':False})
    print(json.dumps({k:v for k,v in result.items() if k not in ['head_body_preservation','closed_eye_tests']}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);a=p.parse_args();main(a.folder.resolve())
