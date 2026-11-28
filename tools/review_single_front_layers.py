"""Review the selected fresh native layers by actual image bytes."""
from pathlib import Path
import argparse,json,hashlib
from PIL import Image
from deepseek_visual_review import call

def main(project):
    cfg=json.loads((project/'rigging/config/01_prepare_native_full.json').read_text(encoding='utf-8-sig'))
    out=project/'processed/selected_layers_review';out.mkdir(exist_ok=False);images=[]
    candidates=[{'slot':'native_depth_composite_reference','source':str(project/'raw/splited/base_open/a01/qwen/reconstruction.png')}]+cfg['layers']
    for i,item in enumerate(candidates):
        source=Path(item['source']);picture=Image.open(source).convert('RGBA');bg=Image.new('RGBA',picture.size,(218,221,229,255));bg.alpha_composite(picture)
        dest=out/(f'{i:02d}_'+item['slot']+'.png');bg.convert('RGB').save(dest)
        images.append({'label':item['slot']+'; original native group coordinates, transforms applied later in Cubism','path':str(dest),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()})
    prompt=('审核一张新正面全身图的SeeThrough原生拆层候选。首图是原生深度合成参考，后面是各独立图层（头部与全身有不同条件裁框，不能直接比较各图绝对位置；进入Cubism时采用已记录的相似变换）。'
       '检查每个图层是否属于标注的语义、是否有明显粘入别的部位、发根轮廓是否可能缺失、脸底是否残留独立五官、裙前后是否属于实际布料。'
       '不要凭灰色判断失败，也不要把被遮挡的合理补全当脏块。服装变化本身不是拒绝理由。raw标签wings实际画的是紫色尾巴，已根据画面归类tail；空件和整头中间图未入模型。'
       '只做可见问题记录和绑定实验建议，不要求新生成更多角度，不虚构已看动态。头发与脸的最终衔接需实际Cubism画面确认；不能从独立部件图自动宣布绑定通过。'
       '返回JSON：inspected_count；layers数组（每个候选slot，semantic_fit true/false/null，visible_defects，blocking_for_motion_test true/false/null）；'
       'root_join_risks；skirt_order_assessment；summary；uncertainty。')
    spec=out/'spec.json';spec.write_text(json.dumps({'model':'deepseek-flash','effort':'high','max_tokens':14000,'prompt':prompt,'images':images},ensure_ascii=False,indent=2),encoding='utf-8')
    answer=call(spec,out/'api');print(json.dumps({'review':str(out/'api/answer.json'),'inspected_count':answer.get('inspected_count')}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);a=p.parse_args();main(a.project.resolve())
