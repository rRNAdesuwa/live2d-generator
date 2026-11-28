"""Register finished native layers and prepare one isolated visual-review sheet."""
from pathlib import Path
import argparse,json,hashlib
from PIL import Image,ImageDraw
from frozen_docs import verify_frozen_docs

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(project):
    freeze=verify_frozen_docs()
    plan=json.loads((project/'raw/config/plan.json').read_text(encoding='utf-8-sig'))
    item=next(x for x in plan['jobs'] if x['id']=='base_open')
    split=project/'raw/splited/base_open'/f"a{item['attempt']:02d}";rp=split/'execution-receipt.json';receipt=json.loads(rp.read_text(encoding='utf-8'))
    if receipt['status']!='completed':raise ValueError('Native pipeline still running')
    if receipt['frozen_snapshot']!=freeze or plan['frozen_sha256']!=freeze['bundle_sha256']:raise ValueError('Frozen source changed')
    generation=project/'raw/generated/base_open'/f"a{item['attempt']:02d}"
    if plan.get('illustration_provider')=='image_gen.imagegen':
        actual=generation/'imagegen.png'
        origin=generation/'imagegen_result.json'
        if (Path(receipt['input']).resolve()!=actual.resolve()
                or sha(origin)!=receipt['generation_receipt_sha256']
                or json.loads(origin.read_bytes())['output_sha256']!=sha(actual)):
            raise ValueError('Unverified ImageGen source')
    else:
        actual=generation/'qwen.png'
    if sha(actual)!=receipt['input_sha256']:raise ValueError('Wrong generated source')
    if (split/'raw-parts.json').exists():raise ValueError('Native registration already exists; preserve the existing record')
    out=project/'processed/native_layers_review';out.mkdir(exist_ok=False)
    records=[];tiles=[]
    for group in receipt['groups']:
        for part in group['parts']:
            source=Path(part['native_path']);picture=Image.open(source).convert('RGBA')
            if sha(source)!=part['native_sha256']:raise ValueError('Native part changed')
            if sha(Path(part['normalized_path']))!=part['normalized_sha256']:raise ValueError('Normalized depth input changed')
            bg=Image.new('RGBA',picture.size,(218,221,229,255));bg.alpha_composite(picture)
            bg.thumbnail((256,256),Image.Resampling.LANCZOS);tiles.append((f"G{group['group']} {part['tag']}",bg.convert('RGB')))
            if part['tag']!='head':records.append({'source':Path(part['normalized_path']).name,'sha256':part['normalized_sha256'],'native_source':str(source),'native_sha256':part['native_sha256'],'native_to_body':group['group_to_body'],'canvas':[1280,1280],'nonempty':picture.getchannel('A').getbbox() is not None})
    source_key='input_sha256' if actual.name=='imagegen.png' else 'qwen_sha256'
    registry={'variant':'base_open','attempt':item['attempt'],'frozen_snapshot':freeze,source_key:receipt['input_sha256'],'seethrough_receipt_sha256':sha(rp),'parts':records,'visual_acceptance':False,'notice':'Registration of unchanged native sources only; head normalized copies are for depth. Import original native head textures with the recorded similarity transform.'}
    (split/'raw-parts.json').write_text(json.dumps(registry,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    sheet=Image.new('RGB',(6*256,4*280),(218,221,229));draw=ImageDraw.Draw(sheet)
    for i,(label,picture) in enumerate(tiles):
        row,col=divmod(i,6);sheet.paste(picture,(col*256,row*280));draw.text((col*256+5,row*280+259),label,fill=(20,20,30))
    sheet.save(out/'native_layers.png')
    print(json.dumps({'parts':len(records),'sheet':str(out/'native_layers.png'),'source_pixels_modified':False}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);a=p.parse_args();main(a.project.resolve())
