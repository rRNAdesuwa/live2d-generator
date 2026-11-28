"""Import only indexed generic mouth/cheek/spiral art into the current rig copy."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
from PIL import Image
from frozen_docs import verify_frozen_docs
from library_assets import mouth,expression

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main(project):
    freeze=verify_frozen_docs();rig=project/'rigging';out=rig/'native_expressions_v12';out.mkdir(exist_ok=False)
    source=rig/'native_eyes_v11/Eyes_HeadBody_11.cmo3'
    if sha(source)!='3f6911bf69f2126b95042eb058e5a956b1045125ce5786017b51df2d821fe0ab':raise ValueError('Baseline changed')
    selections={'mouth':mouth('normal',0,0,'wide'),'cheek':expression('cheek-blush-v1',0,0),'spiral':expression('spiral-eye-v1',0,0)}
    entries=[]
    for part in selections['mouth']['parts_bottom_to_top']:entries.append({**part,'id':'Generic_'+part['slot'],'kind':'mouth','source_kind':'prepared_generic_asset','library_id':'mouth-art-v1'})
    for part in selections['cheek']['parts_bottom_to_top']:
        if not part['optional']:entries.append({**part,'id':'Generic_'+part['slot'],'kind':'cheek','source_kind':'prepared_generic_asset','library_id':'cheek-blush-v1'})
    for side in ['LEFT','RIGHT']:
        part=selections['spiral']['parts_bottom_to_top'][0];entries.append({**part,'id':'Generic_spiral_'+side,'kind':'spiral','side':side,'source_kind':'prepared_generic_asset','library_id':'spiral-eye-v1'})
    layers=[]
    for entry in entries:
        if sha(entry['png'])!=entry['sha256']:raise ValueError('Indexed library content changed')
        image=Image.open(entry['png']).convert('RGBA');canvas=Image.new('RGBA',(1280,1280));canvas.paste(image,(0,0));layers.append({'name':entry['id'],'image':canvas,'visible':True})
        entry['source_canvas']=[512,512];entry['psd_offset']=[0,0]
    spec={'schema':'native-expression-import/1','frozen_snapshot':freeze,'source':str(source),'source_sha256':sha(source),'output':str(out),'library_index_sha256':sha(ROOT/'assets/library/INDEX.json'),'source_script_sha256':sha(__file__),'selections':selections,'entries':entries,'mouth_closed_occluder':'Existing native face skin plus native mouth line; native mouth.png alone has no opaque skin','source_pixels_modified':False,'status':'planned'}
    save(rig/'config/14_native_expressions.json',spec);save(out/'asset_selection.json',spec)
    sys.path.insert(0,str(ROOT/'.local/psdkit'));from psd_builder import build_psd
    psd=out/'expression_import_layout.psd';build_psd(canvas_size=(1280,1280),layers=layers,out_path=psd,crop_to_content=True,keep_channels=True,overwrite=False)
    args=[sys.executable,'-B',str(ROOT/'tools/cubism_bootstrap.py'),str(psd),'--template',str(source),'--output-dir',str(out/'import'),'--name','ExpressionsImported','--root-prefix','ExpressionsImport','--atlas-size','4096','--no-auto-mesh','--heap-gb','8','--timeout-seconds','900']
    with (out/'import_driver.log').open('x',encoding='utf-8') as log:r=subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError('Native import failed; see import_driver.log')
    print(json.dumps({'imported':str(out/'import/ExpressionsImported.cmo3'),'new_layers':len(entries)}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);a=p.parse_args();main(a.project.resolve())
