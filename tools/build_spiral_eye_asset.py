"""Register an original vector spiral as a reusable generic expression asset."""
from pathlib import Path
import hashlib,json,math
import resvg_py

ROOT=Path(__file__).resolve().parents[1];LIB=ROOT/'assets/library'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    index_path=LIB/'INDEX.json';index=json.loads(index_path.read_text(encoding='utf-8'));identifier='spiral-eye-v1'
    if any(a['id']==identifier for a in index['assets']):raise ValueError('Already registered')
    out=LIB/'expressions/spiral_eye_v1';out.mkdir(parents=True,exist_ok=False)
    points=[]
    for i in range(721):
        t=i/720*5.5*math.pi;r=7+164*i/720;points.append((256+r*math.cos(t),256+r*math.sin(t)))
    path='M '+' L '.join(f'{x:.4f},{y:.4f}' for x,y in points)
    svg='<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512"><title>Original generic spiral eye</title><desc>Project-authored mathematical vector path; no character pixels or third-party art.</desc><path d="'+path+'" fill="none" stroke="#49303f" stroke-width="11" stroke-linecap="round" stroke-linejoin="round"/></svg>\n'
    (out/'spiral_eye.svg').write_text(svg,encoding='utf-8');(out/'spiral_eye.png').write_bytes(resvg_py.svg_to_bytes(svg_string=svg))
    usage='Project-authored mathematical SVG path, user-authorized project reuse. No third-party art or character pixels. No separate public redistribution licence supplied.'
    part={'slot':'spiral_eye','png':'spiral_eye.png','svg':'spiral_eye.svg','sha256':sha(out/'spiral_eye.png'),'svg_sha256':sha(out/'spiral_eye.svg'),'optional':False}
    manifest={'schema':'generic-expression-overlay/1','asset_id':identifier,'canvas':[512,512],'source_kind':'prepared_generic_asset','usage':usage,'source_script_sha256':sha(Path(__file__)),'sets':[{'direction':'yaw_p0_pitch_p0','yaw':0,'pitch':0,'nominal_anchors':{'center':[256,256],'radius':171},'parts_bottom_to_top':[part]}],'cubism_integration':{'parameter':{'id':'ParamEyeSpiral','range':[0,1],'default':0,'discrete':True},'clipping':'Corresponding native eye white','placement':'Same iris parent; replace normal iris at expression endpoints. Inherit gaze and eyelid masks.'}}
    save(out/'manifest.json',manifest)
    index['assets'].append({'id':identifier,'label':'圈圈眼','category':'expression_overlay','path':'expressions/spiral_eye_v1','directions_per_type':1,'canvas':[512,512],'formats':['svg','png'],'source_kind':'prepared_generic_asset','usage':usage,'source_manifest':'expressions/spiral_eye_v1/manifest.json'})
    save(out/'index_before.json',json.loads(index_path.read_text(encoding='utf-8')));save(index_path,index)
    print(json.dumps({'registered':identifier,'source_sha256':part['sha256']}))
if __name__=='__main__':main()
