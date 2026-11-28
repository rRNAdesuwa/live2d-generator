"""Direct image audit of head/hair relationships; no automatic art approval."""
from pathlib import Path
import argparse,json,hashlib
from PIL import Image
from deepseek_visual_review import call

def main(folder):
    out=folder/'deepseek_hair_review';out.mkdir(exist_ok=False);images_dir=out/'images';images_dir.mkdir()
    runtime=json.loads((folder/'frames/runtime_result.json').read_text(encoding='utf-8'))
    images=[]
    for frame in runtime['frames']:
        raw=folder/'frames'/(frame['name']+'.png');picture=Image.open(raw).convert('RGBA')
        bg=Image.new('RGBA',picture.size,(218,221,229,255));bg.alpha_composite(picture)
        dest=images_dir/raw.name;bg.convert('RGB').save(dest)
        images.append({'label':f"{frame['name']}: parameter X {frame['x']}, Y {frame['y']} (not measured degrees)",'path':str(dest),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()})
    prompt=('Inspect all 25 actual Cubism renders. This is one frontal texture deformed geometrically, not crossfading generated direction images. '
        'The user rejected a prior model because hair did not follow the head naturally. In this candidate, front hair, back hair and ornament have separately authored XY motion; face and cat ears use automatic facial deformation. '
        'Do not treat this implementation description, nonzero geometry movement, or absence of blur as proof of a pass. Compare across same Y as X varies and same X as Y varies. '
        'Assess whether the skull, bangs, side locks, hair buns, cat-ear roots, ornament and face move as one coherent head with plausible near/far parallax. '
        'Distinguish normal gravity-constrained long-hair tips from a stationary scalp, and distinguish shallow frontal turn from a real larger 3D turn. '
        'Identify specific visible attachment slips, gaps, face sliding under wig, paper-like warp, unnatural width/volume changes and any new intermediate blur/ghosting. '
        'Clothing and absent body are irrelevant. Existing source line softness is not an interpolation fault. These are static ordered samples; you cannot claim to have watched the video or measured timing. '
        'Return concise JSON: inspected_images (25); motion_relationship (front_hair/back_hair/buns/cat_ears/ornament, each with coherent true/false/null, evidence, worst_frame_ids); '
        'defects (array of severity, frame_ids, region, visible_evidence, suggested_geometric_correction); '
        'intermediate_blur_or_ghosting (true/false/null and evidence); natural_turn_acceptable (true/false/null); '
        'supported_turn_range (qualitative, never invented degrees); uncertainties. Do not rubber-stamp, do not infer unseen seams, and never claim user acceptance.')
    spec=out/'spec.json';spec.write_text(json.dumps({'model':'deepseek-flash','effort':'high','max_tokens':18000,'prompt':prompt,'images':images},ensure_ascii=False,indent=2),encoding='utf-8')
    result=call(spec,out/'api');print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);a=p.parse_args();main(a.folder.resolve())
