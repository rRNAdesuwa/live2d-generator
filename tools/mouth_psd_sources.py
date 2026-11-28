"""Build or repack mask-free mouth PSD sources without changing source RGBA.

psd-tools PixelLayer.frompil currently creates a pixel mask automatically. With
an RGBA document the image already has transparency: retaining both squares alpha
when Cubism imports the layer. Remove only a verified duplicate alpha mask.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from PIL import Image
from psd_tools import PSDImage
from psd_tools.api.layers import Group,PixelLayer
from psd_tools.constants import Tag

ROOT=Path(__file__).resolve().parents[1]
SLOTS=('mouth_inner','tongue','teeth_upper','lip_lower','lip_upper')

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(psd,sources):
    layers=[l for l in psd.descendants() if not l.is_group()]
    if len(layers)!=5 or {l.name for l in layers}!=set(SLOTS):raise ValueError('Expected exactly five semantic mouth layers')
    for l in layers:
        if l.has_mask() or l.has_vector_mask():raise ValueError('Unexpected extra layer mask: '+l.name)
        if l.opacity!=255 or not l.visible:raise ValueError('Unexpected opacity or hidden layer')
        got=np.asarray(l.topil().convert('RGBA'));expected=np.asarray(Image.open(sources[l.name]).convert('RGBA'))
        if not np.array_equal(got,expected):raise ValueError('Layer RGBA differs: '+l.name)
    return [{'slot':l.name,'left':l.left,'top':l.top,'rgba_source_sha256':sha(sources[l.name]),'has_user_mask':False,'clipping':l.clipping} for l in layers]

def repack(source,dest,sources):
    source,dest=Path(source),Path(dest)
    if dest.exists():raise FileExistsError(dest)
    psd=PSDImage.open(source)
    removed=[]
    for layer in (l for l in psd.descendants() if not l.is_group()):
        if layer.name not in sources:raise ValueError('Unexpected layer: '+layer.name)
        expected=np.asarray(Image.open(sources[layer.name]).convert('RGBA'))
        if not np.array_equal(np.asarray(layer.topil().convert('RGBA')),expected):raise ValueError('Unexpected source RGBA')
        if layer.has_mask():
            mask=np.asarray(layer.mask.topil().convert('L'))
            if not np.array_equal(mask,expected[:,:,3]):raise ValueError('Mask is not a duplicate alpha: '+layer.name)
            layer.remove_mask();removed.append(layer.name)
    verify(psd,sources);psd.tagged_blocks.set_data(Tag.SAVING_MERGED_TRANSPARENCY)
    dest.parent.mkdir(parents=True,exist_ok=True);psd.save(dest)
    layers=verify(PSDImage.open(dest),sources)
    return {'source':str(source),'source_sha256':sha(source),'psd':str(dest),'psd_sha256':sha(dest),
        'removed_duplicate_alpha_masks':removed,'layers':layers,'canvas':list(psd.size),'cubism_reimport':'pending'}

def build(raw,dest):
    raw,dest=Path(raw),Path(dest)
    if dest.exists():raise FileExistsError(dest)
    sources={s:raw/(s+'.png') for s in SLOTS}
    psd=PSDImage.new('RGBA',(512,512),(255,255,255,0));group=Group.new(psd,'GENERIC_OPEN_MOUTH')
    for slot in SLOTS:
        layer=PixelLayer.frompil(Image.open(sources[slot]).convert('RGBA'),group,slot)
        if layer.has_mask():layer.remove_mask()
        layer.clipping=slot in ('tongue','teeth_upper')
    verify(psd,sources);psd.tagged_blocks.set_data(Tag.SAVING_MERGED_TRANSPARENCY)
    dest.parent.mkdir(parents=True,exist_ok=True);psd.save(dest)
    return {'psd':str(dest),'psd_sha256':sha(dest),'layers':verify(PSDImage.open(dest),sources),'cubism_reimport':'pending'}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    print(json.dumps(build(a.raw,a.output),ensure_ascii=False,indent=2))
