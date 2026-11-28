"""Use native offscreen slot groups for opaque multi-view interpolation.

Each semantic family contains only corresponding same-part source meshes.
NORMAL color plus DISJOINT alpha sums their barycentric keyform weights inside
that family's isolated offscreen surface. Normal OVER composites the completed
part into the character. Source image bytes and all geometry remain unchanged.
"""
from pathlib import Path
import argparse,json,hashlib
from cubism_doc_api import ModelDocument

def apply(source,manifest,output):
    d=ModelDocument(source);m=json.loads(manifest.read_text(encoding='utf-8'));groups={}
    for r in m['layers']:groups.setdefault(r['slot'],[]).append(r)
    for slot,rows in groups.items():
        group=d.source('Group_'+slot)
        d.apply({'op':'set_offscreen_part','target':'Group_'+slot,'enabled':True,
                 'color_composition':'NORMAL','alpha_composition':'OVER'})
        orders={r['draw_order'] for r in rows};assert len(orders)==1
        for _,form in d.forms(group):d.field(form,'drawOrder').text=str(next(iter(orders)))
        for r in rows:
            s=d.source(r['artmesh_id'])
            assert d.named(s,'colorComposition').get('v')=='NORMAL'
            alpha=d.named(s,'alphaComposition');assert alpha.tag=='AlphaComposition'
            alpha.set('v','DISJOINT')
    d.write_new(output)
    record={'schema':'cubism-direction-disjoint-blend/1','source':str(source),
        'output':str(output),'groups':len(groups),'branches':len(m['layers']),
        'method':'NORMAL/DISJOINT children within NORMAL/OVER offscreen semantic parts',
        'geometry_changed':False,'source_pixels_changed':False,'requires':'Cubism 5.3 advanced blend / Core 6 renderer',
        'output_sha256':hashlib.sha256(output.read_bytes()).hexdigest()}
    output.with_suffix('.blend.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(record,ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();apply(a.source.resolve(),a.materials.resolve(),a.output.resolve())
