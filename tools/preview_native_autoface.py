"""Render Cubism's actual frontal-source automatic facial motion at 25 values."""
from pathlib import Path
import argparse
from preview_head_grid import HTML
from preview_project_nine_view_rig import serve

OLD="if(node){const bad=active.filter(r=>r.pose!==node.id).length;wrong+=bad;const expected=materials.layers.filter(r=>r.pose===node.id).length;if(bad||active.length!==expected)throw Error('Wrong or missing source at true key');}"
NEW="if(active.length!==materials.layers.length)throw Error('Native facial test must retain all frontal source meshes without crossfade');"
assert OLD in HTML
NATIVE_HTML=HTML.replace(OLD,NEW).replace('[20,10,0,-10,-20]','[30,15,0,-15,-30]').replace('min="-20" max="20"','min="-30" max="30"')
NATIVE_HTML=NATIVE_HTML.replace('九向头部','Cubism 自动面部动作').replace('九个关键点插值','软件原生变形插值').replace('Assess actual 9-key interpolation before any 25-view generation','Test native Cubism automatic facial motion with one frontal texture source')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sdk',required=True,type=Path);p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--port',type=int,default=47860)
    a=p.parse_args();serve(a.sdk.resolve(),a.materials.resolve(),a.output.resolve(),a.port,html=NATIVE_HTML,texture_notice='Cubism native automatic facial motion, original texture dimensions, one frontal source, no direction opacity crossfade.')
