"""Author original, skin-free mouth SVGs; sample-model pixels are never inputs.

Official tutorials inform separation, closure, masking and view changes.
The particular drawing style and tooth exposure are project design decisions.
"""
from pathlib import Path
import argparse
import hashlib
import io
import json
import math
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import resvg_py

TYPES = {'normal': '平牙', 'canine': '犬牙', 'shark': '鲨鱼齿', 'vampire': '吸血鬼牙'}
STATES = {'small': .2, 'medium': .5, 'wide': 1.}
SLOTS = ['mouth_inner', 'tongue', 'teeth_upper', 'lip_lower', 'lip_upper']
NS = 'http://www.w3.org/2000/svg'
ET.register_namespace('', NS)
REFERENCES = [
    'https://docs.live2d.com/cubism-editor-tutorials/mouth-aiueo/',
    'https://docs.live2d.com/zh-CHS/cubism-editor-tutorials/expression/',
    'https://docs.live2d.com/zh-CHS/cubism-editor-tutorials/xy/',
    'https://docs.live2d.com/en/cubism-editor-manual/clipping-mask/',
    'https://github.com/Live2D/CubismWebSamples/tree/develop/Samples/Resources',
]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def direction_id(yaw, pitch):
    def number(value): return ('m' if value < 0 else 'p') + str(abs(value))
    return f'yaw_{number(yaw)}_pitch_{number(pitch)}'

def project(x, y, yaw, pitch, depth=0):
    # A shallow curved lip surface; teeth/tongue sit behind it.
    z = 24 * (1 - (x / 205) ** 2) + depth
    a, b = math.radians(-yaw), math.radians(pitch)
    rx = math.cos(a) * x + math.sin(a) * z
    rz = -math.sin(a) * x + math.cos(a) * z
    ry = math.cos(b) * y - math.sin(b) * rz
    rz = math.sin(b) * y + math.cos(b) * rz
    perspective = 1500 / (1500 - rz)
    return 256 + rx * perspective, 214 + ry * perspective

def drawing(kind, yaw=0, pitch=0, opening=1., form=0., vowel=None):
    """A small set of authored cubic curves, rather than an ellipse and a white cap."""
    o = max(0., min(1., opening))
    w = (148 + 24 * o) * (1 + .08 * form)
    h = 150 * o
    lift = form * 12 * (1 - .3 * o)
    if vowel:
        w,h,lift={'A':(172,150,0),'I':(187,27,5),'U':(66,58,0),'E':(186,82,6),'O':(88,112,0)}[vowel]
    def coord(point, depth=0):
        x, y = project(*point, yaw, pitch, depth)
        return f'{x:.3f},{y:.3f}'
    def contour(commands, depth=0):
        return ' '.join(command + (' ' + ' '.join(coord(p, depth) for p in points) if points else '')
                        for command, points in commands)
    def svgpath(commands, fill, depth=0, extra=''):
        return f'<path d="{contour(commands, depth)}" fill="{fill}" {extra}/>'
    left, right = (-w, 0), (w, 0)
    middle = -16 * o + lift
    if vowel in ('U','O'):middle=-h*.72
    upper = [('M', [left]), ('C', [(-w*.65, 1), (-w*.30, middle-2), (0, middle)]),
             ('C', [(w*.30, middle-2), (w*.65, 1), right])]
    lower = [('M', [left]), ('C', [(-w*.78, h*.49+lift), (-w*.42, h+lift), (0, h+lift)]),
             ('C', [(w*.42, h+lift), (w*.78, h*.49+lift), right])]
    if vowel in ('U','O'):
        upper=[('M',[left]),('C',[(-w,-h*.48),(-w*.55,middle),(0,middle)]),
               ('C',[(w*.55,middle),(w,-h*.48),right])]
        lower=[('M',[left]),('C',[(-w,h*.65),(-w*.55,h),(0,h)]),
               ('C',[(w*.55,h),(w,h*.65),right])]
    aperture = upper + [('C', [(w*.78, h*.49+lift), (w*.42, h+lift), (0, h+lift)]),
                        ('C', [(-w*.42, h+lift), (-w*.78, h*.49+lift), left]), ('Z', [])]
    if vowel in ('U','O'):
        aperture=upper+[('C',[(w,h*.65),(w*.55,h),(0,h)]),
                        ('C',[(-w*.55,h),(-w,h*.65),left]),('Z',[])]
    if o == 0:
        # One clean closed contour, without a floating lower-lip highlight.
        middle = 3 + form * 11
        upper = [('M', [left]), ('C', [(-w*.61, middle*.8), (-w*.29, middle), (0, middle)]),
                 ('C', [(w*.29, middle), (w*.64, middle*.8), right])]
    defs = '''<defs>
<linearGradient id="oral" x1="0" y1="0" x2=".1" y2="1"><stop stop-color="#431923"/><stop offset=".66" stop-color="#722b3c"/><stop offset="1" stop-color="#8a3b4c"/></linearGradient>
<linearGradient id="enamel" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#c6c9d5"/><stop offset=".62" stop-color="#f7f8fc"/><stop offset="1" stop-color="#fafbff"/></linearGradient>
<linearGradient id="lingual" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#d6808e"/><stop offset=".55" stop-color="#cb6e80"/><stop offset="1" stop-color="#a94a64"/></linearGradient>
</defs>'''
    opening_path = svgpath(aperture, 'white') if o else ''
    groups = {slot: '' for slot in SLOTS}
    groups['mouth_inner'] = svgpath(aperture, 'url(#oral)') if o else ''
    # Continuous complete dental arch. Most of it remains above the aperture.
    offset = lift * .45
    if vowel in ('U','O'):offset=middle-3
    edge = lambda t: -7 - 23 * abs(t) ** 2.2 + offset
    roof = [('M', [(-w*.96, -82+offset)]), ('C', [(-w*.35,-94+offset),(w*.35,-94+offset),(w*.96,-82+offset)]),
            ('L', [(w*.96,edge(.96))])]
    if kind == 'normal':
        rim = [('C', [(w*.68,-9+offset),(w*.28,-7+offset),(0,-7+offset)]),
               ('C', [(-w*.28,-7+offset),(-w*.68,-9+offset),(-w*.96,edge(.96))])]
    elif kind in ('canine', 'vampire'):
        centers = [.61] if kind == 'canine' else [.61,-.61]
        length = (22 if kind == 'canine' else 30) * o ** .8
        locations = sorted(set([.96, -.96, 0, *[c + k for c in centers for k in (-.075, 0, .075)]]), reverse=True)
        rim=[];previous=.96
        for t in locations[1:]:
            def yy(q):
                return edge(q) + sum(length * max(0., 1-abs((q-c)/.075)) for c in centers)
            # Short rounded tip, restrained shoulder width.
            py, ty = yy(previous), yy(t)
            delta = previous-t
            rim.append(('C', [(w*(previous-delta*.40),py),(w*(t+delta*.30),ty),(w*t,ty)]))
            previous=t
    else:
        # Shallow upper crowns; the connected gum-side strip stays hidden.
        rim=[];roots=np.linspace(.9,-.9,6)
        for a,b in zip(roots[:-1],roots[1:]):
            tip=(a+b)/2
            baseline=lambda t: -16*max(0,1-t*t)**1.3-4+offset
            root_a=baseline(a);root_b=baseline(b)
            tip_y=baseline(tip)+30*o**.65
            if a == roots[0]:rim.append(('L',[(w*a,root_a)]))
            rim.extend([('C',[(w*(a-.025),root_a),(w*(tip+.022),tip_y),(w*tip,tip_y)]),
                        ('C',[(w*(tip-.022),tip_y),(w*(b+.025),root_b),(w*b,root_b)])])
    groups['teeth_upper']=svgpath(roof+rim+[('Z',[])],'url(#enamel)',-7)
    # A complete tongue lobe, mostly behind the lower lip; no skin-colored rim.
    ty=h*.32+2
    tongue=[('M',[(-w*.72,ty+25)]),
            ('C',[(-w*.60,ty+1),(-w*.23,ty-7),(0,ty)]),
            ('C',[(w*.24,ty-7),(w*.60,ty+1),(w*.72,ty+25)]),
            ('C',[(w*.85,h+130),(-w*.85,h+130),(-w*.72,ty+25)]),('Z',[])]
    groups['tongue']=svgpath(tongue,'url(#lingual)',-23)
    # Narrow ink contours. No lip skin, outer highlight, gum band or facial patch.
    groups['lip_upper']=svgpath(upper,'none',0,'stroke="#542934" stroke-width="4" stroke-linecap="round"')
    groups['lip_lower']=svgpath(lower,'none',0,'stroke="#863f52" stroke-width="1.8" stroke-linecap="round"') if o else ''
    anchors={
        'corner_image_left':project(-w,0,yaw,pitch),
        'corner_image_right':project(w,0,yaw,pitch),
        'upper_mid':project(0,middle,yaw,pitch),
        'lower_mid_checkpoint':project(0,h+lift,yaw,pitch),
    }
    return defs,opening_path,groups,anchors

def svg_art(kind,yaw,pitch,opening,form=0.,slot=None,visible=True,vowel=None):
    if opening<=0:
        raise ValueError('Closed mouth requires the character-native skinned closed-mouth layer; generic SVG must not implement closure.')
    defs, aperture,groups,anchors=drawing(kind,yaw,pitch,opening,form,vowel)
    if visible:
        defs=defs.replace('</defs>',f'<clipPath id="opening" clipPathUnits="userSpaceOnUse">{aperture}</clipPath></defs>')
    body=[]
    for name in SLOTS:
        if slot and slot!=name:continue
        opacity=''
        if visible and name=='tongue':
            a=max(0.,min(1.,(opening-.15)/.35));opacity=f' opacity="{a*a*(3-2*a):.5f}"'
        clip=' clip-path="url(#opening)"' if visible and name in ('teeth_upper','tongue') else ''
        body.append(f'<g id="{name}"{clip}{opacity}>{groups[name]}</g>')
    svg=(f'<svg xmlns="{NS}" width="512" height="512" viewBox="0 0 512 512">'
         f'<title>{TYPES[kind]}; yaw {yaw:+d}; pitch {pitch:+d}; opening {opening:g}; form {form:g}; vowel {vowel or "none"}</title>'
         '<desc>Original editable vector artwork. No skin, lower teeth, raster images, external resources or third-party model artwork. Raw components are complete; preview uses an opening clip. This SVG is not a Cubism rig.</desc>'
         +defs+''.join(body)+'</svg>')
    return svg,anchors

def raster(svg,size=512):
    return Image.open(io.BytesIO(resvg_py.svg_to_bytes(svg_string=svg,width=size,height=size,skip_system_fonts=True))).convert('RGBA')

def checker(size,color1=(228,230,235),color2=(245,246,249),cell=16):
    im=Image.new('RGBA',(size,size),(*color1,255));d=ImageDraw.Draw(im)
    for y in range(0,size,cell):
        for x in range(0,size,cell):
            if (x//cell+y//cell)%2:d.rectangle((x,y,x+cell-1,y+cell-1),fill=(*color2,255))
    return im

def font(size):
    return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size)

def build(output,prototype=False):
    output.mkdir(parents=True,exist_ok=False)
    directions=[(0,0)] if prototype else [(y,p) for p in (-20,0,20) for y in (-30,0,30)]
    manifest={'schema':'reusable-mouth-library/1','status':'candidate_requires_user_visual_acceptance',
        'authoring':'original cubic SVG curves authored for this project; no image generation used in this revision',
        'reference_pages':REFERENCES,'canvas':[512,512],'no_skin':True,'no_lower_teeth':True,
        'source_generator_sha256':digest(Path(__file__)),'renderer':{'name':'resvg_py','version':resvg_py.__version__},
        'direction_convention':{'yaw_positive':'nose toward image LEFT','pitch_positive':'looking UP'},
        'stack_bottom_to_top':SLOTS,'cubism_clipping':{'tongue':'mouth_inner','teeth_upper':'mouth_inner'},
        'closure_contract':{'generic_svg_must_not_implement_closed_mouth':True,
            'method':'Show character-native skinned closed-mouth keyform; shrink the entire open-mouth parent to a fully occluded position beneath it.',
            'microexpressions':'Use character-specific difference keyframes, never a deformed generic closed-mouth SVG.',
            'missing_native_closed_mouth':'Block closure verification; do not fabricate a generic skin patch.'},
        'warning':'PSD clipping must be re-established in Cubism. Preview masking and SVG motion inspection do not constitute Cubism verification.',
        'sets':[]}
    sheet=Image.new('RGB',(3*420,4*240),'#f3f4f6');sd=ImageDraw.Draw(sheet)
    dirs=Image.new('RGB',(9*210,4*235),'#f3f4f6');dd=ImageDraw.Draw(dirs)
    for row,kind in enumerate(TYPES):
        for di,(yaw,pitch) in enumerate(directions):
            key=direction_id(yaw,pitch);entry={'kind':kind,'label':TYPES[kind],'direction':key,'yaw':yaw,'pitch':pitch,'states':{}}
            for state,opening in STATES.items():
                folder=output/kind/key/state;folder.mkdir(parents=True)
                svg,anchors=svg_art(kind,yaw,pitch,opening)
                (folder/'assembled.svg').write_text(svg,'utf-8');im=raster(svg);im.save(folder/'assembled.png')
                parts=[]
                for slot in SLOTS:
                    raw,_=svg_art(kind,yaw,pitch,opening,slot=slot,visible=False)
                    visible,_=svg_art(kind,yaw,pitch,opening,slot=slot,visible=True)
                    for name,content in [('raw',raw),('visible',visible)]:
                        target=folder/name;target.mkdir(exist_ok=True)
                        sp=target/(slot+'.svg');pp=target/(slot+'.png');sp.write_text(content,'utf-8');pi=raster(content);pi.save(pp)
                        parts.append({'slot':slot,'representation':name,'svg':sp.relative_to(output).as_posix(),'svg_sha256':digest(sp),
                            'png':pp.relative_to(output).as_posix(),'png_sha256':digest(pp),'bbox':pi.getbbox()})
                entry['states'][state]={'opening':opening,'assembled_svg':(folder/'assembled.svg').relative_to(output).as_posix(),
                    'assembled_png':(folder/'assembled.png').relative_to(output).as_posix(),'anchors':anchors,'parts':parts}
                if yaw==0 and pitch==0:
                    col=list(STATES).index(state);tile=checker(220);tile.alpha_composite(im.resize((220,220)))
                    sheet.paste(tile.convert('RGB'),(col*420+100,row*240+15));sd.text((col*420+8,row*240+10),TYPES[kind]+' '+state,font=font(18),fill='#292e38')
                if state=='wide':
                    tile=checker(200);tile.alpha_composite(im.resize((200,200)))
                    dirs.paste(tile.convert('RGB'),(di*210,row*235+28));dd.text((di*210+4,row*235+3),f'{TYPES[kind]} Y{yaw:+} P{pitch:+}',font=font(14),fill='#292e38')
            entry['form_open_keyforms']=[]
            for mouth_form in (-1,0,1):
                for mouth_open in (.2,.5,1.):
                    form_id=f'form_{mouth_form:+d}_open_{mouth_open:g}'
                    folder=output/kind/key/'keyforms';folder.mkdir(exist_ok=True)
                    content,anchors=svg_art(kind,yaw,pitch,mouth_open,mouth_form)
                    sp=folder/(form_id+'.svg');pp=folder/(form_id+'.png')
                    sp.write_text(content,'utf-8');raster(content).save(pp)
                    entry['form_open_keyforms'].append({'ParamMouthForm':mouth_form,'ParamMouthOpenY':mouth_open,
                        'svg':sp.relative_to(output).as_posix(),'png':pp.relative_to(output).as_posix(),
                        'sha256':digest(sp),'anchors':anchors})
            manifest['sets'].append(entry)
            entry['vowels']={}
            for vowel in ('A','I','U','E','O'):
                content,anchors=svg_art(kind,yaw,pitch,1.,vowel=vowel)
                folder=output/kind/key/'vowels';folder.mkdir(exist_ok=True)
                sp=folder/(vowel+'.svg');pp=folder/(vowel+'.png')
                sp.write_text(content,'utf-8');raster(content).save(pp)
                entry['vowels'][vowel]={'svg':sp.relative_to(output).as_posix(),'png':pp.relative_to(output).as_posix(),
                    'sha256':digest(sp),'anchors':anchors}
            (output/kind/(key+'.svg')).write_bytes((output/entry['states']['wide']['assembled_svg']).read_bytes())
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),'utf-8')
    sheet.save(output/'preview_states.png');dirs.save(output/'preview_36.png')
    return manifest

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--prototype',action='store_true');args=ap.parse_args()
    result=build(args.output,args.prototype)
    print(json.dumps({'output':str(args.output),'directional_sets':len(result['sets']),'status':result['status']},ensure_ascii=False))
