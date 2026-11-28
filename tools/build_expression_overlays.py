"""Author and register reusable expression overlays. This builds art, not a rig."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image, PngImagePlugin
import resvg_py


ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / 'assets/library'
SIZE = 512
VIEWS = [(yaw, pitch) for pitch in (-20, 0, 20) for yaw in (-30, 0, 30)]
CLIPPING = 'https://docs.live2d.com/zh-CHS/cubism-editor-manual/clipping-mask/'
BLENDING = 'https://docs.live2d.com/zh-CHS/cubism-editor-manual/blend-mode/'
SHADING = 'https://juku.live2dcs.jp/course/course-74/'
CHEEK = 'https://docs.live2d.com/zh-CHS/cubism-editor-manual/standard-parameter-list/'


def view_id(yaw, pitch):
    axis = lambda value: ('p' if value >= 0 else 'm') + str(abs(value))
    return f'yaw_{axis(yaw)}_pitch_{axis(pitch)}'


def encode_json(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + '\n').encode('utf-8')


def svg(title, definitions, content):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}" viewBox="0 0 {SIZE} {SIZE}">\n'
            f'  <title>{escape(title)}</title>\n'
            '  <desc>Original transparent expression artwork. No base skin, face outline, or third-party artwork.</desc>\n'
            f'  <defs>{definitions}</defs>\n  {content}\n</svg>\n')


def stops(values):
    return ''.join(f'<stop offset="{offset:g}" stop-color="{color}" stop-opacity="{alpha:g}"/>'
                   for offset, color, alpha in values)


def shadow_art(yaw, pitch):
    turn, nod = yaw / 30, pitch / 20
    x0, y0 = 256 + 14 * turn, 66 - 25 * nod
    x1, y1 = 256 - 15 * turn, 323 - 28 * nod
    fade = stops(((0, '#191727', .92), (.28, '#1c192c', .89),
                  (.48, '#211d33', .76), (.65, '#27233b', .51),
                  (.80, '#302a43', .23), (.92, '#382e4a', .055), (1, '#382e4a', 0)))
    grad = (f'<linearGradient id="shadow" gradientUnits="userSpaceOnUse" '
            f'x1="{x0:.2f}" y1="{y0:.2f}" x2="{x1:.2f}" y2="{y1:.2f}">{fade}</linearGradient>')
    shade = svg('黑脸 · 上半脸暗影', grad,
                f'<rect width="{SIZE}" height="{SIZE}" fill="url(#shadow)"/>')

    # Irregular tapered strokes give a separate manga treatment. Their placement
    # follows the view; the normal shadow layer is usable without these marks.
    ink = stops(((0, '#10101c', 0), (.18, '#10101c', .68),
                 (.64, '#151224', .63), (.87, '#19162b', .30), (1, '#19162b', 0)))
    marks = []
    for offset, start, length, width in [(-96, 134, 109, 3.4), (-68, 118, 142, 4.5),
                                         (-43, 128, 118, 3.3), (-14, 111, 152, 4.2),
                                         (15, 127, 127, 3.1), (44, 119, 145, 4.1),
                                         (72, 136, 103, 3.5), (96, 145, 84, 2.5)]:
        near = (1 if offset > 0 else -1) * turn
        x = 256 - 34 * turn + offset * (1 - .13 * abs(turn))
        y = start - 24 * nod - 7 * near * nod
        length *= 1 + .10 * near - .06 * abs(nod)
        drift = 6 * turn + .033 * offset
        tipx, tipy = x + drift, y + length
        w = width * (1 + .12 * near)
        path = (f'M {x-w/2:.2f} {y:.2f} '
                f'C {x-w*.54+drift*.23:.2f} {y+length*.36:.2f} '
                f'{tipx-w*.34:.2f} {y+length*.76:.2f} {tipx:.2f} {tipy:.2f} '
                f'C {tipx+w*.53:.2f} {y+length*.74:.2f} '
                f'{x+w*.55+drift*.20:.2f} {y+length*.32:.2f} {x+w/2:.2f} {y:.2f} Z')
        marks.append(f'<path d="{path}" fill="url(#ink)"/>')
    lines = svg('黑脸 · 可选漫画竖线',
                f'<linearGradient id="ink" x1="0%" y1="0%" x2="0%" y2="100%">{ink}</linearGradient>',
                ''.join(marks))
    return [('face_shadow', shade, False), ('gloom_lines', lines, True)], {
        'gradient_axis': [[round(x0, 2), round(y0, 2)], [round(x1, 2), round(y1, 2)]]}


def blush_art(yaw, pitch):
    turn, nod = yaw / 30, pitch / 20
    bases, hatches, anchors = [], [], {}
    for side, sign in (('R', -1), ('L', 1)):
        near = sign * turn
        x = 256 - 38 * turn + sign * (109 - 13 * abs(turn) + 10 * near)
        y = 286 - 25 * nod + 4 * near - 8 * near * nod
        rx = 64 * (1 + .19 * near - .05 * abs(turn))
        ry = 31 * (1 + .06 * near - .09 * abs(nod))
        tilt = -8 * sign + 5 * turn * nod + 2 * turn
        gradient = stops(((0, '#dc496f', .53), (.30, '#e45479', .46),
                          (.54, '#eb6384', .28), (.73, '#f17493', .12),
                          (.91, '#f5809c', .025), (1, '#f5809c', 0)))
        definition = ('<radialGradient id="flush" gradientUnits="userSpaceOnUse" cx="0" cy="0" r="1" '
                      f'gradientTransform="translate({.055*sign:.3f} -.065) scale(1.04 .92)">'
                      f'{gradient}</radialGradient>')
        base = svg(f'腮红 · {side}', definition,
                   f'<g transform="translate({x:.2f} {y:.2f}) rotate({tilt:.2f}) scale({rx:.2f} {ry:.2f})">'
                   '<ellipse cx="0" cy="0" rx="1.16" ry="1.05" fill="url(#flush)"/></g>')
        bases.append((f'cheek_blush_{side}', base, False))
        strokes = []
        for dx, dy, length, weight, opacity in [(-.35, .08, .37, 2.6, .54),
                                                  (-.13, -.015, .52, 3.05, .66),
                                                  (.10, .02, .49, 2.85, .64),
                                                  (.32, .09, .35, 2.3, .48)]:
            sx, sy, height = dx * rx, dy * ry, length * ry
            skew = height * .46
            d = (f'M {sx-skew/2:.2f} {sy+height/2:.2f} '
                 f'Q {sx-skew*.08:.2f} {sy-height*.13:.2f} {sx+skew/2:.2f} {sy-height/2:.2f}')
            strokes.append(f'<path d="{d}" fill="none" stroke="#ad3156" stroke-width="{weight*(1+.10*near):.2f}" '
                           f'stroke-linecap="round" opacity="{opacity:g}"/>')
        hatch = svg(f'腮红 · {side}可选短线', '',
                    f'<g transform="translate({x:.2f} {y:.2f}) rotate({tilt:.2f})">'+''.join(strokes)+'</g>')
        hatches.append((f'cheek_lines_{side}', hatch, True))
        anchors[f'cheek_center_{side}'] = [round(x, 2), round(y, 2)]
    return bases + hatches, anchors


def png_bytes(vector):
    encoded = resvg_py.svg_to_bytes(svg_string=vector, width=SIZE, height=SIZE, skip_system_fonts=True)
    image = Image.open(BytesIO(encoded)).convert('RGBA')
    metadata = PngImagePlugin.PngInfo()
    metadata.add(b'sRGB', b'\x00')
    result = BytesIO()
    image.save(result, format='PNG', pnginfo=metadata)
    return result.getvalue()


def build():
    index_path, inventory_path = LIB/'INDEX.json', LIB/'inventory.json'
    index = json.loads(index_path.read_text(encoding='utf-8-sig'))
    inventory = json.loads(inventory_path.read_text(encoding='utf-8-sig'))
    jobs = [
        ('face-shadow-v1', '黑脸（上半脸暗影）', 'expressions/face_shadow_v1', shadow_art,
         {'id': 'ParamFaceShadow', 'is_official_standard': False},
         [{'url': SHADING, 'use': '公开课程大纲：准备独立阴影素材，柔化边界并适配头部角度。'},
          {'url': BLENDING, 'use': '正片叠底可压暗下方颜色。'}]),
        ('cheek-blush-v1', '腮红', 'expressions/cheek_blush_v1', blush_art,
         {'id': 'ParamCheek', 'is_official_standard': True},
         [{'url': CHEEK, 'use': '脸颊泛红使用ParamCheek，范围0～1。'}]),
    ]
    existing_ids = {item['id'] for item in index['assets']}
    if any(asset_id in existing_ids or (LIB/folder).exists() for asset_id, _, folder, *_ in jobs):
        raise FileExistsError('Expression overlay version already exists; use a new asset version to revise it.')
    assets = {}
    authoring = {
        'method': '项目原创SVG曲线与透明渐变；PNG由对应SVG栅格化。',
        'source_kind': 'prepared_generic_asset',
        'generator': Path(__file__).relative_to(ROOT).as_posix(),
        'generator_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
        'renderer': 'resvg_py '+resvg_py.__version__,
        'official_sample_pixels_included': False,
        'base_skin_included': False,
    }
    stamp = datetime.now(timezone(timedelta(hours=9))).isoformat(timespec='seconds')
    for asset_id, label, folder, draw, parameter, references in jobs:
        sets = []
        for yaw, pitch in VIEWS:
            direction = view_id(yaw, pitch)
            artwork, anchors = draw(yaw, pitch)
            parts = []
            for slot, vector, optional in artwork:
                stem = f'{direction}/raw/{slot}'
                vector_data, raster_data = vector.encode('utf-8'), png_bytes(vector)
                assets[f'{folder}/{stem}.svg'] = vector_data
                assets[f'{folder}/{stem}.png'] = raster_data
                parts.append({'slot': slot, 'optional': optional, 'svg': stem+'.svg', 'png': stem+'.png',
                              'svg_sha256': sha256(vector_data).hexdigest(), 'sha256': sha256(raster_data).hexdigest()})
            sets.append({'direction': direction, 'yaw': yaw, 'pitch': pitch,
                         'nominal_anchors': anchors, 'parts_bottom_to_top': parts})
        usage = '项目原创通用透明表情层，供项目内部复用。按方向定位到角色自身脸部，不附底肤、脸形或五官。'
        manifest_path = f'{folder}/manifest.json'
        manifest = {
            'schema': 'live2d-expression-overlay/1', 'id': asset_id, 'label': label,
            'created_at': stamp, 'status': 'art_generated', 'canvas': [SIZE, SIZE],
            'formats': ['svg', 'rgba8_srgb_png'], 'authoring': authoring, 'usage': usage,
            'references': references + [{'url': CLIPPING, 'use': '以对应方向的脸部图形网格ID剪贴表情层。'}],
            'direction_convention': {'yaw_positive': 'nose toward image LEFT', 'pitch_positive': 'looking UP',
                                     'L_R': 'character anatomical left/right; neutral L on image right'},
            'cubism_integration': {
                'parameter': {**parameter, 'range': [0, 1], 'default_for_this_overlay': 0},
                'opacity_keys': [{'value': 0, 'artmesh_opacity': 0}, {'value': 1, 'artmesh_opacity': 1}],
                'clipping': '本方向的原生脸部皮肤ArtMesh。暗影渐变覆盖面有意留宽，由脸部蒙版收边。',
                'placement': '独立叠在脸底上、眼眉及其他五官下。按各方向的眼线和颊部锚点定位，随头部变形。',
                'default_blend': 'Normal/Over',
                'alternate_blend': 'Multiply' if asset_id == 'face-shadow-v1' else None,
                'optional_line_layers': '单独图层，默认不启用。',
                'scope': '素材与接入建议；未绑定到任何角色。',
            },
            'sets': sets,
        }
        assets[manifest_path] = encode_json(manifest)
        index['assets'].append({'id': asset_id, 'label': label, 'category': 'expression_overlay',
                                'path': folder, 'directions_per_type': len(VIEWS), 'canvas': [SIZE, SIZE],
                                'formats': ['svg', 'png'], 'source_kind': 'prepared_generic_asset',
                                'usage': usage, 'source_manifest': manifest_path})

    index['status'] = 'active'
    new_index = encode_json(index)
    # Register hashes as part of writing the authored files, without a QA pass
    # or rehashing the unrelated pre-existing library.
    records = {record['path']: record for record in inventory['files']}
    for path, data in {**assets, 'INDEX.json': new_index}.items():
        records[path] = {'path': path, 'sha256': sha256(data).hexdigest(), 'bytes': len(data)}
    for name, data in assets.items():
        path = LIB/name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(data)
    inventory['files'] = [records[name] for name in sorted(records)]
    inventory_path.write_bytes(encode_json(inventory))
    index_path.write_bytes(new_index)
    print(json.dumps({'status': 'generated_and_registered', 'ids': [job[0] for job in jobs],
                      'directions_per_asset': len(VIEWS), 'svg_png_pairs': (len(assets)-len(jobs))//2,
                      'index': str(index_path)}, ensure_ascii=True))


if __name__ == '__main__':
    build()
