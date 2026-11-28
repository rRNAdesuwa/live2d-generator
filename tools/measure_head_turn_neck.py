"""Measure neck exposure and strain from an actual head-turn SDK capture."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from audit_head_neck_attachment import locate, mesh_alpha
from frozen_docs import verify_frozen_docs
from prepare_head_turn_grid import file_record
from psd_workflow import read, write


def deformation_stretch(neutral, moved, indices):
    def edge_matrices(vertices):
        triangles = vertices[indices]
        return triangles[:, 1:] - triangles[:, :1]

    before, after = edge_matrices(neutral), edge_matrices(moved)
    jacobians = np.linalg.solve(before, after)
    singular = np.linalg.svd(jacobians, compute_uv=False)
    return {'mesh_local_scale_p05': float(np.percentile(singular[:, 1], 5)),
            'mesh_local_scale_p95': float(np.percentile(singular[:, 0], 95)),
            'mesh_max_anisotropy': float((singular[:, 0]/singular[:, 1]).max()),
            'mesh_flipped_triangles': int((np.linalg.det(jacobians) <= 0).sum())}


def inspect(runtime, sdk, model):
    data = read(runtime)
    if data['model_sha256'] != file_record(model)['sha256']:
        raise ValueError('Runtime capture is for a different CMO3')
    settings = read(sdk/'native_settings.json')
    origin = np.array(settings['origin_pixels'])
    scale = np.array([1, -1])*settings['pixels_per_unit']
    alpha_atlases = []
    for texture in data['textures']:
        with Image.open(sdk/texture['file']) as image:
            alpha_atlases.append(np.asarray(image.convert('RGBA').getchannel('A'), dtype=float)/255)
    ids = ('Native_neck', 'Native_face', 'Native_topwear')
    layers = {}
    for ident in ids:
        mesh = data['meshInfo'][ident]
        layers[ident] = (np.array(mesh['indices']).reshape(-1, 3), np.array(mesh['uvs']).reshape(-1, 2),
                         alpha_atlases[mesh['texture_index']])

    def vertices(row, ident):
        return np.array(row['meshes'][ident]).reshape(-1, 2)*scale+origin

    def sample(points, ident, queries):
        indices, uv, texture = layers[ident]
        return mesh_alpha(points, indices, uv, texture, queries, True)

    neutral = next(row for row in data['frames'] if all(v == 0 for v in row['values'].values()))
    neck = ids[0]
    rest = vertices(neutral, neck)
    indices = layers[neck][0]
    lo, hi = rest.min(0), rest.max(0)
    y_samples = np.arange(lo[1]+.25, hi[1], .25)
    columns = np.linspace(lo[0], hi[0], 7)[1:-1]
    samples = np.array([[x, y] for x in columns for y in y_samples])
    cells, weights, hits = locate(rest, indices, samples)
    if not hits.all():
        raise ValueError('Neutral neck does not cover the diagnostic sample lattice')
    records = {}
    for row in data['frames']:
        current = vertices(row, neck)
        points = (current[indices[cells]]*weights[..., None]).sum(axis=1)
        neck_alpha = sample(current, neck, points)
        face_alpha = sample(vertices(row, ids[1]), ids[1], points)
        collar_alpha = sample(vertices(row, ids[2]), ids[2], points)
        exposed = neck_alpha*(1-face_alpha)*(1-collar_alpha) >= .5
        p = points.reshape(len(columns), len(y_samples), 2)
        mask = exposed.reshape(len(columns), len(y_samples))
        segment_lengths = np.linalg.norm(np.diff(p, axis=1), axis=-1)
        lengths = np.sum(segment_lengths*(mask[:, 1:] | mask[:, :-1]), axis=1)
        center = mask[len(columns)//2]
        endpoints = p[len(columns)//2][center]
        step = np.diff(p[len(columns)//2], axis=0)
        tangent = np.degrees(np.arctan2(step[:, 0], step[:, 1]))
        records[row['name']] = {'values': row['values'], 'exposed_neck_column_lengths_px': lengths.tolist(),
                                'visible_neck_centerline_px': float(lengths[len(columns)//2]),
                                'visible_centerline_endpoints': endpoints[[0, -1]].tolist() if len(endpoints) else [],
                                'material_centerline_tilt_range_deg': [float(tangent.min()), float(tangent.max())],
                                **deformation_stretch(rest, current, indices)}
    return {'runtime': file_record(runtime), 'neutral': neutral['name'], 'states': records}


def detail_board(audit, runtime, labels, output):
    # The existing audited camera is centered on the head. These native-frame
    # crops keep the complete jaw, mouth and collar at full capture resolution.
    box = (305, 525, 715, 800)
    w, h = box[2]-box[0], box[3]-box[1]
    font = ImageFont.truetype('arial.ttf', 16)
    board = Image.new('RGB', (3*w, ((len(labels)+2)//3)*(h+42)), '#eceef3')
    pen = ImageDraw.Draw(board)
    tiles = []
    for i, label in enumerate(labels):
        frame = runtime.parent/(label+'.png')
        x, y = i % 3*w, i//3*(h+42)
        with Image.open(frame) as image:
            crop = image.convert('RGBA').crop(box)
            board.paste(crop, (x, y), crop)
        state = audit['states'][label]
        text = f'{i+1} {label.replace("_", " ")}   neck {state["visible_neck_centerline_px"]:.1f} canvas px'
        pen.text((x+6, y+h+8), text, fill='#20242b', font=font)
        tiles.append({'number': i+1, 'name': label, 'frame': file_record(frame), 'crop_xyxy': box, 'state': state})
    board.save(output/'neck_detail.png')
    return tiles


def main(model, sdk, static_runtime, playback_runtime, output):
    freeze = verify_frozen_docs()
    out = output.resolve()
    static = inspect(static_runtime, sdk, model)
    playback = inspect(playback_runtime, sdk, model)
    out.mkdir(parents=True, exist_ok=False)
    evidence = detail_board(static, static_runtime,
                            ['Neutral', 'Down', 'Up', 'Left_up', 'Right_up', 'Opposite_right'], out)
    write(out/'geometry.json', {'frozen_snapshot': freeze, 'model': file_record(model),
          'method': 'Official Core vertices and atlas alpha. Five neutral material columns tracked to active poses; face and collar occlude the measured neck. Triangle Jacobians measure actual stretch separately.',
          'static': static, 'playback': playback, 'board': file_record(out/'neck_detail.png'), 'tiles': evidence,
          'status': 'awaiting_visual_review', 'user_acceptance': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'sdk', 'static_runtime', 'playback_runtime', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    main(*(path.resolve() for path in vars(args).values()))
