"""Character-independent Cubism mesh landmarks, coordinate transforms and hair physics defaults."""

import numpy as np
from scipy.spatial import cKDTree


def points(doc, form):
    return np.fromstring(doc.field(form, 'positions').text, sep=' ').reshape(-1, 2)


def zero(doc, source):
    return next(form for params, form in doc.forms(source) if all(v == 0 for v in params.values()))


def affine(a, b, tolerance=.003):
    design = np.c_[a, np.ones(len(a))]
    matrix = np.linalg.lstsq(design, b, rcond=None)[0]
    error = float(np.max(abs(design @ matrix - b)))
    if error > tolerance:
        raise ValueError(f'Frame is not sufficiently affine: {error}')
    return matrix, error


def warp_affine(doc, source):
    cols = int(doc.field(source, 'col').text)
    rows = int(doc.field(source, 'row').text)
    xx, yy = np.meshgrid(np.linspace(0, 1, cols + 1), np.linspace(0, 1, rows + 1))
    return affine(np.c_[xx.ravel(), yy.ravel()], points(doc, zero(doc, source)))[0]


def transform(coordinates, matrix):
    return np.c_[coordinates, np.ones(len(coordinates))] @ matrix


def locate(vertices, indices, queries):
    """Locate queries in nearby mesh triangles and return barycentric coordinates."""
    triangles = vertices[indices]
    origin = triangles[:, 0]
    edge_b = triangles[:, 1] - origin
    edge_c = triangles[:, 2] - origin
    determinant = edge_b[:, 0] * edge_c[:, 1] - edge_b[:, 1] * edge_c[:, 0]
    if np.any(abs(determinant) < 1e-10):
        raise ValueError('Degenerate audit triangle')
    tree = cKDTree(triangles.mean(1))
    _, candidates = tree.query(queries, k=min(24, len(triangles)))
    candidates = candidates.reshape(len(queries), -1)
    q = queries[:, None, :] - origin[candidates]
    b = edge_b[candidates]
    c = edge_c[candidates]
    weight_b = (q[:, :, 0] * c[:, :, 1] - q[:, :, 1] * c[:, :, 0]) / determinant[candidates]
    weight_c = (b[:, :, 0] * q[:, :, 1] - b[:, :, 1] * q[:, :, 0]) / determinant[candidates]
    weights = np.stack([1 - weight_b - weight_c, weight_b, weight_c], axis=-1)
    inside = (weights >= -1e-5).all(-1) & (weights <= 1.00001).all(-1)
    selected = (np.arange(len(queries)), inside.argmax(1))
    return candidates[selected], weights[selected], inside.any(1)


def anchor(doc, mesh, location):
    source = doc.source(mesh)
    indices = np.fromstring(doc.field(source, 'indices').text, dtype=int, sep=' ').reshape(-1, 3)
    triangles, weights, hit = locate(points(doc, source), indices, np.array([location]))
    if not hit[0]:
        raise ValueError('Anchor outside real mesh ' + mesh)
    return indices[triangles[0]], weights[0]


def at(mesh, anchor_record):
    indices, weights = anchor_record
    return weights @ mesh[indices]


def parents(doc):
    by_guid = {doc.source_guid(obj).get('uuid'): doc.source_id(obj)
               for obj in doc.sources if 'DeformerSource' in obj.tag}
    return {doc.source_id(obj): by_guid.get(doc.resolve(doc.named(obj, 'targetDeformerGuid', 'CDeformerGuid')).get('uuid'))
            for obj in doc.sources if obj.tag == 'CArtMeshSource' or 'DeformerSource' in obj.tag}


def smooth(value):
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def physics(settings):
    """Construct the standard front, side and rear Cubism pendulum settings."""
    groups = []
    for i, pid in enumerate(('ParamHairFront', 'ParamHairSide', 'ParamHairBack')):
        radii = ((6, 8), (10, 13), (14, 18))[i]
        vertices = [{'Position': {'X': 0, 'Y': 0}, 'Mobility': 0, 'Delay': 0, 'Acceleration': 0, 'Radius': 0}]
        for k, radius in enumerate(radii):
            vertices.append({
                'Position': {'X': 0, 'Y': sum(radii[:k + 1])}, 'Mobility': (.9, .92, .94)[i] - .02 * k,
                'Delay': .85 + .05 * i + .05 * k, 'Acceleration': (1, .85, .7)[i], 'Radius': radius,
            })
        groups.append({
            'Id': 'FreshHair' + str(i + 1),
            'Input': [
                {'Source': {'Target': 'Parameter', 'Id': 'ParamAngleX'}, 'Weight': 45, 'Type': 'X', 'Reflect': False},
                {'Source': {'Target': 'Parameter', 'Id': 'ParamAngleZ'}, 'Weight': 55, 'Type': 'Angle', 'Reflect': False},
            ],
            'Output': [{'Destination': {'Target': 'Parameter', 'Id': pid}, 'VertexIndex': 1 if i == 0 else 2,
                        'Scale': settings['physics_scales'][i], 'Weight': 100, 'Type': 'Angle', 'Reflect': False}],
            'Vertices': vertices,
            'Normalization': {kind: {'Minimum': -10, 'Default': 0, 'Maximum': 10} for kind in ('Position', 'Angle')},
        })
    return {
        'Version': 3,
        'Meta': {
            'PhysicsSettingCount': 3, 'TotalInputCount': 6, 'TotalOutputCount': 3, 'VertexCount': 9, 'Fps': 60,
            'EffectiveForces': {'Gravity': {'X': 0, 'Y': -1}, 'Wind': {'X': 0, 'Y': 0}},
            'PhysicsDictionary': [{'Id': group['Id'], 'Name': group['Output'][0]['Destination']['Id']} for group in groups],
        },
        'PhysicsSettings': groups,
    }
