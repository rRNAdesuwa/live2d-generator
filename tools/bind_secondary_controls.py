"""Bind registered frontal features and indexed expressions to their own editable Cubism controls."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label

from cubism_attachment import locate, parents, points, smooth, transform
from cubism_authoring_ops import install_single_form
from cubism_compact_mesh import apply as compact
from cubism_doc_api import ModelDocument
from cubism_verify_source_layers import image_mapping
from frozen_docs import verify_frozen_docs
from indexed_expression_parts import import_size, selected_parts
from library_assets import SLOTS
from psd_workflow import sha, write


OPEN = (0., .06, 1 / 3, 2 / 3, 1.)
DIRECTION = (-1., 0., 1.)
SWITCH = (0., .499, .5, 1.)
MOUTH = (0., .049, .05, .1, .35, .65, 1.)


def default(doc, pid):
    return float(doc.field(doc.parameters[pid], "defaultValue").text)


def default_key(doc, axis, keys):
    value = default(doc, axis)
    exact = [key for key in keys if np.isclose(key, value, atol=1e-7, rtol=0)]
    if len(exact) != 1:
        raise ValueError(f"{axis} needs a rest key at {value:g} before binding another control")
    return exact[0]


def axes_of(forms):
    return {axis: sorted({keys[axis] for keys, _ in forms}) for axis in forms[0][0]}


def rest_form(doc, source):
    forms = doc.forms(source)
    axes = axes_of(forms)
    key = {pid: default_key(doc, pid, values) for pid, values in axes.items()}
    return next(f for k, f in forms if k == key)


def ensure_axis(doc, pid, low, high, name):
    if pid not in doc.parameters:
        doc.apply({"op": "create_parameter", "parameter": pid, "name": name,
            "minValue": low, "maxValue": high, "defaultValue": 0, "template": "ParamCheek"})


class Mesh:
    def __init__(self, doc, identifier, pictures):
        self.doc = doc
        self.id = identifier
        self.obj = doc.source(identifier)
        self.xy = points(doc, self.obj)
        self.form = rest_form(doc, self.obj)
        self.local = points(doc, self.form)
        self.order = int(doc.resolve(doc.named(self.form, "drawOrder")).text)
        self.map = np.linalg.lstsq(np.c_[self.xy, np.ones(len(self.xy))], self.local, rcond=None)[0]
        if np.linalg.matrix_rank(self.map[:2]) != 2:
            raise ValueError("No two-dimensional rest registration for " + identifier)
        info = pictures[identifier]
        m00, m01, tx, m10, m11, ty = info["placement"]
        if (m00, m01, m10, m11) != (1., 0., 0., 1.) or (tx, ty) != (int(tx), int(ty)):
            raise ValueError("Use the registered native source artwork for " + identifier)
        if info["optional_placement"] != [1., 0., 0., 0., 1., 0.]:
            raise ValueError("Read the original registration before binding " + identifier)
        left, top = np.floor(self.xy.min(0)).astype(int)
        right, bottom = np.ceil(self.xy.max(0)).astype(int)
        self.origin = np.array([left, top])
        self.image = np.asarray(info["image"].crop((left-int(tx), top-int(ty), right-int(tx), bottom-int(ty))))
        alpha = self.image[:, :, 3]
        # Ignore SeeThrough's almost transparent padding when measuring real material.
        visible = alpha >= max(16, round(float(alpha.max()) * .28))
        y, x = np.nonzero(visible)
        if not len(x):
            raise ValueError("No visible source material for " + identifier)
        self.pixels = np.column_stack((x, y)) + self.origin + .5
        self.low = self.pixels.min(0)
        self.high = self.pixels.max(0)
        self.size = np.maximum(1., self.high - self.low)
        self.center = np.average(self.pixels, axis=0, weights=alpha[y, x])

    def register(self, xy):
        """Map PSD coordinates into this mesh's current parent, respecting nonlinear neutral faces."""
        triangles = np.fromstring(self.doc.field(self.obj, "indices").text, sep=" ", dtype=int).reshape(-1, 3)
        selected, weights, hit = locate(self.xy, triangles, xy)
        result = transform(xy, self.map)
        if np.any(hit):
            result[hit] = np.einsum("ij,ijk->ik", weights[hit], self.local[triangles[selected[hit]]])
        return result

    def offsets(self, delta):
        return delta @ self.map[:2]


def grid(doc, obj, controls, build):
    """Compose authored keys with all pre-existing, independent direct mesh inputs."""
    old = doc.forms(obj)
    existing = axes_of(old)
    retained = {k: v for k, v in existing.items() if k not in controls}
    neutral = {k: default_key(doc, k, v) for k, v in existing.items() if k in controls}
    axes = {**retained, **controls}
    if not axes:
        raise ValueError("A control requires at least one parameter")
    cells = []
    for keys, form in old:
        if any(keys[k] != v for k, v in neutral.items()):
            continue
        for values in product(*controls.values()):
            pose = dict(zip(controls, values))
            result = build(pose, form)
            if "positions" in result:
                result["positions"] = result["positions"].tolist()
            cells.append({"parameters": {**{k: keys[k] for k in retained}, **pose},
                          "template_parameters": keys, **result})
    doc.apply({"op": "set_keyform_grid", "target": doc.source_id(obj),
               "space": "parent_local", "keys": axes, "forms": cells})


def ancestry(graph, node):
    while graph.get(node):
        node = graph[node]
        yield node


def inherited(doc, graph, identifier):
    return {k for node in ancestry(graph, identifier) for k in doc.forms(doc.source(node))[0][0]}


def remove_axes(doc, obj, owned):
    forms = doc.forms(obj)
    existing = axes_of(forms)
    removed = {k: default_key(doc, k, v) for k, v in existing.items() if k in owned}
    if not removed:
        return
    kept = {k: v for k, v in existing.items() if k not in owned}
    if not kept:
        install_single_form(doc, obj, rest_form(doc, obj))
        doc.refresh_index()
        return
    cells = [{"parameters": {k: values[k] for k in kept}, "template_parameters": values}
             for values, _ in forms if all(values[k] == v for k, v in removed.items())]
    doc.apply({"op": "set_keyform_grid", "target": doc.source_id(obj), "keys": kept, "forms": cells})


def own_local_controls(doc, graph, pictures, ids, owned):
    """Keep head-turn and gaze shapes while replacing the previous local expression exactly once."""
    targets = set(ids)
    nodes = {ancestor for name in targets for ancestor in ancestry(graph, name)}
    for node in nodes:
        obj = doc.source(node)
        if not (set(doc.forms(obj)[0][0]) & owned):
            continue
        dependants = {name for name in pictures if node in ancestry(graph, name)}
        if not dependants.issubset(targets):
            raise ValueError(f"{node} also moves {sorted(dependants-targets)}. Separate its expression inputs before binding.")
        remove_axes(doc, obj, owned)


def attach(doc, obj, reference, graph):
    parent = graph[reference.id]
    if not parent:
        raise ValueError("Attach the native face and eyes to their registered head branch before binding controls")
    doc.set_ref(doc.named(obj, "targetDeformerGuid", "CDeformerGuid"), doc.source_guid(doc.source(parent)))
    graph[doc.source_id(obj)] = parent


def clip(doc, mesh, mask):
    doc.apply({"op": "set_clipping", "target": mesh, "masks": [mask]})


def source_assets(doc, pictures):
    canvas = next(c for c in doc.root.iter("CImageCanvas") if not c.get("xs.ref"))
    dimensions = [int(doc.field(canvas, k).text) for k in ("pixelWidth", "pixelHeight")]
    assets = selected_parts()
    for name, item in assets.items():
        if name not in pictures:
            raise ValueError("Start from prepare_front with indexed expressions; missing " + name)
        with Image.open(item["png"]) as source:
            artwork = source.convert("RGBA")
        size = import_size(dimensions, artwork.size)
        item["import_scale"] = np.array(size) / artwork.size
        img = artwork if size == artwork.size else artwork.resize(size, Image.Resampling.LANCZOS)
        box = img.getchannel("A").getbbox()
        actual = pictures[name]
        # Fully transparent RGB is immaterial; all visible source texels must come from the indexed asset.
        expected = np.asarray(img.crop(box))
        found = np.asarray(actual["image"])
        if (found.shape != expected.shape or (actual["placement"][2], actual["placement"][5]) != box[:2]
                or not np.array_equal(expected[:, :, 3], found[:, :, 3])
                or not np.array_equal(expected[expected[:, :, 3] > 0], found[expected[:, :, 3] > 0])):
            raise ValueError("Embedded artwork differs from the registered library image: " + name)
    return assets


def add_gaze(doc, graph, mesh, white):
    axes = [k for k in ("ParamEyeBallX", "ParamEyeBallY") if k not in inherited(doc, graph, mesh.id)]
    if not axes:
        return
    parent = graph[mesh.id]
    low = mesh.local.min(0)
    size = np.ptp(mesh.local, axis=0)
    name = "IndexedGaze_" + mesh.id.split("_")[-1]
    doc.apply({"op": "create_warp", "id": name, "parent": parent,
        "rect": [*(low - .5*size), *(2.*size)], "bezier": [1, 1], "divisions": [4, 4]})
    doc.apply({"op": "reparent_preserve", "target": mesh.id, "parent": name})
    graph[mesh.id] = name
    graph[name] = parent
    warp = doc.source(name)
    def shape(pose, old):
        shift = np.array([pose.get("ParamEyeBallX", 0)*white.size[0]*.12,
                          -pose.get("ParamEyeBallY", 0)*white.size[1]*.11])
        return {"positions": points(doc, old) + mesh.offsets(shift)}
    grid(doc, warp, {pid: DIRECTION for pid in axes}, shape)


def eye_profile(white, xy):
    x, y = white.pixels.T
    columns = np.unique(x)
    upper = np.interp(xy[:, 0], columns, [y[x == k].min() for k in columns])
    lower = np.interp(xy[:, 0], columns, [y[x == k].max() for k in columns])
    half = max(.5, np.ptp(columns)/2)
    u = np.clip((xy[:, 0] - (columns[0]+columns[-1])/2) / half, -1, 1)
    return upper, lower, u


def pupil_center(mesh):
    rgba = mesh.image
    y, x = np.indices(rgba.shape[:2])
    coords = np.stack((x+.5+mesh.origin[0], y+.5+mesh.origin[1]), axis=-1)
    inner = np.sum(((coords-mesh.center)/(mesh.size*.36))**2, axis=2) < 1
    inner &= rgba[:, :, 3] >= max(32, .45*rgba[:, :, 3].max())
    if not inner.any():
        raise ValueError("No visible central iris in " + mesh.id)
    light = rgba[:, :, :3] @ np.array([.2126, .7152, .0722])
    components, n = label(inner & (light <= np.quantile(light[inner], .22)))
    group = max(range(1, n+1), key=lambda k: np.count_nonzero(components == k))
    chosen = coords[components == group]
    center = chosen.mean(0)
    radius = .90*np.minimum(center-mesh.low, mesh.high-center)
    if min(radius) < 1:
        raise ValueError("Pupil core has no intact outer iris in " + mesh.id)
    return center, radius


def bind_eye(doc, pictures, assets, graph, side, short):
    pid = "ParamEye" + short + "Open"
    smile = "ParamEye" + short + "Smile"
    white_id, lash_id, iris_id = ("Native_"+kind+"_"+side for kind in ("eye_white", "lash", "iris"))
    own_local_controls(doc, graph, pictures, [white_id, lash_id, iris_id, "Indexed_spiral_"+short], {pid, smile})
    white = Mesh(doc, white_id, pictures)
    for identifier in (white_id, lash_id):
        mesh = white if identifier == white_id else Mesh(doc, identifier, pictures)
        xy = mesh.xy
        top, bottom, u = eye_profile(white, xy)
        height = np.maximum(bottom-top, .07*white.size[1])
        middle = 1-u**2
        # The ordinary closed lash dips toward the middle in image coordinates.
        # The smiling lash rises there. The corner-to-corner baseline retains the source tilt.
        edges = np.array([white.low, white.high])
        edge_top, edge_bottom, _ = eye_profile(white, edges)
        baseline = np.interp(u, [-1, 1], (edge_top+edge_bottom)/2)
        def shape(pose, old):
            o, s = pose[pid], pose[smile]
            closed = baseline + (.27-.54*s)*white.size[1]*middle
            lower = o*(bottom - s*middle*white.size[1]*.22) + (1-o)*closed
            aperture = max(o, .019)*(1-.20*s*middle)
            upper = lower-height*aperture
            y = xy[:, 1]
            after = np.where(y < top, upper + (y-top)*(.85+.15*o),
                             np.where(y > bottom, lower + (y-bottom)*(.85+.15*o), upper+(y-top)*aperture))
            delta = np.column_stack((np.zeros_like(y), after-y))
            result = {"positions": points(doc, old) + mesh.offsets(delta)}
            if o == 1 and s == 0:
                result["positions"] = points(doc, old)
            if identifier == white_id:
                result["opacity"] = float(o > 0)
            return result
        grid(doc, mesh.obj, {pid: OPEN, smile: [0., 1.]}, shape)
    iris = Mesh(doc, iris_id, pictures)
    remove_axes(doc, iris.obj, {"ParamEyeBallX", "ParamEyeBallY"})
    if len(iris.xy) < 100:
        # Coarse static models imported by an existing caller can be upgraded
        # here while their source UV and original parent mapping are still affine.
        compact(doc, {"target": iris.id, "rect": [*iris.xy.min(0), *np.ptp(iris.xy, axis=0)],
                      "divisions": [20, 20]}, parent_tolerance=1.e-5)
        iris = Mesh(doc, iris_id, pictures)
    add_gaze(doc, graph, iris, white)
    iris = Mesh(doc, iris_id, pictures)
    center, radius = pupil_center(iris)
    radial = np.linalg.norm((iris.xy-center)/radius, axis=1)
    core = .55
    contracted = np.where(radial <= core, .43*radial, np.where(radial < 1, .43*core +
                          (radial-core)*(1-.43*core)/(1-core), radial))
    scale = np.divide(contracted, radial, out=np.ones_like(radial), where=radial > 1.e-9)
    pupil_delta = (iris.xy-center)*(scale-1)[:, None]
    if np.linalg.norm(pupil_delta, axis=1).max() < .1:
        raise ValueError("The iris mesh lacks vertices inside its native pupil; use the prepared dense eye mesh")
    def iris_shape(pose, old):
        return {"positions": points(doc, old) + pose["ParamPupilSmall"]*iris.offsets(pupil_delta),
                "opacity": float(pose[pid] > 0 and pose["ParamEyeSpiral"] < .5)}
    grid(doc, iris.obj, {pid: [0., .06, 1.], "ParamEyeSpiral": SWITCH, "ParamPupilSmall": [0., 1.]}, iris_shape)
    clip(doc, iris_id, white_id)
    spiral_id = "Indexed_spiral_" + short
    obj = doc.source(spiral_id)
    attach(doc, obj, iris, graph)
    asset = assets[spiral_id]
    raw = points(doc, obj)/asset["import_scale"]
    target = (raw-asset["anchor"])*(min(iris.size)*.48/asset["radius"]) + iris.center
    pos = iris.register(target)
    grid(doc, obj, {pid: [0., .06, 1.], "ParamEyeSpiral": SWITCH},
         lambda p, f: {"positions": pos, "opacity": float(p[pid] > 0 and p["ParamEyeSpiral"] >= .5),
                        "draw_order": iris.order+1})
    clip(doc, spiral_id, white_id)
    return {"side": side, "pupil": center.tolist(), "fixed_radius": radius.tolist(), "width": iris.size[0],
            "center": iris.center.tolist(), "eye_width": white.size[0], "bottom": white.high[1]}


def bind_brow(doc, pictures, graph, side, short):
    mesh = Mesh(doc, "Native_brow_"+side, pictures)
    base = "ParamBrow"+short
    keys = {base+k: DIRECTION for k in ("X", "Y", "Angle", "Form") if base+k not in inherited(doc, graph, mesh.id)}
    if not keys:
        return
    offset = mesh.xy-mesh.center
    u = np.clip((mesh.xy[:, 0]-mesh.low[0])/mesh.size[0], 0., 1.)
    side_sign = 1 if short == "L" else -1
    def shape(p, old):
        theta = np.radians(9*p.get(base+"Angle", 0)*side_sign)
        rotation = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
        shift = offset @ rotation - offset
        shift[:, 0] += p.get(base+"X", 0)*mesh.size[0]*.095
        shift[:, 1] -= p.get(base+"Y", 0)*mesh.size[0]*.085
        shift[:, 1] -= p.get(base+"Form", 0)*mesh.size[0]*.095*4*u*(1-u)
        return {"positions": points(doc, old) + mesh.offsets(shift)}
    grid(doc, mesh.obj, keys, shape)


def bind_cheeks(doc, pictures, assets, graph, eyes, lips):
    face = Mesh(doc, "Native_face", pictures)
    for eye, short, sign in zip(eyes, ("L", "R"), (1, -1)):
        name = "Indexed_cheek_blush_" + short
        obj, asset = doc.source(name), assets[name]
        xy = points(doc, obj) / asset["import_scale"]
        center = [eye["center"][0] + sign*.12*eye["eye_width"], eye["bottom"] + .38*(lips.center[1]-eye["bottom"])]
        width = np.ptp(xy[:, 0])
        target = (xy-asset["anchor"])*(.73*eye["eye_width"]/width) + center
        pos = face.register(target)
        attach(doc, obj, face, graph)
        grid(doc, obj, {"ParamCheek": [0., 1.]},
            lambda p, f: {"positions": pos, "opacity": .78*p["ParamCheek"], "draw_order": face.order+2})
        clip(doc, name, face.id)


def bind_mouth(doc, pictures, assets, graph, eyes):
    own_local_controls(doc, graph, pictures, ["Native_mouth", *("Indexed_"+k for k in SLOTS)],
                       {"ParamMouthOpenY", "ParamMouthForm"})
    mesh = Mesh(doc, "Native_mouth", pictures)
    face = Mesh(doc, "Native_face", pictures)
    eye_spacing = abs(eyes[0]["center"][0]-eyes[1]["center"][0])
    width = max(mesh.size[0], .39*eye_spacing)
    height = width*.42
    near = mesh.size[0]
    openings = np.array(MOUTH)
    widths = [.96*near, near, near, 1.06*near, max(1.07*near,.64*width), max(1.08*near,.83*width), width]
    heights = [.22, .35, .35, max(.9,.08*height), .32*height, .67*height, height]
    keys = {"ParamMouthOpenY": MOUTH, "ParamMouthForm": DIRECTION}
    def line(p, old):
        form = p["ParamMouthForm"]
        delta = mesh.xy-mesh.center
        relative = np.clip(abs(delta[:, 0])/max(1., mesh.size[0]*.5), 0, 1.3)
        motion = np.column_stack((.16*form*delta[:, 0], -.07*width*form*relative**1.7))
        return {"positions": points(doc, old) + mesh.offsets(motion), "opacity": float(p["ParamMouthOpenY"] < .05)}
    grid(doc, mesh.obj, keys, line)
    for offset, slot in enumerate(SLOTS):
        name = "Indexed_" + slot
        obj, asset = doc.source(name), assets[name]
        raw = points(doc, obj)/asset["import_scale"]
        relative = raw-asset["anchor"]
        attach(doc, obj, mesh, graph)
        def shape(p, old):
            o, f = p["ParamMouthOpenY"], p["ParamMouthForm"]
            w = np.interp(o, openings, widths)*(1+.16*f)
            h = np.interp(o, openings, heights)
            moved = relative*[w/asset["width"], h/asset["height"]]
            norm = np.minimum(1.3, abs(relative[:, 0])/(asset["width"]/2))
            moved[:, 1] -= f*.07*width*norm**1.7
            return {"positions": mesh.register(moved + mesh.center), "opacity": 1.,
                    "draw_order": (mesh.order+1 if o >= .05 else face.order-10) + offset}
        grid(doc, obj, keys, shape)
        if slot in ("tongue", "teeth_upper"):
            clip(doc, name, "Indexed_mouth_inner")
    return mesh


def bind_hair(doc, pictures):
    mesh = Mesh(doc, "Native_hair_front", pictures)
    t = smooth(((mesh.xy[:, 1]-mesh.low[1])/mesh.size[1]-.34)/.66)
    u = np.clip((mesh.xy[:, 0]-mesh.low[0])/mesh.size[0]*2-1, -1., 1.)
    sides = smooth((np.abs(u)-.42)/.48)
    def shape(p, old):
        front, side = p["ParamHairFront"], p["ParamHairSide"]
        dx = t*mesh.size[0]*(.017*front*(1-.7*sides) + .022*side*sides)
        dy = t*mesh.size[1]*(.003*front*u - .006*side*sides*u)
        return {"positions": points(doc, old) + mesh.offsets(np.c_[dx, dy])}
    grid(doc, mesh.obj, {"ParamHairFront": DIRECTION, "ParamHairSide": DIRECTION}, shape)


def bind_limbs_and_cloth(doc, pictures, graph):
    for side, short in (("LEFT", "L"), ("RIGHT", "R")):
        for slot, pid in (("legwear", "ParamLeg"+short), ("handwear", "ParamArm"+short)):
            name = "Native_"+slot+"_"+side
            if name not in pictures:
                continue
            mesh = Mesh(doc, name, pictures)
            if pid in inherited(doc, graph, name):
                continue
            ensure_axis(doc, pid, -1, 1, ("腿部轻摆 " if slot == "legwear" else "手臂轻摆 ")+short)
            t = np.clip((mesh.xy[:, 1]-mesh.low[1])/mesh.size[1], 0, 1)
            if slot == "legwear":
                # Both hip and ankle retain their position, with a small bend at the knee.
                bend = mesh.size[1]*.012*np.sin(np.pi*t)**2
                shift = np.column_stack((bend, -.035*bend))
            else:
                pivot = mesh.pixels[mesh.pixels[:, 1] <= mesh.low[1]+.06*mesh.size[1]].mean(0)
                delta = mesh.xy-pivot
                shift = np.column_stack((-delta[:, 1], delta[:, 0]))*np.radians(2.5)
            grid(doc, mesh.obj, {pid: DIRECTION},
                 lambda p, f: {"positions": points(doc, f) + p[pid]*mesh.offsets(shift)})
    skirts = [k for k in ("Native_skirt_front", "Native_skirt_back") if k in pictures]
    for ident in skirts or ["Native_topwear"]:
        mesh = Mesh(doc, ident, pictures)
        if "ParamClothSway" in inherited(doc, graph, ident):
            continue
        ensure_axis(doc, "ParamClothSway", -1, 1, "衣摆")
        t = smooth(((mesh.xy[:, 1]-mesh.low[1])/mesh.size[1]-.27)/.73)
        dx = mesh.size[0]*.014*t
        u = np.clip((mesh.xy[:, 0]-mesh.center[0])/mesh.size[0]*2., -1, 1)
        shift = np.column_stack((dx, dx*.18*u))
        grid(doc, mesh.obj, {"ParamClothSway": DIRECTION},
             lambda p, f: {"positions": points(doc, f) + p["ParamClothSway"]*mesh.offsets(shift)})


def bind(source, output, *, eyes_only=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    snapshot = verify_frozen_docs()
    original = sha(source)
    doc = ModelDocument(source)
    pictures = image_mapping(doc)
    assets = source_assets(doc, pictures)
    graph = parents(doc)
    for pid, name in (("ParamPupilSmall", "瞳孔缩小"), ("ParamEyeSpiral", "圈圈眼")):
        ensure_axis(doc, pid, 0, 1, name)
    eyes = []
    for side, short in (("LEFT", "L"), ("RIGHT", "R")):
        eyes.append(bind_eye(doc, pictures, assets, graph, side, short))
        bind_brow(doc, pictures, graph, side, short)
    if not eyes_only:
        lips = bind_mouth(doc, pictures, assets, graph, eyes)
        bind_cheeks(doc, pictures, assets, graph, eyes, lips)
        bind_hair(doc, pictures)
        bind_limbs_and_cloth(doc, pictures, graph)
    output.mkdir(parents=True, exist_ok=False)
    model = output/"Controls.cmo3"
    doc.write_new(model)
    if original != sha(source) or snapshot != verify_frozen_docs():
        raise ValueError("The source or frozen instructions changed during the control stage")
    receipt = output/"binding.json"
    write(receipt, {"source_sha256": original, "model_sha256": sha(model), "frozen": snapshot["bundle_sha256"],
        "scope": "eyes_and_brows" if eyes_only else "all_secondary_controls",
        "measured_eyes": eyes, "library": {k: {"id": a["asset_id"], "sha256": a["sha256"]} for k, a in assets.items()},
        "status": "authored_pending_official_sdk_review"})
    return {"model": str(model), "receipt": str(receipt)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eyes-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(bind(args.source, args.output, eyes_only=args.eyes_only), ensure_ascii=False))
