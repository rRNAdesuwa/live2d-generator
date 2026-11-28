"""Import a verified portrait PSD and register editable facial and full-body materials."""
import argparse
import gc
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from psd_tools import PSDImage
from psd_tools.constants import Compression, Tag

from cubism_compact_mesh import apply as compact
from cubism_doc_api import ModelDocument
from frozen_docs import verify_frozen_docs
from indexed_expression_parts import selected_parts
from psd_workflow import read, sha, write


def prepare(project, manifest_path, review_path, target):
    project, target = project.resolve(), target.resolve()
    manifest, review = read(manifest_path), read(review_path)
    psd = Path(manifest["psd"])
    layout_path = Path(manifest["layout"])
    freeze = verify_frozen_docs()
    if (target.parent != project / "rigging" or not target.name.startswith("native_autoface_")
            or sha(psd) != manifest["psd_sha256"] or layout_path.parent.parent != project / "processed"
            or sha(layout_path) != manifest["layout_sha256"] or manifest["frozen"] != freeze
            or review["psd_sha256"] != sha(psd) or not review["pass_for_rig"]
            or sha(review["annotation"]) != review["annotation_sha256"]):
        raise ValueError("Model import requires this project's visually approved PSD and its actual readback")
    layout = read(layout_path)
    target.mkdir(parents=True, exist_ok=True)
    materials_file = target / "materials.json"
    if materials_file.exists():
        raise FileExistsError("Prepared model is already registered")
    original = PSDImage.open(psd)
    recorded = [layer for layer in original.descendants() if not layer.is_group()]
    if [layer.name for layer in recorded] != [r["slot"] for r in layout["layers"]]:
        raise ValueError("Unexpected source PSD order")
    # Cubism imports only visible raster layers. Its staging copy uses the actual
    # reopened PSD for every character texel. Library art is imported losslessly,
    # with its full 512px reference grid, then fitted in the editable meshes.
    stage_path = target / "source_for_cubism.psd"
    stage = PSDImage.new(mode="RGBA", size=original.size) if not stage_path.exists() else None
    particles = selected_parts()
    rows, library, parts = [], [], {}
    for layer, item in zip(recorded, layout["layers"]):
        name = layer.name
        pic = layer.topil().convert("RGBA")
        if layer.has_mask() or layer.opacity != 255 or layer.is_visible() != item.get("visible",True):
            raise ValueError("Unexpected transparency in " + name)
        xy = [layer.left, layer.top]
        if xy != item["xy"] or list(pic.size) != item["size"]:
            raise ValueError("Unexpected placement in " + name)
        expected = np.array(Image.open(item["tile"]).convert("RGBA"))
        actual = np.array(pic)
        live = expected[:,:,3] > 0
        if not np.array_equal(actual[:,:,3],expected[:,:,3]) or not np.array_equal(actual[live],expected[live]):
            raise ValueError("PSD texture no longer matches the reviewed layer " + name)
        picture_source = str(psd)
        pixel_sha = item["tile_sha256"]
        asset = particles.get(name)
        if asset:
            if asset["sha256"] != item["library_sha256"] or layer.is_visible():
                raise ValueError("Unexpected indexed material " + name)
            raw = Image.open(asset["png"]).convert("RGBA")
            box = raw.getchannel("A").getbbox()
            pic, xy = raw.crop(box), list(box[:2])
            picture_source, pixel_sha = str(asset["png"]), asset["sha256"]
        if stage is not None:
            flat = stage.create_pixel_layer(pic, name=name, left=xy[0], top=xy[1], compression=Compression.RLE)
            if flat.has_mask():
                flat.remove_mask()
        part = item["part"]
        semantic = name[7:] if name.startswith("Native_") else item["slot"]
        if semantic.endswith(("_LEFT","_RIGHT")):
            semantic = semantic.rsplit("_",1)[0]
        r = {"artmesh_id":name, "slot":semantic, "part":part, "source":picture_source,
             "image_sha256":pixel_sha,"draw_order":item["draw_order"],"pose":"center_level",
             "mesh_rect":[*xy,*pic.size],"source_kind":"prepared_generic_asset" if asset else "registered_native_PSD"}
        if asset:
            r.update(asset_id=asset["asset_id"],source_placement=item["source_placement"])
        (library if asset else rows).append(r)
        parts.setdefault(part,[]).append(name)
    if stage is not None:
        stage.tagged_blocks.set_data(Tag.SAVING_MERGED_TRANSPARENCY)
        stage.save(stage_path)
    canvas = list(original.size)
    del stage, original, recorded
    gc.collect()
    model_import = target / "import/FrontImported.cmo3"
    if not model_import.exists():
        root = project.parents[1]
        call = [sys.executable, "-B", str(root/"tools/cubism_bootstrap.py"),str(stage_path),
                "--output-dir",str(target/"import"),"--name","FrontImported","--root-prefix","NativeFrontRoot",
                "--atlas-size","4096","--heap-gb","8","--timeout-seconds","900","--no-auto-mesh"]
        with (target/"native_import.log").open("x",encoding="utf-8") as log:
            subprocess.run(call,cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
    doc = ModelDocument(model_import)
    for part in parts:
        doc.apply({"op":"create_part","id":"Part_"+part,"name":part,"parent":"__RootPart__"})
    for r in [*rows,*library]:
        name, rect = r["artmesh_id"], r["mesh_rect"]
        if r["slot"] == "iris":
            divisions = [20,20]
        elif r["slot"] in ("brow","eye_white","lash"):
            divisions = [18,8]
        else:
            divisions = [max(2,min(32,math.ceil(length/24))) for length in rect[2:]]
        compact(doc,{"target":name,"rect":rect,"divisions":divisions})
        doc.apply({"op":"set_parent_part","target":name,"parent":"Part_"+r["part"]})
        doc.apply({"op":"set_draw_order","target":name,"parameters":{},"value":r["draw_order"]})
        if r.get("asset_id"):
            doc.apply({"op":"set_key_opacity","target":name,"parameters":{},"value":0.})
    for side in ("LEFT","RIGHT"):
        doc.apply({"op":"set_clipping","target":"Native_iris_"+side,"masks":["Native_eye_white_"+side]})
    for pid in ("ParamAngleX","ParamAngleY"):
        doc.apply({"op":"set_parameter","parameter":pid,"values":{"minValue":-30,"maxValue":30,"defaultValue":0}})
    model=target/"NativeFrontPrepared.cmo3"
    doc.write_new(model)
    write(materials_file,{"schema":"native-autoface-input/1","frozen_snapshot":freeze,
          "model":str(model),"model_sha256":sha(model),"working_psd":str(psd),"working_psd_sha256":sha(psd),
          "import_psd":str(stage_path),"import_psd_sha256":sha(stage_path),
          "visual_approval":str(review_path),"visual_approval_sha256":sha(review_path),
          "layers":rows,"parts":parts,"indexed_expression_parts":library,"canvas":canvas,
          "poses":[{"id":"center_level","yaw":0,"pitch":0}],"source_pixels_modified":False})
    print(model,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("project","manifest","review","target"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    prepare(a.project,a.manifest,a.review,a.target)
