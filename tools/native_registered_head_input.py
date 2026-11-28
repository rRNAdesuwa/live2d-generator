"""Run the pinned SeeThrough CLI with a measured source crop for the head group."""

import argparse
import ast
import gc
import hashlib
import inspect
import json
import runpy
import sys
from functools import wraps
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def measured_crop(spec, source):
    record = json.loads(spec.read_bytes())
    with Image.open(source) as original:
        width, height = original.size
    box = record["crop_source_xyxy"]
    if (record["source_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest() or
            len(box) != 4 or not all(type(n) is int for n in box) or
            not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)):
        raise ValueError("Registered head crop does not match this drawing")
    return tuple(box)


def install_crop(module, box):
    # The native v3 pipeline nests its head-crop helper inside apply_layerdiff.
    # Retain its original group calls, RNG progression and native-to-body mapping.
    fn = module.apply_layerdiff
    lines,start=inspect.getsourcelines(fn)
    tree = ast.parse("".join(lines))
    [inner] = [node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name=="_crop_head"]
    if [arg.arg for arg in inner.args.args] != ["img","xywh"]:
        raise ValueError("The pinned native head input interface changed")
    x0,y0,x1,y1=box
    inner.body=ast.parse(f"return img[{y0}:{y1}, {x0}:{x1}], ({x0},{y0},{x1},{y1})").body
    ast.increment_lineno(ast.fix_missing_locations(tree),start-1)
    exec(compile(tree,inspect.getsourcefile(fn),"exec"),module.__dict__)


def release_unused_cuda(module, stage):
    # The body decoder reserves buffers for 13 layers before the 11-layer head
    # pass. Unused buffers take up dedicated memory on this Windows GPU.
    cuda=module.torch.cuda
    retained=cuda.memory_reserved()
    gc.collect()
    cuda.empty_cache()
    print(f"{stage}: allocator reserve {retained//1048576} -> {cuda.memory_reserved()//1048576} MiB",flush=True)


def install_stage_cleanup(module):
    pipeline=module.KDiffusionStableDiffusionXLPipeline
    generate=pipeline.__call__
    @wraps(generate)
    def run_group(instance,*args,**kwargs):
        if kwargs.get("group_index")==1:
            release_unused_cuda(module,"before native head")
        return generate(instance,*args,**kwargs)
    pipeline.__call__=run_group

    estimate_depth=module.apply_marigold
    @wraps(estimate_depth)
    def run_depth(*args,**kwargs):
        # The official depth model reads the finished RGBA files from disk.
        module.layerdiff_pipeline=None
        release_unused_cuda(module,"before native depth")
        return estimate_depth(*args,**kwargs)
    module.apply_marigold=run_depth


def main():
    cli=argparse.ArgumentParser(add_help=False)
    cli.add_argument("--registered-crop",type=Path,required=True)
    known,upstream=cli.parse_known_args()
    source=Path(upstream[upstream.index("--srcp")+1]).resolve()
    box=measured_crop(known.registered_crop,source)
    from utils import inference_utils
    install_crop(inference_utils,box)
    install_stage_cleanup(inference_utils)
    script=ROOT/"vendor/see-through/inference/scripts/inference_psd.py"
    sys.argv=[str(script),*upstream]
    runpy.run_path(str(script),run_name="__main__")


if __name__=="__main__":
    main()
