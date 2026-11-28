"""Render comparable neutral, displaced and single-layer witnesses from a layout or its PSD."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw
from psd_tools import PSDImage

from psd_workflow import read, sha, write


def evidence(layout_path, spec_path, output, psd=None):
    layout, spec = read(layout_path), read(spec_path)
    if sha(layout["source"]) != layout["source_sha256"]:
        raise ValueError("Source artwork has changed")
    source = Image.open(layout["source"]).convert("RGB")
    scale = layout["grid"]["scale"]
    origin = layout["grid"]["translation"]
    inputs = {}
    if psd:
        doc = PSDImage.open(psd)
        actual = [x for x in doc.descendants() if not x.is_group()]
        if [x.name for x in actual] != [row["slot"] for row in layout["layers"]]:
            raise ValueError("PSD layer order differs from the reviewed layout")
        for layer in actual:
            inputs[layer.name] = (layer.topil().convert("RGBA"), (layer.left, layer.top), layer.is_visible())
    else:
        for row in layout["layers"]:
            if sha(row["tile"]) != row["tile_sha256"]:
                raise ValueError("Changed tile " + row["slot"])
            inputs[row["slot"]] = (Image.open(row["tile"]).convert("RGBA"), row["xy"], row.get("visible", True))
    width, height = spec["panel"]
    cols = spec["columns"]
    sheet = Image.new("RGB", (cols*(width+6), (height+28)*((len(spec["panels"])+cols-1)//cols)), "#eeeff1")
    draw = ImageDraw.Draw(sheet)
    for i, panel in enumerate(spec["panels"]):
        x0, y0, x1, y1 = panel["source_box"]
        zoom = min(width/(x1-x0), height/(y1-y0))
        size = (max(1,round((x1-x0)*zoom)), max(1,round((y1-y0)*zoom)))
        if panel.get("original"):
            img = source.crop((x0,y0,x1,y1)).resize(size, Image.Resampling.LANCZOS)
        else:
            img = Image.new("RGBA", size, panel.get("matte", "#f3f2ee"))
            for key, (texture, (x,y), visible) in inputs.items():
                if ("only" in panel and key not in panel["only"]) or key in panel.get("hide",[]):
                    continue
                if not visible and key not in panel.get("show",[]):
                    continue
                dx, dy = panel.get("move",{}).get(key, [0, 0])
                left = (x0-dx)*scale + origin[0]-x
                top = (y0-dy)*scale + origin[1]-y
                if left >= texture.width or top >= texture.height or left+(x1-x0)*scale<=0 or top+(y1-y0)*scale<=0:
                    continue
                transform = (scale/zoom,0,left,0,scale/zoom,top)
                img.alpha_composite(texture.transform(size, Image.Transform.AFFINE, transform, Image.Resampling.BICUBIC))
        px, py=(i%cols)*(width+6), (i//cols)*(height+28)
        sheet.paste(img.convert("RGB"), (px+(width-size[0])//2, py+(height-size[1])//2))
        draw.text((px+4,py+height+5),panel["label"],fill="#242830")
    sheet.save(output)
    write(output.with_suffix(".evidence.json"),{"source":str(psd or layout_path),
          "source_sha256":sha(psd or layout_path),"layout_sha256":sha(layout_path),"witnesses":spec["panels"],
          "sheet_sha256":sha(output),"method":"real registered RGBA crops, per-layer visibility and measured offsets"})
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("layout",type=Path)
    p.add_argument("spec",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--psd",type=Path)
    a = p.parse_args()
    print(evidence(a.layout,a.spec,a.output,a.psd))
