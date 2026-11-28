"""Place native body and face textures on one portrait grid without shrinking the face."""
import math

from PIL import Image


def portrait_grid(source_size, head_transform):
    scale = head_transform["scale"]
    # Shift the common origin by less than half a pixel so native face texels
    # can be copied verbatim at integer positions.
    offset = [v - round(v) for v in head_transform["translation"]]
    return {"canvas": [math.ceil(n * scale + delta) for n, delta in zip(source_size, offset)],
            "scale": scale, "translation": offset, "source_size": list(source_size)}


def place_native(image, source_to_native, grid):
    """Return the cropped, placed RGBA and its top-left position on the portrait."""
    box = image.getchannel("A").getbbox()
    if box is None:
        raise ValueError("A transparent source cannot be registered as a material")
    magnification = grid["scale"] / source_to_native["scale"]
    dx, dy = [out - local * magnification for out, local in
              zip(grid["translation"], source_to_native["translation"])]
    if (math.isclose(magnification, 1.0, abs_tol=1e-9)
            and abs(dx - round(dx)) < 1e-8 and abs(dy - round(dy)) < 1e-8):
        tile = image.crop(box)
        x, y = box[0] + round(dx), box[1] + round(dy)
    else:
        # Two native source pixels cover Pillow's bicubic filter radius.
        x = max(0, math.floor((box[0] - 2) * magnification + dx))
        y = max(0, math.floor((box[1] - 2) * magnification + dy))
        right = min(grid["canvas"][0], math.ceil((box[2] + 2) * magnification + dx))
        bottom = min(grid["canvas"][1], math.ceil((box[3] + 2) * magnification + dy))
        if right <= x or bottom <= y:
            raise ValueError("Source lies outside the registered portrait")
        inverse = (1 / magnification, 0, (x - dx) / magnification,
                   0, 1 / magnification, (y - dy) / magnification)
        tile = image.transform((right - x, bottom - y), Image.Transform.AFFINE,
                               inverse, resample=Image.Resampling.BICUBIC)
    visible = tile.getchannel("A").getbbox()
    if visible is None:
        raise ValueError("The registered texture has no visible pixels")
    x, y = x + visible[0], y + visible[1]
    tile = tile.crop(visible)
    if not (0 <= x < x + tile.width <= grid["canvas"][0] and
            0 <= y < y + tile.height <= grid["canvas"][1]):
        raise ValueError("The registered texture extends beyond its portrait canvas")
    return tile, (x, y)
