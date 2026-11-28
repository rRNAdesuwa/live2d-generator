"""Draw a Qwen conditioning diagram from intended positions, without character pixels."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def draw_guide(spec_path, output):
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if output.exists():
        raise FileExistsError(output)
    w, h = spec["canvas"]
    image = Image.new("RGB", (w, h), "white")
    drawing = ImageDraw.Draw(image)
    cx = w // 2
    face = spec["face"]
    drawing.ellipse(tuple(face["outline"]), fill="#fafbfc", outline="#818a94", width=5)
    drawing.line((cx, face["outline"][1], cx, face["chin_y"]), fill="#a7b0b8", width=3)
    eye_y = face["eye_y"]
    for x in face["eyes_x"]:
        drawing.ellipse((x - 21, eye_y - 13, x + 21, eye_y + 13), outline="#38434b", width=4)
        drawing.ellipse((x - 7, eye_y - 7, x + 7, eye_y + 7), fill="#38434b")
    drawing.line((cx - 17, face["mouth_y"], cx + 17, face["mouth_y"]), fill="#818a94", width=3)
    for mirrored in (False, True):
        def points(key):
            return [(w - x if mirrored else x, y) for x, y in spec[key]]

        drawing.line(points("torso_half"), fill="#8c959e", width=7, joint="curve")
        for key, color in [("arm", "#4c7184"), ("leg", "#89949d"), ("foot", "#89949d")]:
            coords = points(key)
            drawing.line(coords, fill=color, width=12, joint="curve")
            for x, y in coords:
                drawing.ellipse((x - 8, y - 8, x + 8, y + 8), fill=color)
        wrist = points("arm")[-1]
        palm = points("palm")
        drawing.polygon(palm, outline="#4c7184", fill="#e2edf0")
        drawing.line([wrist, palm[0], *palm[1:], wrist], fill="#4c7184", width=4)
        for start, end in spec["fingers"]:
            line = [(w - x if mirrored else x, y) for x, y in (start, end)]
            drawing.line(line, fill="#4c7184", width=5)
    image.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw_guide(args.spec, args.output)
