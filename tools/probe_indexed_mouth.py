"""Capture untouched library mouth states with the official Core/Framework, before character integration."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib.request import urlopen

from frozen_docs import verify_frozen_docs
from library_assets import LIBRARY, mouth
from preview_head_grid import HTML
from preview_project_nine_view_rig import serve
from psd_workflow import ROOT, read, sha, write


CAPTURE = """
 const id = p.ids.indexOf('ParamMouthOpenY');
 if (id < 0) throw Error('Missing mouth opening axis');
 for (const [name, requested] of Object.entries(materials.samples)) {
   p.values.set(p.defaultValues);
   if (requested !== null) p.values[id] = requested;
   model.update();
   draw();
   const response = await fetch('/capture/' + name + '.png', {
     method: 'POST', body: canvas.toDataURL('image/png').split(',')[1]
   });
   if (!response.ok) throw Error('Could not save ' + name);
   frames.push({name, mouth_open: p.values[id],
     active_drawables: Array.from(d.ids).filter((_, i) => d.opacities[i] > 1e-6)});
 }
 const result = {status: 'rendered_actual_official_Core_and_Framework', kind: 'indexed_mouth',
   states: frames.length, compiled_moc_sha256: materials.compiled_moc_sha256, frames, textures};
 const saved = await fetch('/result', {method: 'POST', body: JSON.stringify(result)});
 if (!saved.ok) throw Error('Could not save receipt');
 window.result = result;
}
main().catch(async error => {
 window.result = {status: 'failed', kind: 'indexed_mouth', error: String(error)};
 await fetch('/result', {method: 'POST', body: JSON.stringify(window.result)});
});
</script>
"""


def probe(output, tooth_kind, port):
    output = output.resolve()
    freeze = verify_frozen_docs()
    resolved = mouth(tooth_kind, 0, 0, "medium")
    sdk_file = LIBRARY / resolved["rig"]["model3"]
    refs = read(sdk_file)["FileReferences"]
    output.mkdir(parents=True, exist_ok=False)
    spec = output / "source.json"
    moc = sdk_file.parent / refs["Moc"]
    write(spec, {"scope": "generic library component only", "frozen_snapshot": freeze,
                 "asset_id": "mouth-rig-v10", "kind": tooth_kind, "layers": [],
                 "model3": str(sdk_file), "model3_sha256": sha(sdk_file),
                 "compiled_moc_sha256": sha(moc),
                 "textures": {name: sha(sdk_file.parent / name) for name in refs["Textures"]},
                 "samples": {"default": None, "closed": 0, "quarter": 0.25, "half": 0.5, "wide": 1}})
    html = HTML.split(" const axis=v=>", 1)[0] + CAPTURE
    frames = output / "frames"
    threading.Thread(target=serve, args=(sdk_file.parent, spec, frames, port),
                     kwargs={"html": html, "texture_notice": "Original indexed generic mouth atlas."},
                     daemon=True).start()
    url = f"http://127.0.0.1:{port}/"
    for _ in range(50):
        try:
            with urlopen(url, timeout=1):
                break
        except OSError:
            time.sleep(0.2)
    else:
        raise RuntimeError("Library preview did not start.")
    subprocess.run([sys.executable, "-B", str(ROOT / "tools/run_web_preview_check.py"),
                    "--url", url, "--output", str(output / "browser"), "--debug-port", str(port + 1),
                    "--timeout-seconds", "55", "--compact-result", "--expected-kind", "indexed_mouth"],
                   check=True)
    from PIL import Image
    result = read(frames / "runtime_result.json")
    if result["compiled_moc_sha256"] != sha(moc) or result["states"] != 5:
        raise ValueError("Unexpected compiled model or incomplete sweep.")
    results = []
    for frame in result["frames"]:
        png = frames / (frame["name"] + ".png")
        with Image.open(png) as image:
            alpha = image.convert("RGBA").getchannel("A")
            results.append({**frame, "path": str(png), "sha256": sha(png), "bbox": alpha.getbbox(),
                            "nontransparent_pixels": alpha.width * alpha.height - alpha.histogram()[0]})
    write(output / "readback.json", {"scope": "unplaced generic mouth at front view",
                                     "source": str(spec), "source_sha256": sha(spec), "frames": results})
    print(json.dumps([{key: row[key] for key in ("name", "mouth_open", "nontransparent_pixels")}
                      for row in results]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--kind", choices=["normal", "canine", "shark", "vampire"], default="normal")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    probe(args.output, args.kind, args.port)
