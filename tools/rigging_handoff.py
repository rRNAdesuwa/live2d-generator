"""Carry the front PSD's observed material roles, landmarks and source pixels into rigging."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from frozen_docs import sha, verify_frozen_docs
from psd_workflow import read, write


HAIR_TYPES = {"front_draped_twin_tails", "rear_curtain", "mixed", "other", "none"}
SLOTS = {"hair": "hair_back", "fringe": "hair_front", "face": "face", "ties": "headwear",
         "shoulders": "topwear", "brows": "brow", "neck": "neck", "neckwear": "neckwear",
         "rear_hair": "rear_hair", "left_brow": "brow_left", "right_brow": "brow_right"}
SOURCES = {"hair": "back hair.png", "fringe": "front hair.png", "face": "face.png", "ties": "headwear.png",
           "shoulders": "topwear.png", "brows": "eyebrow.png", "neck": "neck.png", "neckwear": "neckwear.png"}


def material(image):
    """Identify the same registered image even when the PSD importer trims transparent margins."""
    box = image.getchannel("A").getbbox()
    if box is None:
        return None
    pixels = np.array(image.crop(box))
    pixels[pixels[:, :, 3] == 0, :3] = 0
    return {"box": list(box), "rgba_sha256": hashlib.sha256(pixels.tobytes()).hexdigest()}


def nearest(mask, target):
    y, x = np.nonzero(mask)
    if not len(x):
        return None
    index = np.argmin((x - target[0])**2 + (y - target[1])**2)
    return [int(x[index]), int(y[index])]


def bounds(mask):
    y, x = np.nonzero(mask)
    return [int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)] if len(x) else None


def check_neck_region(roles, images, original, band_witness):
    """Compare the whole collar opening with the registered front and two independent layer toggles."""
    from scipy.ndimage import label
    band_mask = np.asarray(images[roles["neckwear"]].getchannel("A"))>=128
    band_components, count = label(band_mask)
    band_point = band_witness.get("xy") if isinstance(band_witness,dict) else band_witness
    component = 0
    if isinstance(band_point,list) and len(band_point)==2 and all(type(v) is int for v in band_point):
        x,y = band_point
        if 0<=x<original.width and 0<=y<original.height:
            component = band_components[y,x]
    if not component and count:
        component = 1+np.argmax(np.bincount(band_components.ravel())[1:])
    band = bounds(band_components==component) if component else None
    neck, clothing = roles["neck"], roles["shoulders"]
    if not band or not neck or not clothing:
        return {}, {}
    x0,y0,x1,y1 = band
    margin = max(2,round((x1-x0)*.35))
    box = (max(0,x0-margin),max(0,y0-margin),min(original.width,x1+margin),min(original.height,y1+margin))
    layers = {name:image.crop(box) for name,image in images.items()}
    def stack(skip):
        comp = Image.new("RGBA",layers[neck].size)
        for name,tile in layers.items():
            if name not in skip:
                comp.alpha_composite(tile)
        return np.asarray(comp).astype(int)
    current = stack(())
    without_neck = stack((neck,))
    lifted = stack((clothing,))
    without_both = stack((neck,clothing))
    front = np.asarray(original.crop(box)).astype(int)
    def rgb_error(a,b):
        # The native neck often lacks the original chin shadow. Compare its hue to
        # the photographed pixel while retaining a smaller penalty for lightness.
        delta = a[:,:,:3]-b[:,:,:3]
        light = delta.mean(axis=2)
        return abs(delta-light[:,:,None]).mean(axis=2)+.15*abs(light)
    visible_now = abs(current-without_neck).max(axis=2)>=5
    visible_without_clothes = abs(lifted-without_both).max(axis=2)>=8
    skin = (np.asarray(layers[neck])[:,:,3]>=220) & (front[:,:,3]>=220)
    err_now, err_lifted = rgb_error(current,front), rgb_error(lifted,front)
    covered = skin & visible_without_clothes & ~visible_now & (err_lifted<=24) & (err_now-err_lifted>=8)
    regions, count = label(covered)
    sizes = np.bincount(regions.ravel(), minlength=count+1)
    largest = int(sizes[1:].max()) if count else 0
    threshold = max(6,round((x1-x0)**2*.005))
    if largest>=threshold:
        left,top,right,bottom = bounds(regions==(1+int(np.argmax(sizes[1:]))))
        area = [left+box[0],top+box[1],right+box[0],bottom+box[1]]
        raise ValueError(f"The collar covers source-visible neck skin across {largest} connected pixels at {area}. Hiding the clothing restores skin closer to the registered front. Recheck the back collar, neck, choker and front collar order or register the necessary native subdivision.")
    exposed = skin & visible_now & (err_now<=40)
    by,bx = np.nonzero(exposed)
    extra = {}
    if len(bx):
        # Track separated skin samples from the visible opening on the finished runtime as well.
        for i,(u,v) in enumerate(((.25,.25),(.75,.25),(.5,.8))):
            px,py = nearest(exposed,(np.quantile(bx,u),np.quantile(by,v)))
            point = [px+box[0],py+box[1]]
            if all(row["xy"]!=point for row in extra.values()):
                extra[f"skin_region_{i}"] = {"xy":point,"role":"neck","visible_in":["neutral"]}
    return {"box":list(box),"source_supported_covered_pixels":int(covered.sum()),"largest_covered_region":largest,
            "visible_skin_samples":int(len(bx))}, extra


def collar_witnesses(witnesses, roles, images, original):
    """Test the actual source-designated skin and band pixels in the pre-rig layer stack."""
    result = {}
    for label, role in (("skin","neck"),("band","neckwear"),("front_collar","shoulders")):
        point = witnesses.get(label)
        if point is None:
            if label == "front_collar":
                continue
            raise ValueError("For a choker, mark a visible skin point beside the band and a band point in neckwear_witnesses")
        if isinstance(point,dict) and point.get("visible") is False and label=="skin" and point.get("reason"):
            result[label] = point
            continue
        coordinate = point.get("xy") if isinstance(point,dict) else point
        if (not isinstance(coordinate,list) or len(coordinate)!=2 or not all(type(v) is int for v in coordinate)
                or not (0<=coordinate[0]<original.width and 0<=coordinate[1]<original.height)):
            raise ValueError("Expected a source canvas pixel for neckwear_witnesses."+label)
        slot = roles[role]
        if not slot or images[slot].getpixel(tuple(coordinate))[3] < 128:
            raise ValueError(f"{label} misses its registered {role} layer at {coordinate}")
        x,y = coordinate
        box = (x-1,y-1,x+2,y+2)
        full = Image.new("RGBA",(3,3))
        hidden = full.copy()
        for name, layer in images.items():
            tile = layer.crop(box)
            full.alpha_composite(tile)
            if name!=slot:
                hidden.alpha_composite(tile)
        difference = abs(np.asarray(full).astype(int)-np.asarray(hidden).astype(int)).max(2)
        if difference[1,1] < 3:
            raise ValueError(f"The PSD covers the source-designated {label} at {coordinate}. Check neck, choker and front/back collar ordering.")
        visible_in = point.get("visible_in",["neutral","combined"]) if isinstance(point,dict) else ["neutral","combined"]
        if not isinstance(visible_in,list) or not visible_in or not all(isinstance(name,str) for name in visible_in):
            raise ValueError("Each visible neckwear witness needs its applicable pose names")
        result[label] = {"xy":coordinate,"role":role,"visible_in":visible_in,"psd_toggle_delta":int(difference[1,1]),
                         "reference_rgb":list(original.getpixel((x,y)))[:3],"psd_rgba":list(full.getpixel((1,1)))}
    return result


def observe(roles, images, original, order):
    arrays = {role: np.asarray(images[slot]) for role, slot in roles.items() if slot}
    masks = {role: value[:, :, 3] >= 128 for role, value in arrays.items()}
    size = (original.height, original.width)
    y, x = np.ogrid[:size[0], :size[1]]
    face_box = bounds(masks["face"]) if "face" in masks else None
    observed = {"face_box": face_box, "suggestion": "needs_review", "anchors": {}}
    if not face_box:
        return observed
    x0, y0, x1, y1 = face_box
    width, height = x1-x0, y1-y0
    cx = (x0+x1)/2
    marks = observed["anchors"]
    marks["upper_face"] = [nearest(masks["face"], (x0+u*width, y0+v*height))
                           for u, v in ((.22,.26),(.5,.31),(.77,.26))]
    if "fringe" in masks:
        forehead = masks["fringe"] & masks["face"] & (y < y0 + .49*height)
        if forehead.any():
            marks["fringe_landmarks"] = [nearest(forehead, (x0+u*width, y0+v*height))
                                         for u, v in ((.22,.26),(.5,.31),(.77,.26))]
    brow_masks = [masks[k] for k in ("brows","left_brow","right_brow") if k in masks]
    if brow_masks:
        brow_mask = np.logical_or.reduce(brow_masks)
        marks["brows"] = {}
        for side, region in (("viewer_left", x < cx), ("viewer_right", x >= cx)):
            brow = brow_mask & region
            by, bx = np.nonzero(brow)
            if len(bx):
                marks["brows"][side] = [nearest(brow, (np.quantile(bx, q), np.median(by))) for q in (.2,.5,.8)]
    if "hair" not in masks:
        observed["suggestion"] = "none"
        return observed
    if "shoulders" not in masks or not masks["hair"].any():
        return observed
    hair, garment = masks["hair"], masks["shoulders"]
    hair_box = bounds(hair)
    left, right = round(cx-.19*width), round(cx+.19*width)
    bottom = hair_box[3]
    if bottom <= y1+.2*height or right <= left:
        observed["suggestion"] = "other"
        return observed
    marks["alpha_gap"] = [left,y1,right,bottom]
    mid = hair[:, left:right].any(1)
    cap_rows = np.flatnonzero(mid[:y1])
    marks["cap_bottom_y"] = int(cap_rows[-1]) if len(cap_rows) else None
    votes = {}
    rgb = np.asarray(original.convert("RGB")).astype(np.int16)
    cloth_error = abs(arrays["shoulders"][:, :, :3].astype(np.int16) - rgb).mean(2)
    hair_error = abs(arrays["hair"][:, :, :3].astype(np.int16) - rgb).mean(2)
    visible = (arrays["hair"][:, :, 3] >= 230) & (arrays["shoulders"][:, :, 3] >= 230) & (y >= y1)
    directional = {}
    ties = masks.get("ties")
    for side, sign, region in (("viewer_left", -1, x < left), ("viewer_right", 1, x >= right)):
        lower = hair & region & (y >= y1)
        yy, xx = np.nonzero(lower)
        overlap = visible & region
        votes[side] = {"overlap_px": int(overlap.sum()), "hair_matches_reference": int((overlap & (cloth_error-hair_error>10)).sum()),
                       "garment_matches_reference": int((overlap & (hair_error-cloth_error>10)).sum())}
        if not len(xx):
            continue
        upper = hair & region & (y > y0-.25*height) & (y < y0+.6*height)
        target = (cx+sign*.63*width, y0+.25*height)
        root = nearest(upper & ties, target) if ties is not None else None
        visible_tie = root is not None
        if root is None:
            root = nearest(upper, target)
        tip_y = np.quantile(yy,.93)
        tip = nearest(lower, (np.median(xx[yy>=tip_y]),tip_y))
        shoulder = nearest(garment & region, (cx+sign*.78*width,y1+.21*height))
        if root and tip and shoulder:
            directional[side] = {"tie": root, "tip": tip, "shoulder": shoulder, "visible_tie":visible_tie}
    marks.update(directional)
    observed.update(central_hair_pixels=int(hair[y1:bottom,left:right].sum()),
                    shoulder_overlap=votes, hair_in_front_in_psd=order.index(roles["hair"]) > order.index(roles["shoulders"]))
    if (observed["central_hair_pixels"] == 0 and len(directional) == 2 and observed["hair_in_front_in_psd"]
            and all(v["hair_matches_reference"] >= 5 for v in votes.values())):
        observed["suggestion"] = "front_draped_twin_tails"
    return observed


def make_handoff(mapping, layers, registered_front, psd_sha256, plan, item):
    declaration = mapping.get("rigging") or {}
    slots = declaration.get("slots", {})
    unknown = set(slots) - SLOTS.keys()
    if unknown:
        raise ValueError("Unknown rigging material roles: "+str(sorted(unknown)))
    images = {entry["name"]: entry["image"] for entry in layers}
    roles = {}
    for role, default in SLOTS.items():
        candidates = [e["slot"] for e in mapping["layers"] if role in SOURCES and e.get("source") == SOURCES[role]]
        slot = slots.get(role, default if default in images else next(iter(candidates), None))
        if slot is not None and slot not in images:
            raise ValueError(f"Rigging role {role} references missing PSD slot {slot}")
        roles[role] = slot
    with Image.open(registered_front) as front:
        if any(i.size != front.size for i in images.values()):
            raise ValueError("Use the registered SeeThrough front in the PSD coordinate system")
        observed = observe(roles, images, front, list(images))
        witnesses = {}
        if declaration.get("neckwear_kind")=="choker":
            if not roles["neckwear"] or not roles["neck"]:
                raise ValueError("Register the native choker and neck materials for the collar check")
            reference = front.convert("RGBA")
            declared = declaration.get("neckwear_witnesses",{})
            named = collar_witnesses(declared,roles,images,reference)
            observed["neck_region"], extra = check_neck_region(roles,images,reference,declared["band"])
            witnesses = {**extra, **named}
    collar_record=None
    if declaration.get("neckwear_kind")=="choker":
        from native_collar_planes import partition
        _,collar_record=partition(images)
    hair = declaration.get("hair_layout")
    if hair is not None and hair not in HAIR_TYPES:
        raise ValueError("Choose hair_layout from "+", ".join(sorted(HAIR_TYPES)))
    if hair == "none" and roles["hair"] and np.asarray(images[roles["hair"]])[:,:,3].max() >= 128:
        raise ValueError("A visible hair layer requires an observed layout; a scalp without hanging lengths can use other")
    if hair == "rear_curtain" and observed["suggestion"] == "front_draped_twin_tails":
        raise ValueError("The shoulder centre is transparent and both side locks overlap the garment in front. Recheck hair_layout against the registered front.")
    if hair=="other" and observed["suggestion"]=="front_draped_twin_tails" and not declaration.get("observation","").strip():
        raise ValueError("Describe the visible alternative attachment when both locks lie in front and the shoulder centre is clear")
    anchors = {**observed["anchors"], **declaration.get("anchors",{})}
    if hair in ("rear_curtain","mixed"):
        rear = anchors.get("rear",{})
        if not all(rear.get(k) for k in ("root","tip","shoulder")):
            raise ValueError("Register the visible rear root, tip and shoulder in rigging.anchors.rear")
        if hair=="mixed" and not anchors.get("front_strands"):
            raise ValueError("Register the shoulder-front strands as well as the rear region of a mixed hairstyle")
    if hair == "front_draped_twin_tails" and not roles["hair"]:
        raise ValueError("Identify the registered native hair layer for the twin tails")
    neckwear = declaration.get("neckwear_kind", "none" if not roles["neckwear"] else None)
    if neckwear not in (None,"none","choker","other"):
        raise ValueError("Use neckwear_kind choker, other or none")
    if neckwear == "none" and roles["neckwear"] and np.asarray(images[roles["neckwear"]])[:,:,3].max() >= 128:
        raise ValueError("Identify the visible neckwear as a choker or other neckwear")
    return {"schema":"front-rigging-handoff/1","project":plan["run_id"],"variant":item["id"],"attempt":item["attempt"],
            "input_sha256":plan["input_sha256"],"registered_front_sha256":sha(registered_front),"psd_sha256":psd_sha256,
            "canvas":list(next(iter(images.values())).size),"slots":roles,
            "materials":{role:material(images[slot]) for role,slot in roles.items() if slot},
            "hair_layout":hair or ("none" if observed["suggestion"]=="none" else "needs_review"),
            "neckwear_kind":neckwear or "needs_review","observed":observed,
            "anchors":anchors,
            "neckwear_witnesses":witnesses,"collar_planes":collar_record,
            "observation":declaration.get("observation",""),"tolerances_px":declaration.get("tolerances_px",{})}


def project_handoff(project, required=True):
    project = Path(project).resolve()
    pointer = project/"processed/export_manifest.json"
    registration = project/"rigging/config/registered_psd.json"
    if registration.is_file():
        stamp = read(registration)
        if stamp["export_pointer_sha256"] == (sha(pointer) if pointer.is_file() else None):
            path = registration.parent/stamp["handoff"]
            if (not path.resolve().is_relative_to(registration.parent) or sha(path)!=stamp["handoff_sha256"]
                    or sha(Path(stamp["psd"]))!=stamp["psd_sha256"] or sha(Path(stamp["front"]))!=stamp["front_sha256"]):
                raise ValueError("The registered PSD or its aligned reference has changed")
            data = read(path)
            if data["psd_sha256"]!=stamp["psd_sha256"] or data["project"]!=project.name:
                raise ValueError("Registered material roles do not name the current project's PSD")
            return collar_evidence(data,Path(stamp["psd"]))
    if not pointer.exists() and not required:
        return None
    if not pointer.exists():
        raise ValueError("Export the front PSD to register this project's material roles")
    selected = read(pointer)
    directory = Path(selected["output"]).resolve()
    metadata = directory/"manifest.json"
    if sha(metadata) != selected["manifest_sha256"]:
        raise ValueError("PSD export manifest changed")
    item = next((row for row in read(metadata)["files"] if row["variant"]=="base_open"),{})
    record = item.get("rigging_handoff")
    if not record and not required:
        return None
    if not record:
        raise ValueError("This PSD export predates the material handoff. Register its actual materials before choosing a hair branch.")
    path = (directory/record["file"]).resolve()
    psd = (directory/item["file"]).resolve()
    if not all(f.is_relative_to(directory) for f in (path,psd)) or sha(path)!=record["sha256"] or sha(psd)!=item["sha256"]:
        raise ValueError("The front handoff and its PSD must match the selected export")
    data = read(path)
    if data.get("schema")!="front-rigging-handoff/1" or data["psd_sha256"]!=item["sha256"] or data["project"]!=Path(project).name:
        raise ValueError("Material handoff is from another PSD or project")
    return collar_evidence(data,psd)


def collar_evidence(data,psd):
    if "collar_planes" in data or data.get("neckwear_kind")!="choker":
        return data
    # Existing approved front PSDs can predate the motion-time collar check.
    # Recover its exact material witnesses in memory, leaving the receipt intact.
    from native_collar_planes import SLOTS,for_rows,partition
    index=psd.parent/"layers.json"
    if index.is_file():
        project=psd.parent.parent
        rows=[]
        for row in read(index).get("layers",[]):
            source=(project/row["source"]).resolve()
            if not source.is_relative_to(project):
                break
            rows.append({**row,"source":str(source)})
        else:
            if rows:
                _,record=for_rows(rows)
                return {**data,"collar_planes":record}
    from psd_tools import PSDImage
    document=PSDImage.open(psd)
    images={}
    for layer in document.descendants():
        if layer.is_group() or layer.name not in SLOTS or not layer.is_visible():
            continue
        image=Image.new("RGBA",document.size)
        image.paste(layer.topil().convert("RGBA"),(layer.left,layer.top))
        images[layer.name]=image
    _,record=partition(images)
    return {**data,"collar_planes":record}


def register_psd(project, psd, front, declaration):
    """Register an existing approved PSD without generating or rewriting any character pixels."""
    from psd_tools import PSDImage
    verify_frozen_docs()
    project, psd, front = (Path(p).resolve() for p in (project,psd,front))
    document = PSDImage.open(psd)
    layers = []
    for layer in document.descendants():
        if layer.is_group() or not layer.is_visible():
            continue
        if layer.has_mask() or layer.opacity!=255:
            raise ValueError("Use the reviewed native PSD with masks applied and full-opacity material layers")
        canvas = Image.new("RGBA",document.size)
        pixels = layer.topil()
        if pixels is None:
            raise ValueError("Expected raster PSD artwork for "+layer.name)
        canvas.paste(pixels.convert("RGBA"),(layer.left,layer.top))
        layers.append({"name":layer.name,"image":canvas})
    names = [v["name"] for v in layers]
    if not names or len(set(names))!=len(names):
        raise ValueError("Identify unique visible native PSD material slots")
    mapping = {"layers":[{"slot":n} for n in names],"rigging":declaration}
    plan_path = project/"raw/config/plan.json"
    plan = read(plan_path) if plan_path.exists() else {"run_id":project.name,"input_sha256":sha(front)}
    entry = next((j for j in plan.get("jobs",[]) if j["id"]=="base_open"),{"id":"base_open","attempt":None})
    data = make_handoff(mapping,layers,front,sha(psd),plan,entry)
    folder = project/"rigging/config"
    folder.mkdir(parents=True,exist_ok=True)
    tag = hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    output = folder/("psd_handoff_"+tag[:16]+".json")
    write(output,data)
    current = project/"processed/export_manifest.json"
    stamp = {"psd":str(psd),"psd_sha256":sha(psd),"front":str(front),"front_sha256":sha(front),
             "handoff":output.name,"handoff_sha256":sha(output),"export_pointer_sha256":sha(current) if current.is_file() else None}
    write(folder/"registered_psd.json",stamp)
    return output


def allow_rear_curtain(source):
    rig = next((p for p in Path(source).resolve().parents if p.name=="rigging"),None)
    if rig is None:
        return
    handoff = project_handoff(rig.parent,required=False)
    if handoff and handoff["hair_layout"] != "rear_curtain":
        raise ValueError(f"The registered layout is {handoff['hair_layout']}. The whole-layer rear-curtain tool needs a confirmed rear curtain; use the observed front/strand layout.")
