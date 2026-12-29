"""Build editable sparse geology from verified Mountain RGB16 and height inputs."""
from argparse import ArgumentParser
import json
from pathlib import Path
import struct
import subprocess
from time import perf_counter
import zlib

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pyspng

from voxel_masks import HEIGHT, COLOR, ORIGIN, L0, digest

N = 512
STEP = 4096 // N
PITCH = STEP * L0
LABELS = ("Reddish Granite / ridge", "Talus", "Sand", "Rounded gravel")
# Keep the stable VVF1 sandstone binding for existing seeds and the sandstone control.
TAGS = ("sandstone", "talus", "sand", "gravel")


def sources():
    inputs = json.loads(Path("out/dev/src/editor/inputs.json").read_text())
    if inputs["commit"] != subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip():
        raise ValueError("Re-run isolith_dev.py at the current commit")
    assets = inputs["assets"]
    for key in (HEIGHT, COLOR):
        if digest(Path(assets[key]["source"])) != assets[key]["oid"]:
            raise ValueError(f"Unverified Mountain input {key}")
    raw = np.memmap(assets[HEIGHT]["source"], dtype="<f4", mode="r", shape=(8193, 8193))
    low, high = float(raw.min()), float(raw.max())
    if not np.isfinite([low, high]).all() or low >= high:
        raise ValueError("Invalid height range")
    # Match the four clamped L0 taps in importMountain.hlsl, including the closed edge.
    taps = (np.arange(4097) * 2, np.maximum(0, np.arange(4097) * 2 - 1))
    elevation = np.zeros((4097, 4097), dtype=np.float64)
    for z in taps:
        for x in taps:
            elevation += (raw[np.ix_(z, x)] - low) / (high - low)
    elevation *= 300 / 4
    image = pyspng.load(Path(assets[COLOR]["source"]).read_bytes())
    if image.shape[:2] != (8193, 8193) or image.dtype != np.uint16 or image.shape[2] not in (3, 4):
        raise ValueError("Expected registered Mountain RGB16")
    # Linearize before filtering. The endpoint at 8192 has zero footprint.
    linear = ((np.arange(65536) / 65535) ** 2.2).astype(np.float32)
    rgb = np.empty((N, N, 3), dtype=np.float32)
    for i in range(0, N, 8):
        stripe = linear[image[16*i:16*(i+8), :8192, :3]]
        rgb[i:i+8] = stripe.reshape(8, 16, N, 16, 3).mean(axis=(1, 3))
    return elevation, rgb, {k: assets[k]["oid"] for k in (HEIGHT, COLOR)}


def cues(elevation, rgb):
    # Macro relief over ~16m rather than micro normals.
    h = elevation[STEP//2::STEP, STEP//2::STEP] + ORIGIN[1]
    padded = np.pad(h, 2, mode="reflect")
    dx = padded[2:-2, 4:] - padded[2:-2, :-4]
    dz = padded[4:, 2:-2] - padded[:-4, 2:-2]
    slope = np.rad2deg(np.arctan(np.hypot(dx, dz) / (4 * PITCH)))
    r, g, b = np.moveaxis(rgb, 2, 0)
    total = r + g + b + .01
    return dict(height=h, slope=slope, red=r, green=g, blue=b,
                yellow=(np.minimum(r, g)-b)/total, vegetation=(g-np.maximum(r, b))/total,
                warmth=(r-g)/total, light=.2126*r+.7152*g+.0722*b)


def inspect(c):
    levels = (0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100)
    info = {"percentiles": levels}
    for key, value in c.items():
        info[key] = np.percentile(value, levels).round(5).tolist()
    return info


def ramp(x, low, high):
    t = np.clip((x-low)/(high-low), 0, 1)
    return t*t*(3-2*t)


def classify(c, *, yellow=.095, warmth=.035, scree=27., lowland=-18., green=.006):
    slope, h, light = c["slope"], c["height"], c["light"]
    bare = (1-ramp(c["vegetation"], green, green+.019))*ramp(h, -49.5, -46.5)
    ochre = ramp(c["warmth"], warmth-.03, warmth+.03)
    yellow_tone = ramp(c["yellow"], yellow-.01, yellow+.018)
    gentle = 1-ramp(slope, 10., 23.)
    loose = ramp(slope, scree-13, scree-2)*(1-ramp(slope, scree+5, scree+16))
    # Warm cliff faces are strong yellow too. Reserve fine sediment for gentle benches.
    sand = gentle*yellow_tone*(1-.45*ochre)
    # Low, exposed, gently tilted, mottled foothills. No water-course inference.
    mean = np.pad(light, 1, mode="edge")
    detail = np.abs(light - (mean[1:-1, :-2]+mean[1:-1, 2:]+mean[:-2, 1:-1]+mean[2:, 1:-1])*.25)
    gravel = (1-ramp(h, lowland-16, lowland+16))*ramp(slope, 2, 6)*(1-ramp(slope, 12, 19))
    gravel *= ramp(detail, .0006, .0035)*(1-.8*sand)
    talus = loose*(1-.7*sand)*(1-.75*gravel)
    ridge = ochre*(1-.9*talus)*(1-.9*sand)*(1-.8*gravel)
    masks = np.stack((ridge, talus, sand, gravel), axis=-1)*bare[..., None]
    masks /= np.maximum(1, masks.sum(axis=-1, keepdims=True))
    masks[masks < 1/255] = 0
    return masks.astype(np.float32)


def atlas(path, rgb, masks):
    w, top, gap = 430, 91, 19
    sheet = Image.new("RGB", (3*w+4*gap, top+2*(w+62)+gap), "#14191c")
    draw = ImageDraw.Draw(sheet)

    def label(x, y, msg, size, tint="#f2f0e9"):
        draw.text((x, y), msg, fill=tint, font=ImageFont.truetype("segoeui.ttf", size))

    label(gap, 8, "Mountain     /     Geological field calibration", 31)
    label(gap, 53, "2 km × 2 km     •     X right, Z down     •     3.90625 m pitch     •     highlights show surface weights, dark areas retain default rock", 17, "#b1c2bf")
    colors = np.array([[255,146,84], [124,179,255], [255,213,74], [78,224,184]])
    base = rgb**(1/2.2)*255
    gray = base.mean(axis=-1, keepdims=True)*.76
    for i, caption in enumerate(("Source albedo", "Effective weights", *LABELS)):
        x, y = gap+(w+gap)*(i%3), top+(w+62)*(i//3)
        if i == 0:
            tile = base
        elif i == 1:
            tile = gray*(1-masks.sum(axis=-1, keepdims=True)) + masks@colors
        else:
            wt = masks[..., i-2:i-1]
            tile = gray*(1-wt) + wt*colors[i-2]
            caption += f"    /    {100*wt.mean(dtype=np.float64):.2f}% mean"
        tile = Image.fromarray(np.uint8(np.clip(tile, 0, 255)))
        sheet.paste(tile.resize((w, w), Image.Resampling.LANCZOS), (x, y))
        label(x, y+w+6, caption, 20, tuple(colors[i-2]) if i>=2 else "#f2f0e9")
    sheet.save(path)


def shell(elevation):
    # Bound each closed cell footprint, adding half a cell for centered Y interpolation.
    windows = np.lib.stride_tricks.sliding_window_view(elevation, (STEP+1, STEP+1))[::STEP, ::STEP]
    bottom = np.floor(windows.min(axis=(2, 3))/PITCH - .5).astype(np.int32)
    top = np.floor(windows.max(axis=(2, 3))/PITCH - .5).astype(np.int32) + 1
    return bottom, top


def raster(weight, bottom, top):
    z, x = np.nonzero(weight)
    spans = top[z, x]-bottom[z, x]+1
    y = (np.arange(spans.sum()) + np.repeat(bottom[z, x] - (spans.cumsum()-spans), spans))
    z, x = np.repeat(z, spans), np.repeat(x, spans)
    # VVF1 page keys sort by Z then Y then X. In-page order is X, Z, Y.
    keys, inverse = np.unique(np.column_stack((z//4, y//4, x//4)), return_inverse=True, axis=0)
    pages = np.zeros((len(keys), 64), dtype="<f4")
    pages[inverse.reshape(-1), (x%4)+4*(z%4)+16*(y%4)] = weight[z, x]
    return keys[:, ::-1].astype("<i4"), pages


def archive(out, masks, support):
    crc = 0

    def write(data):
        nonlocal crc
        out.write(data)
        crc = zlib.crc32(data, crc)

    def string(text):
        data = text.encode("utf8")
        write(struct.pack("<I", len(data))+data)

    stats = {}
    write(struct.pack("<4sIQ", b"VVF1", len(TAGS), len(TAGS)+1))
    for i, tag in enumerate(TAGS):
        weight = masks[..., i]
        keys, pages = raster(weight, *support)
        if not len(keys):
            raise ValueError(f"{tag} has no support, check thresholds")
        write(struct.pack("<Q", i+1))
        string(LABELS[i] if i == 0 else "Mountain / "+LABELS[i])
        string(f"[geology:{tag}] RGB16 and macro slope study")
        # R8 runtime, scalar, linear, zero fallback, independent CPU/GPU/disk limits.
        write(struct.pack("<3I4fI4f5I", 0, 0, 1, *ORIGIN, L0, 3, 0, 0, 0, 0,
                          4096, 32768, 65536, 1, len(keys)))
        payload = np.zeros((len(keys), 64, 4), dtype="<f4")
        payload[:, :, 0] = pages
        mixed = np.ptp(pages, axis=1) > 0
        for key, page, explicit in zip(keys, payload, mixed):
            write(key.tobytes()+struct.pack("<I", 2 if explicit else 1))
            write(page.tobytes() if explicit else page[0].tobytes())
        stats[tag] = dict(label=LABELS[i], pages=len(keys), activeCells=int(np.count_nonzero(pages)),
                          activeColumns=int(np.count_nonzero(weight)), mean=float(weight.mean()),
                          max=float(weight.max()), constants=int(np.count_nonzero(~mixed)))
    out.write(struct.pack("<I", crc))
    return stats


def generate(folder, calibration):
    start = perf_counter()
    elevation, rgb, ids = sources()
    loaded = perf_counter()
    c = cues(elevation, rgb)
    masks = classify(c, **calibration)
    support = shell(elevation)
    ready = perf_counter()
    folder.mkdir(parents=True, exist_ok=True)
    file = folder/"Mountain.vvf"
    with file.open("xb") as out:
        stats = archive(out, masks, support)
    saved = perf_counter()
    atlas(folder/"Mountain.png", rgb, masks)
    summary = dict(source=ids, calibration=calibration, cueDistribution=inspect(c),
                   origin=ORIGIN, pitch=PITCH, grid=N, fields=stats, bytes=file.stat().st_size,
                   sha256=digest(file), meanDefault=float((1-masks.sum(axis=2)).mean()),
                   seconds=dict(source=loaded-start, classifyAndBound=ready-loaded, encode=saved-ready))
    (folder/"Mountain.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="New output directory within the development slot")
    parser.add_argument("--yellow", type=float, default=.095, help="Normalized min(R,G) minus B for sand")
    parser.add_argument("--warmth", type=float, default=.035, help="Normalized R minus G for the ridge")
    parser.add_argument("--scree", type=float, default=27., help="Central macro slope in degrees")
    parser.add_argument("--lowland", type=float, default=-18., help="Half strength gravel elevation in metres")
    parser.add_argument("--green", type=float, default=.006, help="Normalized green excess rejection start")
    options = vars(parser.parse_args())
    folder = options.pop("folder")
    if not np.isfinite(list(options.values())).all():
        parser.error("Calibration must be finite")
    generate(folder, options)
