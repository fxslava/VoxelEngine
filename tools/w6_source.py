"""Audit Mountain inputs and verify source-map registration. Requires Python 3.11+, NumPy and Pillow."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image

# LFS object IDs from the Wave 5.1 integration, before resampling or conversion.
LFS = {
    "Mountain_Albedo.png": "56af89f469b07776b7ca39463a825533a06749657c3cc1e8e06af550d8a2bd88",
    "Mountain_Norm.png": "cac511b5c15f114ae8214183910bf2e2ff684f137d33de80935aa8415ea0282e",
    "mountain.r32": "d8f7bd3ac831b5dafda4ad588945b8529bb45005f70698530b56f8d136e1e1d7",
}


def fingerprint(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != LFS.get(path.name, digest):
        raise ValueError(f"{path}: wrong SHA256 {digest}. Check the original LFS checkout.")
    return {"bytes": path.stat().st_size, "sha256": digest}


def legacy(path, uuid):
    """Check directory bounds and identity, without decoding sector payloads."""
    with path.open("rb") as f:
        magic, version, flags, layer, gx, gy, gz, size, count = struct.unpack("<4sIIQ36x5I", f.read(76))
        if (magic, version, layer, gx, gy, gz, size) != (b"VXLR", 1, int(uuid, 16), 128, 20, 128, 8):
            raise ValueError("Unexpected legacy layer header")
        if f.read(size) != b"Mountain" or not count:
            raise ValueError("Unexpected legacy layer name or count")
        pages = [0] * 11
        total = path.stat().st_size
        end = f.tell() + count * 32
        for _ in range(count):
            lod, _, mask, offset, length, _ = struct.unpack("<IIQQII", f.read(32))
            if lod > 10 or not mask or not length or offset < end or offset + length > total:
                raise ValueError("Invalid sector in legacy layer")
            pages[lod] += mask.bit_count()
        return dict(flags=flags, sectors=count, occupiedPagesPerLod=pages, **fingerprint(path))


def elevation(path, side):
    if path.stat().st_size != side * side * 4:
        raise ValueError(f"Bad elevation size at {path}")
    data = np.memmap(path, dtype="<f4", mode="r", shape=(side, side))
    low, high = float(data.min()), float(data.max())
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise ValueError(f"Invalid elevation data at {path}")
    return data, dict(min=low, max=high, side=side, **fingerprint(path))


def inspect(path, out, height):
    info = fingerprint(path)
    with path.open("rb") as stream:
        width, rows, bits, color_type = struct.unpack(">IIBB", stream.read(26)[16:])
    if (width, rows, bits, color_type) != (8193, 8193, 16, 2):
        raise ValueError("Expected 8193 x 8193 RGB16")
    with Image.open(path) as im:
        info.update(width=width, height=rows, bitsPerChannel=bits, channels="RGB", png=im.info)
        # Pillow exposes the high byte for 16-bit RGB PNGs. Only diagnostics use this view.
        data = np.asarray(im)
        im.resize((1024, 1024), Image.Resampling.BOX).save(out / (path.stem + "_reference.png"))
    z, x = np.mgrid[8:8180:31, 9:8180:31].reshape(2, -1)
    dx = height[z, x+1] - height[z, x-1]
    dz = height[z+1, x] - height[z-1, x]
    h = height[z, x]
    slope = np.hypot(dx, dz)
    normal = path.name == "Mountain_Norm.png"
    scores = {}
    for swap in (False, True):
        for flip_z in (False, True):
            for flip_x in (False, True):
                a, b = (x, z) if swap else (z, x)
                rgb = data[8192-a if flip_z else a, 8192-b if flip_x else b].astype(float) / 255
                matrix = np.corrcoef([*rgb.T, h, dx, dz, slope])[:3, 3:]
                score = (-matrix[0, 1] + matrix[1, 2] - matrix[2, 3]) / 3 if normal else matrix[:, [0, 3]].mean()
                tag = ("XZ" if not swap else "ZX") + ("-flipX" if flip_x else "") + ("-flipZ" if flip_z else "")
                scores[tag] = float(score)
                if tag == "XZ":
                    info.update(samples=len(h), meanRGB=rgb.mean(0).tolist(),
                                corrRGBvsHeightDxDzSlope=matrix.tolist())
                    if normal:
                        unit = np.linalg.norm(rgb * 2 - 1, axis=1)
                        linearized = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4)
                        info.update(rawUnitMAE=float(np.abs(unit-1).mean()),
                                    srgbUnitMAE=float(np.abs(np.linalg.norm(linearized*2-1, axis=1)-1).mean()))
    if max(scores, key=scores.get) != "XZ" or scores["XZ"] < (.9 if normal else .5):
        raise ValueError(f"Registration failed for {path}")
    info.update(orientationScores=scores, auditBits=8)
    return info


def main(root, out):
    if root.resolve() in (out.resolve(), *out.resolve().parents):
        raise ValueError("Choose an output outside the source assets")
    out.mkdir(exist_ok=True, parents=True)
    scene_path = root / "scenes/Mountain.scene"
    scene = json.loads(scene_path.read_text(encoding="utf-8-sig"))
    config = scene["voxelWorld"]
    if [config[k] for k in ("worldMin", "worldMax", "gridX", "gridY", "gridZ")] != [
            [-1000, -50, -1000], [1000, 250, 1000], 128, 20, 128]:
        raise ValueError("Unexpected Mountain world")
    uuid = scene["entities"][0]["uuid"]
    source, stats = elevation(root / "mountain.r32", 8193)
    report = {"scene": fingerprint(scene_path), "world": config, "mountain.r32": stats}
    for path in sorted(root.glob("Mountain*.png")):
        report[path.name] = inspect(path, out, source)
    if not LFS.keys() <= report.keys():
        raise ValueError("Missing source maps")
    raw = root / "mountain_raw.r32"
    if raw.exists():
        lowres, result = elevation(raw, 4097)
        result["correlationVsOriginalStride17"] = float(np.corrcoef(
            lowres[::17, ::17].ravel(), source[::34, ::34].ravel())[0, 1])
        report[raw.name] = result
    layer = root / f"scenes/Mountain.layers/{uuid}.voxel"
    if layer.exists():
        report[layer.name] = legacy(layer, uuid)
    helmet = json.loads((root / "DamagedHelmet.gltf").read_text())
    report["nonTerrainMaps"] = [image["uri"] for image in helmet["images"]]
    report["mapInventory"] = [p.relative_to(root).as_posix() for p in sorted(root.rglob("*"))
                              if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff",
                                                      ".tga", ".dds", ".r32", ".exr", ".bmp", ".ktx2"}]
    (out / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("Mountain pixels and world agree in XZ", out / "audit.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.assets, args.output)
