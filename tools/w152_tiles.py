"""Compile periodic, linear meadow textures from individual Wave 15.2 footprints.

Python 3.11+, numpy, cbor2. See docs/w152-tiles.md for the binary contract.
"""
import argparse
import hashlib
import json
import math
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cbor2
import numpy as np

HEADER = struct.Struct("<4s7I")
PRESETS = {"sparse": .35, "meadow": 1., "dense": 4.}
MASTER = 2048
VERSION = 1


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass
class Species:
    uri: str
    weight: float
    scale: tuple
    yaw: tuple
    center: tuple
    extent: tuple
    levels: list
    digest: str


def sources(folder, scene):
    """Read the scene mix without baking painted or scene-dependent colors."""
    mix = []
    for layer in scene["proceduralMaterials"]["distributions"]:
        uri = layer["uri"]
        if (not layer["enabled"] or layer["weight"] <= 0 or
                layer["field"] != "0000000000000000" or
                not uri.startswith("dist://") or uri == "dist://Rock"):
            continue
        name = uri[7:]
        require(name and all(c.isalnum() or c in "_-" for c in name), "Invalid asset ID")
        raw = (folder / (name + ".isodist")).read_bytes()
        doc = cbor2.loads(raw)
        require(doc["version"] in (2, 3) and doc["uri"] == uri, f"Missing v2/v3 asset {uri}")
        f = doc["footprint"]
        require(f["revision"] == 1 and not f["cluster"], f"Need individual bake of {uri}")
        n = f["resolution"]
        require(n in (32, 64, 128, 256, 512) and len(f["mips"]) == n.bit_length(),
                f"Invalid pyramid in {uri}")
        levels = []
        for m in f["mips"]:
            color = np.frombuffer(m["color"], "u1").reshape(n, n, 4).astype("f4") / 255
            nt = np.frombuffer(m["normals"], "u1").reshape(n, n, 4).astype("f4") / 255
            nt[..., :3] = 2 * nt[..., :3] - 1
            # Carry tint as a separate attribute, never apply it to RGB.
            color[..., :3] *= color[..., 3:4]
            nt *= color[..., 3:4]
            levels.append(np.pad(np.concatenate((color, nt), axis=2), ((0, 1), (0, 1), (0, 0))))
            n //= 2
        extent = (f["extentX"], f["extentZ"])
        scale = (layer["scale"][0] * doc["minScale"], layer["scale"][1] * doc["maxScale"])
        yaw = tuple(math.radians(a + b) for a, b in
                    zip(layer["yaw"], (doc["minYaw"], doc["maxYaw"])))
        require(0 < scale[0] <= scale[1] and min(extent) > 0 and
                levels[0][..., 3].max() > 0, f"Invalid dimensions or empty footprint {uri}")
        mix.append(Species(uri, layer["weight"], scale, yaw, (f["centerX"], f["centerZ"]),
                           extent, levels, hashlib.sha256(raw).hexdigest()))
    require(mix, "No enabled unmasked vegetation assets found")
    return mix


def positions(mix, width, spacing, multiplier, seed):
    """Generate on a torus. Randomize draw order to avoid layer-order color bias."""
    rng = np.random.Generator(np.random.PCG64(seed))
    plants = []
    for i, plant in enumerate(mix):
        count = round(multiplier * plant.weight * (width / spacing)**2)
        require(len(plants) + count <= 1_000_000, "Recipe exceeds one million instances")
        roots = rng.random((count, 2))
        angles = rng.uniform(*plant.yaw, count)
        scales = rng.uniform(*plant.scale, count)
        for (x, z), angle, scale in zip(roots, angles, scales):
            plants.append((i, x, z, math.cos(angle), math.sin(angle), scale))
    require(plants, "No plants at this width and density")
    rng.shuffle(plants)
    return plants


def stamp(dst, asset, x, z, c, s, scale):
    """Rasterize a rotated footprint at a continuous root in pixel coordinates.

    Inverse map pixel centers before wrapping destination indices. Crossing a
    corner affects all four quadrants with one consistent source-over order.
    """
    n = len(dst)
    w, h = (e * scale for e in asset.extent)
    dx, dz = (e * scale for e in asset.center)
    cx, cz = x + c*dx - s*dz, z + s*dx + c*dz
    level = max(0, round(math.log2((len(asset.levels[0])-1) / min(w, h))))
    src = asset.levels[min(level, len(asset.levels)-1)]
    side = len(src) - 1
    # Include half a sample beyond every edge for transparent-border bilinear.
    rx = .5 * (abs(c)*w + abs(s)*h) * (1 + 1/side)
    rz = .5 * (abs(s)*w + abs(c)*h) * (1 + 1/side)
    require(2*max(rx, rz) + 2 < n, "Footprint spans a period. Increase --width.")
    col = np.arange(math.floor(cx-rx), math.ceil(cx+rx), dtype="i4")
    row = np.arange(math.floor(cz-rz), math.ceil(cz+rz), dtype="i4")
    tx = (col + .5 - cx).astype("f4")[None, :]
    tz = (row + .5 - cz).astype("f4")[:, None]
    u = (c*tx + s*tz) * (side/w) + (.5*side-.5)
    v = (-s*tx + c*tz) * (side/h) + (.5*side-.5)
    j, i = np.nonzero((u > -1) & (v > -1) & (u < side) & (v < side))
    u, v = u[j, i], v[j, i]
    left, top = np.floor(u).astype("i4"), np.floor(v).astype("i4")
    a = (u - left).astype("f4")[:, None]
    b = (v - top).astype("f4")[:, None]
    # Last row and column are transparent padding, also accessed by index -1.
    lo = src[top, left] * (1-a) + src[top, left+1] * a
    hi = src[top+1, left] * (1-a) + src[top+1, left+1] * a
    sample = lo * (1-b) + hi * b
    sample[:, 4], sample[:, 6] = (c*sample[:, 4] - s*sample[:, 6],
                                  s*sample[:, 4] + c*sample[:, 6])
    jj = row[j] % n
    ii = col[i] % n
    dst[jj, ii] = sample + dst[jj, ii] * (1-sample[:, 3:4])


def raster(mix, plants, width):
    tile = np.zeros((MASTER, MASTER, 8), dtype="f4")
    for i, x, z, c, s, scale in plants:
        stamp(tile, mix[i], x*MASTER, z*MASTER, c, s, scale*MASTER/width)
    return tile


def encode(tile):
    """Quantize a single level without feeding quantization into coarser levels."""
    packed = np.empty(tile.shape, dtype="u1")
    for y in range(0, len(tile), 64):
        line = tile[y:y+64].copy()
        alpha = line[..., 3]
        divisor = np.maximum(alpha, 1.e-12)
        line[..., :3] /= divisor[..., None]
        line[..., 7] /= divisor
        normals = line[..., 4:7]
        length = np.sqrt((normals * normals).sum(axis=2))
        normals[length < 1.e-12] = (0, 1, 0)
        normals /= np.where(length < 1.e-12, 1, length)[..., None]
        normals *= .5
        normals += .5
        packed[y:y+64] = np.clip(line * 255 + .5, 0, 255).astype("u1")
    # Extend RGB and normals one texel into transparent areas, including across
    # the seam. The gutter has zero alpha and never contributes to later mips.
    alpha = packed[..., 3]
    empty = alpha == 0
    if empty.any():
        best = np.zeros_like(alpha)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            nearby = np.roll(alpha, (dy, dx), axis=(0, 1))
            j, i = np.nonzero(empty & (nearby > best))
            best[j, i] = nearby[j, i]
            packed[j, i] = packed[(j-dy) % len(tile), (i-dx) % len(tile)]
            alpha[j, i] = 0
    return packed


def write_pyramid(tile, files):
    n = len(tile)
    while True:
        if n <= max(files):
            packed = encode(tile)
            color = packed[..., :4].tobytes()
            normals = packed[..., 4:].tobytes()
            for size, stream in files.items():
                if size >= n:
                    stream.write(color)
                    stream.write(normals)
        if n == 1:
            return
        tile = .25*(tile[::2, ::2] + tile[1::2, ::2] + tile[::2, 1::2] + tile[1::2, 1::2])
        n //= 2


def validate(path, expected, reference):
    """Check persisted header, lengths, encoded normals and integrated energy."""
    digest = hashlib.sha256()
    levels = []
    with path.open("rb") as file:
        header = file.read(HEADER.size)
        require(HEADER.unpack(header) == expected, f"Bad header {path}")
        digest.update(header)
        n = expected[2]
        for _ in range(expected[3]):
            maps = []
            for _ in range(2):
                raw = file.read(n*n*4)
                digest.update(raw)
                maps.append(np.frombuffer(raw, "u1").reshape(n, n, 4))
            rgba, nt = maps
            a = rgba[..., 3]
            coverage = a.mean() / 255
            rgb = [np.mean(rgba[..., k].astype("f4") * a, dtype="f8") / 65025 for k in range(3)]
            require(abs(coverage-reference[3]) <= .51/255, "Alpha drift exceeds UNORM rounding")
            require(np.max(np.abs(np.array(rgb)-reference[:3])) < 1.01/255, "Albedo energy drift")
            norm2 = sum((nt[..., k].astype("f4")/127.5-1)**2 for k in range(3))
            require(np.all((a == 0) | (np.abs(norm2 - 1) < .014)), "Invalid normals")
            item = dict(size=n, coverage=coverage, premultipliedRGB=rgb)
            if not levels:
                # Pixel centers on either side are neighbors, not duplicates.
                tex = a.astype("f4") / 255
                item["edgeMeanJumpXZ"] = [float(abs(tex[:, 0]-tex[:, -1]).mean()),
                                          float(abs(tex[0]-tex[-1]).mean())]
                item["interiorMeanJumpXZ"] = [float(abs(np.diff(tex, axis=k)).mean()) for k in (1, 0)]
            levels.append(item)
            n //= 2
        require(n == 0 and not file.read(1), "Incorrect mip count or trailing bytes")
    return dict(file=path.name, sha256=digest.hexdigest(), bytes=path.stat().st_size, levels=levels)


def seam_test(mix, width):
    # Render across four corners and compare against a circular shift of the
    # same stamps near the center, including a second partially occluding stamp.
    side = 512
    for plant in mix:
        for angle in (.43, 1.25):
            src = np.zeros((side, side, 8), dtype="f4")
            shifted = np.zeros_like(src)
            scale = min(MASTER/width, side/(4*max(plant.extent)))
            for x, z in ((0.25, .75), (-3.5, .25)):
                args = math.cos(angle), math.sin(angle), scale
                stamp(src, plant, x, z, *args)
                stamp(shifted, plant, x+side//2, z+side//2, *args)
            require(np.allclose(src, np.roll(shifted, (side//2, side//2), axis=(0, 1)), atol=1.e-6),
                    f"Boundary mismatch {plant.uri}")


def compile_variant(mix, args, preset, variant):
    from contextlib import ExitStack
    seed = (args.seed + variant) & 0xffffffff
    width_mm = round(args.width * 1000)
    width = width_mm / 1000
    plants = positions(mix, width, args.spacing, PRESETS[preset]*args.density, seed)
    counts = Counter(mix[p[0]].uri for p in plants)
    tile = raster(mix, plants, width)
    reference = tile[..., :4].mean(axis=(0, 1), dtype="f8")
    require(np.isfinite(reference).all() and reference[3] > 0, "Empty or invalid tile")
    paths, headers = {}, {}
    with ExitStack() as stack:
        files = {}
        for size in args.sizes:
            paths[size] = args.output / f"{preset}-{variant}-{size}.isotile"
            stream = stack.enter_context(paths[size].open("xb"))
            headers[size] = (b"ISTL", VERSION, size, size.bit_length(), width_mm, len(plants), seed, 0)
            stream.write(HEADER.pack(*headers[size]))
            files[size] = stream
        write_pyramid(tile, files)
    del tile
    verified = [validate(paths[size], headers[size], reference) for size in args.sizes]
    print(f"{preset}-{variant}    {len(plants)} plants    {100*reference[3]:.3f}% coverage", flush=True)
    return dict(preset=preset, variant=variant, seed=seed, instances=len(plants), counts=counts,
                widthMM=width_mm, multiplier=PRESETS[preset]*args.density, textures=verified)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("individual", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", choices=[1024, 2048], default=[1024, 2048])
    parser.add_argument("--presets", nargs="+", choices=list(PRESETS), default=["meadow"])
    parser.add_argument("--variants", type=int, default=1)
    parser.add_argument("--seed", type=int, default=152007)
    parser.add_argument("--width", type=float, default=16, help="Physical tile side in metres")
    parser.add_argument("--spacing", type=float, default=.24, help="Production candidate spacing (m)")
    parser.add_argument("--density", type=float, default=1, help="Multiplier applied to all presets")
    args = parser.parse_args()
    require(0 < args.variants <= 64 and 0 <= args.seed <= 0xffffffff, "Invalid variants or seed")
    require(0 < args.width <= 1000 and .001 <= args.spacing <= 100 and 0 < args.density <= 100,
            "Invalid width, spacing or density")
    require(len(set(args.presets)) == len(args.presets) and len(set(args.sizes)) == len(args.sizes),
            "Repeated size or preset")
    require(not args.output.exists() or not any(args.output.iterdir()), "Use a fresh output directory")
    raw = args.scene.read_bytes()
    mix = sources(args.individual, json.loads(raw))
    seam_test(mix, args.width)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = dict(version=VERSION, master=MASTER, spacing=args.spacing,
                    sceneSHA256=hashlib.sha256(raw).hexdigest(),
                    sources=[dict(uri=m.uri, weight=m.weight, scale=m.scale, yawRadians=m.yaw,
                                  sourceSHA256=m.digest) for m in mix],
                    recipes=[compile_variant(mix, args, preset, variant)
                             for preset in args.presets for variant in range(args.variants)])
    with (args.output / "manifest.json").open("x", encoding="utf8") as manifest:
        json.dump(metadata, manifest, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
