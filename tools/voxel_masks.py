"""Offline Virtual Voxel Masks conversion. Run from a resolved sparse checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from time import perf_counter
import zlib

import numpy as np


MOUNTAIN = {"Mountain", "MountainVirtual", "MountainCaves", "Gallery",
            "Section", "SplineGallery", "LongRun"}
ORIGIN = (-1000., -50., -1000.)
L0 = 2000 / 4096
WEIGHTS = np.array([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64])
HEIGHT = "assets/mountain.r32"
COLOR = "assets/Mountain_Albedo.png"


def _encode(blocks):
    # BC7 mode 6. Keep both endpoint p-bits zero, preserving absent
    # channels. Use the actual uniform RGBA metric, including alpha.
    data = blocks.astype(np.float32)
    lo, hi = data.min(axis=1), data.max(axis=1)
    sparse = (data.max(axis=2) == 0).any(axis=1)
    multi = np.count_nonzero(hi, axis=1) > 1
    if np.any(multi):
        # Principal direction, constrained through zero for sparse blocks.
        mean = data.mean(axis=1, keepdims=True)
        mean[sparse] = 0
        residual = data - mean
        # Start from the greatest variance component to avoid the
        # (1,1,1,1) null space of negatively correlated channels.
        variance = (residual ** 2).sum(axis=1)
        axis = np.eye(4, dtype=np.float32)[variance.argmax(axis=1)]
        for _ in range(6):
            projected = np.einsum("ntc,nc->nt", residual, axis)
            axis = np.einsum("ntc,nt->nc", residual, projected)
            axis /= np.maximum(1e-10, np.linalg.norm(axis, axis=1, keepdims=True))
        projected = np.einsum("ntc,nc->nt", residual, axis)
        lo[multi] = (mean[:, 0] + projected.min(axis=1, keepdims=True) * axis)[multi]
        hi[multi] = (mean[:, 0] + projected.max(axis=1, keepdims=True) * axis)[multi]
        lo[sparse] = 0
    lo = np.clip(np.rint(lo / 2), 0, 127).astype(np.uint64)
    hi = np.clip(np.ceil(hi / 2), 0, 127).astype(np.uint64)
    first, last = lo.astype(np.float32) * 2, hi.astype(np.float32) * 2
    delta = last - first
    t = np.einsum("ntc,nc->nt", data - first[:, None], delta)
    t *= 64 / np.maximum(1, (delta ** 2).sum(axis=1, keepdims=True))
    indices = np.searchsorted((WEIGHTS[:-1] + WEIGHTS[1:]) / 2, t).astype(np.uint64)
    # Anchor index drops the high bit. Swapping the endpoints leaves
    # the interpolation unchanged because weights[i]+weights[15-i]=64.
    flip = indices[:, 0] > 7
    lo[flip], hi[flip] = hi[flip], lo[flip]
    indices[flip] = 15 - indices[flip]
    out = np.zeros((len(data), 2), dtype="<u8")
    out[:, 0] = 1 << 6
    for channel in range(4):
        out[:, 0] |= lo[:, channel] << (7 + 14 * channel)
        out[:, 0] |= hi[:, channel] << (14 + 14 * channel)
    out[:, 1] = indices[:, 0] << 1
    for i in range(1, 16):
        out[:, 1] |= indices[:, i] << (4 * i)
    return out.view(np.uint8)


def encode_bc7(blocks):
    """Encode N x 16 x 4 uint8 independent channels to N x 16 BC7 bytes."""
    if blocks.dtype != np.uint8 or blocks.shape[1:] != (16, 4):
        raise ValueError("Expected uint8[N,16,4]")
    out = np.zeros((len(blocks), 16), dtype=np.uint8)
    out[:, 0] = 64
    nonempty = np.flatnonzero(blocks.any(axis=(1, 2)))
    for i in range(0, len(nonempty), 8192):
        subset = nonempty[i:i+8192]
        out[subset] = _encode(blocks[subset])
    return out


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_vvm(path, lod, origin, pitch, keys, support, heights, pixels,
              *, reference=False, groups=1, surface=True, colormap=False):
    """Keys are N x (x,y,z,group), sorted by (group,z,y,x). No dense allocation."""
    if (lod not in (2, 3) or not 1 <= groups <= 64 or pitch <= 0 or
            not np.isfinite([*origin, pitch]).all()):
        raise ValueError("Invalid VVM layout")
    n = len(keys)
    if not (pixels.shape == (n, 64, 4) and pixels.dtype == np.uint8 and
            heights.shape == (n, 16) and support.shape == (n, 64) and
            keys.shape == (n, 4)):
        raise ValueError("Inconsistent page arrays")
    if n:
        if (support.dtype != bool or keys.dtype.kind not in "iu" or
                np.any(keys < -2**31) or np.any(keys >= 2**31) or
                heights.dtype.kind != "i" or np.any(heights < -32768) or np.any(heights > 32767)):
            raise ValueError("Invalid VVM page metadata")
        if not (keys[:, 3].min() >= 0 and keys[:, 3].max() < groups and
                np.all(np.lexsort(keys.T) == np.arange(n)) and
                not np.any((keys[1:] == keys[:-1]).all(axis=1))):
            raise ValueError("Bad VVM page order or group")
        if not (pixels.any(axis=(1, 2)).all() and
                np.all(support | ~pixels.any(axis=2))):
            raise ValueError("Empty page or weight outside support")
    if colormap and (groups != 1 or not surface or
                     not np.array_equal(support, pixels[:, :, 3] > 0)):
        raise ValueError("A VVC1 page requires one surface group with alpha coverage")
    magic = b"VVC1" if colormap else b"VVM1"
    header = struct.pack("<4sIII4fII", magic, lod, groups, int(not reference),
                         *origin, pitch, n, int(surface))
    payload = np.empty((n, 40 + (256 if reference else 64)), dtype=np.uint8)
    payload[:, :8] = np.packbits(support, axis=1, bitorder="little")
    payload[:, 8:40] = np.ascontiguousarray(heights, dtype="<i2").view(np.uint8)
    if reference:
        payload[:, 40:] = pixels.reshape(n, 256)
    else:
        payload[:, 40:] = encode_bc7(pixels.reshape(-1, 16, 4)).reshape(n, 64)
    index = np.empty((n, 5), dtype="<u4")
    index[:, :4] = keys
    index[:, 4] = np.fromiter(map(zlib.crc32, payload), dtype="<u4", count=n)
    with path.open("xb") as target:
        target.write(header)
        index.tofile(target)
        payload.tofile(target)
    return {"file": path.name, "sha256": digest(path), "bytes": path.stat().st_size,
            "pages": n, "lod": lod, "pitch": pitch, "codec": "RGBA8" if reference else "BC7_UNORM"}


def mountain_sources(assets, *, color_l2=None):
    # Keep the 16-bit albedo precision. The green excess in Mountain is
    # subtle, particularly on the shaded side of the ridge.
    try:
        import pyspng
    except ImportError:
        pyspng = None
        from torchvision.io import read_file, decode_png

    raw = np.memmap(assets[HEIGHT]["source"], dtype="<f4", mode="r", shape=(8193, 8193))
    low, high = float(raw.min()), float(raw.max())
    if not np.isfinite([low, high]).all() or low >= high:
        raise ValueError("Invalid Mountain height range")
    # Match the four clamped L0 taps of importMountain.hlsl and
    # migrate_mountain.py. Keep an endpoint for the last closed footprint.
    j = np.arange(4097) * 2
    k = np.maximum(0, j - 1)
    elevation = np.zeros((4097, 4097), dtype=np.float64)
    for u in (j, k):
        for v in (j, k):
            elevation += (raw[np.ix_(u, v)] - low) / (high - low)
    elevation *= 300 / 4  # metres above the world origin
    rgb = (pyspng.load(Path(assets[COLOR]["source"]).read_bytes())[:, :, :3].transpose(2, 0, 1)
           if pyspng else decode_png(read_file(assets[COLOR]["source"])).numpy())
    if rgb.shape != (3, 8193, 8193) or rgb.dtype != np.uint16:
        raise ValueError("Expected registered Mountain RGB16 albedo")
    linear = ((np.arange(65536, dtype=np.float64) / 65535) ** 2.2).astype(np.float32)
    # Linear-light chromatic excess. Smoothly reject neutral and warm rock
    # and taper to full suitability near the 95th percentile of the source.
    # Average *after* mapping so small green patches survive downsampling.
    weight = np.empty((4096, 4096), dtype=np.float32)
    for z in range(0, 4096, 64):
        stripe = linear[rgb[:, 2*z:2*z+128, :8192]]
        if color_l2 is not None:
            # One independent RGB average per 8x8 source footprint. Preserve
            # linear floats until the final quantization at the requested LOD.
            color_l2[z//4:z//4+16] = stripe.reshape(3, 16, 8, 1024, 8).mean(axis=(2, 4)).transpose(1, 2, 0)
        r, g, b = stripe
        green = (g - np.maximum(r, b)) / (r + g + b + .01)
        t = np.clip((green - .006) / .05, 0, 1)
        weight[z:z+64] = (t*t*(3-2*t)).reshape(64, 2, 4096, 2).mean(axis=(1, 3))
    return elevation, weight, {"heightRange": [low, high], "sourceDimensions": [8193, 8193],
                               "meanSuitability": float(weight.mean())}


def coverage(elevation, weight, step, center, filtered, bottom, top):
    # Reconstruct from the mask lattice at every L0 sample. This isolates
    # attachment error from BC7, rendered mesh LOD and missing residency.
    pos = np.arange(4096) / step - .5
    i = np.floor(pos).astype(int)
    f = pos - i
    a, b = i.clip(0, len(center)-1), (i+1).clip(0, len(center)-1)
    cells = np.arange(4096) // step
    green = steep = missed = passed = passed_steep = 0
    sum_error = sum_height = 0.
    for z in range(0, 4096, 64):
        rows = slice(z, z+64)
        def bilinear(data):
            x = data[a[rows]] * (1-f[rows, None]) + data[b[rows]] * f[rows, None]
            return x[:, a] * (1-f) + x[:, b] * f
        h = elevation[rows, :-1]
        error = np.abs(h - bilinear(center))
        y = np.floor(h / (L0 * step))
        index = np.ix_(cells[rows], cells)
        active = filtered[index] > 0
        cliff = active & ((top[index] - bottom[index]) >= 2)
        missed += int(np.count_nonzero(active & ((y < bottom[index]) | (y > top[index]))))
        green += int(active.sum())
        steep += int(cliff.sum())
        passed += int(np.count_nonzero(active & (error <= 1)))
        passed_steep += int(np.count_nonzero(cliff & (error <= 1)))
        if weight is not None:
            sum_error += np.abs(bilinear(filtered) / 255 - weight[rows]).sum()
        sum_height += error[active].sum()
    result = dict(activeL0=green, steepL0=steep, missedSupportL0=missed,
                  heightMaeMetres=sum_height / max(1, green),
                  within1m=passed / max(1, green), steepWithin1m=passed_steep / max(1, steep))
    if weight is not None:
        result["weightMaeL0"] = sum_error / 4096**2
    return result


def rasterize(elevation, weight, lod, *, color_l2=None):
    step = 1 << lod
    pitch = L0 * step
    n = 4096 // step
    if color_l2 is None:
        filtered = np.rint(weight.reshape(n, step, n, step).mean(axis=(1, 3)) * 255).astype(np.uint8)
    else:
        if weight is not None or color_l2.shape != (1024, 1024, 3):
            raise ValueError("Colormap coverage must be independent of vegetation")
        color = color_l2 if lod == 2 else color_l2.reshape(n, 2, n, 2, 3).mean(axis=(1, 3))
        # Black is valid. Every source XZ column contributes its own
        # conservative vertical span, including bare rock and snow.
        filtered = np.full((n, n), 255, dtype=np.uint8)
    center = elevation[step//2::step, step//2::step]
    # The full set of Y cells intersected over the closed XZ footprint of
    # this cell. A continuous bilinear patch attains extrema at corners.
    # Shared edge taps make the shell connected even across chunk seams.
    windows = np.lib.stride_tricks.sliding_window_view(elevation, (step+1, step+1))[::step, ::step]
    bottom = np.floor(windows.min(axis=(2, 3)) / pitch).astype(np.int32)
    top = np.floor(windows.max(axis=(2, 3)) / pitch).astype(np.int32)
    z, x = np.nonzero(filtered)
    spans = top[z, x] - bottom[z, x] + 1
    y = np.arange(spans.sum()) + np.repeat(bottom[z, x] - (spans.cumsum() - spans), spans)
    z, x = np.repeat(z, spans), np.repeat(x, spans)
    # Group only intersected cells. Sort by sparse page address in ZYX.
    plane = n // 4
    levels = int(top.max()) // 4 + 1
    ids, page = np.unique((z//4 * levels + y//4) * plane + x//4, return_inverse=True)
    cz, cy = np.divmod(ids // plane, levels)
    cx = ids % plane
    keys = np.column_stack((cx, cy, cz, np.zeros_like(ids)))
    pixels = np.zeros((len(ids), 64, 4), dtype=np.uint8)
    cell = x%4 + 4*(z%4) + 16*(y%4)
    channel = 0 if color_l2 is None else 3
    pixels[page, cell, channel] = filtered[z, x]
    support = pixels[:, :, channel] != 0
    if color_l2 is not None:
        rgb = np.rint(color * 255).astype(np.uint8)
        pixels[page, cell, :3] = rgb[z, x]
    # Populate every column in an allocated page, including zero-weight
    # neighbours needed for attachment. No height-only page is allocated.
    t = np.arange(16)
    h = center[cz[:, None]*4 + t//4, cx[:, None]*4 + t%4]
    heights = np.rint((h / pitch - 4*cy[:, None]) * 1024)
    if np.any(np.abs(heights[support.reshape(len(ids), 4, 16).any(axis=1)]) >= 32768):
        raise ValueError("Attachment offset overflow on an occupied column")
    heights = heights.clip(-32768, 32767).astype("<i2")
    metrics = coverage(elevation, weight, step, center, filtered, bottom, top)
    metrics.update(nonzeroColumns=len(spans), supportedCells=len(y), maxColumnSpan=int(spans.max()),
                   exactLatticeCoverage=float(np.count_nonzero(support)) / len(y),
                   occupiedFraction=float(support.mean()), rgba8Bytes=40 + 316 * len(ids))
    if color_l2 is not None:
        metrics["quantizationMaeRGB"] = np.abs(rgb / 255. - color).mean(axis=(0, 1)).tolist()
    if metrics["missedSupportL0"] or metrics["exactLatticeCoverage"] != 1.:
        raise ValueError("Lost surface coverage")
    return (keys, support, heights, pixels), metrics


# Earlier scene generation ignored these two files. Never pick up arbitrary
# private journals from a user's primary checkout.
FROZEN = {
    "assets/scenes/voxelized.layers/8858e30c6cac9cf4.voxel":
        "f4a04dc98e164901bd376e32a2a089669ce7d2b0251d3dc119ef0a063e670af2",
    "assets/scenes/voxelized_rebake.layers/f25a41e7ad47d3b5.voxel":
        "80a7fa70c0bd01f91252feaccf360fe74371967afe28477070f673e60179661f",
}


def frozen_layer(root, key, world):
    if key not in FROZEN:
        raise ValueError(f"Unmapped frozen layer {key}")
    path = (root / key).resolve(strict=True)
    if not path.is_relative_to(root) or digest(path) != FROZEN[key]:
        raise ValueError(f"Expected original frozen layer {key} with SHA256 {FROZEN[key]}")
    with path.open("rb") as source:
        header = struct.unpack("<4sI4xQ36x3I", source.read(68))
    if header != (b"VXLR", 1, int(path.stem, 16), world["gridX"], world["gridY"], world["gridZ"]):
        raise ValueError(f"Incompatible frozen layer {key}")
    return dict(source=str(path), sha256=FROZEN[key], bytes=path.stat().st_size)


def convert(inputs, output, default_lod=2, reference=False, local_root=None, *,
            color_bc7=True, color_fallback=None):
    started = perf_counter()
    assets = inputs["assets"]
    if local_root is None:
        worktrees = subprocess.check_output(["git", "worktree", "list", "--porcelain"])
        local_root = Path(worktrees.decode().splitlines()[0].removeprefix("worktree "))
    local_root = local_root.resolve(strict=True)
    dependencies = {}
    if default_lod not in (2, 3):
        raise ValueError("Expected mask LOD 2 or 3")
    output.mkdir(parents=True, exist_ok=False)
    scenes = output / "assets/scenes"
    scenes.mkdir(parents=True)
    manifest = dict(commit=inputs["commit"], inputOids={k: v["oid"] for k, v in assets.items()},
                    defaultLod=default_lod, scenes={}, datasets={})
    color_l2 = np.empty((1024, 1024, 3), dtype=np.float32)
    elevation, weight, manifest["mountain"] = mountain_sources(assets, color_l2=color_l2)
    average = color_l2.mean(axis=(0, 1), dtype=np.float64).tolist()
    fallback = average if color_fallback is None else list(color_fallback)
    if len(fallback) != 3 or not all(0 <= c <= 1 for c in fallback):
        raise ValueError("Expected three linear fallback channels in [0,1]")
    manifest["colormap"] = dict(version=1, source=COLOR, transfer="pow(encoded,2.2)",
                                meanLinearRGB=average, fallback=fallback)
    manifest["sourceSeconds"] = perf_counter() - started
    for lod in (2, 3):
        tick = perf_counter()
        pages, metrics = rasterize(elevation, weight, lod)
        name = f"Mountain.L{lod}"
        args = (lod, ORIGIN, L0 * 2**lod, *pages)
        report = write_vvm(scenes / f"{name}.vvm", *args)
        report.update(metrics, seconds=perf_counter() - tick)
        if reference:
            report["reference"] = write_vvm(scenes / f"{name}.rgba8.vvm", *args, reference=True)
        manifest["datasets"][name] = report
        print(name, report, flush=True)
        del pages, args

        tick = perf_counter()
        pages, metrics = rasterize(elevation, None, lod, color_l2=color_l2)
        name = f"Mountain.Color.L{lod}"
        args = (lod, ORIGIN, L0 * 2**lod, *pages)
        report = write_vvm(scenes / f"{name}.vvc", *args, reference=not color_bc7, colormap=True)
        report.update(metrics, seconds=perf_counter() - tick)
        if reference and color_bc7:
            report["reference"] = write_vvm(scenes / f"{name}.rgba8.vvc", *args,
                                             reference=True, colormap=True)
        manifest["datasets"][name] = report
        print(name, report, flush=True)
        del pages, args

    sources = {k: Path(v["source"]) for k, v in assets.items() if k.endswith(".scene")}
    sources.update({p.as_posix(): p for p in sorted(Path("tests/fixtures").rglob("*.scene"))})
    empty = (np.empty((0, 4), int), np.empty((0, 64), bool), np.empty((0, 16), "<i2"),
             np.empty((0, 64, 4), np.uint8))
    for key, path in sources.items():
        scene = json.loads(path.read_text(encoding="utf-8-sig"))
        if scene.get("format") != "dx12engine.scene" or "voxelMasks" in scene or "voxelColormap" in scene:
            raise ValueError(f"Expected unmigrated scene {key}")
        if Path(key).is_absolute() or ".." in Path(key).parts:
            raise ValueError(f"Unsafe scene name {key}")
        target = output / key
        target.parent.mkdir(parents=True, exist_ok=True)
        world = scene.get("voxelWorld", {})
        origin = tuple(world.get("worldMin", ORIGIN))
        pitch = (world.get("worldMax", [1000])[0] - origin[0]) / (world.get("gridX", 128)*32)
        mountain = target.stem in MOUNTAIN and key.startswith("assets/scenes/")
        if mountain and (origin != ORIGIN or pitch != L0 or
                         world["worldMax"] != [1000, 250, 1000] or world["gridZ"] != 128):
            raise ValueError(f"Unexpected Mountain transform in {key}")
        if mountain:
            name = f"Mountain.L{default_lod}.vvm"
            scene["voxelColormap"] = dict(version=1, file=f"Mountain.Color.L{default_lod}.vvc",
                                           fallback=fallback)
        else:
            name = f"{target.stem}.L{default_lod}.vvm"
            manifest["datasets"][key] = write_vvm(target.with_name(name), default_lod, origin,
                                                   pitch * 2**default_lod, *empty, surface=False)
        scene["voxelMasks"] = {"file": name, "channelNames": ["Vegetation"] if mountain else []}
        target.write_bytes((json.dumps(scene, indent=2, ensure_ascii=False) + "\n").encode())
        check = json.loads(target.read_bytes())
        check.pop("voxelMasks")
        if mountain:
            check.pop("voxelColormap")
        if check != json.loads(path.read_text(encoding="utf-8-sig")):
            raise ValueError(f"Unexpected changes in {key}")
        stem = Path(key).with_suffix("").as_posix()
        sidecars = [k for k in assets if k.startswith(stem + ".") and k != key]
        missing = [f"{stem}.layers/{e['uuid']}.voxel" for e in scene["entities"]
                   if e.get("voxelLayer", {}).get("source") == 1
                   and f"{stem}.layers/{e['uuid']}.voxel" not in assets]
        for layer in missing:
            dependencies[layer] = frozen_layer(local_root, layer, world)
            sidecars.append(layer)
        if mountain:
            sidecars.extend([HEIGHT, COLOR, "assets/Mountain_Norm.png", "assets/scenes/Mountain.w6f"])
        elif key == "assets/scenes/Canyon.scene":
            sidecars.append("assets/heightmaps/Canyon.r32")
        manifest["scenes"][key] = dict(inputSha256=digest(path), outputSha256=digest(target),
                                       dataset=name, originalFieldsPreserved=True,
                                       sidecars=sorted(set(sidecars)), localDependencies=missing)
        if mountain:
            manifest["scenes"][key]["colormap"] = scene["voxelColormap"]["file"]
    manifest["localDependencies"] = dependencies
    (output / "local-assets.tsv").write_bytes(
        "".join(f"{key}\t{v['source']}\n" for key, v in dependencies.items()).encode("utf-8"))
    manifest["seconds"] = perf_counter() - started
    (output / "migration.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(len(sources), "scenes in", manifest["seconds"], "seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("out/dev/src/editor/inputs.json"))
    parser.add_argument("--output", type=Path, required=True, help="New destination folder")
    parser.add_argument("--default-lod", type=int, choices=(2, 3), default=2)
    parser.add_argument("--reference", action="store_true", help="Also write uncompressed RGBA8 oracles")
    parser.add_argument("--color-bc7", action=argparse.BooleanOptionalAction, default=True,
                        help="Encode BC7 color fields by default. Use --no-color-bc7 for RGBA8 only.")
    parser.add_argument("--color-fallback", type=float, nargs=3, metavar=("R", "G", "B"),
                        help="Linear colormap fallback (default: measured mean)")
    parser.add_argument("--local-root", type=Path, help="Root containing pinned legacy assets (default primary checkout)")
    args = parser.parse_args()
    convert(json.loads(args.inputs.read_text()), args.output, args.default_lod, args.reference, args.local_root,
            color_bc7=args.color_bc7, color_fallback=args.color_fallback)
