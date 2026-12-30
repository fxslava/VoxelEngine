"""Audit v3 conversion and compare 4, 8 and 16 weighted colors on stored captures.

Usage: python -B tests/w153_baker.py <input-library> <baked-library>
Requires numpy and cbor2. The optional --study switch accepts v2 projection
libraries too. Report JSON to stdout, never modify input or output assets.
"""
import argparse
import json
from pathlib import Path

import cbor2
import numpy as np


def pixels(payload, n):
    return np.frombuffer(payload, "u1").reshape(n, n, 4).astype(np.float64)


def quantize(rgb, weights, capacity):
    # Independent high-precision implementation of the deterministic histogram
    # fit. Resolve ties by bin index. Float32 tie cases can reorder centers.
    codes = ((rgb.astype(np.int32) >> 3) @ np.array([1, 32, 1024])).ravel()
    count = np.bincount(codes, weights)
    keep = count > 0
    sums = np.stack([np.bincount(codes, weights * channel) for channel in rgb.T], axis=1)
    mass = count[keep]
    points = sums[keep] / mass[:, None] / 255
    centers = np.average(points, weights=mass, axis=0)[None, :]
    distance = np.full(len(points), 4.)
    while len(centers) < capacity:
        distance = np.minimum(distance, ((points - centers[-1])**2).sum(axis=1))
        score = distance * mass**.25
        if score.max() < 1.e-10:
            break
        centers = np.vstack([centers, points[score.argmax()]])
    for _ in range(10):
        index = ((points[:, None, :] - centers[None, :, :])**2).sum(axis=2).argmin(axis=1)
        centers = np.array([np.average(points[index == i], weights=mass[index == i], axis=0)
                            for i in np.unique(index)])
    return centers


def rms(rgb, weights, centers):
    residual = np.full(len(rgb), np.inf)
    for center in centers:
        residual = np.minimum(residual, ((rgb / 255 - center)**2).sum(axis=1))
    return float(np.sqrt(np.average(residual, weights=weights)))


def check(source, target, study):
    original = cbor2.loads(source.read_bytes())
    data = cbor2.loads(target.read_bytes())
    for key in ("uri", "models", "pivot", "rotation", "offset", "scale", "views",
                "mode", "cutoff", "inheritance", "tint"):
        assert original[key] == data[key], (target, key)
    f = data["footprint"]
    n = f["resolution"]
    rgba = pixels(f["mips"][0]["color"], n)
    active = rgba[..., 3] > 0
    rgb, mass = rgba[active, :3], rgba[active, 3]
    assert len(rgb), target
    mean = np.average(rgb / 255, weights=mass, axis=0)
    assert np.allclose(f["stats"]["meanAlbedo"], mean)
    row = {"asset": target.stem, "bytes": target.stat().st_size}
    if study:
        row["linear_rgb_rms"] = {k: rms(rgb, mass, quantize(rgb, mass, k)) for k in (4, 8, 16)}
        if data["version"] == 2:
            return row
    assert data["version"] == 3 and f["vistaRevision"] == 1
    palette = np.asarray(f["palette"])
    assert palette.shape[1] == 4 and 1 <= len(palette) <= f["paletteSize"]
    assert np.all((palette >= 0) & (palette <= 1))
    assert np.all(np.diff(palette[:, 3]) <= 0)
    assert np.isclose(palette[:, 3].sum(), 1)
    assert np.allclose(palette[:, :3].T @ palette[:, 3], mean, atol=1.e-6)
    assert len(f["response"]) == 4 and all(0 <= c <= 8 for c in f["response"])
    row["stored_linear_rgb_rms"] = rms(rgb, mass, palette[:, :3])
    base = pixels(f["mips"][0]["vista"], n)
    row["transparent_soil_ao_texels"] = int(np.count_nonzero((base[..., 0] < 255) & ~active))
    row["soil_visibility"] = base[..., 0].mean()/255
    row["leaf_visibility"] = np.average(base[active, 1], weights=mass)/255
    row["vista_bytes"] = 0
    assert len(f["mips"]) == n.bit_length()
    for i, mip in enumerate(f["mips"]):
        size = n >> i
        color = pixels(mip["color"], size)
        normal = pixels(mip["normals"], size)[..., :3] / 127.5 - 1
        depth = np.frombuffer(mip["depth"], "<f4").reshape(size, size)
        material = pixels(mip["vista"], size)
        row["vista_bytes"] += len(mip["vista"])
        assert np.all((depth >= 0) & (depth <= 1))
        assert np.allclose(np.linalg.norm(normal[color[..., 3] > 0], axis=1), 1, atol=.008)
        assert abs(color[..., 3].mean()-rgba[..., 3].mean()) < 1
        assert np.max(np.abs((color[..., :3]*color[..., 3:]).mean(axis=(0, 1))/255 -
                             mean*rgba[..., 3].mean())) < 2
        def reduce(a):
            return a.reshape(size, 1 << i, size, 1 << i).sum(axis=(1, 3))
        alpha = rgba[..., 3]
        area = reduce(alpha)
        ground = reduce(base[..., 0]) / (4**i)
        leaf = np.divide(reduce(base[..., 1] * alpha), area, where=area > 0,
                         out=np.full_like(area, 255.))
        roughness = np.minimum(1., np.sqrt(f["roughness"]**2 + .5*material[..., 3]/255))
        assert np.max(abs(material[..., 0]-ground)) < .501
        assert np.max(abs(material[..., 1]-leaf)) < .501
        assert np.max(abs(material[..., 2]-roughness*255)) < .501
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--study", action="store_true")
    args = parser.parse_args()
    files = sorted(args.source.glob("*.isodist"))
    assert files
    rows = [check(file, args.target / file.name, args.study) for file in files]
    assert sum(r.get("transparent_soil_ao_texels", 0) for r in rows) or all("vista_bytes" not in r for r in rows)
    report = {"assets": rows, "total_bytes": sum(r["bytes"] for r in rows),
              "total_vista_bytes": sum(r.get("vista_bytes", 0) for r in rows)}
    if args.study:
        report["mean_rms"] = {k: np.mean([r["linear_rgb_rms"][k] for r in rows]) for k in (4, 8, 16)}
    print(json.dumps(report, indent=2))
