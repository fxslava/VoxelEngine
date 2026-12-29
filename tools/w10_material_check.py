"""Check Mountain's verified W6 field against actual ISOLITH_MATERIAL_DUMP jobs.

The C++ w6_compare oracle checks the decoder using the capture's own inputs.
This check independently joins those inputs to nodes of the original field.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


def mapped_field(runtime):
    assets = json.loads((runtime / "inputs.json").read_text())["assets"]
    files = dict(row.split("\t", 1) for row in (runtime / "assets.tsv").read_text(encoding="utf8").splitlines())
    recipe_key = "assets/scenes/Mountain.w6.json"
    field_key = "assets/scenes/Mountain.w6f"
    for key in (recipe_key, field_key):
        if (runtime / key).exists() or Path(files[key]) != Path(assets[key]["source"]):
            raise ValueError(f"Local override or changed mapping for {key}")
    recipe = json.loads(Path(files[recipe_key]).read_text(encoding="utf-8-sig"))
    if not recipe["enabled"] or recipe["field"] != "Mountain.w6f":
        raise ValueError("Mountain does not select the original field")
    data = Path(files[field_key]).read_bytes()
    if hashlib.sha256(data).hexdigest() != assets[field_key]["oid"] or data[:4] != b"W6F1":
        raise ValueError("Mountain field differs from verified input")
    palette = np.frombuffer(data, "<f4", 24, 4).reshape(8, 3)
    levels = {}
    offset = 100
    for lod in (5, 6, 7):
        side = 1 + (4096 >> lod)
        nodes = np.frombuffer(data, "<f2", side * side * 32, offset).reshape(side, side, 32)
        if not np.isfinite(nodes).all() or not np.allclose(nodes[:, :, :8].sum(2, dtype="f4"), 1, atol=.001):
            raise ValueError(f"Invalid surface weights at L{lod}")
        levels[lod] = nodes
        offset += nodes.nbytes
    if offset != len(data):
        raise ValueError("Unexpected trailing field data")
    return palette, levels


def compare(path, palette, levels):
    data = path.read_bytes()
    n, half_count = struct.unpack_from("<II", data)
    if not 0 < n <= 2048 or len(data) != 8 + n * (112 + 1024) + 2 * half_count:
        raise ValueError("Malformed capture")
    jobs = np.frombuffer(data, "<i4", n * 28, 8).reshape(n, 28)
    decoded = jobs[:, 3]
    lod, stride = map(int, jobs[0, 6:8])
    if (np.any(jobs[:, 6:8] != [lod, stride]) or stride not in (32, 256)
            or np.any((decoded < -4) | (decoded > 3))):
        raise ValueError("Invalid LOD or layout")
    if np.any(jobs[:, 20:24].view("<f4") != [-1000, -50, -1000, 2000 / 4096]):
        raise ValueError("Wrong Mountain transform")
    # Brick keys are world lattice coordinates in groups of four samples.
    nodes = levels[lod]
    x, z = (jobs[:, [0, 2]] >> (lod - 2 - decoded[:, None])).T
    surface = (x >= 0) & (z >= 0) & (x < len(nodes) - 1) & (z < len(nodes) - 1)
    if not surface.any() or np.any((jobs[:, 26] & 1) != surface):
        raise ValueError("Missing or incorrect field support")
    x = x[surface, None] + [0, 1, 0, 1]
    z = z[surface, None] + [0, 0, 1, 1]
    expected = nodes[z, x].astype("<f4")
    # The residency provider uses the field histogram and measured residual.
    rgb = .32 * (expected[:, :, :8] @ palette) + .68 * expected[:, :, 8:11]
    features = np.frombuffer(data, "<f2", half_count, 8 + n * 112).reshape(-1, stride)
    indices = jobs[surface, 8:12]
    if np.any(indices < 0) or np.any(indices >= len(features)):
        raise ValueError("Invalid surface node index")
    actual = features[indices, :32]
    if np.any(actual[:, :, :8] != expected[:, :, :8]) or np.any(actual[:, :, 11:] != expected[:, :, 11:]):
        raise ValueError("Captured palette or surface features differ from W6F1")
    # Allow one half ULP step for host FMA and FP16 rounding differences.
    delta = abs(actual[:, :, 8:11].view("<u2").astype("i4") - rgb.astype("<f2").view("<u2"))
    if delta.max() > 1:
        raise ValueError("Captured albedo differs from W6F1")
    output = np.frombuffer(data, "u1", n * 1024, len(data) - n * 1024).reshape(n, 64, 16)
    groups = {}
    for level in np.unique(decoded[surface]):
        colors = output[(decoded == level) & surface, :, :3].reshape(-1, 3)
        groups[int(level)] = dict(samples=len(colors), meanRGB8=colors.mean(0).round(3).tolist(),
                                  minRGB8=colors.min(0).tolist(), maxRGB8=colors.max(0).tolist())
    return dict(capture=str(path), latentLOD=lod, jobs=n, surfaceJobs=int(surface.sum()),
                verifiedCorners=x.size, maxAlbedoULP=int(delta.max()), decodedLevels=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", nargs="+", type=Path)
    parser.add_argument("--runtime", type=Path, default=Path("out/dev/src/editor"))
    args = parser.parse_args()
    field = mapped_field(args.runtime)
    print(json.dumps([compare(path, *field) for path in args.captures], indent=2))
