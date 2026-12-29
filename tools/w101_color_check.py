"""Verify Mountain VVC1 colors from the original RGB16 map, including bare terrain."""
import argparse
import json
from pathlib import Path

import numpy as np

from voxel_masks import COLOR, digest
from w9_fidelity import read_dataset
from w9_map import mapped


def check_level(path, lod, source):
    desc, keys, pages = read_dataset(path, 0, b"VVC1")
    step = 2 << lod
    side = 8192 // step
    if desc != (b"VVC1", lod, 1, -1000., -50., -1000., 2000 / side, len(keys), 1):
        raise ValueError(f"{path}: wrong registration or format")
    # Integrate directly from all 16-bit texels in FP64 for each lattice.
    # This deliberately bypasses the converter's FP32, two-stage L3 filter.
    reference = np.empty((side, side, 3), dtype=np.float64)
    lut = (np.arange(65536, dtype=np.float64) / 65535) ** 2.2
    for channel, plane in enumerate(source):
        for row in range(0, side, 16):
            stripe = lut[plane[row*step:(row+16)*step, :8192]]
            reference[row:row+16, :, channel] = stripe.reshape(16, step, side, step).mean(axis=(1, 3))
    visited = np.zeros((side, side), dtype=bool)
    peak = np.zeros(3)
    total = np.zeros(3)
    count = 0
    for i in range(0, len(keys), 1024):
        batch = pages[i:i+1024]
        block = batch["pixels"].reshape(-1, 64, 4)
        support = (batch["support"][:, None] >> np.arange(64, dtype=np.uint64)) & 1
        if np.any(block[:, :, 3] != support*255) or block[support == 0].any():
            raise ValueError("Alpha or bytes outside support")
        page, cell = np.nonzero(support)
        x = keys[i+page, 0]*4 + cell%4
        z = keys[i+page, 2]*4 + (cell//4)%4
        if np.any((x < 0) | (z < 0) | (x >= side) | (z >= side)):
            raise ValueError("Out-of-range column")
        visited[z, x] = True
        delta = np.abs(block[page, cell, :3] / 255. - reference[z, x])
        peak = np.maximum(peak, delta.max(axis=0))
        total += delta.sum(axis=0)
        count += len(delta)
    if not visited.all() or peak.max() > .5/255 + 5e-7:
        raise ValueError(f"Missing columns or wrong linear albedo at L{lod}: {peak}")
    return dict(columns=int(visited.sum()), coveredTexels=count, maxLinearError=peak.tolist(),
                meanAbsoluteLinearError=(total/count).tolist(), meanSource=reference.mean(axis=(0, 1)).tolist())


def check(runtime, migration):
    from torchvision.io import read_file, decode_png
    assets = json.loads((runtime/"inputs.json").read_text())["assets"]
    if digest(Path(assets[COLOR]["source"])) != assets[COLOR]["oid"]:
        raise ValueError("Albedo no longer matches verified inputs")
    source = decode_png(read_file(assets[COLOR]["source"])).numpy()
    if source.shape != (3, 8193, 8193) or source.dtype != np.uint16:
        raise ValueError("Expected registered Mountain RGB16 albedo")
    baseline = mapped(runtime, migration)
    result = {}
    scene = json.loads(baseline["assets/scenes/Mountain.scene"].read_text())
    binding = scene["voxelColormap"]
    key = "assets/scenes/" + binding["file"]
    for lod in (2, 3):
        files = mapped(runtime, migration, color_lod=lod, color_bc7=False)
        if any(files[k] != path for k, path in baseline.items() if k != key):
            raise ValueError("Changing colormap LOD changed another input")
        result[lod] = check_level(files[key], lod, source)
    return dict(binding=binding, levels=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("migration", type=Path)
    parser.add_argument("--runtime", type=Path, default=Path("out/dev/src/editor"))
    args = parser.parse_args()
    print(json.dumps(check(args.runtime, args.migration), indent=2))
