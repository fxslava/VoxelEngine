"""Audit the VVF1 Mountain seed against all 4096² L0 height taps, without rendering."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import zlib

import numpy as np

PITCH = 2000/512


def read_fields(path):
    data = path.read_bytes()
    if zlib.crc32(memoryview(data)[:-4]) != struct.unpack("<I", data[-4:])[0]:
        raise ValueError("VVF checksum")
    f = io.BytesIO(data)

    def get(fmt):
        return struct.unpack("<"+fmt, f.read(struct.calcsize("<"+fmt)))

    if get("4sIQ") != (b"VVF1", 4, 5):
        raise ValueError("Expected unedited Mountain seed")
    for index in range(4):
        if get("Q") != (index+1,):
            raise ValueError("Unexpected field ID")
        label = f.read(get("I")[0]).decode()
        description = f.read(get("I")[0]).decode()
        descriptor = get("3I4fI4f5I")
        if (descriptor[:12] != (0, 0, 1, -1000., -50., -1000., PITCH/8, 3, 0, 0, 0, 0)
                or not description.startswith("[geology:")):
            raise ValueError("Unexpected sparse lattice")
        # A dense test-only view of one scalar at a time, with a page of guard cells.
        volume = np.zeros((88, 512, 512), dtype=np.float32)
        for _ in range(descriptor[-1]):
            x, y, z, kind = get("3iI")
            if not (0 <= x < 128 and -1 <= y < 21 and 0 <= z < 128 and kind in (1, 2)):
                raise ValueError("Out-of-range page")
            values = np.frombuffer(f.read(16 if kind==1 else 1024), dtype="<f4")[::4]
            volume[4*y+4:4*y+8, 4*z:4*z+4, 4*x:4*x+4] = values.reshape(-1, 4, 4) if kind==2 else values[0]
        yield label, volume
    if f.tell() != len(data)-4:
        raise ValueError("Unexpected trailing data")


def check(path):
    asset = json.loads(Path("out/dev/src/editor/inputs.json").read_text())["assets"]["assets/mountain.r32"]
    with Path(asset["source"]).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != asset["oid"]:
            raise ValueError("Source height identity")
    raw = np.memmap(asset["source"], dtype="<f4", mode="r", shape=(8193, 8193))
    low, high = float(raw.min()), float(raw.max())
    # Independently build the clamped 2x2 L0 footprint by slicing instead of a meshgrid.
    h = np.zeros((4096, 4096), dtype=np.float64)
    for dz in [0, -1]:
        for dx in [0, -1]:
            stripe = raw[max(-dz, 0):8192+dz:2, max(-dx, 0):8192+dx:2]
            # The first -1 tap clamps to index 0, not index 1.
            h[-dz:, -dx:] += (stripe-low)/(high-low)
            if dz:
                h[0, -dx:] += (raw[0, -dx:8192+dx:2]-low)/(high-low)
            if dx:
                h[-dz:, 0] += (raw[-dz:8192+dz:2, 0]-low)/(high-low)
            if dx and dz:
                h[0, 0] += (raw[0, 0]-low)/(high-low)
    h *= 75/PITCH
    # For trilinear Y sampling both owner taps must match the column's authored weight.
    y = np.floor(h-.5).astype(np.int16)+4
    xz = np.arange(4096)//8
    results = {}
    total = np.zeros((512, 512), dtype=np.float64)
    for label, volume in read_fields(path):
        maxima = volume.max(axis=0)
        total += maxima
        mismatch = 0
        for start in range(0, 4096, 128):
            z = xz[start:start+128, None]
            owner = y[start:start+128]
            target = maxima[z, xz]
            mismatch += int(np.count_nonzero((volume[owner, z, xz] != target) |
                                             (volume[owner+1, z, xz] != target)))
        results[label] = dict(mismatchedL0=mismatch, activeL0=64*int(np.count_nonzero(maxima)),
                              meanWeight=float(maxima.mean(dtype=np.float64)),
                              occupiedCells=int(np.count_nonzero(volume)))
    print(json.dumps(dict(samplesPerField=y.size, fields=results, maxSum=float(total.max()),
                          meanResidual=float(np.maximum(0, 1-total).mean())), indent=2))
    if total.max()>1.000001 or any(v["mismatchedL0"] or not v["activeL0"] for v in results.values()):
        raise ValueError("Geology support mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    check(parser.parse_args().archive)
