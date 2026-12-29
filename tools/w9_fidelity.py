"""Independent BC7 validation. Run after conversion with Python 3.11+, NumPy and Pillow.

python -B tools/w9_fidelity.py --scenes out/migration/assets/scenes --output out/fidelity.json
"""
import argparse
import json
from pathlib import Path
import struct
import zlib

import numpy as np
from PIL import Image, __version__ as pillow_version


def decode(blocks):
    """Use Pillow's native BCN codec, independently of both VVM decoders."""
    blocks = np.asarray(blocks, dtype=np.uint8).reshape(-1, 16)
    if np.any((blocks[:, 0] & 127) != 64):
        raise ValueError("unexpected BC7 block mode")
    pixels = Image.frombytes("RGBA", (4, len(blocks)*4), blocks.tobytes(), "bcn", (7, "BC7"))
    return np.asarray(pixels).reshape(-1, 4)


class Metrics:
    def __init__(self):
        # Four per-channel histograms of absolute byte error and leakage.
        self.error = np.zeros((4, 256), dtype=np.int64)
        self.zero = np.zeros_like(self.error)
        self.false = np.zeros((4, 4, 2), dtype=np.int64)
        self.thresholds = (26, 64, 128, 192)
        self.empty = 0
        self.leak = 0

    def add(self, source, result):
        empty = ~source.any(axis=1)
        self.empty += int(empty.sum())
        self.leak += int(result[empty].any(axis=1).sum())
        diff = np.abs(source.astype(np.int16) - result)
        for c in range(4):
            self.error[c] += np.bincount(diff[:, c], minlength=256)
            zero = source[:, c] == 0
            self.zero[c] += np.bincount(result[zero, c], minlength=256)
        for i, t in enumerate(self.thresholds):
            actual, predicted = source >= t, result >= t
            self.false[i, :, 0] += (~actual & predicted).sum(axis=0)
            self.false[i, :, 1] += (actual & ~predicted).sum(axis=0)

    def report(self):
        n = int(self.error[0].sum())
        if not n:
            raise ValueError("empty fidelity sample")
        weights = np.arange(256) / 255.
        return dict(texels=n, empty_texels=self.empty, empty_texels_with_leak=self.leak,
                    mae=(self.error @ weights / n).tolist(),
                    rmse=np.sqrt(self.error @ weights**2 / n).tolist(),
                    p99=[int(np.searchsorted(row.cumsum(), n*.99))/255 for row in self.error],
                    maximum=[int(row.nonzero()[0][-1])/255 for row in self.error],
                    zero_samples=self.zero.sum(axis=1).tolist(),
                    zero_samples_with_leak=self.zero[:, 1:].sum(axis=1).tolist(),
                    mean_leak_when_zero=(self.zero @ weights /
                                         np.maximum(1, self.zero.sum(axis=1))).tolist(),
                    thresholds_u8={t: dict(false_positive=f[:, 0].tolist(),
                                           false_negative=f[:, 1].tolist(),
                                           error_rate=(f.sum(axis=1)/n).tolist())
                                   for t, f in zip(self.thresholds, self.false)})


def synthetic():
    from voxel_masks import encode_bc7
    rng = np.random.default_rng(907)
    size = 4096
    # Uniform noise plus independent, spatially smooth ramps with hard zero
    # boundaries. The latter model overlapping scalar fields at a sparse edge.
    noise = rng.integers(0, 256, (size, 16, 4), dtype=np.uint8)
    noise[rng.random(noise.shape) < .15] = 0
    noise[rng.random(noise.shape[:2]) < .02] = 0
    x, z = np.meshgrid(np.arange(4)-1.5, np.arange(4)-1.5)
    ramps = (rng.uniform(-100, 260, (size, 1, 4))
             + rng.normal(0, 30, (size, 1, 4))*x.reshape(1, 16, 1)
             + rng.normal(0, 30, (size, 1, 4))*z.reshape(1, 16, 1))
    for name, source in [('independent_noise', noise),
                         ('independent_ramps', ramps.round().clip(0, 255).astype(np.uint8))]:
        encoded = encode_bc7(source.copy())
        actual = decode(encoded)
        reference = source.reshape(-1, 4)
        raw, gated = Metrics(), Metrics()
        raw.add(reference, actual)
        gated.add(reference, np.where(reference.any(axis=1)[:, None], actual, 0))
        yield name, dict(correlation=np.corrcoef(reference.T).tolist(), raw=raw.report(),
                         with_support=gated.report(), rgba8_bytes=source.nbytes,
                         bc7_bytes=encoded.nbytes)


def read_dataset(path, codec, magic=b"VVM1"):
    header = struct.Struct("<4s3I4f2I")
    with path.open("rb") as stream:
        values = header.unpack(stream.read(header.size))
    if values[0] != magic or values[3] != codec:
        raise ValueError(f"{path}: wrong header")
    count = values[8]
    dtype = np.dtype([("key", "<i4", 4), ("crc", "<u4")])
    data = np.dtype([("support", "<u8"), ("height", "<i2", 16),
                     ("pixels", "u1", 64 if codec else 256)])
    if header.size + count * (dtype.itemsize + data.itemsize) != path.stat().st_size:
        raise ValueError(f"{path}: invalid size")
    index = np.memmap(path, dtype, "r", offset=header.size, shape=(count,))
    pages = np.memmap(path, data, "r", offset=header.size+count*dtype.itemsize, shape=(count,))
    for i, page in enumerate(pages):
        if zlib.crc32(page.tobytes()) != index["crc"][i]:
            raise ValueError(f"{path}: CRC failure in page {i}")
    return values[:3] + values[4:], index["key"], pages


def compare(directory, lod, *, colormap=False):
    if colormap:
        magic = b"VVC1"
        ref = directory / f"Mountain.Color.L{lod}.rgba8.vvc"
        bc = directory / f"Mountain.Color.L{lod}.vvc"
        if not ref.is_file() and (directory / f"Mountain.Color.L{lod}.bc7.vvc").is_file():
            ref, bc = bc, directory / f"Mountain.Color.L{lod}.bc7.vvc"
    else:
        magic = b"VVM1"
        ref = directory / f"Mountain.L{lod}.rgba8.vvm"
        bc = directory / f"Mountain.L{lod}.vvm"
    desc, keys, pages = read_dataset(ref, 0, magic)
    other, compressed_keys, encoded = read_dataset(bc, 1, magic)
    if desc != other or desc[1] != lod or not np.array_equal(keys, compressed_keys):
        raise ValueError("reference and BC7 datasets have different layouts")
    raw, gated, supported = Metrics(), Metrics(), Metrics()
    for start in range(0, len(pages), 1024):
        a, b = pages[start:start+1024], encoded[start:start+1024]
        if any(not np.array_equal(a[field], b[field]) for field in ("support", "height")):
            raise ValueError("surface metadata changed in compression")
        mask = ((a["support"][:, None] >> np.arange(64, dtype=np.uint64)) & 1).astype(bool).ravel()
        reference = a["pixels"].reshape(-1, 4)
        actual = decode(b["pixels"])
        if reference[~mask].any():
            raise ValueError("reference has data outside support")
        if colormap and not np.all(reference[mask, 3] == 255):
            raise ValueError("colormap alpha disagrees with support")
        raw.add(reference, actual)
        gated.add(reference, np.where(mask[:, None], actual, 0))
        supported.add(reference[mask], actual[mask])
    return dict(pages=len(pages), rgba8_bytes=ref.stat().st_size, bc7_bytes=bc.stat().st_size,
                raw=raw.report(), with_support=gated.report(), supported_only=supported.report())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=Path, help="directory with Mountain.L{2,3}[.rgba8].vvm")
    parser.add_argument("--colormaps", type=Path, help="directory with Mountain.Color.L{2,3}[.rgba8].vvc")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    known = np.frombuffer(bytes.fromhex("40c01ff40302fe1f1132547698badcfe"), dtype=np.uint8)
    if decode(known)[[0, 8, 15]].tolist() != [[0, 64, 128, 254], [135, 97, 61, 153], [255, 127, 1, 63]]:
        raise RuntimeError("BC7 decoder self-test failed")
    report = dict(pillow=pillow_version, numpy=np.__version__, seed=907, channel_order="RGBA",
                  **dict(synthetic()))
    if args.scenes:
        for lod in (2, 3):
            report[f"Mountain.L{lod}"] = compare(args.scenes, lod)
    if args.colormaps:
        for lod in (2, 3):
            report[f"Mountain.Color.L{lod}"] = compare(args.colormaps, lod, colormap=True)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
