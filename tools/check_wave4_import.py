"""Independent bounded Canyon oracle for the unedited, endpoint-mapped snapshots."""
import hashlib
import math
import struct
import sys
from compare_wave4 import journal


def digest(stream):
    h = hashlib.sha256()
    while block := stream.read(1024 * 1024):
        h.update(block)
    return h.hexdigest()


def validate(raw_path, first, second):
    with open(raw_path, "rb") as raw, journal(first) as atlas, journal(second) as other:
        checksum = digest(atlas)
        if checksum != digest(other):
            raise ValueError("Unedited journals are not byte-identical")
        atlas.seek(0)
        offsets = {}
        while header := atlas.read(96):
            words = struct.unpack("<24I", header)
            if words[0] != 0x31415456 or (words[1] == 1 and words[2:6] != (1, 0, 1, 0)):
                raise ValueError("Unexpected generation or layer")
            if words[1] == 3:
                if atlas.read(1):
                    raise ValueError("Expected one import transaction")
                break
            key = words[6], words[7], words[9]
            if words[1] != 1 or words[12] != 0 or key in offsets:
                raise ValueError("Unexpected page identity")
            offsets[key] = atlas.tell()
            atlas.seek(4096, 1)
        else:
            raise ValueError("Missing import commit")

        def height(level, x, z):
            pos = offsets[level, x // 32, z // 32]
            atlas.seek(pos + 4 * (x % 32 + 32 * (z % 32)))
            return struct.unpack("<f", atlas.read(4))[0]

        def endpoint(x, z):
            u, v = x * 8191 / 8192, z * 8191 / 8192
            i, j = int(u), int(v)
            a, b = u - i, v - j
            raw.seek(4 * (8192 * j + i))
            p, q = struct.unpack("<ff", raw.read(8))
            raw.seek(4 * (8192 * (j + 1) + i))
            r, s = struct.unpack("<ff", raw.read(8))
            return ((p * (1-a) + q*a) * (1-b) + (r * (1-a) + s*a) * b) * 2600

        checked = [0] * 11
        for level, tx, tz in offsets:
            size = 8192 >> level
            width = (size + 31) // 32
            if tx >= width or tz >= width:
                raise ValueError("Outside grid")
            # Sample opposite ends of each owner and a varying interior point.
            for u, v in [(0, 0), (31, 31), ((tx*7+tz*3)%32, (tz*13+tx)%32)]:
                x, z = min(tx*32+u, size-1), min(tz*32+v, size-1)
                expected = endpoint(x, z) if not level else sum(
                    height(level-1, 2*x+dx, 2*z+dz) for dz in range(2) for dx in range(2)) / 4
                actual = height(level, x, z)
                if not math.isfinite(actual) or struct.pack("<f", expected) != struct.pack("<f", actual):
                    raise ValueError(f"Mismatch L{level} ({x},{z}) expected {expected} saw {actual}")
                checked[level] += 1
        if len(offsets) != 87383:
            raise ValueError("Missing pages")
        print(f"Identical journals SHA256 {checksum}, {len(offsets)} pages")
        print(f"Exact binary32 comparisons {sum(checked)}, L0 through L10 {checked}")


if __name__ == "__main__":
    validate(*sys.argv[1:])
