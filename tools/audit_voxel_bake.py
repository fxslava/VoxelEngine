"""Audit a .voxel sidecar cascade by cascade, off the GPU.

    python tools/audit_voxel_bake.py assets/scenes/<scene>.layers/*.voxel

Exits non-zero when a cascade is absent, holds no chunks, or has a container the
runtime would refuse. Written because "OfflineVoxelizer writes every cascade" was a
claim nothing could check without booting the engine -- and a sidecar baked before the
CSG-overflow fix stops at LOD4, which reads at runtime as a world with no far field.

Parses the layer directory, then every container header + TOC, and reports whether each
cascade's containers are structurally valid and carry real payload -- which is the claim
"OfflineVoxelizer writes every cascade" reduced to something checkable without a device.
"""
import struct, sys, collections

HDR = 24
TOC = 20

def container_report(blob):
    """(status, format, occupancy_bits, chunk_count, payload_bytes)"""
    if len(blob) < HDR:
        return "TooShort", None, 0, 0, 0
    chunkCount, totalSize, r0, r1, occLo, occHi = struct.unpack_from('<IIIIII', blob, 0)
    tagMagic = (r0 >> 24) & 0xFF
    fmt = (r0 >> 16) & 0xFF
    occ = occLo | (occHi << 32)
    bits = bin(occ).count('1')
    if bits != chunkCount:
        return "CountMismatch", fmt, bits, chunkCount, 0
    if chunkCount == 0:
        return "EmptyContainer", fmt, 0, 0, 0
    if len(blob) < HDR + chunkCount * TOC:
        return "TooShort", fmt, bits, chunkCount, 0

    payload = 0
    for i in range(chunkCount):
        base = HDR + i * TOC
        idx, volCount, volOff, dataOff, counts = struct.unpack_from('<IIIII', blob, base)
        seed = counts & 0xFFFF
        pay = (counts >> 16) & 0xFFFF
        payload += seed * 2 + pay * 2 + volCount * 4
    return "Ok", fmt, bits, chunkCount, payload


def audit(path):
    d = open(path, 'rb').read()
    o = 0
    def u32():
        nonlocal o
        v = struct.unpack_from('<I', d, o)[0]; o += 4; return v
    def u64():
        nonlocal o
        v = struct.unpack_from('<Q', d, o)[0]; o += 8; return v

    magic, ver, flags = u32(), u32(), u32()
    uuid = u64(); order = u32(); blend = u32(); radius = u32()
    minc = (u32(), u32(), u32()); maxc = (u32(), u32(), u32())
    grid = (u32(), u32(), u32())
    nameBytes = u32(); sectorCount = u32()
    o += nameBytes

    entries = []
    for _ in range(sectorCount):
        lod = u32(); si = u32(); occ = u64(); off = u64(); nb = u32(); pad = u32()
        entries.append((lod, si, occ, off, nb))

    print(f"== {path}")
    print(f"   world grid {grid}, authored chunk box {minc}..{maxc}, "
          f"{'RAW' if flags & 1 else 'COMPRESSED'}")
    print(f"   {'LOD':>3} {'sectors':>7} {'chunks':>7} {'payload MiB':>11} {'avg B/chunk':>11}  status")

    per = collections.defaultdict(lambda: collections.Counter())
    tot = collections.defaultdict(lambda: [0, 0, 0])   # sectors, chunks, payload

    for lod, si, occ, off, nb in entries:
        blob = d[off:off + nb]
        status, fmt, bits, cc, payload = container_report(blob)
        per[lod][status] += 1
        # occupancy in the DIRECTORY must match the container's own
        if bits != bin(occ).count('1'):
            per[lod]["DirectoryOccupancyMismatch"] += 1
        t = tot[lod]
        t[0] += 1; t[1] += cc; t[2] += payload

    worst = 0
    for lod in sorted(tot):
        s, c, p = tot[lod]
        avg = (p / c) if c else 0
        status = ", ".join(f"{k}x{v}" for k, v in sorted(per[lod].items()))
        flag = ""
        if per[lod].get("Ok", 0) != s:
            flag = "   <-- NOT ALL CONTAINERS PARSE"
            worst = 1
        elif c == 0:
            flag = "   <-- NO CHUNKS"
            worst = 1
        print(f"   L{lod:<2} {s:>7} {c:>7} {p / (1024 * 1024):>11.2f} {avg:>11.0f}  {status}{flag}")

    cascades = sorted(tot)
    missing = [l for l in range(11) if l not in tot]
    print(f"   cascades present: {cascades}")
    if missing:
        # A cascade with no sector at all is the failure this tool exists for: the far
        # field is streamed from the bake and nothing else, so an absent cascade is a
        # band of the world that can never be drawn.
        print(f"   !! cascades ABSENT from the bake: {missing}")
        worst = 1
    print()
    return worst


rc = 0
for p in sys.argv[1:]:
    rc |= audit(p)
sys.exit(rc)
