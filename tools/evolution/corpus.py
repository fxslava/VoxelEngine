"""Build nested page-count sweeps and a blind validation corpus from Mountain.

Run after capture.py and split.py with the same output directory. Only the
destination slot changes. The JSON sidecar records source byte offsets in
output order so any job can be compared directly to the captured stream.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import struct

JOB = 112
SIZES = (128, 512, 2048, 8192)


def keys(data):
    assert len(data) % JOB == 0
    return {struct.unpack_from('<4i', data, i) for i in range(0, len(data), JOB)}


def collect(stream, sites, excluded):
    # Match the 36-frame site windows and the post-cut delay in split.py.
    names = list(sites)
    rows = {name: {} for name in names}
    prior = set()
    offset = 4 + 4 * struct.unpack_from('<I', stream)[0]
    while offset < len(stream):
        frame, count = struct.unpack_from('<II', stream, offset)
        offset += 8
        name = names[min((frame - 1) // 36, len(names) - 1)]
        group = rows[name]
        for pos in range(offset, offset + count * JOB, JOB):
            k = struct.unpack_from('<4i', stream, pos)
            if name == 'Excavated':
                if frame <= 268:
                    prior.add(k)
                    continue
                if k in prior:
                    continue
            if k in excluded or k in group:
                continue
            ox, oy, oz, step = struct.unpack_from('<4f', stream, pos + 80)
            pitch = math.ldexp(step, k[3])
            centre = [o + (4 * a + 1.5) * pitch for o, a in zip((ox, oy, oz), k)]
            group[k] = (math.dist(centre, sites[name]), frame, pos)
        offset += count * JOB
    assert offset == len(stream)
    return rows


def quota(n, i, count):
    return n // count + int(i < n % count)


def clusters(rows, count, excluded, blind):
    # Use page-centre distance quantiles to separate the two workloads.
    # Within each LOD rank 4^3 groups by population, then by distance.
    # Keep neighbouring keys consecutive and rotate LODs between groups.
    ranked = sorted((v[0], k) for k, v in rows.items() if k not in excluded)
    n = len(ranked)
    pool = ranked[n // 2:] if blind else ranked[:n // 3]
    chunks = defaultdict(list)
    for distance, (x, y, z, lod) in pool:
        chunks[lod, x >> 2, y >> 2, z >> 2].append((distance, (x, y, z, lod)))
    levels = defaultdict(list)
    for chunk, members in chunks.items():
        levels[chunk[0]].append((-len(members), members[0][0], chunk, members))
    for queue in levels.values():
        queue.sort(reverse=True)
    order = sorted(levels, key=lambda l: (levels[l][-1][:2], l))
    out = []
    while len(out) < count:
        if not any(levels.values()):
            raise ValueError('Insufficient captured jobs')
        for lod in order:
            if levels[lod]:
                members = levels[lod].pop()[-1]
                out.extend(k for _, k in members[:count - len(out)])
    return out


def build(root):
    files = {f: (root / f).read_bytes() for f in
             ('stream.bin', 'sites.json', 'manifest.json', 'train.bin', 'hold.bin', 'fields.bin')}
    stream = files['stream.bin']
    sites = json.loads(files['sites.json'])
    manifest = json.loads(files['manifest.json'])
    assert files['fields.bin'] == stream[4:4 + 4 * struct.unpack_from('<I', stream)[0]]
    excluded = set()
    for part in ('train', 'hold'):
        data = files[part + '.bin']
        ids = keys(data)
        assert len(ids) == len(manifest[part]) == len(data) // JOB
        assert excluded.isdisjoint(ids)
        excluded.update(ids)
    rows = collect(stream, sites, excluded)
    metadata = {'inputs': {f: sha256(v).hexdigest() for f, v in files.items()},
                'selection': 'Nested nearest-third dense 4x4x4 chunks cycling LOD, blind farther half of remaining keys. Disjoint from train and hold.',
                'provenance': 'Ranges are half-open. sourceOffsets are byte offsets in stream.bin. Only bytes 16..19 of each job change.',
                'datasets': {}}
    for blind, sizes in [(False, SIZES), (True, [4096])]:
        chosen = {}
        for i, (name, group) in enumerate(rows.items()):
            chosen[name] = clusters(group, quota(max(sizes), i, len(rows)), excluded, blind)
            excluded.update(chosen[name])
        for n in sizes:
            label = 'blind' if blind else f'p{n}'
            buf = bytearray()
            offsets = []
            groups = {}
            for i, (name, group) in enumerate(rows.items()):
                subset = chosen[name][:quota(n, i, len(rows))]
                distances, frames, positions = zip(*(group[k] for k in subset))
                groups[name] = dict(slots=[len(offsets), len(offsets) + len(subset)],
                                    metres=[min(distances), max(distances)],
                                    frames=[min(frames), max(frames)])
                for pos in positions:
                    buf.extend(stream[pos:pos + 16])
                    buf.extend(struct.pack('<I', len(offsets)))
                    buf.extend(stream[pos + 20:pos + JOB])
                    offsets.append(pos)
            ids = keys(buf)
            assert len(ids) == n
            adjacent = sum((x+a, y+b, z+c, l) in ids for x, y, z, l in ids
                           for a, b, c in ((1,0,0), (0,1,0), (0,0,1)))
            lods = dict(sorted(Counter(k[3] for k in ids).items()))
            meta = dict(pages=n, sha256=sha256(buf).hexdigest(), facePairs=adjacent,
                        lods=lods, groups=groups, sourceOffsets=offsets)
            metadata['datasets'][label] = meta
            (root / (label + '.bin')).write_bytes(buf)
            print(label, n, 'pages', adjacent, 'face pairs', lods, meta['sha256'])
    (root / 'corpus.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    build(cli.parse_args().root)
