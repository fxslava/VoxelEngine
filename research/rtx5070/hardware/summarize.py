"""Summarize the diagnostic readbacks separately from all fitness timings."""
import argparse
import csv
import hashlib
import json
import lzma
from pathlib import Path
from statistics import median, quantiles

import numpy as np

from inspect_dxil import count, parse


def readback(root, label):
    path = root / f'counts-{label}.raw'
    data = path.read_bytes() if path.exists() else lzma.decompress(path.with_suffix('.raw.xz').read_bytes())
    words = np.frombuffer(data, dtype='<u4')
    n = 2048 * 64
    if len(words) != n * 5:
        raise ValueError(f'Expected 2048 pages in {path}')
    return *words[:4*n].reshape(-1, 4).T, words[4*n:]


def source_counts(root):
    a, _, b, c, d = readback(root, 'Counts')
    taps, _, planes, repeats, _ = readback(root, 'Reuse')
    fields = {'hashes': a & 65535, 'noise': (a >> 16) & 255, 'octaves': a >> 24,
              'visits': b & 65535, 'stoneBands': (b >> 16) & 255, 'waveWidth': b >> 24,
              'directoryReads': c & 65535, 'fieldWords': c >> 16}
    summary = {k: dict(mean=float(v.mean()), min=int(v.min()), max=int(v.max()), sum=int(v.sum()))
               for k, v in fields.items()}
    active, waves = int((d & 65535).sum()), int((d >> 16).sum())
    width = summary['waveWidth']['min']
    if (width <= 0 or width != summary['waveWidth']['max'] or
            active != summary['stoneBands']['sum'] or active > width * waves):
        raise ValueError("Invalid stone lane accounting")
    summary.update(samples=len(a), activeStoneLanes=active, stoneWaves=waves,
                   stoneLaneFraction=active/(waves * width),
                   fieldPayloadBytes=16*summary['directoryReads']['sum']+4*summary['fieldWords']['sum'],
                   overlap=int(taps.sum()), planes=int(planes.sum()), sameWarpCoordinates=int(repeats.sum()),
                   reuseFraction=float(taps.sum()/planes.sum()))
    summary['sha256'] = {}
    for name in ('Counts', 'Reuse', 'Wave'):
        raw = root / f'counts-{name}.raw'
        packed = raw.with_suffix('.raw.xz')
        data = raw.read_bytes() if raw.exists() else lzma.decompress(packed.read_bytes())
        summary['sha256'][name] = hashlib.sha256(data).hexdigest()
    if not np.all(readback(root, 'Wave')[3] == width):
        raise ValueError('Wave and Counts probes disagree')
    return summary


def stats(values):
    q = quantiles(values, n=10, method='inclusive')
    return dict(p10=q[0], median=median(values), p90=q[8])


def probes(folder):
    names = ('hot', 'stream', 'fp32_vector', 'fp32_scalar', 'fp16_vector',
             'fp16_scalar', 'wave_split', 'lane_split')
    with (folder / 'probes.csv').open() as file:
        rows = list(csv.DictReader(file))
    times = {key: [] for key in names}
    sums = {key: set() for key in names}
    if len(rows) != len(names) * 41:
        raise ValueError('Expected 41 complete blocks')
    for index, row in enumerate(rows):
        name = row['probe']
        if (len(times[name]) != int(row['round']) or
                divmod(index, len(names)) != (int(row['round']), int(row['order'])) or
                int(row['threads']) != (8388608 if name in names[:2] else 1048576)):
            raise ValueError('Invalid block')
        sums[name].add(row['first_mib_sum'])
        times[name].append(int(row['ticks']) / int(row['frequency']) * 1e6)
    if any(len(s) != 1 for s in sums.values()):
        raise ValueError('Unstable diagnostic checksum')
    if sums['hot'] != sums['stream']:
        raise ValueError('Mismatched copy output')
    analysis = {}
    for name in names:
        copy = name in names[:2]
        listing = (folder / (('copy' if copy else name) + '.ll')).read_text()
        ops = count(listing)
        # 2 x 16 B per copied record or 4 chains x 512 MAD x 2 FLOP.
        microseconds = median(times[name])
        rate = (32 * 8388608 / 1e3 if copy else 4096 * 1048576 / 1e6) / microseconds
        analysis[name] = dict(us=stats(times[name]), rate=rate, unit='GB/s' if copy else 'TFLOP/s',
                              **ops)
    pairs = [('hot', 'stream'), ('wave_split', 'lane_split'), ('fp32_scalar', 'fp16_scalar'),
             ('fp32_vector', 'fp16_vector'), ('fp32_scalar', 'fp32_vector'), ('fp16_scalar', 'fp16_vector')]
    ratios = {f'{a}/{b}': stats([x/y for x, y in zip(times[a], times[b])]) for a, b in pairs}
    for bits in (16, 32):
        a, b = [f'fp{bits}_{form}' for form in ('scalar', 'vector')]
        left, right = [parse((folder / f'{key}.ll').read_text()) for key in (a, b)]
        analysis[a]['sameBodyAsVector'] = left == right
        analysis[a]['sameSumAsVector'] = sums[a] == sums[b]
    return dict(probes=analysis, pairedTimeRatios=ratios)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    result = probes(args.root / 'hw')
    counts = source_counts(args.root)
    for key, digest in counts['sha256'].items():
        name = f'counts-{key}.raw'
        data = (args.root / name).read_bytes()
        packed = lzma.compress(data, preset=1)
        if hashlib.sha256(lzma.decompress(packed)).hexdigest() != digest:
            raise ValueError(f'Corrupt archive {name}')
        (here / (name+'.xz')).write_bytes(packed)
    (here / 'counts.json').write_text(json.dumps(counts, indent=2)+'\n')
    (here / 'probes.json').write_text(json.dumps(result, indent=2)+'\n')
    csv_text = (args.root / 'hw/probes.csv').read_text()
    (here / 'probes.csv').write_text(csv_text)
