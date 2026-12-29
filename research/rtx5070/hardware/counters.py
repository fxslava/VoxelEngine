"""Extract only interior DX12 samples from the six isolated Nsight Systems runs."""
import argparse
from bisect import bisect_left, bisect_right
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
from statistics import median, mean

HERE = Path(__file__).resolve().parent
METRICS = dict(
    gr='GR Active',
    active='SMs Active',
    issue='SM Issue',
    warps='Compute Warps in Flight',
    dram_read='DRAM Read Bandwidth',
    dram_write='DRAM Write Bandwidth',
)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def samples(db, name):
    args = [v for v, in db.execute("SELECT value FROM META_DATA_CAPTURE "
                                  "WHERE name LIKE 'PROCESS_0:ARGUMENT_%' ORDER BY name")]
    if args != ['p8192', '400', '1', 'diagnostic', 'Ref']:
        raise ValueError(f'Unexpected profiler arguments {args}')
    keys = [v + ' [Throughput %]' for v in METRICS.values()]
    data = {}
    for t, key, value in db.execute("""SELECT g.timestamp, m.metricName, g.value
            FROM GPU_METRICS g JOIN TARGET_INFO_GPU_METRICS m USING(typeId,metricId)
            WHERE m.metricName LIKE '%[Throughput %]'"""):
        if key in keys:
            data.setdefault(t, {})[key] = value
    times = sorted(data)
    if abs(median(b - a for a, b in zip(times, times[1:])) - 100000) > 1000:
        raise ValueError('Expected 10 kHz samples')
    spans = list(db.execute("""SELECT start, end FROM DX12_WORKLOAD JOIN StringIds ON id=nameId
                            WHERE value='ID3D12CommandQueue::ExecuteCommandLists' ORDER BY start"""))
    if len(spans) != 403:
        raise ValueError(f'{name} malformed workload count {len(spans)}')
    # Skip upload and validation bookends. Trim at least one sample period
    # at each edge, plus time at the tail to reduce Detail contamination.
    for i, (start, end) in enumerate(spans[2:-1]):
        first = bisect_left(times, start + 110000)
        last = bisect_right(times, end - 150000)
        if last <= first:
            raise ValueError(f'No samples available for {name} round {i}')
        for t in times[first:last]:
            values = {k: data[t][v] for k, v in zip(METRICS, keys)}
            yield dict(id=name, round=i, span_ns=end-start, offset_ns=t-start, **values)


def collect(root):
    records, manifest = [], {}
    with (HERE / 'dxil.csv').open() as file:
        hashes = {(row['id'], row['stage']): row['sha256'] for row in csv.DictReader(file)}
    for name in ('Ref', 'X6', 'P7a', 'P14b', 'X4', 'P16'):
        folder = root / ('profile-' + name)
        files = ['p8192.bin', 'fields.bin', 'Ref/Bake.dxil', 'Ref/Detail.dxil', 'trace.sqlite']
        actual = {f: digest(folder / f) for f in files}
        for f in files[:2]:
            if actual[f] != digest(HERE.parents[1] / 'uhd630/evo' / f):
                raise ValueError(f'{name} incorrect input {f}')
        for stage in ('Bake', 'Detail'):
            if actual[f'Ref/{stage}.dxil'] != hashes[name, stage]:
                raise ValueError(f'{name} incorrect shader {stage}')
        manifest[name] = actual
        with closing(sqlite3.connect((folder / 'trace.sqlite').as_uri()+'?mode=ro&immutable=1', uri=True)) as db:
            records.extend(samples(db, name))
    with (HERE / 'counters.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, records[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    (HERE / 'traces.json').write_text(json.dumps(manifest, indent=2)+'\n')


def summarize():
    with (HERE / 'counters.csv').open() as file:
        rows = list(csv.DictReader(file))
    print('ID samples median_us', *METRICS)
    for name in dict.fromkeys(r['id'] for r in rows):
        selected = [r for r in rows if r['id'] == name]
        spans = {int(r['round']): int(r['span_ns']) for r in selected}
        if set(spans) != set(range(400)):
            raise ValueError(f'Incomplete trace for {name}')
        print(name, len(selected), round(median(spans.values()) / 1000, 2),
              *(round(mean(float(r[k]) for r in selected), 2) for k in METRICS))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', type=Path, help='Re-extract from this evidence directory')
    args = parser.parse_args()
    if args.root:
        collect(args.root)
    summarize()
