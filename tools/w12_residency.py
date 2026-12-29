"""Summarize matched w9_run.py --trace replays of the W12 residency route."""
import argparse
import collections
import csv
import json
import statistics
from pathlib import Path

PHASES = [('cold', 1, 12), ('fixed', 13, 28), ('flight', 29, 46),
          ('teleport', 47, 58), ('close', 59, 67), ('sculpt', 68, 96),
          ('return', 97, 112), ('warm', 113, 125)]


def route():
    # Zero-based script frames. The material trace is one-based.
    actions = [dict(op='teleport', atFrame=27+t, eye=[-250+t*9, 215, -290+t*4]) for t in range(1,18)]
    return actions + [
        dict(op='teleport', atFrame=46, eye=[-105.47, 34, 8]),
        dict(op='voxel', atFrame=67, dabs=[dict(tool='subtract', center=[-105.47,30.3,17.1],
                                                 radius=5.5, strength=1)]),
        dict(op='teleport', atFrame=96, eye=[-250, 215, -290])
    ]


def frame_ms(rows):
    # Same complete spans as cine_perf.py, including pre-warmup samples.
    grouped = collections.defaultdict(list)
    for r in rows:
        if r['lane']=='GPU Graphics (D3D12)' and int(r['depth'])==0:
            grouped[int(r['frame'])+1].append(r)
    return {f:max(float(r['end_ms']) for r in frame)-min(float(r['start_ms']) for r in frame)
            for f,frame in grouped.items()
            if {'Thumbnails','Scene','Editor UI'} <= {r['scope'] for r in frame}}


def stats(values):
    seq = sorted(values)
    return dict(n=len(seq), p50=statistics.median(seq), p95=seq[(len(seq)*95-1)//100],
                p99=seq[(len(seq)*99-1)//100])


def replay(folder):
    run = json.loads((folder/'run.json').read_text())
    assert run['ok'] and json.loads((folder/'actions.json').read_text())==route()
    def read(name):
        with (folder/name).open() as source:
            return list(csv.DictReader(source))
    material = sorted(read('materials.csv'), key=lambda r: int(r['frame']))
    geometry = read('section.csv')
    spans=frame_ms(read('profile.csv.frames.csv'))
    assert [int(r['frame']) for r in material] == list(range(1,126))
    assert [int(r['tick']) for r in geometry] == list(range(1,126))
    assert all(int(r['hits'])+int(r['generated'])+int(r['pending'])==int(r['requested']) for r in material)
    out = dict(exe=run['exe'], capacity=material[0]['decoded_bytes'], phases={},
               frames=run['events'].get('GPU frame'), geometry={})
    for key in ('uncovered','fallback','missing_requests','resident','visible',
                'fills_total','evictions_total','refreshes_total'):
        out['geometry'][key]=stats([int(r[key]) for r in geometry])
    for name,start,end in PHASES:
        rows = material[start-1:end]
        summary = {k:stats([float(r[k]) for r in rows]) for k in rows[0]
                   if k not in ('frame','latent_bytes','decoded_bytes','index_bytes','scratch_bytes')}
        durations = [ms for f,ms in spans.items() if start<=f<=end]
        if durations:
            summary['frame_ms']=stats(durations)
        if 'visible_pixels' in rows[0] and sum(int(r['visible_pixels']) for r in rows):
            total=sum(int(r['visible_pixels']) for r in rows)
            summary['coverage']={k:round(sum(int(r[k]) for r in rows)/total,6)
                                 for k in ('exact_pixels','fallback_pixels','uncovered_pixels')}
            assert all(int(r['visible_pixels'])==sum(int(r[k]) for k in
                        ('exact_pixels','fallback_pixels','uncovered_pixels')) for r in rows)
        out['phases'][name]=summary
    return out


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--route', type=Path, help='Write replay JSON for w9_run.py')
    parser.add_argument('paths',nargs='*',type=Path,help='Mountain run directories')
    args=parser.parse_args()
    if args.route:
        args.route.write_text(json.dumps(route(), indent=2))
    if args.paths:
        print(json.dumps({str(path):replay(path) for path in args.paths}, indent=2))
