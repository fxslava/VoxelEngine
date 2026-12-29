"""Summarize matched w9_run.py --trace replays of the W12 residency route."""
import csv
import json
import statistics
import sys
from pathlib import Path

PHASES = [('cold', 1, 12), ('fixed', 13, 28), ('flight', 29, 46),
          ('teleport', 47, 58), ('close', 59, 67), ('sculpt', 68, 96),
          ('return', 97, 112), ('warm', 113, 125)]


def stats(values):
    seq = sorted(values)
    return dict(p50=statistics.median(seq), p95=seq[(len(seq)*95-1)//100],
                p99=seq[(len(seq)*99-1)//100])


def replay(folder):
    run = json.loads((folder/'run.json').read_text())
    assert run['ok']
    def read(name):
        with (folder/name).open() as source:
            return list(csv.DictReader(source))
    material = sorted(read('materials.csv'), key=lambda r: int(r['frame']))
    geometry = read('section.csv')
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
        if 'visible_pixels' in rows[0] and sum(int(r['visible_pixels']) for r in rows):
            total=sum(int(r['visible_pixels']) for r in rows)
            summary['coverage']={k:round(sum(int(r[k]) for r in rows)/total,6)
                                 for k in ('exact_pixels','fallback_pixels','uncovered_pixels')}
            assert all(int(r['visible_pixels'])==sum(int(r[k]) for k in
                        ('exact_pixels','fallback_pixels','uncovered_pixels')) for r in rows)
        out['phases'][name]=summary
    return out


if __name__ == '__main__':
    runs={path:replay(Path(path)) for path in sys.argv[1:]}
    print(json.dumps(runs, indent=2))
