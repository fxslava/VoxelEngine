"""Retrospective graphics queue breakdown, with aligned slow-frame cohorts."""
import argparse
from collections import defaultdict
import csv
import gzip
from math import ceil, isfinite
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
TIMED = [('cold', 1, 160), ('cold_after_start', 2, 160), ('travel', 161, 232),
         ('near', 161, 184), ('flight', 185, 196), ('return_flight', 197, 208),
         ('approach', 209, 232), ('stop', 233, 372)]
VISUAL = [('turn', 67, 86), ('edit', 146, 219)]
STAGES = ['feedback_ms', 'compact_ms', 'plan_ms', 'bake_ms', 'publication_ms', 'detail_ms']


def measures(r):
    # These are sibling GPU scopes. The independent budget clock is a
    # cross-check, never an additional term in the queue span.
    if int(r['feedback_overflow']) or int(r['pages']) != int(r['published']):
        raise ValueError(f'Invalid admission at frame {r["frame"]}')
    d = {k: float(r[k]) for k in ['gpu_ms', *STAGES, 'coverage_ms', 'cpu_ms', 'wait_ms']}
    d['material_ms'] = sum(d[k] for k in STAGES)
    d['other_gpu_ms'] = d['gpu_ms']-d['material_ms']-d['coverage_ms']
    d['generation_ms'] = float(r['generation_us'])/1000
    d['cpu_plan_ms'] = float(r['cpu_plan_us'])/1000
    d['pages'] = int(r['pages'])
    if any(v < 0 or not isfinite(v) for v in d.values()):
        raise ValueError(f'Invalid scope accounting at frame {r["frame"]}')
    return d


def percentile(values, p):
    s = sorted(values)
    i = (len(s)-1)*p/100
    return s[int(i)] + (i-int(i))*(s[ceil(i)]-s[int(i)])


def summarize(rows, label, lo, hi):
    frames = {i: measures(rows[i]) for i in range(lo, hi+1)}
    count = ceil(len(frames)/20)
    cohorts = {'mean': list(frames)}
    for lane in ('gpu', 'cpu'):
        cohorts[lane+'_tail'] = sorted(frames, key=lambda i: -frames[i][lane+'_ms'])[:count]
    for stat in (*cohorts, 'p50', 'p95', 'p99'):
        selected = cohorts.get(stat, cohorts['mean'])
        summary = dict(phase=label, statistic=stat, n=len(selected),
                       tail_frames=' '.join(map(str, selected)) if stat.endswith('tail') else '')
        for field in frames[lo]:
            values = [frames[i][field] for i in selected]
            v = fmean(values) if stat in cohorts else percentile(values, int(stat[1:]))
            summary[field] = round(v, 7)
        summary.update(overruns=None, exact=None, uncovered=None)
        if stat in cohorts:
            summary['overruns'] = sum(float(rows[i]['generation_us']) > int(rows[i]['budget'])
                                      for i in selected)
            visible = sum(int(rows[i]['visible_pixels']) for i in selected)
            if visible:
                for k in ('exact', 'uncovered'):
                    summary[k] = sum(int(rows[i][k+'_pixels']) for i in selected)/visible
        yield summary


def reduce(source):
    groups = defaultdict(dict)
    with gzip.open(source, 'rt', newline='') as stream:
        for r in csv.DictReader(stream):
            config = (r['id'], r['policy'], int(r['budget']), r['visual'])
            f = int(r['frame'])
            if f in groups[config] or config[-1] not in ('True', 'False'):
                raise ValueError(f'Invalid frame {config} {f}')
            groups[config][f] = r
    for (name, policy, budget, gallery), rows in sorted(groups.items()):
        for phase in VISUAL if gallery == 'True' else TIMED:
            for summary in summarize(rows, *phase):
                yield dict(id=name, policy=policy, budget=budget, **summary)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path, nargs='?', default=HERE/'frames.csv.gz')
    cli.add_argument('--out', type=Path, default=HERE/'critical.csv')
    args = cli.parse_args()
    rows = list(reduce(args.source))
    with args.out.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} rows written to {args.out}')
