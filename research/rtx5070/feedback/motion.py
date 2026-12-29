"""Validate the supplemental motion targets and reduce matching pixel cohorts.

Import with research/rtx5070 on the module path. LOD values remain in the
GPU's zero-based scale. A finer resolved level can satisfy the relaxed target
even when a missing blend neighbor prevents strictly exact filtering.
"""
import csv
from pathlib import Path
from hierarchy import heatmap

FIELDS = ('target_q8', 'covered_target_q8', 'target_deficit_q8', 'resolved_at_least_target')


def check(folder, bands=None):
    """Return merged rows in the same frame and band order as heatmap.check."""
    folder = Path(folder)
    if bands is None:
        bands = heatmap.check(folder)
    with (folder/'materials.csv.motion.csv').open() as source:
        target = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(source)]
    target.sort(key=lambda r: (r['frame'], r['band']))
    if len(target) != len(bands):
        raise ValueError(f'Incomplete motion trace {folder}')
    result = []
    for r, m in zip(bands, target):
        goal, valid, loss, met = (m[k] for k in FIELDS)
        n, holes = r['visible'], r['uncovered']
        covered = n-holes
        extra = valid-r['covered_requested_q8']
        unserved = goal-valid-(r['requested_q8']-r['covered_requested_q8'])
        if (m['frame'] != r['frame'] or m['band'] != r['band'] or
                not 0 <= extra <= 1024*covered or not 0 <= unserved <= 1024*holes or
                valid > 3072*covered or goal-valid > 3072*holes or
                not r['exact']+r['fine_only'] <= met <= covered or
                not covered-met <= loss <= (covered-met)*3072 or
                not 0 <= r['deficit_q8']-loss <= extra or loss < r['resolved_q8']-valid):
            raise ValueError(f'Invalid motion target {folder} frame {r["frame"]} band {r["band"]}')
        result.append(r | {k: m[k] for k in FIELDS})
    return result


def aggregate(rows):
    """Weight levels and losses by eligible pixels. Per-target coverage includes holes."""
    def total(k):
        return sum(r[k] for r in rows)
    def mean(k, count):
        return total(k)/(256*count) if count else None
    n = total('visible')
    covered = n-total('uncovered')
    return dict(requested_lod=mean('requested_q8', n), target_lod=mean('target_q8', n),
                covered_requested_lod=mean('covered_requested_q8', covered),
                covered_target_lod=mean('covered_target_q8', covered),
                resolved_lod=mean('resolved_q8', covered),
                target_deficit=mean('target_deficit_q8', covered),
                target_met=total('resolved_at_least_target')/n if n else None,
                relaxation=(total('target_q8')-total('requested_q8'))/(256*n) if n else None)
