"""Audit the P7a Mountain-512-depth terminal requests using the raw trace."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from churn import packer, records, require


def audit(folder):
    run = json.loads((folder/'run.json').read_text(encoding='utf-8-sig'))
    require(run['ok'] and 'P7a' in run['command'][0], 'expected successful P7a run')
    with (folder/'materials.csv').open(encoding='utf-8-sig') as source:
        rows = {int(r['frame']): r for r in csv.DictReader(source)}
    jobs = records(folder/'materials.csv.keys', False)
    owners = records(folder/'materials.csv.owners', True)
    frames = range(1, 225)
    require(set(frames) == jobs.keys() == owners.keys() == rows.keys(), 'frames')
    for f in frames:
        r = rows[f]
        require(int(r['request_keys']) == len(owners[f][0]) and
                int(r['published']) == len(jobs[f]) and
                int(r['evicted']) == len(owners[f][1]) and
                not int(r['feedback_overflow']) and not int(r['invalidated']), f'frame {f}')
    exact = [f for f in frames if int(rows[f]['visible_pixels']) and
             rows[f]['visible_pixels'] == rows[f]['exact_pixels']]
    require(exact == [99, 100] + list(range(146, 225)), 'exact interval')
    last = max(set(frames)-set(exact))
    pack = packer([t for f in frames for t in (jobs[f], *owners[f])])
    request = lambda f: pack(owners[f][0])
    # Deduplicate in small chunks to bound working memory.
    def union(first, end):
        chunks = [np.unique(np.concatenate([request(f) for f in range(i, min(i+8, end))]))
                  for i in range(first, end, 8)]
        return np.unique(np.concatenate(chunks))
    before = union(1, last)
    now = request(last)
    new = ~np.isin(now, before, assume_unique=True)
    leaves = owners[last][0][new]
    require(len(leaves) == 2 and np.all(leaves[:, 4] == 2), 'detail pair')
    root = 3 + int(run['env']['ISOLITH_GEO_REFINEMENT'])
    require(np.all(leaves[:, 3] < root), 'nonroot')
    print('first seen XYZ LOD mask', leaves.tolist(), 'root', root)
    # coverTaps one level up yields floor(x/2)..ceil(x/2) per axis.
    # Invert d steps to test whether an earlier finer request could reach
    # either key by transitive expansion, including crossing filter taps.
    for f in range(1, last):
        a = owners[f][0]
        for x, y, z, lod, _ in leaves:
            scale = 1 << np.maximum(lod-a[:, 3], 0)
            potential = (a[:, 3] < lod) & (np.abs(a[:, 0]-x*scale) < scale)
            b, s = a[potential, 1:3], scale[potential, None]
            require(not np.any(np.all(np.abs(b-[y, z]*s) < s, axis=1)), f'child in {f}')
    pair = pack(leaves)
    for k in pair:
        visits = [f for f in range(last, 225) if k in request(f)]
        published = [f for f in frames if k in pack(jobs[f])]
        require(visits == list(range(last, 225, 16)) and published == [147], 'pair timing')
        print('requested', visits, 'published', published)
    all_known = np.union1d(before, now)
    future = union(last+1, 225)
    require(not len(np.setdiff1d(future, all_known, assume_unique=True)), 'later novelty')
    print('historical union', len(all_known), 'union 146-224', len(future))
    future = set(future)
    live, ever = set(), set()
    for f in frames:
        live.difference_update(pack(owners[f][1]))
        live.update(pack(jobs[f]))
        ever.update(pack(jobs[f]))
        r = rows[f]
        require(len(live) == int(r['active']), 'live count')
        if f == last:
            require(ever.isdisjoint(pair) and set(now)-live == set(pair), 'prior or other miss')
        if f == last+2:
            require(set(pack(jobs[f])) == set(pair) and int(r['feedback_frames']) == 2
                    and int(r['direct_published']) == 2, 'delayed direct publication')
        if last <= f <= last+2:
            print(f, 'missing from 146-224 union', len(future-live))
        if f in (99, 100, 101, 129, 144, 145, 146, 147, 148, 161, 224):
            a = request(f)
            print(f, r['elapsed_us'], r['visible_pixels'], r['fallback_pixels'],
                  r['uncovered_pixels'], r['published'], r['feedback_frames'],
                  'missing', len(set(a)-live), 'lag16', len(np.intersect1d(
                      a, request(f-16), assume_unique=True)))
    print('last job', max(f for f in frames if len(jobs[f])),
          'ever published', len(ever), 'never published', len(set(all_known)-ever))


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
