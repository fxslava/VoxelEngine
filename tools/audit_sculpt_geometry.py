"""Audit ISOLITH_DECISIONS=1 and ISOLITH_PAGE_TRACE captures from a single scene.

python -B tools/audit_sculpt_geometry.py path/to/events.csv path/to/results.json
The proxy ends at draw selection, not pixel visibility. A DX12 slot can
select a measured-empty mesh. Dormant work is reported, not called lost.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def ancestors(key):
    lod, x, y, z = key
    while lod < 10:
        lod, x, y, z = lod + 1, x >> 1, y >> 1, z >> 1
        yield lod, x, y, z


def audit(file):
    frame = 1
    intervals, previews, holes = [], [], []
    counters = [Counter() for _ in range(11)]
    due, latest, dirty, drawn, interest = {}, {}, {}, {}, {}
    previous, needed, retired, slots = set(), set(), set(), set()
    stale, regressions, uncovered = [], [], []
    decisions, last_need, last_dirty = 0, set(), set()
    with file.open('rb') as stream:
        if stream.readline().strip() != b'us,event,lod,x,y,z,slot,revision':
            raise ValueError(f'Unexpected event header in {file}')
        for line in stream:
            _, event, level, x, y, z, slot, rev = line.rstrip().split(b',')
            if event == b'present':
                outstanding = {k for k, v in dirty.items() if k in drawn and drawn[k] < v}
                skipped = (previous & dirty.keys()) - slots
                intervals.append(dict(frame=frame, selected=len(drawn), holes=max(holes, default=None),
                                      dirty_selected=len(outstanding), skipped_visible=len(skipped),
                                      hidden_submissions=len(slots - previous),
                                      levels=sorted({k[0] for k in drawn})))
                if skipped and slots - previous:
                    uncovered.append(dict(frame=frame, skipped=min(skipped), hidden=min(slots - previous)))
                previous = set(drawn)
                if needed:
                    last_need, last_dirty = needed, set(dirty)
                frame += 1
                drawn, dirty, slots, needed, holes = {}, {}, set(), set(), []
                continue
            if event == b'coverage':
                holes.append(int(rev))
                continue
            if event == b'preview':
                previews.append(frame)
                continue
            if event == b'decision':
                decisions += 1
                continue
            if event not in (b'draw', b'dirtyNeed', b'publish', b'add', b'evict', b'need',
                             b'refresh', b'interest', b'estimateReject', b'slotChange', b'request'):
                continue
            lod, v = int(level), int(rev)
            k = (lod, int(x), int(y), int(z))
            counters[lod][event.decode()] += 1
            if event == b'need':
                needed.add(k)
            elif event == b'interest':
                interest.setdefault(k, dict(parent=k, first=frame, revision=v, first_child_draw=None))
            elif event == b'dirtyNeed':
                due[k] = dirty[k] = v
                retired.discard(k)
            elif event == b'refresh':
                slots.add(k)
                if k in due and v < due[k]:
                    stale.append([frame, k, v, due[k]])
            elif event == b'evict':
                if k in due:
                    retired.add(k)
                latest.pop(k, None)
            elif event in (b'publish', b'add'):
                if k in latest and v < latest[k]:
                    regressions.append([frame, k, v, latest[k]])
                latest[k] = v
            elif event == b'draw':
                drawn[k] = v
                if interest:
                    for ancestor in ancestors(k):
                        item = interest.get(ancestor)
                        if item and item['first_child_draw'] is None and v >= item['revision']:
                            item.update(first_child_draw=frame, child=k, drawn_revision=v)
    if not intervals or not decisions:
        raise ValueError('Require completed Presents and ISOLITH_DECISIONS=1')
    start = min(previews, default=frame)
    end = max(previews, default=frame)
    windows = {}
    for name, rows in (('before', intervals[:start-1]), ('during', intervals[start-1:end]),
                       ('after', intervals[end:])):
        if not rows:
            continue
        windows[name] = dict(frames=len(rows), coverage_reports=sum(r['holes'] is not None for r in rows),
                             gap_frames=sum(bool(r['holes']) for r in rows),
                             last_holes=rows[-1]['holes'], min_selected=min(r['selected'] for r in rows),
                             stale_draws=sum(r['dirty_selected'] for r in rows),
                             last_stale=rows[-1]['dirty_selected'],
                             min_lod=min((l for r in rows for l in r['levels']), default=None))
    missing = []
    for k, v in sorted(due.items()):
        counts = counters[k[0]]
        counts['due_keys'] += 1
        if k in retired:
            counts['retired'] += 1
        elif latest.get(k, -1) >= v:
            counts['current'] += 1
        else:
            # Still on the last demand queue is unresolved, not proof
            # that the scheduler lost the request. Never count it current.
            status = 'queued' if k in last_dirty else 'lost' if k in last_need else 'dormant'
            counts[status] += 1
            missing.append(dict(key=k, wanted=v, installed=latest.get(k), status=status))
    return dict(source=str(file), presents=len(intervals), previews=len(previews), decisions=decisions,
                windows=windows, levels=[dict(lod=l, **c) for l, c in enumerate(counters)],
                lost=sum(c['lost'] for c in counters), queued=sum(c['queued'] for c in counters),
                dormant=sum(c['dormant'] for c in counters), pending=missing, stale_submissions=stale,
                install_regressions=regressions, interests=list(interest.values()),
                skipped_visible_with_hidden_work=len(uncovered), examples=uncovered[:5],
                last_frame=intervals[-1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = audit(args.events)
    args.output.write_text(json.dumps(data, indent=2), encoding='utf-8')
    print(data['windows'], 'lost', data['lost'], 'pending', len(data['pending']),
          'stale submissions', len(data['stale_submissions']), 'regressions',
          len(data['install_regressions']), 'interests', len(data['interests']))
