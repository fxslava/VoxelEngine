"""Read-only Wave 6.2 trace counter audit. Output JSON goes to stdout.

python -B tools/analyze_vista_requests.py <verified-root> [additional-run-dir ...]
"""
from collections import Counter
import csv
import json
from pathlib import Path
import sys


TRACK = set(b"""present vistaPlan vistaAdd vistaRefresh evict add densityAdd densityEvict
    dispatchAdd dispatchRefresh deferAdd deferRefresh completeAdd completeRefresh
    meshDispatchAdd meshDispatchRefresh publish installEmpty refresh
    vistaRegister vistaRelease preview vistaAck gpuTick gpuDraw draw
    estimateReject installAdd installRefresh evictCold evictExchange densityCold densityExchange""".split())
UPPER = (0, 119, 25, 128)
LOWER = (0, 119, 24, 128)


def summarize(path):
    run = json.loads((path / 'run.json').read_text(encoding='utf-8-sig'))
    reference = json.loads((path / 'priority.json').read_text(encoding='utf-8-sig'))
    cuda, ridge = run['backend'] == 'cu', 'ridge' in path.name
    counts, raw, age = Counter(), Counter(), {}
    ever_evicted, ever_requested, reasked = set(), set(), set()
    absent, open_requests, grants, p0_since = {}, {}, set(), {}
    outstanding, pending, ridge_keys = {}, {}, []
    awaiting_payload, return_jobs = set(), set()
    active = False
    tick = plan = gpu = oldest = 0
    presents = []
    first_upper = None
    with (path / 'events.csv').open('rb') as stream:
        if next(stream).strip() != b'us,event,lod,x,y,z,slot,revision':
            raise ValueError(f'{path}: wrong schema')
        for line in stream:
            event = line.split(b',', 2)[1]
            if event not in TRACK:
                continue
            if event in (b'draw', b'gpuDraw') and not ridge:
                raw[event.decode('ascii')] += 1
                continue
            us, ev, lod, x, y, z, slot, rev = line.strip().split(b',')
            e = ev.decode('ascii')
            raw[e] += 1
            if e == 'present':
                presents.append(int(us))
                tick += 1
                grants.clear()
                continue
            k = tuple(map(int, (lod, x, y, z)))
            v = int(rev)
            if e == 'vistaPlan':
                plan = v
            elif e == 'vistaRegister':
                active = True
            elif e == 'vistaRelease':
                active = False
            elif e == 'preview':
                pending[v] = tick
            elif e == 'vistaAck':
                for stamp in [p for p in pending if p <= v]:
                    oldest = max(oldest, tick - pending.pop(stamp))
            elif e == 'gpuTick':
                gpu = v - 1
            elif e == 'evict':
                ever_evicted.add(k)
                absent[k] = tick
                open_requests.pop(k, None)
                counts['evictionsActive' if active else 'evictionsOutside'] += 1
            elif e == 'densityEvict':
                outstanding[k] = tick
            elif e == 'densityAdd':
                if outstanding.pop(k, None) is not None:
                    counts['densityReloads'] += 1
            elif e == 'add':
                if absent.pop(k, None) is not None:
                    counts['reloads'] += 1
                    counts['reloadsActive' if active else 'reloadsOutside'] += 1
                    if not cuda:
                        awaiting_payload.add(k)
                open_requests.pop(k, None)
            elif e in ('installAdd', 'installRefresh') and k in awaiting_payload:
                counts['return_' + e] += 1
                awaiting_payload.remove(k)
            elif e == 'estimateReject' and (k, v) in return_jobs:
                counts['return_estimateReject'] += 1
                open_requests.pop(k, None)
                return_jobs.remove((k, v))
            elif e in ('vistaAdd', 'vistaRefresh'):
                p0 = ((v >> 24) & 255) == 0
                granted = bool(v & 1)
                lane = e[5:]
                if granted:
                    counts['grant' + lane] += 1
                    if p0:
                        counts['grantP0' + lane] += 1
                        grants.add((lane, k))
                if e == 'vistaRefresh':
                    batch = v >> 32
                    if batch > plan:
                        raise ValueError(f'{path}: future queue epoch')
                    for group in ('all', 'p0' if p0 else 'other'):
                        if group not in age or plan - batch > age[group]['age']:
                            age[group] = dict(age=plan-batch, tick=tick, plan=plan,
                                              batch=batch, key=k, priority=(v >> 24) & 255)
                    if p0:
                        prev, start = p0_since.get(k, (-2, plan))
                        if prev != plan - 1:
                            start = plan
                        p0_since[k] = (plan, start)
                        counts['maxContiguousP0Wait'] = max(counts['maxContiguousP0Wait'], plan-start)
                        if granted:
                            p0_since.pop(k)
                else:
                    if k in ever_requested:
                        counts['repeatRows'] += 1
                    ever_requested.add(k)
                    if k in ever_evicted:
                        reasked.add(k)
                        counts['rerequestRows'] += 1
                        counts['rerequestP0'] += p0
                        counts['rerequestGranted' if granted else 'rerequestUngrant'] += 1
                        if k in absent:
                            if k not in open_requests:
                                counts['episodes'] += 1
                                open_requests[k] = tick
                            else:
                                counts['episodeRetries'] += 1
                        else:
                            counts['rowsAfterReturn'] += 1
            elif e in ('dispatchAdd', 'dispatchRefresh', 'deferAdd', 'deferRefresh'):
                lane = 'Add' if e.endswith('Add') else 'Refresh'
                if (lane, k) in grants:
                    counts['p0_' + e] += 1
                if e.endswith('Add') and k in ever_evicted:
                    counts['return_' + e] += 1
                    if cuda and e == 'dispatchAdd':
                        return_jobs.add((k, v))
            if ridge and k in (UPPER, LOWER):
                source_tick = gpu if not cuda and e == 'gpuDraw' else tick
                if k == UPPER and e == 'gpuDraw' and source_tick >= 116 and first_upper is None:
                    first_upper = dict(tick=source_tick, loggedTick=tick, revision=v, loggedUs=int(us))
                if 114 <= source_tick <= 123 or e in ('add', 'dispatchAdd', 'installEmpty'):
                    ridge_keys.append([source_tick, tick, e, k[2], int(slot), v, int(us)])
    counts.update(uniqueRerequests=len(reasked), uniqueRequests=len(ever_requested),
                  uniqueEvicted=len(ever_evicted), maxPending=oldest,
                  unresolved=len(open_requests), pendingAtEnd=len(pending),
                  awaitingPayload=len(awaiting_payload))
    checks = {
        'p0_Add': counts['p0_dispatchAdd'], 'p0_Refresh': counts['p0_dispatchRefresh'],
        'p0_max_queue_age': age['p0']['age'], 'rerequest_rows': counts['rerequestRows'],
        'rerequest_keys': len(reasked)
    }
    diffs = {k: (n, reference['counts'].get(k, 0)) for k, n in checks.items()
             if n != reference['counts'].get(k, 0)}
    if age['all']['age'] != reference['max_queue_age']:
        diffs['max_queue_age'] = (age['all']['age'], reference['max_queue_age'])
    for lane in ('Add', 'Refresh'):
        if counts['grant'+lane] != raw['dispatch'+lane] + raw['defer'+lane]:
            diffs['unaccounted'+lane] = counts['grant'+lane] - raw['dispatch'+lane] - raw['defer'+lane]
    if len(presents) < 2:
        raise ValueError(f'{path}: trace has too few frames')
    intervals = sorted(b-a for a,b in zip(presents, presents[1:]))
    timing = dict(spanUs=presents[-1]-presents[0], maxUs=max(intervals),
                  p50Us=intervals[(len(intervals)-1)//2], p95Us=intervals[(len(intervals)*95-1)//100])
    if first_upper:
        # The input clock comes from the existing input log. Use producing
        # presents rather than the later DX12 diagnostic readback timestamp.
        with (path/'analysis/inputs.csv').open(newline='') as f:
            start = next(r for r in csv.DictReader(f) if r['input_frame'] == '116')
        first_upper.update(inputUs=int(start['input_us']), inputRevision=int(start['revision']),
                           latencyUs=presents[first_upper['tick']] - int(start['input_us']))
    return dict(revision=run['revision'], raw=raw, counters=counts, refreshAge=age,
                upper=first_upper, intervals=timing, ridgeRows=ridge_keys, discrepancies=diffs)


if __name__ == '__main__':
    base, *others = map(Path, sys.argv[1:])
    cases = sorted(base.glob('*-Canyon-*'))
    if len(cases) != 8:
        raise SystemExit('Expected eight verified Canyon cases')
    results = {p.name: summarize(p) for p in cases + others}
    for path in cases:
        row = results[path.name]
        if row['revision'] != '39a218871dfca19eeaeb4b208faaafd98c1c482d':
            raise SystemExit(f'{path}: unexpected Wave 6.2 revision')
    print(json.dumps(results, indent=2))
    if any(row['discrepancies'] for row in results.values()):
        raise SystemExit('Counter discrepancies found')
