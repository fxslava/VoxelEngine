"""Compare geometry policies on one immutable sequence of *admitted* DX12 runs.

Input must be the original 60-byte 8.2.1 traces. Outputs are payload models,
never measurements of effective memory bandwidth or future frame times.
"""
import argparse
from bisect import bisect_left

import csv
from itertools import groupby
from pathlib import Path

from analyze_vg_allocator import Append, CLASSES, DEFERRED, STRIDE, inspect, read_stages
from analyze_wave41 import table


class Mirror:
    """Append to the retired t-2 destination. Only continuous survivors can skip copies."""
    def __init__(self, eighths):
        self.room = eighths
        self.tables = [{}, {}]

    def step(self, frame, runs):
        target = self.tables[frame['frame'] % 2]
        same = {}
        keep = {}
        fresh = {}
        for slot, n, body, unchanged, incoming in runs:
            prior = target.get(slot)
            if prior and unchanged and prior[2] == body:
                same[slot] = prior[0]
            if prior and (slot in same or self.room is not None) and n <= prior[1]:
                keep[slot] = prior
            else:
                extra = (n * (self.room or 0) + 7) // 8 if incoming and prior else 0
                fresh[slot] = n + extra
        tail = max((x + reserved for x, reserved, _ in keep.values()), default=0)
        compact = tail + sum(fresh.values()) > frame['capacity']
        if compact:
            keep.clear()
            tail = 0
        target.clear()
        copied = padding = 0
        for slot, n, body, _, incoming in runs:
            if slot in keep:
                first, space, _ = keep[slot]
            else:
                first, space = tail, n if compact else fresh[slot]
                tail += space
            target[slot] = first, space, body
            padding += space - n
            if not incoming and first != same.get(slot):
                copied += body
        assert tail <= frame['capacity']
        assert not frame['reuse'] or not copied
        return dict(compactions=int(compact), copy_B=copied * STRIDE,
                    allocations=len(target)-len(keep), padding_B=padding * STRIDE,
                    holes_B=(tail-padding-frame['emitted']) * STRIDE)


class Blocks:
    """MeshBlockAllocator list, tail and substitution order. Release retired runs first."""
    def __init__(self, cap):
        self.free = [[] for _ in CLASSES]
        self.tail = cap
        self.live = {}

    def step(self, sizes):
        for slot, (at, cls) in list(self.live.items()):
            if slot not in sizes or sizes[slot] > CLASSES[cls]:
                self.free[cls].append(at)
                del self.live[slot]
        failures = oversized = waste = allocated = 0
        for slot, n in sizes.items():
            if slot not in self.live:
                c = bisect_left(CLASSES, n)
                if c == len(CLASSES):
                    oversized += 1
                    continue
                if self.free[c]:
                    at = self.free[c].pop()
                elif self.tail >= CLASSES[c]:
                    self.tail -= CLASSES[c]
                    at = self.tail
                else:
                    c = next((j for j in range(c+1, len(CLASSES)) if self.free[j]), None)
                    if c is None:
                        failures += 1
                        continue
                    at = self.free[c].pop()
                self.live[slot] = (at, c)
                allocated += 1
            waste += CLASSES[self.live[slot][1]] - n
        holes = sum(len(f) * c for f, c in zip(self.free, CLASSES))
        largest = max([self.tail] + [c for f, c in zip(self.free, CLASSES) if f])
        return dict(failures=failures, oversize=oversized, padding_B=waste*STRIDE,
                    allocations=allocated, holes_B=holes * STRIDE,
                    stranded_B=(self.tail+holes-largest)*STRIDE)


class Segments:
    """Optimistic independently writable segments with best-fit and local packing."""
    def __init__(self, cap, mib):
        chunk = (mib << 20) // STRIDE
        self.cap = [min(chunk, cap - i) for i in range(0, cap, chunk)]
        self.live = {}
        self.tail = [0] * len(self.cap)

    def step(self, sizes):
        used = [0] * len(self.cap)
        for slot, (j, n) in list(self.live.items()):
            if slot not in sizes or sizes[slot] > n:
                del self.live[slot]
            else:
                used[j] += n
        allocated = copies = compact = failures = waste = oversized = 0
        for slot, n in sizes.items():
            if slot in self.live:
                waste += self.live[slot][1] - n
                continue
            j = min((i for i, c in enumerate(self.cap) if self.tail[i] + n <= c),
                    key=lambda i: self.cap[i]-self.tail[i], default=None)
            if j is None:
                j = min((i for i, c in enumerate(self.cap) if used[i] + n <= c),
                        key=lambda i: used[i], default=None)
                if j is None:
                    if n > self.cap[0]:
                        oversized += 1
                    else:
                        failures += 1
                    continue
                compact += 1
                copies += used[j]
                self.tail[j] = used[j]
            self.tail[j] += n
            used[j] += n
            self.live[slot] = (j, n)
            allocated += 1
        return dict(compactions=compact, copy_B=copies*STRIDE, failures=failures,
                    oversize=oversized, allocations=allocated, padding_B=waste*STRIDE,
                    holes_B=(sum(self.tail)-sum(used))*STRIDE)


def replay(path):
    frames, stages = read_stages(path)
    cap = frames[1]['capacity']
    models = {f'D-{n}MiB': Segments(cap, n) for n in (4, 8, 16, 32)}
    models['E-list'] = Blocks(cap)
    mirrors = {'B-mirror': Mirror(None), **{f'C-{n*12.5:g}%': Mirror(n) for n in (0, 1, 2, 4)}}
    append = Append()
    previous = {}
    with Path(str(path)+'.pages.csv').open(newline='') as stream:
        groups = groupby(csv.DictReader(stream), lambda p: int(p['frame']))
        tick, pages = next(groups, (None, None))
        for t, f in frames.items():
            if f['capacity'] != cap:
                raise ValueError('Replay fixed-budget captures separately')
            rows = list(pages) if t == tick else []
            inspect(f, rows, stages[t], append)
            if t == tick:
                tick, pages = next(groups, (None, None))
            runs, current = [], {}
            changed = survivor = 0
            for p in rows:
                if int(p['offset']) >= DEFERRED:
                    continue
                slot, body = int(p['slot']), int(p['body'])
                n = max(body, int(p['draw']))
                incoming = p['kind'] != 'survivor'
                prior = previous.get(slot)
                same = bool(not incoming and prior and not prior[0])
                current[slot] = incoming, n-body
                runs.append((slot, n, body, same, incoming))
                if not incoming and not f['reuse']:
                    survivor += body
                    if prior and prior[1] != n-body:
                        changed += body
            previous = current
            sizes = {r[0]:r[1] for r in runs}
            yield t, 'A', dict(copy_B=f['copy_bytes'], relocated_B=f['relocated_bytes'],
                               allocations=len(sizes), padding_B=0, holes_B=f['holes_bytes'])
            yield t, 'B-active', dict(compactions=f['append_swap'], copy_B=f['append_copy_bytes'],
                                      holes_B=f['append_hole_bytes'], payload_B=f['append_payload_bytes'])
            for name, mirror in mirrors.items():
                yield t, name, mirror.step(f, runs)
            for name, model in models.items():
                yield t, name, model.step(sizes)
            yield t, 'F-bound', dict(changed_cap_body_B=changed*STRIDE,
                                     survivor_B=survivor*STRIDE, cap_B=f['cap_bytes'])
        if tick is not None:
            raise ValueError('Unmatched page rows')


def run(traces, out):
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for path in traces:
        case = '-'.join(path.parts[-3:-1])
        rows = [dict(tick=t, strategy=name, **r) for t, name, r in replay(path)]
        table(out/f'{case}.csv', rows)
        for name in sorted({r['strategy'] for r in rows}):
            subset = [r for r in rows if r['strategy'] == name]
            values = {}
            for k in subset[0].keys() - {'strategy', 'tick'}:
                aggregate = max if k in ('padding_B', 'holes_B', 'stranded_B') else sum
                values[('max_' if aggregate == max else '')+k] = aggregate(r[k] for r in subset)
            failed = sum(bool(r.get('failures') or r.get('oversize')) for r in subset)
            summary.append(dict(case=case, strategy=name, frames=len(subset), failed_frames=failed,
                                **dict(sorted(values.items()))))
        print(case, flush=True)
        table(out/'policies.csv', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('traces', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.traces, args.output)
