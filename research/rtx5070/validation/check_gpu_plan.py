"""Offline model checks for geoPlan.hlsl. No GPU or capture required.

Optional --owners points at the ownership capture root. Its *.owners records
are production PageID samples, not observations of the GPU planner. Report
the required pool sizes for matching the full stationary sample unions.
"""
import argparse
from functools import lru_cache
from itertools import product
from pathlib import Path
import random
import math


@lru_cache(maxsize=16384)
def taps(key, level):
    ratio = 1 << (level - key[3])
    return tuple((*p, level) for p in product(*(
        range(v // ratio, 1 - ((-v) // ratio)) for v in key[:3])))


def score(policy, bias, metres, age):
    age = min(64, age)
    d = math.log2(max(.125, metres))
    if policy == 0:
        return 1 + int(max(0, min(46, 12 + 4*d - age))), 0
    if age >= 64:
        return 1, 0
    weight = 1 if policy == 2 else max(0, min(1, bias/4)) if policy == 3 else 0
    spread = round(43*weight)
    tiers = 46 - spread
    distance = max(0, min(1, (d + 3)/14 - age/128))
    return 2 + min(tiers-1, int(distance*tiers)), spread


def at(priority, level, root):
    base, spread = priority
    if base >= 48:
        return base
    if level == root:
        return 0
    return base + spread*(root-1-level)//(root-1)


def policies():
    rng = random.Random(5070)
    for root in range(7, 13):
        for spread in range(44):
            bias = spread*4/43
            ranks = [(1, 0)] + [(n, spread) for n in range(2, 48-spread)] + [(48, 0), (63, 0)]
            for level in range(root + 1):
                order = [at(rank, level, root) for rank in ranks]
                assert order == sorted(order)
                assert min(order) >= 0 and max(order[:-2]) < 48
                if level < root:
                    assert len(set(order)) == len(order)
                    assert all(at(rank, level+1, root) <= at(rank, level, root) for rank in ranks)
                    if spread == 43:
                        assert at(ranks[-3], level+1, root) < at(ranks[1], level, root)
            sources = []
            for i in range(40):
                metres, age = 2**rng.uniform(-5, 16), rng.randrange(80)
                assert score(1, 0, metres, age) == score(3, 0, metres, age)
                assert score(2, 0, metres, age) == score(3, 4, metres, age)
                rank = score(3, bias, metres, age)
                assert rank in ranks
                key = (*(rng.randrange(-15, 16) for _ in range(3)), rng.randrange(root+1))
                sources.append((key, rank if i % 4 else (rng.randrange(48, 64), 0)))
            expand(rng, sources, root)
    print('All 44 level weights at roots 7..12 passed projection and priority checks')


def expand(rng, sources, root):
    """Random interleavings of individual corner offers vs full projection."""
    reference = {}
    actual = {}
    work = []
    for key, priority in sources:
        work.append((key, priority, key[3], 0, False))
        for level in range(key[3], root + 1):
            score = at(priority, level, root)
            for k in taps(key, level):
                reference[k] = min(score, reference.get(k, 64))
    while work:
        i = rng.randrange(len(work))
        key, priority, level, corner, improved = work[i]
        projected = taps(key, level)
        k = projected[corner]
        score = at(priority, level, root)
        if score < actual.get(k, 64):
            improved = True
            actual[k] = score
        if corner + 1 < len(projected):
            work[i] = key, priority, level, corner + 1, improved
        elif improved and level < root:
            work[i] = key, priority, level + 1, 0, False
        else:
            work[i] = work[-1]
            work.pop()
    assert reference == actual
    return actual


def band(age):
    assert age >= 3
    return sum(age < limit for limit in (64, 48, 32, 24, 16, 11, 10, 9, 8, 7, 6, 5, 4))


def retention():
    # Current IDs reserve the first N positions before absent misses append.
    # This models a fully valid frame, including retirement after publication.
    queue, resident, last_motion, capacity = {}, set(), 0, 5

    def step(frame, moving, current, grant):
        nonlocal queue, last_motion
        if moving:
            last_motion = frame
        eligible = {k: (first, last) for k, (first, last) in queue.items()
                    if k not in resident and frame - last < (4 if last <= last_motion else 64)}
        queue = {k: (eligible.get(k, (frame, frame))[0], frame) for k in current if k not in resident}
        absent = [k for k in eligible if k not in current][:capacity-len(current)]
        queue.update((k, eligible[k]) for k in absent)
        resident.update(list(queue)[:grant])
        assert len(queue) <= capacity

    step(1, False, [0, 1, 2, 3], 1)
    step(2, False, [4, 5, 6, 2], 0)
    assert set(queue) == {1, 2, 4, 5, 6} and queue[2] == (1, 2)
    step(65, False, [], 2)
    assert 1 not in queue and 2 in queue
    step(66, False, [], 0)
    assert not queue
    step(67, True, [7, 8], 0)
    step(68, False, [8], 0)
    step(71, False, [], 0)
    assert set(queue) == {8} and queue[8] == (67, 68)
    step(72, False, [], 5)
    step(73, False, [], 0)
    assert not queue and 8 in resident


def pressure(band=band):
    rng = random.Random(42)
    for age in range(3, 256):
        assert 0 <= band(age + 1) <= band(age) <= 13
        assert 833 + 13 * band(age) + 12 < 1024
    for _ in range(100):
        sources = [((rng.randrange(-20, 21), rng.randrange(-20, 21),
                     rng.randrange(-20, 21), rng.randrange(13)), (rng.randrange(1, 64), 0))
                   for _ in range(120)]
        expand(rng, sources, 12)
    live = {}
    evictions = 0
    capacity = 680
    for frame in range(1, 501):
        requests = [((rng.randrange(-35, 36), rng.randrange(-10, 11),
                      rng.randrange(-20, 21), rng.randrange(4)), (rng.randrange(1, 64), 0))
                    for _ in range(rng.randrange(1, 16))]
        want = expand(rng, requests, 6)
        if frame % 17:  # simulated overflow frames discard work and provisional touches
            victims = sorted((k for k in live if k not in want and frame - live[k] > 2),
                             key=lambda k: (band(frame - live[k]), k[3], rng.random()))
            missing = sorted(want.keys() - live.keys(),
                             key=lambda k: (want[k], -k[3], rng.random()))
            grant = min(rng.randrange(200), capacity - len(live) + len(victims))
            selected = missing[:grant]
            for k in victims[:max(0, len(selected) + len(live) - capacity)]:
                del live[k]
                evictions += 1
            for k in (live.keys() & want.keys()):
                live[k] = frame
            for k in selected:
                live[k] = frame
        assert len(live) <= capacity
        for key, stamp in live.items():
            if key[3] < 6:
                assert all(live[p] >= stamp for p in taps(key, key[3] + 1))
    assert evictions > 0
    print(f'100 projection tests, 500 pressure frames, {evictions} evictions passed')


def capacity(folder):
    import numpy as np
    from churn import records

    def unique(a):
        return np.unique(np.ascontiguousarray(a, dtype='<i4').view('V12')).view('<i4').reshape(-1, 3)

    for scene in ('Mountain', 'MountainCaves'):
        samples = records(folder / (scene + '-512-depth') / 'materials.csv.owners', True)
        for start in (224, 209, 161):
            keys = np.concatenate([samples[i][0][:, :4] for i in range(start, 225)])
            assert keys[:, 3].min() >= -4 and keys[:, 3].max() <= 8
            direct = total = 0
            parents = np.empty((0, 3), dtype='<i4')
            for level in range(-4, 9):
                requested = unique(keys[keys[:, 3] == level, :3])
                direct += len(requested)
                current = unique(np.concatenate((requested, parents)))
                total += len(current)
                for axis in range(3):
                    odd = current[(current[:, axis] & 1) != 0].copy()
                    current[:, axis] //= 2
                    odd[:, axis] = odd[:, axis] // 2 + 1
                    current = np.concatenate((current, odd))
                parents = unique(current)
            print(f'{scene} frames {start}..224, {direct} direct, {total} including support')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--owners', type=Path)
    args = parser.parse_args()
    policies()
    retention()
    pressure()
    pressure(lambda age: 13-min(13,age.bit_length()-1))
    if args.owners:
        capacity(args.owners)
