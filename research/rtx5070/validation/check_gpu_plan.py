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


@lru_cache(maxsize=16384)
def taps(key, level):
    ratio = 1 << (level - key[3])
    return tuple((*p, level) for p in product(*(
        range(v // ratio, 1 - ((-v) // ratio)) for v in key[:3])))


def expand(rng, sources, root):
    """Random interleavings of individual corner offers vs full projection."""
    reference = {}
    actual = {}
    work = []
    for key, priority in sources:
        work.append((key, priority, key[3], 0, False))
        for level in range(key[3], root + 1):
            score = 0 if priority < 48 and level == root else priority
            for k in taps(key, level):
                reference[k] = min(score, reference.get(k, 64))
    while work:
        i = rng.randrange(len(work))
        key, priority, level, corner, improved = work[i]
        projected = taps(key, level)
        k = projected[corner]
        score = 0 if priority < 48 and level == root else priority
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


def pressure():
    rng = random.Random(42)
    for age in range(3, 256):
        assert 0 <= band(age + 1) <= band(age) <= 13
        assert 833 + 13 * band(age) + 12 < 1024
    for _ in range(100):
        sources = [((rng.randrange(-20, 21), rng.randrange(-20, 21),
                     rng.randrange(-20, 21), rng.randrange(13)), rng.randrange(1, 64))
                   for _ in range(120)]
        expand(rng, sources, 12)
    live = {}
    evictions = 0
    capacity = 680
    for frame in range(1, 501):
        requests = [((rng.randrange(-35, 36), rng.randrange(-10, 11),
                      rng.randrange(-20, 21), rng.randrange(4)), rng.randrange(1, 64))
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
    pressure()
    if args.owners:
        capacity(args.owners)
