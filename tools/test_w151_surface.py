"""Wave 15.1 independent scalar reference for voxel surface projection.

Run python -B tools/test_w151_surface.py. This checks mathematical contracts
on synthetic L0 density bytes, not a GPU trace or a mesh intersection oracle.
"""
from itertools import product
from math import floor, sqrt
from random import Random
import unittest

ISO = 127
AXES = range(3)
CORNERS = tuple(product((0, 1), repeat=3))


def interpolate(cell, q, derivative=None):
    """Trilinear basis or one exact partial derivative in cell-local units."""
    value = 0.
    for k, concentration in cell.items():
        w = concentration
        for i in AXES:
            if i == derivative:
                w *= 1 if k[i] else -1
            else:
                w *= q[i] if k[i] else 1-q[i]
        value += w
    return value


def dominant(v):
    return max((1, 0, 2), key=lambda i: abs(v[i]))


def crossings(sample, axis, lateral, intervals):
    """Scan integer intervals. Each interval has exactly one owning cube."""
    for j in intervals:
        anchor = list(lateral)
        anchor[axis] = j
        base = tuple(map(floor, anchor))
        cell = {k: sample(*(base[i]+k[i] for i in AXES)) for k in CORNERS}
        q = [anchor[i]-base[i] for i in AXES]
        a = interpolate(cell, q)
        q[axis] = 1
        b = interpolate(cell, q)
        if (a > ISO) == (b > ISO):
            continue
        # The restriction of a trilinear polynomial to an axis is linear.
        q[axis] = (ISO-a)/(b-a)
        outward = tuple(-interpolate(cell, q, i) for i in AXES)
        if dominant(outward) != axis:
            continue
        length = sqrt(sum(v*v for v in outward))
        yield (base, tuple(base[i]+q[i] for i in AXES), tuple(v/length for v in outward))


class SurfaceTests(unittest.TestCase):
    def test_l0_xzy_and_positive_halo(self):
        def address(slot, x, y, z):
            return slot*33**3+x+33*z+1089*y
        self.assertEqual(address(0, 32, 32, 32)+1, address(1, 0, 0, 0))
        self.assertEqual(len({address(17, *k) for k in product(range(33), repeat=3)}), 33**3)
        # An edited corner belongs to the next page on all three axes.
        self.assertEqual({tuple(x-h for x, h in zip((4, 2, 8), k)) for k in CORNERS},
                         set(product((3, 4), (1, 2), (7, 8))))

    def test_fractional_cube_ownership(self):
        # The shader shares an interval on either side of a fractional split.
        # At integer splits the crossing interval owns its endpoints.
        for n in range(1, 33):
            edge = 32/n
            for j in range(32):
                fractions = [0, .3, .5, .99, 1]
                fractions += [i*edge-j for i in range(n) if j < i*edge < j+1]
                for t in fractions:
                    hits = []
                    for i in range(n):
                        lo, hi = i*edge, (i+1)*edge
                        if j < floor(lo) or j >= hi:
                            continue
                        if (j >= lo or j+t >= lo) and (j+1 <= hi or j+t < hi):
                            hits.append(i)
                    self.assertEqual(len(hits), 1, (n, j, t))

    def test_six_normals_and_cube_ownership(self):
        for axis, sign in product(AXES, (-1, 1)):
            for cut in (-8, 0, 8, 32):
                def sample(*p):
                    return max(0, min(255, ISO-sign*30*(p[axis]-cut)))
                hits = [h for lo in (cut-8, cut)
                        for h in crossings(sample, axis, (.25, .5, .75), range(lo, lo+8))]
                self.assertEqual(len(hits), 1)
                key, p, normal = hits[0]
                self.assertEqual(p[axis], cut)
                self.assertEqual(normal[axis], sign)
                # Exact 127 is air. The solid side owns the interval, including
                # its upper endpoint when a floor lies on a partition boundary.
                self.assertEqual(key[axis], cut-(sign > 0))

    def test_stacked_floors_and_ceiling(self):
        def tiers(x, y, z):
            return 240 if y <= 1 or 4 <= y <= 6 or 10 <= y <= 12 else 14
        ray = (.25, 0, .5)
        roots = list(crossings(tiers, 1, ray, range(16)))
        self.assertEqual([p[1] for _, p, _ in roots], [1.5, 3.5, 6.5, 9.5, 12.5])
        self.assertEqual([n[1] for _, _, n in roots], [1, -1, 1, -1, 1])
        self.assertEqual(len({key for key, _, _ in roots}), 5)
        self.assertEqual(list(crossings(tiers, 1, ray, range(8))) +
                         list(crossings(tiers, 1, ray, range(8, 16))), roots)
        # A one-winner-per-lane reservoir cannot retain every crossing.
        winners = {}
        for key, _, _ in roots:
            winners.setdefault(key[1]//8, []).append(key)
        self.assertEqual([len(v) for v in winners.values()], [3, 2])

    def test_quantized_non_distance(self):
        # The left density would overstep a narrow air gap if interpreted
        # as a safe sphere-tracing distance. A one-voxel scan sees both faces.
        def clipped(x, y, z):
            return 0 if y == 1 else 254
        roots = list(crossings(clipped, 1, (.5, 0, .25), range(2)))
        self.assertEqual([p[1] for _, p, _ in roots], [.5, 1.5])
        self.assertEqual((clipped(0, 0, 0)-ISO)*2/ISO, 2)
        self.assertEqual(clipped(0, 0, 0), clipped(0, 2, 0))

    def test_undersampled_slab_is_unrecoverable(self):
        def thin(x, y, z):
            return 254 if .2 < y < .8 else 0
        self.assertGreater(thin(0, .5, 0), ISO)
        self.assertFalse(list(crossings(thin, 1, (.25, 0, .75), range(8))))
        self.assertFalse(list(crossings(lambda *_: ISO, 2, (.25, .75, 0), range(8))))

    def test_dominant_axis_ties(self):
        self.assertEqual(dominant((3, -3, -3)), 1)
        self.assertEqual(dominant((-3, 1, 3)), 0)
        self.assertEqual(dominant((-3, 1, -4)), 2)
        for axis in AXES:
            roots = list(crossings(lambda x, y, z: 187-40*(x+y+z), axis, (.5, .5, .5), range(1)))
            self.assertEqual(len(roots), int(axis == 1))

    def test_random_cells_against_finite_differences(self):
        rng = Random(151)
        checked = 0
        for _ in range(512):
            cell = {k: rng.randrange(256) for k in CORNERS}
            lateral = [rng.random() for _ in AXES]
            for axis in AXES:
                for _, q, normal in crossings(lambda *k: cell[k], axis, lateral, range(1)):
                    checked += 1
                    self.assertAlmostEqual(interpolate(cell, q), ISO, places=9)
                    grad = []
                    for i in AXES:
                        left, right = list(q), list(q)
                        left[i] -= 1e-5
                        right[i] += 1e-5
                        grad.append((interpolate(cell, right)-interpolate(cell, left))/2e-5)
                    length = sqrt(sum(v*v for v in grad))
                    for i in AXES:
                        self.assertAlmostEqual(normal[i], -grad[i]/length, places=7)
        self.assertGreater(checked, 100)


if __name__ == '__main__':
    unittest.main(verbosity=2)
