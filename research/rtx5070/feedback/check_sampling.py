"""CPU checks for the temporal feedback indexing and packing contracts."""
import itertools
import math
import unittest


def pixel(side, tile, frame, extent=None):
    """Match feedbackPixel on valid tiles, with 1-based numeric frames."""
    x, y = tile
    t = frame-1
    v = (x*73856093 ^ y*19349663) & 0xffffffff  # w6Hash(int3(tile,0),4)
    v = ((v ^ (v >> 16))*0x7feb352d) & 0xffffffff
    v = ((v ^ (v >> 15))*0x846ca68b) & 0xffffffff
    salt = v ^ (v >> 16)
    cycle = t//(side*side) + (t//16 if side == 2 else 0)
    rank = t ^ (salt + cycle*((salt >> 8) | 1))
    u = w = 0
    for _ in range(side.bit_length()-1):
        u, w = 2*u + ((rank ^ (rank >> 1)) & 1), 2*w + (rank & 1)
        rank >>= 2
    ex, ey = extent or (side, side)
    return x*side + u*ex//side, y*side + w*ey//side


class Feedback(unittest.TestCase):
    def test_cycles_and_edges(self):
        for side in (1, 2, 4, 8):
            for extent in itertools.product(range(1, side+1), repeat=2):
                tile = 965, 531
                x, y = (v*side for v in tile)
                expected = set(itertools.product(range(x, x+extent[0]), range(y, y+extent[1])))
                n = side*side
                for cycle in (0, 1, 3, 4, 63, 64):
                    actual = {pixel(side, tile, i+1, extent)
                              for i in range(cycle*n, (cycle+1)*n)}
                    self.assertEqual(expected, actual)

    def test_halton_phases(self):
        for side in (2, 4, 8):
            for tile in ((0, 0), (1, 0), (160, 89), (147, 23), (898, 505)):
                n = side*side
                steps = max(n, 16)*n
                seq = [pixel(side, tile, f+1) for f in range(steps+16)]
                for phase in range(16):
                    self.assertEqual(n, len(set(seq[phase:steps:16])))
                self.assertTrue(all(a != b for a, b in zip(seq, seq[16:])))
                # One of every four quadrants per four aligned samples.
                for i in range(0, steps, 4):
                    quadrants = {(x//(side//2), y//(side//2)) for x, y in seq[i:i+4]}
                    self.assertEqual(4, len(quadrants))

    def test_signed_footprint(self):
        for integer in range(-128, 129):
            for value in (integer-.001, integer, integer+.001):
                for lod in range(13):
                    for level in (lod, min(lod+.001, 12)):
                        bits = (lod+1) | (math.ceil(level) << 8)
                        self.assertNotEqual(bits, 0)
                        q = math.floor(value)
                        compact = []
                        for i in range((bits & 255)-1, (bits >> 8)+1):
                            compact.append((i, q >> 2, (q+1) >> 2))
                            q >>= 1
                        direct = []
                        for i in range(lod, math.ceil(level)+1):
                            q = math.floor(value/(2**(i-lod)))
                            direct.append((i, q >> 2, (q+1) >> 2))
                        self.assertEqual(direct, compact)

    def test_wave_reservation(self):
        for width in (16, 32, 64):
            for stride in (1, 2, 5, 17):
                lanes = list(range(0, width, stride))
                for base in (0, 123, 127, 128, 130):
                    indices = [base+sum(k < lane for k in lanes) for lane in lanes]
                    self.assertEqual(indices, list(range(base, base+len(lanes))))
                    self.assertEqual(sum(i >= 128 for i in indices),
                                     max(0, base+len(lanes)-max(128, base)))


if __name__ == '__main__':
    unittest.main()
