"""Policy invariants independent of capture timing and GPU availability."""
import unittest

from analyze_vg_allocator import Append, CLASSES, EMPTY, inspect
from vg83_pool import Blocks, Mirror, Segments


class MirrorTest(unittest.TestCase):
    def step(self, m, tick, *runs):
        frame = dict(frame=tick, capacity=36, emitted=sum(r[1] for r in runs), reuse=False)
        return m.step(frame, runs)

    def test_equal_length_replacement_rejects_stale_body(self):
        for room in (None, 0, 1, 2, 4):
            m = Mirror(room)
            bake = (0, 18, 18, False, True)
            self.step(m, 1, bake)
            self.step(m, 2, bake)
            self.assertEqual(self.step(m, 3, (0, 18, 18, False, False))['copy_B'], 18*60)
            self.assertEqual(self.step(m, 4, (0, 18, 18, True, False))['copy_B'], 0)

    def test_reserve_only_after_growth_then_repack_on_pressure(self):
        m = Mirror(4)
        self.assertEqual(self.step(m, 1, (0, 6, 6, False, True))['padding_B'], 0)
        self.step(m, 2, (0, 6, 6, False, False))
        self.assertEqual(self.step(m, 3, (0, 12, 12, False, True))['padding_B'], 6*60)
        self.step(m, 4, (0, 12, 12, False, False))
        result = self.step(m, 5, (1, 24, 24, False, True), (0, 12, 12, True, False))
        self.assertEqual(result['compactions'], 1)
        self.assertEqual(result['padding_B'], 0)
        self.assertEqual(result['copy_B'], 12*60)

    def test_persistent_slot_can_hold_new_revision(self):
        for room, expected in ((None, 1), (0, 0)):
            m = Mirror(room)
            self.step(m, 1, (0, 18, 18, False, True))
            self.step(m, 2, (0, 18, 18, False, False))
            self.assertEqual(self.step(m, 3, (0, 12, 12, False, True))['allocations'], expected)


class LimitsTest(unittest.TestCase):
    def test_class_tail_and_large_run(self):
        self.assertEqual(len(CLASSES), 45)
        blocks = Blocks(128)
        self.assertEqual(blocks.step({0: 128})['failures'], 0)
        r = blocks.step({1: 63, 2: 12, 3: 131073})
        self.assertEqual((r['oversize'], r['failures'], r['padding_B']), (1, 1, 65*60))

    def test_segment_boundary(self):
        pool = Segments(2*1024*1024//60, 1)
        self.assertEqual(pool.step({0: 1024*1024//60 + 1})['oversize'], 1)


class TraceTest(unittest.TestCase):
    def test_mirror_proof_and_stride(self):
        model = Append(24)
        history = [{}, {}]

        def run(tick, kind, copied=0, **changes):
            row = dict(frame=tick, emitted=6, capacity=100, reuse=0)
            page = dict(slot=1, lod=0, x=0, y=0, z=0, kind=kind, revision=2, offset=3, body=6,
                        draw=6, previous_offset=3 if tick > 1 else EMPTY, capacity=100,
                        copied=copied, reserved=9)
            page.update(changes)
            inspect(row, [page], {'copy_survivors': 1}, model, history)
            return row

        run(1, 'add')
        self.assertEqual(run(2, 'survivor', 6)['copy_bytes'], 144)
        for changes in (dict(offset=4), dict(revision=3), dict(x=1), dict(reserved=3)):
            with self.assertRaises(ValueError):
                run(3, 'survivor', **changes)
        r = run(3, 'survivor')
        self.assertEqual((r['reuse_saved_bytes'], r['internal_bytes'], r['pair_bytes']), (144, 72, 4800))
        run(4, 'refresh')
        with self.assertRaises(ValueError):
            run(5, 'survivor')


if __name__ == '__main__':
    unittest.main()
