import tempfile
import unittest
from pathlib import Path
from compare_wave5 import compare


class ReplayTests(unittest.TestCase):
    def setUp(self):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.out = Path(cache.name)
        self.cu, self.dx = self.out / "cu.csv", self.out / "dx.csv"

    def write(self, dest, offset=0, slot=0, stale=False, empty=False):
        rows = ["us,event,lod,x,y,z,slot,revision"]
        for frame in range(1, 4):
            def event(name, x=0, index=0, value=0):
                rows.append(f"{frame},{name},0,{x},0,0,{index},{value}")
            if not empty:
                if frame == 1:
                    event("densityAdd" if dest == self.cu else "add", 4, slot)
                event("decision", index=2, value=frame+offset)
                event("vertices", index=50, value=15)
                event("coverage", index=1)
                event("resident", 4, slot, frame+offset-int(stale and frame == 3))
                event("draw", 4, slot, 1)
            event("present")
        dest.write_text("\n".join(rows), encoding="utf-8")

    def test_normalizes_epoch_slot_and_density_event_names(self):
        self.write(self.cu, offset=1)
        self.write(self.dx, slot=1)
        report = compare(self.cu, self.dx, self.out)
        self.assertEqual(report["paired"], 3)
        self.assertFalse(report["first_difference"])
        self.assertFalse(report["violations"])

    def test_locates_first_stale_heat_and_out_of_budget_slot(self):
        self.write(self.cu, slot=2, stale=True)
        self.write(self.dx)
        report = compare(self.cu, self.dx, self.out)
        self.assertEqual(report["first_difference"]["heat"]["present"], 3)
        self.assertEqual(report["violations"], {"cu_invalid_slot": 3, "cu_unheated_draw": 1})

    def test_no_vacuous_success(self):
        self.write(self.cu, empty=True)
        self.write(self.dx, empty=True)
        with self.assertRaises(ValueError):
            compare(self.cu, self.dx, self.out)


if __name__ == "__main__":
    unittest.main()
