"""Synthetic parser checks only. Run with python -B tools/test_w6_bench.py."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from w6_bench import FIELDS, analyze


class BenchTrace(unittest.TestCase):
    def collect(self, overflow=0, demand=1, drop=0, hole=0):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/"events.csv").write_text("us,event,lod,x,y,z,slot,revision\n"+"".join(
                f"{i},coverage,0,0,0,0,1,{int(i==hole)}\n{i},draw,0,0,0,0,0,0\n{i},present,0,0,0,0,0,0\n"
                for i in range(1,201)))
            (folder/"materials.csv").write_text(",".join(FIELDS)+"\n"+"".join(
                f"{i},{demand},1,{int(i>1)},{int(i==1)},0,{int(i==1)},{int(i==1)},8192,1024,24,64,16,{overflow}\n"
                for i in range(1,201) if i!=drop))
            return analyze(folder,True,200)

    def test_convergence(self):
        data=self.collect()
        self.assertTrue(data["converged"])
        self.assertEqual(data["cold"]["miss_frames"],1)
        self.assertEqual(data["warm"]["frame_us"]["n"],60)

    def test_reject(self):
        self.assertFalse(self.collect(overflow=1)["converged"])
        self.assertFalse(self.collect(drop=150)["converged"])
        data=self.collect(hole=159)
        self.assertFalse(data["converged"])
        self.assertEqual(data["full"]["holes_after_coverage"],1)
        with self.assertRaises(ValueError):
            self.collect(demand=2)


if __name__=="__main__":
    unittest.main()
