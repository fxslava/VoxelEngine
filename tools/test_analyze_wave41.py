"""Run with python -B tools/test_analyze_wave41.py. No GPU or third-party packages."""
import tempfile
from pathlib import Path
import unittest

from analyze_wave41 import analyze, coverage, dist


class Audit(unittest.TestCase):
    def test_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"engine.log").write_text("""
[Adaptive] DX12 1 enabled true density 4/8 mesh 0/24 terrainRAM 16 pending 0 staged 2/8 floor 0 bias 0.125 target 2.5 splits 1 held 0 limited 0 rejectedPx 0.0
[SculptGesture] mode=height event=press time_us=37
[SculptPreview] mode=height revision=2 generation=2 dabs=2 input_us=37 published_us=40 latest_us=39 queue_us=0 pick_us=1 stage_us=1 dispatch_us=1 filter_us=0 preview_us=1 sample_wait_us=0 dispatch_wait_us=0 center_key=2,3,7
[SculptGesture] mode=height event=release time_us=65
[SculptCommit] mode=height generation=3 dabs=2 updates=1 commit_us=2
""")
            (folder/"events.csv").write_text("""us,event,lod,x,y,z,slot,revision
10,coverage,0,0,0,0,4,1
12,add,0,2,3,7,5,0
14,draw,0,2,3,7,5,1
15,presentBegin,0,0,0,0,0,0
16,fenceWait,0,0,0,0,0,1
20,present,0,0,0,0,0,0
23,evict,0,2,3,7,5,1
25,draw,1,1,1,3,6,1
26,coverage,0,0,0,0,4,0
30,present,0,0,0,0,0,0
32,add,0,2,3,7,7,0
40,preview,0,0,0,0,0,2
41,draw,0,2,3,7,7,2
42,refresh,0,2,3,7,7,2
43,publish,0,2,3,7,7,2
43,refresh,0,2,3,8,2,2
44,publish,0,2,3,8,2,2
44,draw,0,2,3,8,2,2
45,coverage,0,0,0,0,4,0
50,present,0,0,0,0,0,0
50,refresh,1,1,1,3,6,2
51,publish,1,1,1,3,6,2
52,draw,1,1,1,3,6,2
53,draw,0,2,3,8,2,1
54,refresh,0,2,3,8,2,3
55,publish,0,2,3,8,3,3
60,present,0,0,0,0,0,0
""")
            r = analyze(folder,folder/"results")
            self.assertEqual(r["sculpt"]["stages_us"]["input_to_present"]["p95"],13)
            self.assertEqual(r["sculpt"]["before_release_updates"],1)
            self.assertEqual(r["sculpt"]["center_before_release_updates"],1)
            self.assertEqual(r["sculpt"]["stages_us"]["input_to_center_present"]["p95"],23)
            self.assertEqual(r["sculpt"]["fine_before_release_updates"],1)
            self.assertEqual(r["sculpt"]["dabs"],2)
            self.assertEqual((r["refine"],r["coarsen"],r["bidirectional_regions"]),(1,2,1))
            self.assertEqual(r["pages"]["reloads"],1)
            self.assertEqual(r["waits_us"]["fenceWait"]["total"],1)
            self.assertEqual(r["pressure"]["density_fraction"]["max"],.5)
            self.assertEqual(r["coverage"]["first_zero_report"],2)
            self.assertEqual(r["matched_slot_changes"],1)
            self.assertEqual(r["retained_draw_revision_regressions"],1)
            self.assertEqual(r["unique_selected_by_lod"][0],2)

    def test_legacy_and_missing_coverage(self):
        self.assertEqual(coverage("Frame 1 | requested 2 resident 1 new 1 fallback 0 uncovered 1",[])["initial"],1)
        self.assertEqual(coverage("Render list (seamless): ... 0 HOLE(s)",[])["last"],0)
        self.assertEqual(coverage("",[])["reports"],0)
        self.assertIsNone(dist([]))
        self.assertEqual(dist(range(1,101))["p99"],99)


if __name__=="__main__":
    unittest.main()
