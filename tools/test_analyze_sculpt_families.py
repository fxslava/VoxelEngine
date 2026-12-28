"""Run with python -B tools/test_analyze_sculpt_families.py, no GPU required."""
import tempfile
import unittest
from pathlib import Path

from analyze_sculpt_families import consumers, inspect


class FamilyAudit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root/'engine.log').write_text('[SculptPreview] center_key=2,3,7 input_frame=0\n')
        (self.root/'lod.csv').write_text("""frame,reference,sameView,terrain,untagged,lost,gained,adjacentLost,adjacentGained
0,-1,0,100,0,-1,-1,-1,-1
1,0,1,92,0,8,0,8,0
2,1,1,100,0,0,8,0,8
""")
        self.events = self.root/'events.csv'
        self.pages = self.root/'trace.pages.csv'
        rows = ['us,event,lod,x,y,z,slot,revision']
        pages = ['frame,lod,x,y,z,revision,slot,kind,offset,body,draw,previous_offset,capacity,buffer']
        for n in (1,2,3):
            rows.extend([f'0,decision,0,0,0,0,8,{n}', '0,coverage,0,0,0,0,2,0'])
            for slot, y in enumerate((2,3)):
                rev = 1 if n == 2 and y == 3 else n
                rows.extend([f'0,resident,0,2,{y},7,{slot},{n}', f'0,draw,0,2,{y},7,{slot},{rev}'])
                kind = 'survivor' if rev != n else 'refresh'
                previous = slot*3 if n>1 else 4294967295
                pages.append(f'{n},0,2,{y},7,{rev},{slot},{kind},{slot*3},3,3,{previous},6,{n%2}')
            rows.append('0,present,0,0,0,0,0,0')
        # All proofs intentionally retire after the final Present.
        for n in (1,2,3):
            rows.extend([f'0,gpuTick,0,0,0,0,2,{n}', f'0,meshUsage,0,6,6,0,6,{n}',
                         f'0,gpuDraw,0,2,2,7,0,{n}', f'0,gpuDraw,0,2,3,7,1,{1 if n==2 else n}'])
        self.events.write_text('\n'.join(rows)+'\n')
        self.pages.write_text('\n'.join(pages)+'\n')

    def test_retirement_and_zero_based_raster(self):
        result = inspect(self.root,self.root/'result',self.pages)
        self.assertFalse(result['problems'])
        gap, = result['lost']
        self.assertEqual((gap['tick'],gap['raster'],gap['mixed_faces'],gap['next_gained']), (2,1,1,8))
        self.assertEqual(gap['focus_gpu'],[[0,2,2,7,2],[0,2,3,7,1]])
        self.assertEqual(len(consumers((2,3,7))),8)

    def test_corrupt_survivor_range_and_age(self):
        self.pages.write_text(self.pages.read_text().replace('survivor,3,3,3,3','survivor,2,3,3,0'))
        self.events.write_text(self.events.read_text().replace('0,gpuDraw,0,2,2,7,0,3','0,gpuDraw,0,2,2,7,0,1'))
        result = inspect(self.root,self.root/'result',self.pages)
        for key in ('survivor_mismatch','mesh_range_overlap','draw_binding_mismatch','gpu_revision_regression'):
            self.assertEqual(result['counts'][key],1,key)

    def test_wrong_priority_or_partial_grant(self):
        # A visible P0 consumer is missing from its neighbor's family grant.
        flags = (1 << 32) | 4
        block = f'0,vistaRefresh,0,2,2,7,0,{flags|65}\n0,vistaRefresh,0,2,3,7,1,{flags}\n'
        self.events.write_text(self.events.read_text().replace('0,decision',block+'0,decision',1))
        result = inspect(self.root,self.root/'result',self.pages)
        self.assertEqual(result['counts']['invalid_focus_group'],1)

    def test_complementary_face_all_or_none(self):
        flags = (1 << 32) | 4
        block = (f'0,vistaRefresh,0,2,3,7,0,{flags|65}\n'
                 f'0,vistaRefresh,0,2,3,8,1,{flags|65}\n')
        original = self.events.read_text()
        self.events.write_text(original.replace('0,decision',block+'0,decision',1))
        result = inspect(self.root,self.root/'result',self.pages)
        self.assertFalse(result['problems'])
        self.assertEqual(result['counts']['complementary_grants'],1)
        block += f'0,vistaRefresh,0,3,3,7,2,{flags}\n'
        self.events.write_text(original.replace('0,decision',block+'0,decision',1))
        result = inspect(self.root,self.root/'result',self.pages)
        self.assertEqual(result['counts']['invalid_focus_group'],1)

    def test_sibling_grant_boundary(self):
        flags = (1 << 32) | (255 << 24) | 132
        block = f'0,vistaRefresh,0,2,2,7,0,{flags|1}\n0,vistaRefresh,0,2,3,7,1,{flags}\n'
        self.events.write_text(self.events.read_text().replace('0,decision',block+'0,decision',1))
        result = inspect(self.root,self.root/'result',self.pages)
        self.assertEqual(result['counts']['split_sibling_grant'],1)


if __name__ == '__main__':
    unittest.main()
