import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from vg83_vertices import compare, distribution


class CompareVertices(unittest.TestCase):
    def fixture(self, path, stride, *, copied=None, revision=2):
        path.mkdir()
        meta = dict(command=['app', '--scene', 'fixture'], revision='test', sha256='test',
                    scene='fixture', code=0, env=dict(ISOLITH_VERTEX_BYTES=str(stride)))
        (path/'run.json').write_text(json.dumps(meta))
        (path/'engine.log').write_text(f'DX12 terrain stride {stride} bytes\n')
        (path/'compute.csv').write_text(
            'frame,stage,duration_us,capacity,emitted,reuse\n'
            '1,emission,1500,32,12,0\n1,emit_caps,500,32,12,0\n'
            '2,copy_survivors,1000,32,9,0\n3,density,1,32,9,1\n')
        (path/'timeline.csv').write_text('frame,lane,name,begin_us,end_us\n'
                                        '0,GPU Graphics,Render_Voxel_Shells_And_Tiles,0,5000\n')
        header, zero, count = ('', '', '') if copied is None else (',copied', ',0', f',{copied}')
        (path/'compute.csv.pages.csv').write_text(
            f'frame,lod,x,y,z,revision,kind,body,draw,offset,previous_offset{header}\n'
            f'1,0,1,2,3,1,add,9,12,0,4294967295{zero}\n'
            f'1,1,1,2,3,1,add,30,0,4294967294,4294967295{zero}\n'
            f'2,0,1,2,3,{revision},survivor,9,9,3,0{count}\n'
            f'3,0,1,2,3,2,survivor,9,9,3,3{zero}\n')
        return path

    def test_logical_payload_and_match(self):
        with TemporaryDirectory() as tmp:
            left = self.fixture(Path(tmp)/'control', 60)
            right = self.fixture(Path(tmp)/'compact', 24, copied=0, revision=9)
            result = compare(left, right)
            self.assertEqual(result['different_draw_ticks'], [2])
            self.assertEqual(result['matched_draw_ticks'], 2)
            a,b = result['common']
            self.assertEqual(a['logical']['copy_survivors']['bytes'], 540)
            self.assertEqual(b['logical']['copy_survivors']['bytes'], 0)
            self.assertEqual(b['logical']['emission']['bytes'], 216)
            self.assertEqual(b['logical']['emit_caps']['bytes'], 72)
            self.assertEqual(b['stage_ms']['Render_Voxel_Shells_And_Tiles']['p50'], 5.0)
            self.assertEqual(result['matched'][0]['logical']['copy_survivors']['bytes'], 0)
            self.assertEqual(distribution([1, 3, 5, 9])['p50'], 3)
            self.assertIsNone(distribution([]))

    def test_stride_mismatch(self):
        with TemporaryDirectory() as tmp:
            left = self.fixture(Path(tmp)/'control', 60)
            right = self.fixture(Path(tmp)/'compact', 24)
            (right/'engine.log').write_text('DX12 terrain stride 60 bytes')
            with self.assertRaisesRegex(ValueError, 'stride'):
                compare(left, right)
