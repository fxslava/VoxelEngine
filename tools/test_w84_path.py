"""Device-free regression for the Wave 8.4 trace analyzer. Set TEMP inside the lease."""
import csv
from pathlib import Path
import tempfile
import unittest

from w84_path import analyze, exclusive, export, reconstruct


class TraceTest(unittest.TestCase):
    def test_partition(self):
        spans = [('all',0,80,0,0), ('inner',20,70,1,1), ('leaf',30,40,2,2)]
        result = list(exclusive(spans,[10]))
        self.assertEqual([n for n,a,b,v in result],['all','all','inner','leaf','inner','all'])
        self.assertEqual(sum(b-a for n,a,b,v in result),80)

    def test_replay(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            with (path/'timeline.csv').open('w',newline='') as graph, (path/'compute.csv').open('w',newline='') as mesh:
                cpu, gpu = csv.writer(graph),csv.writer(mesh)
                cpu.writerow('frame lane name begin_us end_us depth value thread'.split())
                gpu.writerow('frame stage start_us end_us'.split())
                for i in range(3):
                    a=i*10000
                    def trace(lane,n,x,y=None,d=0,v=0,t=42):
                        cpu.writerow([i,lane,n,a+x,a+(x if y is None else y),d,v,t])
                    trace('Main','Frame',0,10000)
                    trace('Main Thread','Play mode + camera',20,50)
                    trace('Brush','Pick',30,85,t=50)
                    trace('Marker','Sampler submit',41,v=3,t=50)
                    trace('GPU Sampler','sampler + copy',45,70,v=3,t=50)
                    trace('Detail','Sampler fence',43,78,v=3,t=50)
                    trace('Brush','Publish',85,90,t=50)
                    trace('Marker','Geometry tick',100,v=i+101)
                    trace('Marker','Compute submit',200,v=i+99 if i>=2 else 0)
                    trace('Marker','Geometry return',220)
                    gpu.writerow([i+101,'density',a+250,a+900])
                    trace('Marker','Graphics submit',500)
                    trace('Marker','Graphics signal queued',510,v=i+101)
                    trace('Render','Present',520,9850)
                    trace('Marker','Swap present',530)
                    trace('Detail','Graphics ring wait',540,9840,v=i)
                    trace('GPU Graphics','Scene',1000,9000)
                    trace('GPU Graphics','Voxel',1000,7000,d=1)
                    trace('GPU Graphics','GI Capture',1500,6500,d=2)
            result = reconstruct(path,0)
            analyze(result)
            self.assertEqual(result['issues']['observed_us'],30000)
            self.assertEqual(result['issues']['causal_replay_us'],30000)
            self.assertEqual(sum(b-a for f,l,n,a,b,*_ in result['nodes'] if l=='Graphics'),24000)
            density = next(row for row in result['nodes'] if row[2]=='density' and row[0]==2)
            self.assertIn((0,'Graphics'),[tuple(result['nodes'][j][:2]) for j in density[6]])
            self.assertIn('GPU Sampler',[r[1] for r in result['nodes']])
            export(path,path/'paths','time-only',0)
            (path/'events.csv').write_text('us,event,l,x,y,z,rank,bits\n')
            export(path,path/'paths','full-trace',0)
            self.assertTrue((path/'paths/full-trace.frames.csv').exists())


if __name__=='__main__':
    unittest.main()
