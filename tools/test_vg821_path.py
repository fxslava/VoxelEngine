"""Small clock-domain regression tests without running an editor."""
import unittest
from unittest.mock import patch
from vg821_path import reconstruct


def trace():
    frames,compute={},{}
    for f in range(5):
        t=f*100
        def row(l,n,a,b=None,v=0,tid='1'):
            return l,n,t+a,t+(b if b is not None else a),v,tid
        frames[f]=[
            row('Main','Frame',0,100),row('Main Thread','Editor actions',1,3),
            row('Main Thread','Play mode + camera',3,5),
            row('Marker','Geometry tick',20,v=f+1),
            row('Detail','Retire mesh readback',21,22,max(f-1,0)),
            row('Marker','Consume feedback',24),
            row('Marker','Compute submit',30,v=max(f-1,0)),
            row('Detail','Read PageID',32,34,f-2),
            row('Marker','Graphics submit',38),
            row('Detail','Graphics ring wait',40,100,f),
            row('GPU Graphics (D3D12)','PageId_Feedback',60,65),
            row('GPU Graphics (D3D12)','Tonemap_Pass',65,82)]
        compute[f]=[('density',37+t,40+t),('copy_survivors',40+t,56+t)]
    frames[2]+=[('Brush','Author',204,217,7,'2'),
                ('Marker','Brush submit',206,206,1,'2'),
                ('Detail','Brush fence',207,216,1,'2'),
                ('GPU Brush','Height kernel + copy',211,215,1,'2')]
    return frames,compute


class Path(unittest.TestCase):
    def setUp(self):
        with patch('vg821_path.traces',return_value=trace()):
            self.data=reconstruct(None)
        self.nodes=self.data['nodes']

    def node(self,frame,name):
        return next(n for n in self.nodes if n[0]==frame and n[2]==name)

    def test_exact_reconstruction_and_no_negative_slack(self):
        self.assertEqual(self.data['issues']['observed_us'],482)
        self.assertEqual(self.data['issues']['causal_replay_us'],482)
        for i,n in enumerate(self.nodes):
            self.assertEqual(n[8]+n[9],n[3])
            if n[10] is None:
                # CPU tail after the last submission is outside the sink.
                self.assertEqual((n[0],n[1]),(4,'Main'))
                self.assertGreaterEqual(n[3],438)
            else:
                self.assertGreaterEqual(n[10],0)
            for p in n[6]:
                self.assertLess(p,i)
        self.assertTrue(self.nodes[-1][11])

    def test_cross_frame_waits(self):
        for f,name,source,op in [(3,'Consume feedback',2,'Read PageID'),
                                 (2,'Read PageID',0,'PageId_Feedback'),
                                 (3,'Retire mesh readback',1,'copy_survivors'),
                                 (3,'density',1,'Tonemap_Pass'),
                                 (4,'PageId_Feedback',4,'copy_survivors')]:
            parents=[self.nodes[i] for i in self.node(f,name)[6]]
            self.assertIn(self.node(source,op),parents)

    def test_worker_does_not_serialize_its_gpu_twice(self):
        job=self.node(2,'Height kernel + copy')
        enqueue=self.node(2,'Brush enqueue')
        self.assertEqual(job[1],'GPU Brush')
        self.assertEqual(enqueue[1],'Brush')
        self.assertEqual(job[9],5)
        self.assertEqual(self.node(2,'Brush fence return')[9],1)
        self.assertEqual(self.node(2,'Preview join')[9],3)


if __name__=='__main__':
    unittest.main()
