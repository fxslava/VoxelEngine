"""CPU invariants for the directional acquisition and runtime-profile import."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cbor2
import numpy as np

from vista_optics import Capture, directions, install, source_key
from vista_optics_fit import features, harmonics, isotropic, nnls, sample_lut


class OpticsTests(unittest.TestCase):
    def test_planar_projection(self):
        # One opaque 1 m² quad. Tiling to twelve coincident copies exercises
        # deterministic z ties without changing the expected silhouette.
        p = np.array([[0, .2, 0], [1, .2, 0], [0, .2, 1], [1, .2, 1]])
        n = np.tile([0, 1, 0], (4, 1))
        attr = np.column_stack([p, n, np.ones((4, 6))])
        quad = attr[[0, 1, 2, 2, 1, 3]].reshape(2, 3, 12)
        cluster = (np.tile(quad, (12, 1, 1)), np.ones((1, 1, 4)), .5)
        direction = np.array([.8, .6, 0.])
        capture = Capture(cluster, direction, 128)
        self.assertAlmostEqual(capture.area, .6, delta=.02)
        self.assertTrue(np.allclose(capture.n @ direction, .6))
        self.assertTrue((capture.query(capture.p, .8) < 0).all())
        self.assertGreaterEqual(capture.query(np.array([[.25, 0, .5]]), 0)[0], 0)
        self.assertLess(capture.query(np.array([[-2., 0, .5]]), 0)[0], 0)

    def test_real_sh_and_periodic_lut(self):
        data = dict(views=directions(6, 10, 0), lights=directions(6, 10, .5))
        b = harmonics(data['lights'], 4)
        for l in range(5):
            band = b[:, l*l:(l+1)**2]
            self.assertTrue(np.allclose(np.sum(band**2, axis=1), (2*l+1)/(4*np.pi)))
        basis = features(data, 'h4')
        expected = np.array([.26, .12, .08, .31])
        signal = basis @ expected
        self.assertTrue(np.allclose(nnls(basis, signal), expected))
        self.assertTrue(np.allclose(sample_lut(isotropic(signal), data), signal))

    def test_install_and_source_validation(self):
        doc = dict(version=3, uri='dist://Test', pivot=[0]*3, offset=[0]*3,
                   rotation=[0]*3, scale=1., cutoff=.45, footprint={'response': [0]*4},
                   models=[dict(w=1, h=1, color=bytes(4), vertices=bytes(144))])
        response = [.26, .12, .08, .31]
        report = dict(model='vista-h4-half-angle-v1',
                      assets={doc['uri']: dict(key=source_key(doc), response=response)})
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path/'in').mkdir()
            source = path/'in/Test.isodist'
            source.write_bytes(cbor2.dumps(doc))
            file = path/'report.json'
            file.write_text(json.dumps(report))
            install(file, path/'in', path/'out')
            original = cbor2.loads(source.read_bytes())
            merged = cbor2.loads((path/'out/Test.isodist').read_bytes())
            self.assertEqual(original, doc)
            original['footprint']['response'] = response
            self.assertEqual(original, merged)
            doc['pivot'][1] = 1.
            source.write_bytes(cbor2.dumps(doc))
            with self.assertRaises(ValueError):
                install(file, path/'in', path/'invalid')
            self.assertFalse((path/'invalid').exists())


if __name__ == '__main__':
    unittest.main()
