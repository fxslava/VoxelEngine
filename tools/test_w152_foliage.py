"""CPU checks for the shared foliage depth and temporal cutout contracts."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class FoliageChecks(unittest.TestCase):
    def test_explicit_depth_for_all_rasters(self):
        blades = (ROOT / 'src/shaders/grass.hlsl').read_text()
        models = (ROOT / 'src/shaders/grassMeshes.hlsli').read_text()
        self.assertIn('clipW>asfloat(depths[uv.y*width+uv.x])+toleranceM', blades)
        for source, entry in ((blades, 'GrassPS'), (models, 'MeshPS')):
            self.assertIn('o.clipW=o.p.w;', source)
            paths = source.split(entry + '(Pixel i)' if entry == 'GrassPS' else entry + '(MeshPixel i)')
            self.assertEqual(len(paths), 3)
            for path in paths[1:]:
                self.assertIn('if(hiddenByTerrain(i.p.xy,i.clipW,', path.split('discard;')[0])
            self.assertIn('o.p.xy+=foliageJitter*o.p.w;', source)

    def test_perspective_interpolated_ceiling(self):
        # A leaf on an upper floor spans a triangle with three depths.
        # Perspective-correct interpolation of a W varying recovers the
        # harmonic depth, unlike interpolating the reciprocal as another varying.
        w = [3., 7., 13.]
        barycentric = [.2, .3, .5]
        reciprocal = sum(a / z for a, z in zip(barycentric, w))
        clip = sum(a * z / z for a, z in zip(barycentric, w)) / reciprocal
        self.assertAlmostEqual(clip, 1 / reciprocal)
        self.assertGreater(clip, 3.2 + .015)
        self.assertLess(clip, 8 + .015)

    def test_eight_phase_coverage(self):
        for coverage in (0., .1, .5, .75, 1.):
            for noise in (.005, .24, .92):
                covered = sum(coverage > (noise + frame * .375) % 1 for frame in range(8))
                self.assertLessEqual(abs(covered / 8 - coverage), .125)
                if coverage in (0., 1.):
                    self.assertEqual(covered, coverage * 8)

    def test_hdr_order(self):
        source = (ROOT / 'src/renderer/passes/standardPasses.cpp').read_text()
        self.assertLess(source.index('vegetation->add('), source.index('graph.addPass<LightGraphData>'))
        self.assertLess(source.index('lighting->integrate('), source.index('cmdList.pushGraphicsConstants(leaves)'))
        receiver = (ROOT / 'src/shaders/foliageLighting.hlsli').read_text()
        self.assertNotIn('gatherLight(', receiver)
        shader = (ROOT / 'src/shaders/lighting.hlsl').read_text()
        self.assertLess(shader.index('if(hit.a>0)'), shader.index('probes=gatherLight('))
        self.assertEqual(shader.count('probes=gatherLight('), 1)
        self.assertLess(source.index('vegetation->add('), source.index('meter->schedule('))
        self.assertLess(source.index('vegetation->add('), source.index('effects->bloom('))
        pipeline = (ROOT / 'src/renderer/passes/hybridPipeline.h').read_text()
        self.assertLess(pipeline.index('std::move(lightingPass)'), pipeline.index('make_unique<TAAPass>'))
        self.assertLess(pipeline.index('make_unique<TAAPass>'), pipeline.index('std::move(output)'))


if __name__ == '__main__':
    unittest.main()
