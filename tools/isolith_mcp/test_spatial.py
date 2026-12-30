"""Opt-in native MCP smoke test. Run on a dedicated, adapter-locked Mountain editor."""
import math
import os
from pathlib import Path
import struct
import unittest

if __package__:
    from .client import Client
else:
    from client import Client


@unittest.skipUnless(os.environ.get("ISOLITH_TEST_INSTANCE"), "requires a dedicated Mountain editor")
class SpatialTest(unittest.TestCase):
    def setUp(self):
        client = Client(os.environ["ISOLITH_TEST_INSTANCE"])
        self.call = client.__enter__().call
        self.addCleanup(client.__exit__)

    def test_composed_queries(self):
        schema = self.call("inspect", op="spatial")
        self.assertIn("raycast", schema["query"])
        self.call("status", op="wait", terrain=True)
        origin = [-105.47, 42, 17]
        result = self.call("query", op="batch", queries=[
            dict(op="height", origin=origin),
            dict(op="raycast", origin=origin, direction=[0, -2, 0]),
            dict(op="density", position=origin),
            dict(op="material", position=origin, limit=1),
            dict(op="nearby", position=origin, radius=8, limit=1),
        ])
        height, ray, voxel, geology, nearby = result["results"]
        self.assertTrue(height["hit"])
        self.assertTrue(ray["hit"])
        self.assertAlmostEqual(height["distance"], ray["distance"], places=4)
        self.assertAlmostEqual(origin[1] - height["position"][1], ray["distance"], places=4)
        self.assertAlmostEqual(math.hypot(*ray["normal"]), 1., places=4)
        nearest = self.call("query", op="nearest", origin=ray["position"], distance=voxel["pitch"])
        self.assertTrue(nearest["hit"])
        self.assertLess(nearest["distance"], 0.001)
        self.assertEqual(voxel["solid"], voxel["density"] > 127)
        total = sum(row["weight"] for row in geology["layers"]) + geology["fallbackWeight"]
        self.assertAlmostEqual(total, 1., places=5)
        self.assertLessEqual(len(geology["distributions"]), 1)
        self.assertLessEqual(len(nearby["items"]), 1)
        with self.assertRaises(RuntimeError):
            self.call("query", op="raycast", origin=origin, direction=[0, 0, 0])

    def test_view_and_capture(self):
        old = self.call("view", op="get")
        with self.assertRaises(RuntimeError):
            self.call("view", op="set", fov=55, isolation=dict(min=[0, 0, 0], max=[0, 0, 0]))
        self.assertEqual(self.call("view", op="get")["fov"], old["fov"])
        with self.assertRaises(RuntimeError):
            self.call("view", op="capture", name="../invalid")
        self.addCleanup(self.call, "view", op="set", position=old["position"],
                        target=old["target"], fov=old["fov"])
        self.call("view", op="set", position=[-105.47, 32.24, 17], target=[-105, 30, 20], fov=65)
        status = self.call("status")
        goal = status["frame"] + 2
        complete = self.call("status", op="wait", frame=goal)
        self.assertGreaterEqual(complete["frame"], goal)
        view = self.call("view", op="get")
        self.assertAlmostEqual(view["fov"], 65, places=3)
        self.assertLess(math.dist(view["target"], [-105, 30, 20]), .001)
        result = self.call("view", op="capture", name="spatial-smoke", width=192)
        data = Path(result["path"]).read_bytes()
        self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(data[-8:-4], b"IEND")
        width, height = struct.unpack_from(">II", data, 16)
        self.assertEqual(width, min(192, view["width"]))
        self.assertEqual(height, max(1, width * view["height"] // view["width"]))


if __name__ == "__main__":
    unittest.main()
