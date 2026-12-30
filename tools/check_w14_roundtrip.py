"""Independent checks for one native geometry replay. Requires NumPy and Trimesh."""
from pathlib import Path
import json
import sys
import numpy as np
import trimesh


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(folder):
    def load(stem):
        return trimesh.load_mesh(folder / (stem + ".obj"), process=False, maintain_order=True)

    def verify_surface(name):
        surface = load(name)
        bounds = read(folder / (name + ".json"))
        limits = np.array([bounds["min"], bounds["max"]])
        assert (surface.bounds[0] >= limits[0] - 1e-6).all()
        assert (surface.bounds[1] <= limits[1] + 1e-6).all()
        counts = np.bincount(surface.edges_unique_inverse)
        assert counts.max() == 2 and surface.is_winding_consistent
        # Both endpoints of each open edge must share a clipping plane.
        edges = surface.vertices[surface.edges_unique[counts == 1]]
        contact = np.abs(edges[:, :, None, :] - limits) < 1e-6
        assert contact.all(axis=1).any(axis=(1, 2)).all()
        return dict(triangles=len(surface.faces), boundaryEdges=len(edges),
                    internalBoundaryEdges=0, components=int(surface.body_count))

    source, result = load("isolated"), load("roundtrip")
    for item in (source, result):
        assert item.is_volume and (item.area_faces > 0).all()
        assert np.all(np.bincount(item.edges_unique_inverse) == 2)
    assert np.array_equal(source.faces, result.faces)
    displacement = np.linalg.norm(source.vertices - result.vertices, axis=1)
    assert np.array_equal(source.vertices.astype(np.float32), result.vertices.astype(np.float32))
    meta = read(folder / "isolated.json")
    stats = dict(trimesh=trimesh.__version__, triangles=len(source.faces),
                 vertices=len(source.vertices), watertight=bool(source.is_watertight),
                 consistentWinding=bool(source.is_winding_consistent), volume=float(source.volume),
                 boundaryEdges=0, nonManifoldEdges=0,
                 maxPositionDeviationMetres=float(displacement.max()),
                 rmsPositionDeviationMetres=float(np.sqrt((displacement**2).mean())),
                 exportMiBPerSecond=meta["bytes"]*1000/(1048576*meta["exportMs"]),
                 exportTrianglesPerSecond=len(source.faces)*1000/meta["exportMs"])
    placed = (folder/"place").is_dir()
    steps = ["surface", "before", "after"] + (["union","cut"] if placed else ["coarse"])
    for stem in steps:
        stats[stem] = verify_surface(stem)
    pairs = [("union","undo"),("cut","after"),("after","reload")] if placed else [("before","undo"),("after","reload")]
    for a,b in pairs:
        assert (folder/(a+".obj")).read_bytes() == (folder/(b+".obj")).read_bytes()
        left, right = [read(folder/(stem+"-collision.json")) for stem in (a,b)]
        if placed:
            assert left == right
        else:
            for field in ("key","density","triangles"):
                assert left[field] == right[field]
    stats["undoMatchesUnion" if placed else "undoMatchesOriginal"] = stats["reloadMatchesSubtraction"] = True
    stats["collision"] = {s:read(folder/(s+"-collision.json")) for s in (("before","union","after") if placed else ("before","after"))}
    if placed:
        qty = [sum(page["occupied"] for page in data) for data in stats["collision"].values()]
        assert qty[0] < qty[1] > qty[2]
    else:
        assert stats["collision"]["before"]["density"] > 127 >= stats["collision"]["after"]["density"]
        assert stats["collision"]["before"]["triangles"] != stats["collision"]["after"]["triangles"]
    stats["validation"] = read(folder/"validation.json")
    stats["editor"] = [read(folder / s / "run.json") for s in (("place","reopen") if placed else ("create", "reload"))]
    (folder/"comparison.json").write_text(json.dumps(stats, indent=2))
    print(folder, stats["maxPositionDeviationMetres"], stats["volume"])


if __name__ == "__main__":
    for directory in sys.argv[1:]:
        compare(Path(directory))
