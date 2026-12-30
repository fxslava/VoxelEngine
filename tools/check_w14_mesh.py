"""Cross-check OBJ and embedded asset geometry without repair or scene code."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh


def oriented_triangles(mesh):
    """Sort triangles, preserving winding and allowing cyclic index rotation."""
    triangles = mesh.triangles.astype(np.float32)
    order = np.lexsort(tuple(triangles[:, :, k] for k in (2, 1, 0)))
    first = order[:, 0]
    cycles = (first[:, None] + np.arange(3)) % 3
    rotated = triangles[np.arange(len(triangles))[:, None], cycles].reshape(-1, 9)
    return rotated[np.lexsort(rotated.T[::-1])]


def inspect_mesh(path):
    # Keep authored position indices at UV and per-face normal seams.
    # Otherwise Trimesh splits shared positions into rendering vertices.
    mesh = trimesh.load_mesh(path, process=False, maintain_order=True)
    edges = np.bincount(mesh.edges_unique_inverse)
    report = {
        "path": str(path),
        "trimeshVersion": trimesh.__version__,
        "vertices": len(mesh.vertices),
        "triangles": len(mesh.faces),
        "components": int(mesh.body_count),
        "boundaryEdges": int(np.count_nonzero(edges == 1)),
        "nonManifoldEdges": int(np.count_nonzero(edges > 2)),
        "zeroAreaFaces": int(np.count_nonzero(mesh.area_faces == 0)),
        "watertight": bool(mesh.is_watertight),
        "consistentWinding": bool(mesh.is_winding_consistent),
        "volume": float(mesh.volume),
    }
    asset = path.with_suffix(".isomesh")
    if asset.is_file():
        source = json.loads(asset.read_text(encoding="utf-8"))
        embedded = trimesh.Trimesh(
            vertices=source["positions"],
            faces=np.asarray(source["indices"]).reshape(-1, 3),
            process=False,
        )
        report["sameOrientedTrianglesAtFloatPrecision"] = np.array_equal(
            oriented_triangles(mesh), oriented_triangles(embedded)
        )
        report["assetVolume"] = float(embedded.volume)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("obj", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--closed", action="store_true", help="Require a closed, positive volume mesh")
    args = parser.parse_args()
    reports = [inspect_mesh(path) for path in args.obj]
    args.out.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    for item in reports:
        if item["zeroAreaFaces"] or not item.get("sameOrientedTrianglesAtFloatPrecision", True):
            raise SystemExit(f"Degenerate or changed geometry in {item['path']}")
        if args.closed and not (item["watertight"] and item["consistentWinding"] and item["volume"] > 0):
            raise SystemExit(f"Solid checks failed for {item['path']}")


if __name__ == "__main__":
    main()
