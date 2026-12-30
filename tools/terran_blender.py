"""Blender background CPU conversion of verified, UV-matched Terran Smart Mesh props.

Run with blender --background --factory-startup --python-exit-code 1
--python tools/terran_blender.py -- <sources.json> <editor-runtime>.
The source report is produced by terran_source_audit.py. No scene file is modified.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import bpy
import numpy as np

# Uniform scale by physical height. The second value realigns sideways front faces.
PROFILE = {
    '004': (2.10, True), '005': (1.15, True), '006': (1.45, False),
    '010': (1.65, False), '011': (2.00, True), '012': (1.60, False),
    '015': (1.45, False), '017': (1.40, False), '018': (0.90, False),
    '020': (1.90, True), '022': (0.95, False), '023': (0.68, False),
}


def attribute(items, name, size, dtype=np.float32):
    result = np.empty(len(items) * size, dtype=dtype)
    items.foreach_get(name, result)
    return result.reshape((-1, size))


def convert(root, runtime, item):
    key = item["id"]
    height, sideways = PROFILE[key]
    variant = item["smart"][-1]
    src = root / variant["source"]
    if hashlib.sha256(src.read_bytes()).hexdigest() != variant["sha256"]:
        raise ValueError(f"{key} source changed after inventory")
    color = root / variant["external_maps"]["BaseColor"]
    path = Path("assets/terran") / (key + ".obj")
    albedo = path.with_suffix(color.suffix)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(src), use_image_search=False)
    obj, = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    mesh = obj.data
    mesh.calc_loop_triangles()
    xyz = attribute(mesh.vertices, "co", 3)
    transform = np.array(obj.matrix_world)[:3, :3]
    rotation = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]] if sideways
                        else [[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    transform = rotation @ transform
    xyz = xyz @ transform.T
    pivot = (xyz.min(0) + xyz.max(0)) / 2
    pivot[1] = xyz[:, 1].min()
    xyz = ((xyz - pivot) * (height / np.ptp(xyz[:, 1]))).astype(np.float32)
    uv = attribute(mesh.uv_layers.active.data, "uv", 2)
    uv[:, 1] = 1 - uv[:, 1]
    normals = attribute(mesh.corner_normals, "vector", 3) @ np.linalg.inv(transform)
    normals /= np.maximum(1e-10, np.linalg.norm(normals, axis=1, keepdims=True))
    loops = attribute(mesh.loop_triangles, "loops", 3, np.int32)
    if np.linalg.det(transform) < 0:
        loops = loops[:, ::-1]
    positions = attribute(mesh.loops, "vertex_index", 1, np.int32).ravel()[loops]
    p, q, r = xyz[positions].transpose(1, 0, 2)
    valid = np.linalg.norm(np.cross(q-p, r-p), axis=1) > 1e-12
    uv0, uv1, uv2 = uv[loops].transpose(1, 0, 2)
    a, b = uv1 - uv0, uv2 - uv0
    flat = np.abs(a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]) < 1e-12
    if not valid.any() or any(not np.isfinite(arr).all() for arr in (xyz, uv, normals)):
        raise ValueError(f"{key} invalid mesh attributes")
    if len(loops) != variant["triangles"] or not np.isclose(np.ptp(xyz[:, 1]), height):
        raise ValueError(f"{key} source triangle count or height mismatch")
    faces = np.stack((positions, loops, loops), axis=2)[valid].reshape((-1, 9)) + 1
    with (runtime / path).open("w", encoding="ascii", newline="\n") as out:
        np.savetxt(out, xyz, fmt="v %.9g %.9g %.9g")
        np.savetxt(out, uv, fmt="vt %.9g %.9g")
        np.savetxt(out, normals, fmt="vn %.9g %.9g %.9g")
        np.savetxt(out, faces, fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")
    shutil.copyfile(color, runtime / albedo)
    return dict(id=key, name=item["name"], path=path.as_posix(), albedo=albedo.as_posix(),
                source=variant["source"], dimensions=np.ptp(xyz, axis=0).astype(float).round(5).tolist(),
                triangles=len(faces), invalid_faces_removed=int((~valid).sum()),
                zero_uv_triangles=int((valid & flat).sum()), origin="base center", units="m",
                uv_range=[uv.min(0).tolist(), uv.max(0).tolist()])


if not bpy.app.background:
    raise RuntimeError("Run in a private background Blender process")
report, runtime = map(Path, sys.argv[sys.argv.index("--") + 1:])
data = json.loads(report.read_text(encoding="utf-8"))
root = Path(data["root"])
output = runtime / "assets/terran"
if output.resolve().is_relative_to(root.resolve()):
    raise ValueError("Keep the converted models outside the source collection")
output.mkdir(exist_ok=True, parents=True)
inventory = [convert(root, runtime, a) for a in data["assets"] if a["id"] in PROFILE]
(output / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
