"""Run through Blender MCP after cards.py. Build a reusable packed asset library."""
import bpy
import json
import math
import os
import numpy as np
from pathlib import Path
from mathutils import Vector

temp = Path(os.environ["TEMP"]) / "flora"
root = Path(os.environ["W15_ROOT"]) / "Wave15Vegetation"
manifest = json.loads((temp / "fit.json").read_text())
library = bpy.data.collections.new("Wave 15 vegetation")


def cutouts(meta, level):
    # Hand-shaped folded cards, each half bent back around a vertical rib.
    # Collapse to two crossed, unbent planes for the final mesh. The distant
    # representation is still static geometry and works without a billboard bake.
    radius, height = meta["radius"], meta["height"]
    profiles = [
        [(0., .12, 0.), (.37, .88, .18), (.74, 1., .30), (1., 1., .22)],
        [(0., .22, 0.), (.55, 1., .13), (1., 1., .12)],
        [(0., 1., 0.), (1., 1., 0.)]
    ]
    layers = [[-.54, 0, .54], [-.10, .54], [0]][level]
    segments = [2, 1, 1][level]
    verts, uv, faces = [], [], []
    for axis in range(2):
        for i, depth in enumerate(layers):
            for row, (v, spread, bend) in enumerate(profiles[level]):
                for col in range(segments + 1):
                    u = col / segments
                    x = (2*u-1)*radius
                    y = radius * (-depth*spread + bend*abs(2*u-1))
                    verts.append((-y, x, height*v) if axis else (x, y, height*v))
                    inset = 2 / [192, 144, 96][level]
                    uv.append(((i+inset+u*(1-2*inset))/len(layers), (1-axis+inset+v*(1-2*inset))/2))
                    if row and col:
                        d = len(verts)-1
                        a = d - segments - 2
                        faces.extend([(a, a+1, d), (a, d, d-1)])
    return verts, faces, [[uv[j] for j in face] for face in faces]


def make_mesh(name, meta, level):
    dest = root / name
    stem = "lod" + str(level)
    label = name + " · " + stem.upper()
    if name == "Rock":
        raw = np.load(temp / ("Rock" + str(level) + ".npz"))
        verts, faces, uv = raw["xyz"].tolist(), raw["tris"].tolist(), np.load(temp / f"rock_uv{level}.npy").tolist()
    else:
        verts, faces, uv = cutouts(meta, level)
    mesh = bpy.data.meshes.new(label)
    mesh.from_pydata(verts, [], faces)
    assert not mesh.validate(), label
    mesh.update()
    assert all(f.area > 1e-12 for f in mesh.polygons)
    uv_layer = mesh.uv_layers.new(name="Vegetation")
    for p, coords in zip(mesh.polygons, uv):
        for corner, (u, v) in zip(p.loop_indices, coords):
            assert 0 <= u <= 1 and 0 <= v <= 1
            uv_layer.data[corner].uv = (u, v)

    weights = []
    for x, y, z in verts:
        h = min(1., z / meta["height"])
        # Preserve blossoms at their authored colors, let terrain harmonize the base.
        upper = .04 if name in ("Wildflower", "FloweringGrass") else .35
        weights.append(round(.18 if name == "Rock" else .95 + (upper-.95)*h, 5))
    tint = mesh.attributes.new("Tint", "FLOAT", "POINT")
    tint.data.foreach_set("value", weights)

    mat = bpy.data.materials.new(label)
    if not mat.use_nodes:
        mat.use_nodes = True
    mat.use_backface_culling = False
    tree = mat.node_tree
    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(dest / (stem + ".png")))
    tex.image.pack()
    tex.location = (-600, 400)
    clip = tree.nodes.new("ShaderNodeMath")
    clip.operation = next(k.identifier for k in clip.bl_rna.properties["operation"].enum_items if k.name == "Greater Than")
    clip.inputs[1].default_value = .45
    clip.location = (-310, -200)
    tree.links.new(tex.outputs["Color"], shader.inputs["Base Color"])
    tree.links.new(tex.outputs["Alpha"], clip.inputs[0])
    tree.links.new(clip.outputs[0], shader.inputs["Alpha"])
    shader.inputs["Roughness"].default_value = .84
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(label, mesh)
    obj["lod"] = level
    obj["cutout"] = .45
    obj["distribution"] = name
    library.objects.link(obj)
    obj.hide_viewport = obj.hide_render = level > 0
    with (dest / (stem + ".obj")).open("w", encoding="ascii", newline="\n") as out:
        print("# Y up; metres. UV origin lower left. RGBA and tint in same-stem files.", file=out)
        for v in mesh.vertices:
            x, y, z = v.co
            print(f"v {x:.8g} {z:.8g} {-y:.8g}", file=out)
        for t in uv_layer.data:
            print("vt %.8g %.8g" % tuple(t.uv), file=out)
        for p in mesh.polygons:
            n = p.normal
            if name != "Rock":
                n = (n + Vector((0, 0, .8))).normalized()
            print("vn %.7g %.7g %.7g" % (n.x, n.z, -n.y), file=out)
        for p in mesh.polygons:
            print("f", *(f"{vi+1}/{li+1}/{p.index+1}" for vi, li in zip(p.vertices, p.loop_indices)), file=out)
    (dest / (stem + ".json")).write_text(json.dumps({"tint":weights}) + "\n")
    return len(mesh.polygons)


for name, meta in manifest.items():
    counts = [make_mesh(name, meta, i) for i in range(3)]
    print(name, counts)
    assert counts[0] > counts[1] > counts[2]
bpy.data.libraries.write(str(temp / "Wave15Vegetation.blend"), {library}, fake_user=True, compress=True)


