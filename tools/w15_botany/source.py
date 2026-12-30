"""Run in Blender 5.3 through Blender MCP. The input directory is read-only."""
from pathlib import Path
import os
import bpy
import numpy as np

temp = Path(os.environ["TEMP"]) / "flora"
sources = Path(os.environ.get("W15_BOTANY", "C:/testTripo"))
species = dict(ShortGrass="Grass_Short", TallGrass="Grass_Tall", Broadleaf="Broadleaf",
               Wildflower="Daisy", Fern="Fern", DryGrass="Grass_Dry")
library = "vegetation_library_v1/blender/Forest_Vegetation_Library.blend"


def extract(mesh, dest, scale_to_height=0):
    mesh.calc_loop_triangles()
    xyz = np.array([v.co[:] for v in mesh.vertices])
    xyz[:, 2] -= xyz[:, 2].min()
    if scale_to_height:
        xyz[:, :2] -= (xyz[:, :2].min(0) + xyz[:, :2].max(0)) / 2
        xyz *= scale_to_height / xyz[:, 2].max()
    tris = np.array([t.vertices[:] for t in mesh.loop_triangles])
    uv_layer = mesh.uv_layers.active.data
    uv = np.array([[uv_layer[k].uv[:] for k in t.loops] for t in mesh.loop_triangles])
    masked = np.array(["opaque" not in mesh.materials[t.material_index].name.lower()
                       for t in mesh.loop_triangles])
    np.savez(temp / dest, xyz=xyz, tris=tris, uv=uv, masked=masked)
    print(dest, len(tris), np.ptp(xyz, axis=0).round(3), mesh.materials.keys())


def unpack(obj, dest):
    mat = obj.data.materials[0]
    shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    img = shader.inputs["Base Color"].links[0].from_node.image
    assert img.packed_file
    (temp / (dest + ".jpg")).write_bytes(img.packed_file.data)


with bpy.data.libraries.load(str(sources / library)) as (_, target):
    target.objects = ["SM_" + n + "_V02_LOD0" for n in species.values()]
for name, obj in zip(species, target.objects):
    extract(obj.data, name)
with bpy.data.libraries.load(str(sources / "benchmark_shrub/blender/ForestShrub_Benchmark.blend")) as (_, target):
    target.objects = ["SM_ForestShrub_LOD0"]
extract(target.objects[0].data, "Shrub", .83)
with bpy.data.libraries.load(str(sources / "river_mouth/assets/Library.blend")) as (data, target):
    target.objects = [next(n for n in data.objects if n.endswith(key)) for key in ["reeds", "rock"]]
for name, obj, height in zip(["FloweringGrass", "Rock"], target.objects, [.69, .21]):
    unpack(obj, name)
    extract(obj.data, name, height)
    if name == "Rock":
        bpy.context.scene.collection.objects.link(obj)
        obj.hide_render = True
        decimate = obj.modifiers.new("Wave 15", "DECIMATE")
        for i, count in enumerate([136, 56, 20]):
            decimate.ratio = count / len(obj.data.loop_triangles)
            view = bpy.context.evaluated_depsgraph_get()
            output = obj.evaluated_get(view)
            extract(output.data, name + str(i), height)
        bpy.context.scene.collection.objects.unlink(obj)
