"""CPU orthographic rasterization of original materials for low-poly vegetation cards."""
from pathlib import Path
import math
import os
import json
import numpy as np
from PIL import Image
from scipy import ndimage

temp = Path(os.environ["TEMP"]) / "flora"
sources = Path(os.environ.get("W15_BOTANY", "C:/testTripo"))
dest = Path("Wave15Vegetation")
plants = ["ShortGrass", "TallGrass", "Broadleaf", "FloweringGrass",
          "Wildflower", "Fern", "Shrub", "DryGrass", "Rock"]


def source_texture(name):
    if name == "Shrub":
        path = sources / "benchmark_shrub/textures/Shrub_BaseColorAlpha.png"
    elif name in ["Rock", "FloweringGrass"]:
        path = temp / (name + ".jpg")
    else:
        path = sources / "vegetation_library_v1/textures/T_Botanical_BaseColor.png"
    return Image.open(path).convert("RGBA")


def raster(mesh, texture, width, height, layers, bounds, yaw, pitch=0, light=False):
    """Render independent slabs. A stem spanning a split contributes to both sides."""
    left, right, bottom, top, radius = bounds
    c, s = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    screen = np.array([[c, s, 0], [-s*sp, c*sp, cp], [s*cp, -c*cp, sp]])
    xyz = mesh["xyz"] @ screen.T
    normal = np.cross(*(np.diff(mesh["xyz"][mesh["tris"]], axis=1).transpose(1, 0, 2)))
    normal /= np.maximum(1e-14, np.linalg.norm(normal, axis=1, keepdims=True))
    xyz[:, 0] = (xyz[:, 0] - left) * width / (right - left) - .5
    xyz[:, 1] = (top - xyz[:, 1]) * height / (top - bottom) - .5
    result = np.zeros((layers, height, width, 4), dtype=np.uint8)
    depth = np.full((layers, height, width), -np.inf)
    image = np.array(texture)
    locations = np.arange(max(width, height))
    tex = mesh["uv"] * [image.shape[1], -image.shape[0]] + [0, image.shape[0]]
    tris = xyz[mesh["tris"]]
    minima = np.maximum(0, np.ceil(tris[:, :, :2].min(axis=1)).astype(int))
    maxima = np.minimum([width, height], np.floor(tris[:, :, :2].max(axis=1)).astype(int)+1)
    for i, triangle in enumerate(tris):
        x0, y0 = minima[i]
        x1, y1 = maxima[i]
        if x1 <= x0 or y1 <= y0:
            continue
        a, b, d = triangle
        bx, by, bz = b - a
        dx, dy, dz = d - a
        det = bx*dy - by*dx
        if abs(det) < 1e-8:
            continue
        x = locations[None, x0:x1] - a[0]
        y = locations[y0:y1, None] - a[1]
        u = (x*dy - y*dx)/det
        v = (y*bx - x*by)/det
        iy, ix = np.where((u >= -1e-7) & (v >= -1e-7) & (u+v <= 1+1e-7))
        if not len(ix):
            continue
        u, v = u[iy, ix], v[iy, ix]
        z = a[2] + bz*u + dz*v
        t0, t1, t2 = tex[i]
        tx, ty = (t0[:, None] + u*(t1-t0)[:, None] + v*(t2-t0)[:, None]).astype(int)
        rgba = image[np.minimum(ty, image.shape[0]-1), np.minimum(tx, image.shape[1]-1)]
        if not mesh["masked"][i]:
            rgba[:, 3] = 255
        if light:
            shade = .73 + .33*abs(normal[i] @ [.2, -.5, .84])
            rgba[:, :3] = np.minimum(255, rgba[:, :3]*shade)
        layer = np.clip(((.5 + z/(2*radius))*layers).astype(int), 0, layers-1)
        ix += x0
        iy += y0
        keep = (rgba[:, 3] >= 115) & (z > depth[layer, iy, ix])
        at = layer[keep], iy[keep], ix[keep]
        result[at] = rgba[keep]
        depth[at] = z[keep]
    return [Image.fromarray(row) for row in result]


def generate(name):
    folder = dest / name
    folder.mkdir(exist_ok=True, parents=True)
    mesh = dict(np.load(temp / (name + ".npz")))
    xyz = mesh["xyz"]
    texture = source_texture(name)
    radius = np.max(np.abs(xyz[:, :2])) * 1.01
    height = xyz[:, 2].max()
    meta = {"source":len(mesh["tris"]), "radius":float(radius), "height":float(height)}
    if name == "Rock":
        for i, size in enumerate([256, 128, 64]):
            texture.resize((size, size), Image.Resampling.LANCZOS).save(folder / f"lod{i}.png")
        return meta

    # Group texels by depth, then project from two perpendicular directions.
    # Oversample narrow blades and increase alpha at distant LODs to retain coverage.
    bounds = -radius, radius, 0, height, radius
    views = {}
    for axis in range(2):
        views[axis] = raster(mesh, texture, 640, 640, 3, bounds, axis*math.pi/2, light=True)
    for level, count in enumerate([3, 2, 1]):
        size = [192, 144, 96][level]
        atlas = Image.new("RGBA", (count*size, 2*size))
        for axis in range(2):
            back, center, front = views[axis]
            tiles = [[back, center, front],
                     [Image.alpha_composite(back, center), front],
                     [Image.alpha_composite(Image.alpha_composite(back, center), front)]][level]
            for i, tile in enumerate(tiles):
                tile = tile.resize((size-4, size-4), Image.Resampling.LANCZOS)
                rgba = np.array(tile)
                boost = (1.7 if name in ["ShortGrass", "TallGrass", "Wildflower", "DryGrass"] else 1.15)
                rgba[:, :, 3] = np.minimum(255, rgba[:, :, 3]*boost*(1+level*.2))
                atlas.paste(Image.fromarray(rgba), (i*size+2, axis*size+2))
        rgba = np.array(atlas)
        # Fill edge colors into transparent gutters so filtering cannot create black halos.
        near = ndimage.distance_transform_edt(rgba[:, :, 3] < 55, return_distances=False, return_indices=True)
        rgba[:, :, :3] = rgba[tuple(near)][:, :, :3]
        Image.fromarray(rgba).save(folder / f"lod{level}.png", optimize=True)
    return meta


if __name__ == "__main__":
    manifest = {}
    for plant in plants:
        print(plant, flush=True)
        manifest[plant] = generate(plant)
    (temp / "fit.json").write_text(json.dumps(manifest), encoding="utf-8")
