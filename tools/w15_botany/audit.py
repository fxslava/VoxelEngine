"""Audit the engine-facing OBJ data and render it at source scale for comparison."""
from pathlib import Path
import math
import json
import numpy as np
from PIL import Image, ImageDraw
from cards import dest, temp, plants, source_texture, raster


def read_lod(name, index):
    stem = dest / name / ("lod" + str(index))
    streams = dict(v=[], vt=[], vn=[], f=[])
    for line in stem.with_suffix(".obj").read_text().splitlines():
        field, *args = line.split()
        if field == "f":
            assert len(args) == 3
            streams[field].append([[int(x)-1 for x in t.split("/")] for t in args])
        elif field != "#":
            streams[field].append(list(map(float, args)))
    xyz, uv, normals, faces = map(np.array, streams.values())
    xyz = xyz[:, [0, 2, 1]] * [1, -1, 1]
    vi, ti, ni = faces.transpose(2, 0, 1)
    assert vi.min() >= 0 and vi.max() < len(xyz)
    assert ti.min() >= 0 and ti.max() < len(uv)
    assert ni.min() >= 0 and ni.max() < len(normals)
    assert np.isfinite(xyz).all() and xyz[:, 2].min() == 0
    assert (uv >= 0).all() and (uv <= 1).all()
    assert np.allclose(np.linalg.norm(normals, axis=1), 1)
    tint = json.loads(stem.with_suffix(".json").read_text())["tint"]
    assert len(tint) == len(xyz) and all(0 <= t <= 1 for t in tint)
    edges = np.diff(xyz[vi], axis=1)
    assert np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1).min() > 1e-11
    uv_area = np.abs(np.linalg.det(np.diff(uv[ti], axis=1)))
    assert uv_area.min() > 1e-12
    image = Image.open(stem.with_suffix(".png"))
    assert image.mode == "RGBA"
    coverage = (np.array(image)[:, :, 3] >= 115).mean()
    assert coverage > .01 and (name == "Rock" or coverage < .95)
    return dict(xyz=xyz, tris=vi, uv=uv[ti], masked=[True]*len(vi)), image


def gallery():
    output = Path("docs/w15-botany")
    output.mkdir(exist_ok=True, parents=True)
    metadata = json.loads((temp / "fit.json").read_text())
    sheet = Image.new("RGB", (880, 9*175), "#ced4ca")
    for row, name in enumerate(plants):
        print(name, flush=True)
        meta = metadata[name]
        inputs = [(dict(np.load(temp / (name + ".npz"))), source_texture(name))]
        inputs += [read_lod(name, i) for i in range(3)]
        n = [len(mesh["tris"]) for mesh, _ in inputs]
        assert n[0] > n[1] > n[2] > n[3]
        meta["lods"] = n[1:]
        width = 1.15*max(meta["radius"]*2, meta["height"])
        mid = meta["height"] * .5
        pitch = .19
        bounds = -width/2, width/2, mid-width/2, mid+width/2, width
        for col, (mesh, texture) in enumerate(inputs):
            result = raster(mesh, texture, 640, 640, 1, bounds, .54, pitch=pitch,
                            light=col == 0 or name == "Rock")[0]
            assert result.getbbox()
            thumb = result.resize((320, 320), Image.Resampling.LANCZOS)
            thumb.save(output / (name + str(col) + ".webp"), quality=90)
            mini = thumb.resize((174, 174), Image.Resampling.LANCZOS)
            sheet.paste(mini, (144+col*180, row*175), mini)
        ImageDraw.Draw(sheet).text((8, 70 + row*175), name, fill="#131819", font_size=16)
    sheet.save(temp / "audit.jpg", quality=94)
    (output / "specimens.js").write_text("const specimens = " + json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    gallery()
