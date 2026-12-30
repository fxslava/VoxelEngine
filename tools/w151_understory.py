"""Prepare ordinary scene edits for the Understory distribution demo.

Only writes input files. Run the editor separately under the adapter lease.
"""
import argparse
import struct
from itertools import pairwise
import json
from pathlib import Path


# Eye, pitch (positive looks down), pivot distance. All initial views look along +Z.
POSES = {
    "meadow": [-105.47, 32.24, 16, .22, 3],
    "stacked": [-105, 25.6, 26, .06, 17],
    "roof": [-105, 33.1, 47, .36, 4],
    "upper": [-105, 26.6, 47, .26, 4],
    "lower": [-105, 18.7, 47, .28, 4],
    "wall": [-105, 19.6, 57.6, .02, 3],
    "ceiling": [-105, 20, 49, -.68, 4],
    "sculpt": [-113.5, 31.8, 12.5, .30, 5],
    "solid": [-95, 35.8, 12, .34, 6],
}


def edits(obj):
    def layer(name, **kwargs):
        return dict(op="distribution", name=name, **kwargs)

    def shape(name, shape, center, blend, order, **kwargs):
        return dict(op="primitive", name=name, shape=shape, center=center, blend=blend,
                    order=order, **kwargs)

    return [
        layer("Grass", voxelPlacement=True, slope=[0, 52], density=.74, surfaceAlignment=.86),
        layer("Fern", slope=[60, 120], scale=[.85, 1.45], density=.27, surfaceAlignment=1),
        layer("Broadleaf", slope=[58, 123], scale=[.85, 1.3], density=.35, surfaceAlignment=1),
        layer("ShortGrass", slope=[55, 125], density=.48, surfaceAlignment=1),
        layer("Rock", slope=[126, 180], scale=[1.25, 3.4], density=.14, surfaceAlignment=1),
        layer("Wildflower", elevation=[24, 100000], density=.14),
        layer("FloweringGrass", elevation=[10, 20], density=.15),
        layer("Shrub", elevation=[24, 100000], density=.018),
        # Place before the cuts. This mesh stays outside their influence.
        dict(op="importSolid", name="Limestone outcrop", file=str(obj), scale=18,
             orient=True, center=[-95, 32, 18]),
        dict(op="voxel", layer=1510, order=100, dabs=[
            dict(tool="add", center=[x, 29.55, 18], radius=1.65, strength=1, hardness=.82)
            for x in (-114.4, -113.5, -112.6)]),
        shape("Daylight shaft", "Sphere", [-105, 26, 34], 1, 10, radius=11),
        shape("Lower passage", "Box", [-105, 20, 50], 4, 11, extents=[16, 6, 22], smooth=.8),
        shape("Upper passage", "Box", [-105, 27, 49], 4, 12, extents=[13, 4, 18], smooth=.8),
        shape("Dripstone", "Cone", [-105, 22.4, 52], 3, 13, lowerRadius=0,
              upperRadius=.96, height=2.8, smooth=.35),
        shape("West column", "Truncated Cone", [-109.4, 20, 53], 3, 14, lowerRadius=1.25,
              upperRadius=.84, height=7.4, smooth=.55),
        shape("East spur", "Cone", [-102.4, 17.8, 54], 3, 15, lowerRadius=1.1,
              upperRadius=0, height=3.1, smooth=.4),
    ]


def flight():
    # Smoothly descend into the open shaft and enter the lower passage.
    knots = [(0, -105.47, 33.1, 16, .2), (36, -105, 33, 27, .56),
             (68, -105, 29, 33, .86), (104, -105, 20.4, 36, .32),
             (140, -105, 18.9, 46, .19), (176, -105, 19.1, 56, -.26)]
    path = []
    for a, b in pairwise(knots):
        for i in range(a[0], b[0]):
            t = (i-a[0]) / (b[0]-a[0])
            u = t*t*(3-2*t)
            path.append([round(p+(q-p)*u, 5) for p, q in zip(a[1:], b[1:])])
    path.append(list(knots[-1][1:]))
    return path


def write(file, data):
    with file.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def move(pose, frame):
    return dict(op="teleport", eye=pose[:3], pitch=pose[3], atFrame=frame)


def capture(label, frame):
    return dict(op="capture", label=label, atFrame=frame)


def prepare(source, out, collection, library):
    doc = json.loads(source.read_text(encoding="utf-8-sig"))
    rows = doc["proceduralMaterials"]["distributions"]
    obj = collection / "Rock/lod0.obj"
    if not obj.read_bytes().startswith(b"# Y up"):
        raise ValueError("Resolve the Wave 15 limestone OBJ first")
    commands = edits(obj)
    for command in commands:
        if command["op"] == "distribution" and sum(r["name"] == command["name"] for r in rows) != 1:
            raise ValueError(f"Expected a unique distribution named {command['name']}")
    for uri in {r["uri"] for r in rows if r["uri"].startswith("dist://")}:
        if (library / (uri[7:]+".isodist")).stat().st_size < 1024:
            raise ValueError("Missing distribution payload "+uri)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "build.json", commands)
    write(out / "poses.json", POSES)
    view = []
    audit = []
    for n, (name, camera) in enumerate(POSES.items()):
        start = 27+55*n
        view += [move(camera, start), capture(name, start+50)]
        # Each still is independent. The cut from one view to the next is not a flight.
        audit.append(dict(op="cameraAudit", label=name, eyes=[camera[:3]], radii=[.22]))
    write(out / "tour.json", view)
    path = flight()
    write(out / "flight.json", [move(camera, 60+i) for i, camera in enumerate(path)])
    audit.append(dict(op="cameraAudit", label="flight", eyes=[p[:3] for p in path], radii=[.22]*len(path)))
    write(out / "audit.json", audit)
    write(out / "excavate.json", [
        capture("ridge", 64),
        dict(op="voxel", layer=1510, order=100, atFrame=70, dabs=[
            dict(tool="subtract", center=[x, 29.9, 18], radius=1.9, hardness=.87, strength=1)
            for x in (-114.1, -113.5, -112.9)]),
        capture("cut", 125), dict(op="undo", atFrame=130),
        capture("restored", 185), dict(op="redo", atFrame=190), capture("reopened", 245)])
    write(out / "move.json", [
        capture("original", 64),
        dict(op="move", name="Dripstone", translate=[1.8, 0, 0], atFrame=70),
        capture("translated", 125), dict(op="sceneUndo", atFrame=130),
        capture("undo", 185), dict(op="sceneRedo", atFrame=190), capture("redo", 245)])
    runtime = dict(ISOLITH_DISTRIBUTIONS=str(library), ISOLITH_CAMERA_LIGHT="1",
                   ISOLITH_PROFILE="integrated", ISOLITH_PRESET="9", ISOLITH_QUALITY="2",
                   ISOLITH_VSYNC="0", ISOLITH_EV="0", ISOLITH_GEO_EVAL="0", ISOLITH_GEO_DIRECT="1")
    write(out / "runs.json", dict(settings=runtime, input=str(source), scene=str(out / "Understory.scene"),
          cases={name: dict(script=str(out / (name+".json")), camera=camera, frames=frames)
                 for name, camera, frames in [
                     ("build", POSES["meadow"], 125), ("tour", POSES["meadow"], 535),
                     ("audit", POSES["meadow"], 120), ("flight", path[0]+[3], 252),
                     ("excavate", POSES["sculpt"], 260), ("move", POSES["ceiling"], 260)]}))


def verify(scene, log):
    doc = json.loads(scene.read_text(encoding="utf-8-sig"))
    stack = doc["proceduralMaterials"]
    if not stack["voxelPlacement"]:
        raise ValueError("Missing voxel placement mode")
    layers = {r["name"]: r for r in stack["distributions"]}
    geometry = {e["name"]: e for e in doc["entities"] if "name" in e}
    for edit in edits(Path()):
        if edit["op"] == "distribution":
            layer = layers[edit["name"]]
            for key in ("slope", "elevation", "surfaceAlignment"):
                if key not in edit:
                    continue
                # Normalize authored decimal literals to the editor's stored float32.
                values = edit[key] if isinstance(edit[key],list) else [edit[key]]
                actual = layer[key] if isinstance(layer[key],list) else [layer[key]]
                if actual != [struct.unpack("<f",struct.pack("<f",v))[0] for v in values]:
                    raise ValueError(f"Wrong {key} on {edit['name']}")
        elif edit["op"] == "primitive" and "proceduralLayer" not in geometry[edit["name"]]:
            raise ValueError(f"Missing primitive {edit['name']}")
    solid = doc["geometry"][geometry["Limestone outcrop"]["meshSolid"]]
    if not solid["solid"] or len(solid["indices"]) != 136*3:
        raise ValueError("Missing Wave 15 limestone Mesh Solid")
    if not doc["voxelSnapshot"].get("terrainRevision"):
        raise ValueError("Missing sculpted ridge")
    if log:
        audit = {}
        for line in log.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            if "[CameraAudit] " in line:
                name, payload = line.split("[CameraAudit] ", 1)[1].split(" ", 1)
                audit.setdefault(name, []).append(json.loads(payload))
        expected = {name: 1 for name in POSES}
        expected["flight"] = len(flight())
        if {name: len(rows) for name, rows in audit.items()} != expected:
            raise ValueError("Incomplete camera audit")
        failed = [(name, row) for name, rows in audit.items() for row in rows if not row["clear"]]
        if failed:
            raise ValueError(f"Unsafe camera sweep {failed[:2]}")
        print(sum(expected.values()), "clear swept camera samples")
    print("Verified stacked chambers, sculpt, Mesh Solid and signed distribution settings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--collection", type=Path, default=Path("Wave15Vegetation"))
    parser.add_argument("--library", type=Path)
    parser.add_argument("--audit-log", type=Path)
    args = parser.parse_args()
    if args.out:
        if not args.library:
            parser.error("Supply --library with --out")
        prepare(args.source.resolve(), args.out.resolve(), args.collection.resolve(), args.library.resolve())
    else:
        verify(args.source, args.audit_log)
