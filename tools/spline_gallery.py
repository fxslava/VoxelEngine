"""Generate the editable spline gallery from the published MountainVirtual snapshot."""
import json
import math
import shutil
import sys
from pathlib import Path

source = Path(sys.argv[1])
doc = json.loads(source.read_text(encoding="utf-8-sig"))
objects = doc["entities"]
assert not objects


def uid(n):
    return f"{0x711000+n:016x}"


def entity(n, name, pos=(0, 0, 0), **data):
    objects.append(dict(uuid=uid(n), name=name, transform=dict(position=pos),
                        voxelNode=dict(enabled=True, expanded=False), **data))
    return objects[-1]


def path(n, label, profile, blend, points, width, height, smooth=0, **params):
    anchor = points[0][:3]
    knots = []
    for x, y, z, *extra in points:
        w = extra[0] if extra else width
        h = extra[1] if len(extra) > 1 else height
        roll = extra[2] if len(extra) > 2 else 0
        knots.append(dict(position=[round(v-a, 4) for v, a in zip((x, y, z), anchor)],
                          width=w, height=h, radius=w/2, roll=roll))
    entity(n, label, proceduralLayer=dict(blendMode=blend, layerOrder=n,
                                          blendRadius=smooth, content=uid(n+1)))
    entity(n+1, label + " / Path", anchor, voxelPrimitive=dict(kind=8),
           voxelSpline=dict(profile=profile, points=knots, **params))


def save(stem):
    doc["name"] = stem
    out = source.with_name(stem+".scene")
    out.write_text(json.dumps(doc, indent=2))
    shutil.copytree(source.with_suffix(".layers"), out.with_suffix(".layers"), dirs_exist_ok=True)
    shutil.copyfile(source.with_suffix(".w6.json"), out.with_suffix(".w6.json"))


# Bake this cutter first, then sculpt its floor in the construction replay.
path(10, "West adit", 0, 1, [(24, 152, -328), (24, 152, -295),
    (31, 152, -271), (26, 152, -237), (22, 152, -208)], 13, 13)
path(20, "Switchback", 0, 1, [(92, 162, -340), (92, 162, -298), (97, 162, -278),
    (116, 164, -256), (122, 160, -227), (104, 158, -197), (91, 156, -154)], 18, 18)
path(30, "Vault", 5, 1, [(58, 158, -335), (58, 158, -291),
    (65, 158, -268), (68, 158, -235), (61, 158, -188)], 17, 23)
path(40, "Karst", 1, 4, [(151, 164, -353, 14, 14), (150, 164, -315, 26, 19, -24),
    (154, 165, -286, 15, 16, 8), (162, 162, -259, 37, 31, 27),
    (150, 154, -232, 21, 12, -14), (155, 151, -170, 15, 20)], 20, 15, 1.8)
# The imported mountain is steep here. Keep a continuous channel across
# ridges by sampling the actual VTA1 height pages under each control point.
import struct
journal = source.with_suffix(".layers") / doc["voxelSnapshot"]["id"] / "terrain.vta"
pages = {}
with journal.open("rb") as stream:
    while header := stream.read(96):
        row = struct.unpack("<24I", header)
        if row[1] != 1:
            break
        assert row[12] == 0
        data = stream.read(4096)
        if row[6] == 0:
            pages[row[7], row[9]] = data


def ground(x, z):
    u, v = [round((k+1000)*2.048) for k in (x, z)]
    return round(struct.unpack_from("<f", pages[u//32, v//32], 4*(u%32+32*(v%32)))[0], 2)


channel = []
for i in range(23):
    z = -320-7*i
    x = round(171+16*math.cos(.63*i), 2)
    channel.append((x, ground(x, z)-1, z, 15+3*math.sin(i)))
path(50, "Spillway", 1, 4, channel, 16, 16, 1.4)
# Keep a broad foundation beneath the road crown and the paired ribbons.
road = [(3, 104, -401), (32, 111, -381), (67, 128, -364),
        (86, 144, -341), (92, 147, -312), (92, 147, -296)]
path(55, "Causeway / Foundation", 4, 3,
     [(x, y-24, z) for x, y, z in road], 42, 49, 2, topRatio=.47)
path(60, "Causeway", 4, 3, road, 24, 12, 1.5, topRatio=.54)
path(70, "Road deck", 6, 0, [(x, y+6, z) for x, y, z in road], 13, 6, thickness=1.5)
path(80, "Drainage channel", 6, 1, [(5, 110, -404), (33, 117, -385),
    (70, 134, -368), (90, 150, -345), (96, 153, -312), (96, 153, -296)], 1.8, 6, thickness=2)
for i, (x, z, y) in enumerate([(126, -351, 142), (122, -334, 143)]):
    path(82+i*2, "Aqueduct / Pier " + str(i+1), 3,
         0, [(x, ground(x, z)-8, z), (x, y, z)], 14, 8, cornerRadius=1)
# A reusable hollow, round-corner profile. Its two solids are never rendered by themselves.
profile = entity(90, "Section / Hollow portal", (120, 157, -335),
                 voxelOperator=dict(op=1, operandA=uid(91), operandB=uid(92)))
profile["voxelNode"]["profileOnly"] = True
entity(91, "Outer casing", voxelPrimitive=dict(kind=2), voxelBox=dict(extents=[16, 18, 8], cornerRadius=3))
entity(92, "Clear opening", voxelPrimitive=dict(kind=2), voxelBox=dict(extents=[11, 13, 12], cornerRadius=2))
path(100, "Aqueduct", 7, 0, [(126, 149, -354), (122, 150, -336),
    (121, 152, -321), (126, 153, -309)], 20, 21, profileUuid=uid(90))
save("Construction")
objects.clear()
path(200, "Ridgeline / 1600 m", 0, 1,
     [(x, 135, round(90*math.sin(x/135), 3)) for x in range(-800, 801, 10)], 18, 18)
save("LongRun")
