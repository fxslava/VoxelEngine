"""Numerical reference for the DX12 cross-section. Run with Python 3.12.

This checks the shared MC indexing, lookup packing and first-hit orientation.
The editor tests separately exercise actual shader execution and queue ordering.
"""
from pathlib import Path
import random
import re
import struct

SHADERS = Path(__file__).resolve().parents[1] / "src/shaders"
MESH = (SHADERS / "computeMesh.hlsl").read_text()
CAP = (SHADERS / "voxel_shell.hlsl").read_text()
CASES = [int(a,16) | int(b,16) << 32 for a,b in re.findall(
    r"uint2\((0x[\da-f]+)u, (0x[\da-f]+)u\)", (SHADERS / "mcCases.hlsli").read_text())]


def entries(src, name):
    block = src.split(name+"[",1)[1].split("};",1)[0]
    return [tuple(map(int, row.split(","))) for row in re.findall(r"uint[23]\(([\d, ]+)\)",block)]


CORNERS = entries(MESH, "corners")
ENDS = entries(MESH, "ends")


def sub(a,b):
    return tuple(x-y for x,y in zip(a,b))


def cross(a,b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def triangles(cube, density):
    coded = CASES[cube]
    for t in range(0,coded>>60,3):
        v = []
        for j in range(3):
            a,b = ENDS[(coded >> (4*(t+j))) & 15]
            assert (density[a]>127) != (density[b]>127)
            f = (127-density[a]) / (density[b]-density[a])
            v.append(tuple(x+(y-x)*f for x,y in zip(CORNERS[a],CORNERS[b])))
        yield v


def oriented_hits(p, corner, tris):
    ray = sub(corner,p)
    for a,b,c in tris:
        ab,ac = sub(b,a),sub(c,a)
        n = cross(ab,ac)
        denom = dot(n,ray)
        if abs(denom)<1e-10:
            continue
        offset = sub(p,a)
        t = -dot(n,offset)/denom
        if not 0<t<1:
            continue
        side = cross(ray,offset)
        u,v = dot(side,ac)/denom,-dot(side,ab)/denom
        if u>0 and v>0 and u+v<1:
            yield t,denom>0


def check_marching_cubes():
    assert len(CASES)==256
    assert len(CORNERS)==8 and CORNERS==entries(CAP,"sectionCorners")
    assert len(ENDS)==12 and ENDS==entries(CAP,"sectionEnds")
    rng = random.Random(111)
    tested = 0
    for cube in range(256):
        d = [rng.randrange(128,256) if cube & (1<<k) else rng.randrange(127) for k in range(8)]
        tris = list(triangles(cube,d))
        reference = max(range(8), key=lambda k: abs(d[k]-127))
        for _ in range(12):
            p = tuple(rng.random() for _ in range(3))
            hits = list(oriented_hits(p,CORNERS[reference],tris))
            solid = min(hits)[1] if hits else d[reference]>127
            # Parity from each corner is independent of the winding and
            # reference selected by the first-hit shader.
            for k,corner in enumerate(CORNERS):
                count = len(list(oriented_hits(p,corner,tris)))
                assert solid == ((d[k]>127) ^ bool(count&1)), (cube,p,k)
                tested += 1
    return tested


def check_capture():
    def sample(x,y,z):
        return (3*x + 47*y + 101*z) % 256

    tested = 0
    for axis in range(3):
        for layer in (0,13,31):
            payload = bytearray(2208)
            for i in range(1089):
                xyz = [i%33,i//33]
                xyz.insert(axis,layer)
                payload[16+i*2] = sample(*xyz)
                xyz[axis] += 1
                payload[17+i*2] = sample(*xyz)
            for u in range(32):
                for v in range(32):
                    cell = [u,v]
                    cell.insert(axis,layer)
                    for corner in CORNERS:
                        a,b = [n for k,n in enumerate(corner) if k!=axis]
                        i = u+a+33*(v+b)
                        word = struct.unpack_from("<I",payload,16+4*(i//2))[0]
                        value = (word >> (16*(i&1)+8*corner[axis]))&255
                        assert value==sample(*(x+y for x,y in zip(cell,corner)))
                        tested += 1
    return tested


if __name__=="__main__":
    print(f"{check_capture()} packed corner reads and {check_marching_cubes()} MC parity checks passed")
