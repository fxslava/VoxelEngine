"""Migrate Mountain using the Wave 4 importer. Run from a checkout with LFS assets."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
from compare_wave4 import journal


def source():
    raw = Path("assets/mountain.r32")
    with raw.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != "d8f7bd3ac831b5dafda4ad588945b8529bb45005f70698530b56f8d136e1e1d7":
        raise ValueError(f"Expected original Mountain asset, found {digest}")
    data = np.memmap(raw, dtype="<f4", mode="r", shape=(8193,8193))
    return data, float(data.min()), float(data.max()), digest


def prepare(folder):
    data, low, high, digest = source()
    folder.mkdir(exist_ok=False, parents=True)
    heights = folder / "mountain-metres.r32"
    # importMountain.hlsl L0 centres are (2*x,2*z). The two taps are
    # centre-1 and centre, with edge replication. Keep the legacy float
    # normalization and XZ orientation. Work in strips, never a global atlas.
    x = np.maximum(0, np.arange(-1,8191))
    with heights.open("xb") as f:
        for start in range(0,4096,32):
            rows = np.maximum(0, np.arange(2*start-1,2*start+63))
            window = (data[np.ix_(rows,x)]-low)/(high-low)
            block = window.reshape(32,2,4096,2).mean(axis=(1,3), dtype=np.float64)
            (block*300-50).astype("<f4").tofile(f)
    scene = json.loads(Path("assets/scenes/Mountain.scene").read_text())
    scene.update(name="MountainVirtual",entities=[])
    for key in ("heightmapUri","heightmapHeight","heightmapWidth","terrainHeight"):
        scene["voxelWorld"].pop(key)
    (folder/"seed.scene").write_text(json.dumps(scene,indent=2))
    cmd = dict(op="import",path=heights.as_posix(),replace=True,width=4096,height=4096,
               centers=True, nearest=True,x=-1000,z=-1000,extentX=2000,extentZ=2000,
               bottom=-50,scale=1,offset=0)
    (folder/"import.json").write_text(json.dumps([cmd],indent=2))
    print("Mountain SHA256",digest,"source range",low,high)


def verify(scene):
    data, low, high, digest = source()
    manifest = json.loads(scene.read_text(encoding="utf-8-sig"))
    old = json.loads(Path("assets/scenes/Mountain.scene").read_text())
    for key in ("worldMin","worldMax","gridX","gridY","gridZ","meshCacheBudgetMB"):
        if old["voxelWorld"][key] != manifest["voxelWorld"][key]:
            raise ValueError(f"World mismatch at {key}")
    if manifest["entities"] or set(manifest["voxelSnapshot"]["files"]) != {"terrain.vta"}:
        raise ValueError("Unexpected legacy layer")
    pages = {}
    counts = [0]*11
    with journal(scene) as stream:
        while h := stream.read(96):
            words = struct.unpack("<24I",h)
            if words[0] != 0x31415456 or words[2:4] != (1,0):
                raise ValueError("Unexpected journal generation")
            if words[1] == 3:
                if stream.read(1) or struct.unpack_from("<3I4f",h,16) != (128,20,128,-1000,-50,-1000,2000/4096):
                    raise ValueError("Incorrect commit or grid")
                break
            key = words[6],words[7],words[9]
            if words[1]!=1 or words[4:6]!=(1,0) or words[12]!=0 or key in pages:
                raise ValueError("Unexpected record")
            pages[key] = stream.tell()
            stream.seek(4096,1)
        else:
            raise ValueError("Missing import commit")

        def tile(lod,x,z):
            stream.seek(pages[lod,x,z])
            return np.frombuffer(stream.read(4096),dtype="<f4").reshape(32,32)

        # Independent oracle. Compare every fine sample with four direct
        # clamped raw taps in double precision, and each mip with its children.
        worst, samples = 0., 0
        for lod in range(11):
            n = 4096 >> lod
            size = min(n,32)
            for z in range((n+31)//32):
                for x in range((n+31)//32):
                    actual = tile(lod,x,z)
                    if lod==0:
                        i,j = np.arange(32)*2+64*x,np.arange(32)*2+64*z
                        values = sum(data[np.ix_(np.clip(j+v,0,8192),np.clip(i+u,0,8192))].astype("f8")
                                     for v in (-1,0) for u in (-1,0))
                        expected = (values/4-low)*300/(high-low)-50
                    else:
                        width = min(n*2,64)
                        children = np.block([[tile(lod-1,2*x+i,2*z+j) for i in range((width+31)//32)]
                                             for j in range((width+31)//32)])
                        expected = children[:width,:width].reshape(size,2,size,2).mean((1,3),dtype="f8").astype("f4")
                    diff = np.abs(actual[:size,:size]-expected).max()
                    if not np.isfinite(diff) or diff > (0.00005 if lod==0 else 0):
                        raise ValueError(f"Elevation error {diff} at {lod,x,z}")
                    if not (np.all(actual[size:]==np.finfo("f4").min) and np.all(actual[:,size:]==np.finfo("f4").min)):
                        raise ValueError("Unexpected support outside grid")
                    worst = max(worst,float(diff))
                    samples += size*size
                    counts[lod]+=1
        if sum(counts)!=len(pages):
            raise ValueError("Out of range page")
        print(json.dumps(dict(sha256=digest,pages=counts,samples=samples,maxErrorMetres=worst,
                              centerMetres=float(tile(0,64,64)[0,0]))))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command",choices=["prepare","verify"])
    parser.add_argument("path",type=Path)
    args = parser.parse_args()
    (prepare if args.command=="prepare" else verify)(args.path.resolve())
