"""Offline inspection, read the paired Canyon journals one record at a time."""
from pathlib import Path
import struct, json, sys, math
def journal(scene):
    scene=Path(scene)
    snap=json.loads(scene.read_text(encoding="utf-8-sig"))["voxelSnapshot"]
    return (scene.with_suffix(".layers")/snap["id"]/"terrain.vta").open("rb")

def compare(a,b):
    differing, heights, voxels, mask, maximum, byte, pages=0,0,0,0,0.,0,0
    with journal(a) as x,journal(b) as y:
        while True:
            h,k=x.read(96),y.read(96)
            if not h and not k: break
            if len(h)!=96 or len(k)!=96 or h[:56]!=k[:56]: raise ValueError(f"Different journal structure at {x.tell()}")
            words=struct.unpack("<24I",h)
            if words[1]!=1:continue
            pages+=1
            n=65536 if words[12] else 4096
            p,q=x.read(n),y.read(n)
            if len(p)!=n or len(q)!=n: raise ValueError("Torn page")
            if p==q:continue
            differing+=1
            if words[12]:
                for v,w in zip(p[:32768],q[:32768]):
                    voxels+=v!=w
                    byte=max(byte,abs(v-w))
                mask+=sum(v!=w for v,w in zip(p[32768:],q[32768:]))
            else:
                for v,w in zip(struct.unpack("<1024f",p),struct.unpack("<1024f",q)):
                    if not math.isfinite(v) or not math.isfinite(w): raise ValueError("nonfinite")
                    heights+=v!=w
                    maximum=max(maximum,abs(v-w))
    print(f"pages {pages} differing {differing} height differences {heights} max metres {maximum} density differences {voxels} max byte {byte} mask differences {mask}")
    if maximum>1e-4 or byte>1 or mask: raise ValueError("Backend numerical mismatch")
if __name__=="__main__":compare(*sys.argv[1:])
