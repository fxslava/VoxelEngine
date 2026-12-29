"""Exercise the same signed sites under queries crossing each world axis."""
import argparse
import json
from pathlib import Path
import numpy as np
from jobs import job, PRESETS
from report import raw

STEPS=(1/128,1/1024,1/8192)


def make(out):
    with (out/"axes.txt").open("w") as f:
        for p in (0,1,2,3,4,5,6):
            for axis,view in enumerate((3,0,1)):
                for j,epsilon in enumerate(STEPS):
                    for sign in (-1,1):
                        center=[0,0,0]
                        center[axis]=sign*epsilon
                        f.write(job(f"a{axis}-{p}-{j}-{sign}","fast",p,dims=(128,128,1),view=view,
                                    xyz=center,zoom=2,dump=1))


def count_signs():
    a=np.arange(-32,32,dtype=np.int32).view(np.uint32)
    x,y,z=np.meshgrid(a,a,a)
    h=(x*0x9e3779b9)^(y*0x85ebca77)^(z*0xc2b2ae3d)
    salted=h^((x>>31)*0x4275aad3)^((y>>31)*0xc147a175)^((z>>31)*0x153fa881)
    # The final uint avalanche is a permutation and preserves cardinality.
    positive=(x<32)&(y<32)&(z<32)
    assert np.array_equal(h[positive],salted[positive])
    pairs=np.arange(1,32,2,dtype=np.int32)
    u,v=np.meshgrid(pairs,pairs)
    def xy(x,y):
        return (x.view(np.uint32)*0x9e3779b9)^(y.view(np.uint32)*0x85ebca77)
    before=xy(u,v)==xy(-u,-v)
    after=xy(u,v)==(xy(-u,-v)^0x4275aad3^0xc147a175)
    assert before.all() and not after.any()
    return dict(points=h.size,previousDistinct=len(np.unique(h)),saltedDistinct=len(np.unique(salted)),
                oddMirrorsBefore=int(before.sum()),oddMirrorsAfter=int(after.sum()))


def describe(out):
    result={"keys":count_signs(),"axes":{}}
    print(result["keys"])
    for p,name in enumerate(PRESETS):
        result["axes"][name]={}
        for axis in range(3):
            values=[]
            for j,epsilon in enumerate(STEPS):
                label=f"a{axis}-{p}-{j}-"
                a=raw(out,label+"-1",(128,128))
                b=raw(out,label+"1",(128,128))
                if not (np.isfinite(a[...,:4]).all() and np.isfinite(b[...,:4]).all()):
                    raise ValueError("Nonfinite sign-crossing samples")
                delta=np.abs(a[...,3]-b[...,3])*32
                change=a[...,4].view("<u4")!=b[...,4].view("<u4")
                values.append(dict(separationMetres=2*epsilon,
                                   absHeightP50Metres=float(np.median(delta)),
                                   absHeightP95Metres=float(np.percentile(delta,95)),
                                   absHeightP99Metres=float(np.percentile(delta,99)),
                                   absHeightMaxMetres=float(delta.max()),
                                   fractionCellChange=float(np.mean(change))))
            result["axes"][name]["xyz"[axis]]=values
            print(name,"xyz"[axis],"P95 mm",*(round(1000*v["absHeightP95Metres"],3) for v in values),
                  "ID %",*(round(100*v["fractionCellChange"],3) for v in values))
    (out/"axes.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("make","describe"))
    args=p.parse_args()
    globals()[args.action](args.out)
