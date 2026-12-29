"""Read native timestamp logs and raw outputs, comparing identical world samples."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from jobs import PRESETS,OCTAVES,ZOOMS
from views import unit,light


def raw(out,job,shape=(32,32,32)):
    return np.fromfile(out/(job+".bin"),"<f4").reshape(*shape,8)


def compare(a,b):
    if not (np.isfinite(a[...,:4]).all() and np.isfinite(b[...,:4]).all()):
        raise ValueError("Nonfinite GPU sample")
    mismatch=a.view("<u4")!=b.view("<u4")
    return dict(samples=int(a.size//8),different=int(np.any(mismatch,axis=-1).sum()),
                maxHeight=float(np.abs(a[...,3]-b[...,3]).max()),
                maxAlbedo=float(np.abs(a[...,:3]-b[...,:3]).max()),
                differentCell=int(mismatch[...,4].sum()),differentPalette=int(mismatch[...,5].sum()))


def ns(raw,zoom):
    dy,dx=np.gradient(raw[...,3].astype(float)*(.25*zoom*raw.shape[0]))
    return unit(np.stack((-dx,-dy,np.ones_like(dy)),axis=-1))


def errors(a,b,zoom):
    result=compare(a,b)
    na,nb=ns(a,zoom),ns(b,zoom)
    grazing=(-.85,.43,.12)
    l1=light(a[...,:3],na,grazing)
    l2=light(b[...,:3],nb,grazing)
    angle=np.rad2deg(np.arccos(np.clip(np.sum(na*nb,axis=-1),-1,1)))
    result.update(heightRMSEmetres=float(np.mean(((a[...,3]-b[...,3])*32.)**2)**.5),
                  meanNormalDegrees=float(angle.mean()),p95NormalDegrees=float(np.percentile(angle,95)),
                  grazingRMSE=float(np.mean((l1-l2)**2)**.5))
    return result


def timings(out):
    with (out/"profile.csv").open() as f:
        rows=list(csv.DictReader(f))
    groups={}
    for row in rows:
        if row["job"] in ("timed","sweep"):
            key=f"{row['job']}-{row['path']}-{row['octaves']}"
            groups.setdefault(key,[]).append(float(row["ms"]))
    return {key:dict(n=len(ms),medianMs=float(np.median(ms)),p95Ms=float(np.percentile(ms,95)),
                     samplesPerSecond=float(32768000/np.median(ms)),pagesPerSecond=float(512000/np.median(ms)))
            for key,ms in groups.items()}


def report(out):
    result={"timings":timings(out),"bounds":{},"octaves":{},"palette":{}}
    for path in ["bounds-"+str(i) for i in range(5)]+["volume-"+str(i) for i in range(len(PRESETS))]:
        result["bounds"][path]=compare(raw(out,path+"-full"),raw(out,path+"-fast"))
    mixed=raw(out,"volume-6-fast")
    result["lod"]=compare(mixed[::2,::2,::2],raw(out,"lod")[8:24,8:24,8:24])
    result["neighbor"]=compare(mixed[:,:,24:],raw(out,"neighbor")[:,:,:8])
    for p,(name,zoom) in enumerate(zip(PRESETS,ZOOMS)):
        result["palette"][name]=compare(raw(out,f"volume-{p}-divide"),raw(out,f"volume-{p}-fast"))
        result["bounds"][name]=errors(raw(out,name+"-full",(512,768)),raw(out,name+"-fast",(512,768)),zoom)
        reference=raw(out,f"sweep-{p}-20",(192,320))
        result["octaves"][name]={n:errors(raw(out,f"sweep-{p}-{n}",(192,320)),reference,zoom) for n in OCTAVES}
    (out/"results.json").write_text(json.dumps(result,indent=2))
    print("path, median ms, samples/s, pages/s")
    for path,v in result["timings"].items():
        print(path,round(v["medianMs"],4),round(v["samplesPerSecond"]),round(v["pagesPerSecond"]))
    for test in ("lod","neighbor","bounds","palette"):
        print(test,result[test] if test in ("lod","neighbor") else
              [(k,v["different"],v["maxHeight"],v["differentCell"]) for k,v in result[test].items() if v["different"]])
    for name,rows in result["octaves"].items():
        print(name,"P95 degree",*[round(v["p95NormalDegrees"],2) for v in rows.values()])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    report(p.parse_args().out)
