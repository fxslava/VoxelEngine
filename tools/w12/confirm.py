"""Randomize equal-work execution order and isolate pruning from loop policy."""
import argparse
from pathlib import Path
import csv
import json
import random
import numpy as np
from jobs import job, PRESETS, ZOOMS
from report import raw, compare


def make(out):
    rng=random.Random(43781)
    with (out/"confirm.txt").open("w") as f:
        paths=["full","check","fast","height","divide"]
        for i in range(26):
            rng.shuffle(paths)
            for path in paths:
                f.write(job("confirm" if i>=2 else "warm",path,6))
            for preset in (0,5):
                group=["full","fast"]
                rng.shuffle(group)
                for path in group:
                    f.write(job("confirm" if i>=2 else "warm",path,preset))
        for filename in ("profile","images"):
            for line in (out/(filename+".txt")).read_text().splitlines():
                words=line.split()
                if words[1]!="full" or words[-1]!="1": continue
                words[1]="check"
                words[0]=words[0].replace("-full","-check")
                f.write(" ".join(words)+"\n")


def describe(out):
    with (out/"confirm.csv").open() as f:
        rows=list(csv.DictReader(f))
    result={"timings":{},"bounds":{}}
    for p in (0,5,6):
        result["timings"][PRESETS[p]]={}
        for path in ("full","check","fast","height","divide"):
            times=[float(a["ms"]) for a in rows if a["job"]=="confirm" and a["path"]==path and int(a["preset"])==p]
            if not times: continue
            t=np.percentile(times,[5,50,95,99])
            print(PRESETS[p],path,np.round(t,4))
            result["timings"][PRESETS[p]][path]=dict(samples=32768,groups=512,n=len(times),
                p05Ms=t[0],medianMs=t[1],p95Ms=t[2],p99Ms=t[3],usefulPerSecond=32768000/t[1],pagesPerSecond=512000/t[1])
    for key in ["bounds-"+str(i) for i in range(5)]+["volume-"+str(i) for i in range(len(PRESETS))]+list(PRESETS):
        shape=(512,768) if key in PRESETS else (32,32,32)
        test=compare(raw(out,key+"-check",shape),raw(out,key+"-fast",shape))
        result["bounds"][key]=test
        if test["different"]: print(key,test)
    (out/"confirm.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("make","describe"))
    args=p.parse_args()
    globals()[args.action](args.out)
