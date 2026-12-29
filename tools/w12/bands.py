"""Foliation ablation and matched slices from the same world coordinates."""
import argparse
import csv
from pathlib import Path
import random
import numpy as np
from horizon import matched
from jobs import job
from views import panel,inspect
from report import raw,compare

MODES=("Combined","Bare","Adapted","Double","Quad")
CAPTIONS=("Broad + folded + fine", "Bare granite", "Sandstone contacts", "2x beds", "4x beds")
VIEWS=(("Wide",1.,0),("Close",4.25,0),("Oblique",2.,2),("Vertical",2.,1))


def variant(name,mode,**kw):
    row=job(name,"bands",5,**kw).split()
    row[9]=str(mode)
    return " ".join(row)+"\n"


def make(out):
    rng=random.Random(741)
    with (out/"bands.txt").open("w") as f:
        for i in range(12):
            modes=list(range(len(MODES)))
            rng.shuffle(modes)
            for mode in modes:
                f.write(variant("timed"+MODES[mode],mode))
            paths=["fast","full"]
            if i%2: paths.reverse()
            for path in paths:
                for p in (0,1,2,3,4,5,6):
                    f.write(job("confirm",path,p))
        for name,zoom,view in VIEWS:
            for i,desc in enumerate(MODES):
                f.write(variant(name+desc,i,dims=(768,512,1),zoom=zoom,view=view,dump=1))
            for path in ("fast","full"):
                f.write(job(name+path,path,5,dims=(768,512,1),zoom=zoom,view=view,dump=1))


def describe(out):
    with (out/"bands.csv").open() as f:
        rows=list(csv.DictReader(f))
    for mode in MODES:
        timing=[float(a["ms"]) for a in rows if a["job"]=="timed"+mode][2:]
        print(mode,np.median(timing),np.percentile(timing,95))
    for p in range(7):
        print(p,*[np.median([float(a["ms"]) for a in rows if a["job"]=="confirm"
                        and int(a["preset"])==p and a["path"]==path][2:]) for path in ("full","fast")])
    for name,zoom,_ in VIEWS:
        ref=raw(out,name+"full",(512,768))
        fast=raw(out,name+"fast",(512,768))
        print(name,compare(fast,ref))
        print(name,"harness",compare(fast,raw(out,name+"Combined",(512,768))))


def render(out):
    for name,zoom,_ in VIEWS:
        a=[]
        for i in (1,2,3,4,0):
            path=out/(name+MODES[i]+".bin")
            m=matched(path,zoom)
            a.append((CAPTIONS[i],m[3][1]))
        a.append(("Combined, clay",m[4][1]))
        panel(a,3,(480,320),out/("bands"+name+".png"))
        _,modes=inspect(out/(name+"fast"),768,512,zoom,True)
        panel([modes[0],a[-1],a[-2]],3,(480,320),out/("combined"+name+".png"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("make","describe","render"))
    args=p.parse_args()
    globals()[args.action](args.out)
