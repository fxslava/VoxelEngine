"""Build equal-work DX12 job lists for the Wave 12 generator."""
from pathlib import Path
import argparse

PRESETS=("rock","sandstone","talus","sand","gravel","granite","mixed")
ZOOMS=(1.,1.,3.,7.,4.,1.,1.)
OCTAVES=(3,4,5,6,8,12,20)
PATHS=("full","fast","height","divide")


def job(name,path,preset,n=20,dims=(32,32,32),view=0,zoom=.5,xyz=(0,0,0),params=(1,1,1,1),dump=0):
    return " ".join(map(str,(name,path,*dims,preset,7349,n,view,0,*xyz,zoom,*params,1,dump)))+"\n"


def make(out):
    with (out/"study.txt").open("w") as f:
        for path in ("ref","tuned"):
            f.write(job("warm",path,1,dims=(480,320,1),zoom=1))
        for path in ("ref","tuned","tuned","ref")*3:
            f.write(job("measure",path,1,dims=(480,320,1),zoom=1))
        for path in ("ref","tuned"):
            f.write(job(path+"Wide",path,1,dims=(768,512,1),zoom=1,dump=1))
            f.write(job(path+"Detail",path,1,dims=(768,512,1),zoom=4.25,xyz=(-.238,0,.067),dump=1))
    with (out/"profile.txt").open("w") as f:
        for path in PATHS:
            f.write(job("warm",path,6))
        for i in range(10):
            for path in (PATHS if i%2==0 else reversed(PATHS)):
                f.write(job("timed",path,6))
            for n in (OCTAVES if i%2==0 else reversed(OCTAVES)):
                f.write(job("sweep","fast",6,n))
        for p in range(len(PRESETS)):
            for path in ("full","fast","divide"):
                f.write(job(f"volume-{p}-{path}",path,p,dump=1))
        for idx,(center,params) in enumerate((
            ((-1013.,-2048.,975.),(1,1,1,1)),
            ((-.25,-.25,-.25),(1.2,0,2,2)),
            ((17.,3.,-13.),(.8,2,0,0)),
            ((9.,-31.,1.),(.6,1.15,.85,1.36)),
            ((524288.,0.,-524288.),(1.,1.,1.,1.)))):
            for path in ("full","fast"):
                f.write(job(f"bounds-{idx}-{path}",path,6,xyz=center,params=params,dump=1))
        for key,pitch,center in (("lod",1.,(0,0,0)),("neighbor",.5,(12,0,0))):
            f.write(job(key,"fast",6,zoom=pitch,xyz=center,dump=1))
    with (out/"images.txt").open("w") as f:
        for p,(name,zoom) in enumerate(zip(PRESETS,ZOOMS)):
            for n in OCTAVES:
                f.write(job(f"sweep-{p}-{n}","fast",p,n,dims=(320,192,1),zoom=zoom,dump=1))
            for path in ("full","fast"):
                f.write(job(f"{name}-{path}",path,p,dims=(768,512,1),zoom=zoom,dump=1))
        f.write(job("matchedDetail","fast",1,dims=(768,512,1),zoom=4.25,xyz=(-.238*128,0,.067*128),dump=1))
        for name,p,zoom,view in (("cracks",1,4.25,0),("chips",2,12,0),("graniteDetail",5,4.25,0),
                                 ("oblique",1,1,2),("vertical",1,1,1)):
            f.write(job(name+"-fast","fast",p,dims=(768,512,1),zoom=zoom,view=view,dump=1))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    make(p.parse_args().out)
