"""Offline diagnostic equivalent of the supplied two-pass GLSL study light."""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image
from views import unit, gamma, image, panel


def horizon(h, direction, scale):
    y,x=np.ogrid[:h.shape[0],:h.shape[1]]
    slope=np.zeros_like(h)
    r=1.35
    for _ in range(10):
        dx,dy=np.rint(direction*r).astype(int)
        v=h[np.clip(y+dy,0,h.shape[0]-1), np.clip(x+dx,0,h.shape[1]-1)]
        slope=np.maximum(slope,(v-h)*np.float32(scale/max(np.hypot(dx,dy),1)))
        r*=1.72
    return slope


def matched(path,zoom,volume=True,w=768,h=512):
    raw=np.fromfile(path,"<f4").reshape(h,w,8)
    a=raw[...,:3]
    height=(raw[...,3]-.5)*.25 if volume else raw[...,3]
    scale=zoom*h
    edges=np.pad(height,1,mode="edge")
    dx=(edges[1:-1,2:]-edges[1:-1,:-2])*.5*scale
    dy=(edges[2:,1:-1]-edges[:-2,1:-1])*.5*scale
    n=unit(np.stack((-dx,-dy,np.ones_like(height)),axis=-1))
    sun=unit(np.array([-.74,.56,.77],dtype=np.float32))
    direction=np.array([.9928,.1197])
    occ=0.
    for _ in range(8):
        slope=horizon(height,direction,scale)
        occ+=slope/np.sqrt(1.+slope*slope)
        direction=np.array([[1.,-1.],[1.,1.]])@direction*.7071068
    ao=np.exp(-.23*occ)[...,None]
    to_sun=horizon(height,unit(sun[:2]),scale)
    elevation=sun[2]/np.linalg.norm(sun[:2])
    t=np.clip((to_sun-elevation+.08)/.28,0.,1.)
    shadow=1.-.94*(t*t*(3.-2.*t))[...,None]

    def render(normal,ambient=1.,visibility=1.,albedo=a):
        nl=np.maximum(0.,normal@sun)[...,None]
        spec=np.maximum(0.,normal@unit(sun+[0.,0.,1.]))[...,None]**22
        sky=np.array([.38,.411,.459])*ambient*(.72+.28*normal[...,2:3])
        direct=np.array([1.05,1.,.945])*visibility
        color=albedo*(sky+nl*direct)+.024*spec*direct*nl
        return image(gamma(color[::-1]))

    flat=np.zeros_like(n)
    flat[...,2]=1.
    modes=[("Flat + directional",render(flat)),("Bump + directional",render(n)),
           ("Bump + directional + AO",render(n,ao)),
           ("Bump + AO + horizon shadow",render(n,ao,shadow)),
           ("Clay + AO + horizon shadow",render(n,ao,shadow,.44)),
           ("Horizon AO",image(ao[::-1,...,0]))]
    panel(modes,3,(480,320),path.with_name(path.stem+"-ao.png"))
    modes[3][1].save(path.with_name(path.stem+"-matched.png"))
    return modes


def compare(out,archive):
    for suffix,zoom,name in (("Wide",1.,"sandstone"),("Detail",4.25,"cracks")):
        art=Image.open(archive/"visuals"/f"ISOLITH-Bed-Cracks-{suffix}.jpg")
        source=matched(out/("ref"+suffix+".bin"),zoom,False)
        fast=matched(out/("tuned"+suffix+".bin"),zoom,False)
        nativePath=out/(name+".bin")
        if not nativePath.exists():
            nativePath=out/("sandstone-fast.bin" if suffix=="Wide" else "matchedDetail.bin")
        native=matched(nativePath,zoom)
        group=[("Original supplied preview",art),("DX12 study + AO + shadow",source[3][1]),
               ("DX12 volume + AO + shadow",native[3][1])]
        panel(group+native[:3],3,(480,320),out/("matched"+suffix+".png"))
        panel([group[0],group[1],("DX12 Math + AO + shadow",fast[3][1])]+source[:3],
              3,(480,320),out/("calibration"+suffix+".png"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("subjects",nargs="*",help="Optional name=zoom pairs")
    args=p.parse_args()
    if args.subjects:
        for subject in args.subjects:
            name,zoom=subject.split("=")
            matched(args.out/(name+".bin"),float(zoom))
    else:
        compare(args.out,args.archive)
