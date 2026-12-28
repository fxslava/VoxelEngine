"""Optimistic same-frame occlusion test on captured D32, never feeds the renderer."""
import argparse
import csv
from collections import defaultdict
from itertools import product
from math import ceil, floor, isfinite
from pathlib import Path
from PIL import Image
from vg84_geometry import rows


def project(page, matrix, width, height):
    center = [int(page[k])*32+16 for k in 'xyz']
    points = []
    for offsets in product((-18,18),repeat=3):
        v = [x+y for x,y in zip(center,offsets)]+[1]
        x,y,z,w = [sum(a*b for a,b in zip(v,row)) for row in matrix]
        if w<=0 or z<=0 or not all(map(isfinite,(x,y,z,w))):
            return
        points.append(((1+x/w)*width/2,(1-y/w)*height/2,z/w))
    x,y,z = zip(*points)
    return (max(0,floor(min(x))-1),max(0,floor(min(y))-1),
            min(width,ceil(max(x))+1),min(height,ceil(max(y))+1),min(z))


def estimate(folder):
    masks = {int(r['tick']):r['mask'] for r in rows(folder/'timeline.csv.masks.csv')
             if r['pass']=='GBuffer terrain'}
    pages=defaultdict(list)
    for r in rows(folder/'compute.csv.pages.csv'):
        if r['kind']!='waiting':
            pages[int(r['frame'])].append(r)
    for path in sorted(folder.glob('frame-*.png.mvp'), key=lambda p:int(p.name[6:-8])):
        png=path.with_suffix('')
        with Image.open(png) as frame:
            w,h=frame.size
        depth=Image.frombytes('F',(w,h),png.with_suffix('.png.depth').read_bytes())
        matrices={}
        for line in path.read_text().splitlines():
            tick,lod,*m=line.split()
            matrices[lod]=[list(map(float,m[i:i+4])) for i in range(0,16,4)]
        tick=int(tick)
        selected=hidden=triangles=rejected=uncertain=0
        # A max pyramid over LESS depth. Use a power-of-two level covering
        # the projected rectangle with at most 2x2 nodes. Lazy node queries
        # compute exactly the same maximum from the original D32 pixels.
        cache={}
        for r,mask in zip(pages[tick],masks[tick],strict=True):
            count=int(r['draw'])//3
            if mask not in '136' or not count:
                continue
            selected+=1
            triangles+=count
            rect=project(r,matrices[r['lod']],w,h)
            if rect is None:
                uncertain+=1
                continue
            x0,y0,x1,y1,near=rect
            if x1<=x0 or y1<=y0:
                continue
            scale=1<<(max(x1-x0,y1-y0)-1).bit_length()
            key=(x0//scale*scale,y0//scale*scale,min(w,ceil(x1/scale)*scale),min(h,ceil(y1/scale)*scale))
            if key not in cache:
                cache[key]=depth.crop(key).getextrema()[1]
            if near>cache[key]+2e-6:
                hidden+=1
                rejected+=count
        yield [png.name,tick,selected,uncertain,hidden,triangles,rejected]


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folders',type=Path,nargs='+')
    for folder in ap.parse_args().folders:
        data=list(estimate(folder))
        if not data:
            raise ValueError(f'No capture projections in {folder}')
        with (folder/'hiz.csv').open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow('image tick pages uncertain hidden triangles rejected'.split())
            writer.writerows(data)
        print(folder,data[-1])
