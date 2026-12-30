"""Compile the HYG bright-star subset and NASA SVS diffuse background, AST1 LE.

Sources, credit and licenses in docs/w153-astronomy.md. Never ship the CSV or
the full EXR. This tool consumes local, verified originals only.
"""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import struct
import numpy as np
import OpenEXR


def verify(name, expected):
    with name.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'Unexpected source version: {name}')


def color(index):
    # B-V temperature approximation. Project black-body power at broad
    # RGB band centres relative to D65 and preserve the V flux in Y.
    bv=max(-.4,min(2.0,float(index) if index else .65))
    t=4600*(1/(.92*bv+1.7)+1/(.92*bv+.62))
    power=[math.expm1(14387769/(nm*6500))/math.expm1(14387769/(nm*t))
           for nm in (640,545,455)]
    y=sum(v*w for v,w in zip(power,(.2126,.7152,.0722)))
    return [v/y for v in power]


def catalog(path):
    verify(path,'d9f69fd86bbf90a4e4d52b4c5c53eacfa6dfc0bfdef85bfd94f095e0bebe4ebd')
    stars=[]
    with path.open(encoding='utf-8-sig',newline='') as source:
        for r in csv.DictReader(source):
            if r['id']=='0' or not r['mag'] or float(r['mag'])>6.5:
                continue
            a=math.radians(float(r['ra'])*15)
            d=math.radians(float(r['dec']))
            stars.append([math.cos(d)*math.cos(a),math.sin(d),math.cos(d)*math.sin(a),
                          10**(-.4*float(r['mag'])),*color(r['ci']),0])
    stars=np.array(sorted(stars,key=lambda s:-s[3]),dtype='<f4')
    assert np.isfinite(stars).all() and np.allclose(np.linalg.norm(stars[:,:3],axis=1),1)
    assert np.allclose(stars[:,4:7]@[.2126,.7152,.0722],1)
    # Sirius is the brightest non-solar entry.
    assert math.isclose(math.degrees(math.atan2(stars[0,2],stars[0,0])),101.29,abs_tol=.03)
    return stars


def reduce2(a):
    # The last 2 x 1 mip spans both hemispheres.
    h,w,c=a.shape
    return a.reshape(max(h//2,1),min(h,2),w//2,2,c).mean(axis=(1,3),dtype=np.float32)


def compile_sky(folder,output):
    stars=catalog(folder/'hygdata_v41.csv')
    source=folder/'milkyway_2020_8k.exr'
    verify(source,'361d1961647af073b3b3e4aea4fca85f15b3c9d915e0c8c4befb02520dadd10a')
    # The separate celestial Milky Way layer excludes Hipparcos and Tycho.
    data=OpenEXR.File(str(source)).channels()['RGB'].pixels
    assert data.shape==(4096,8192,3) and np.isfinite(data).all()
    rgb=reduce2(data)*1.5
    output.parent.mkdir(exist_ok=True,parents=True)
    with output.open('xb') as f:
        f.write(struct.pack('<4sIII',b'AST1',len(stars),4096,2048))
        stars.tofile(f)
        while True:
            h,w,_=rgb.shape
            rgba=np.ones((h,w,4),dtype='<f2')
            rgba[:,:,:3]=np.maximum(rgb,0)
            rgba.tofile(f)
            if w==1:break
            rgb=reduce2(rgb)
    print(len(stars),'stars, mean RGB',rgb.ravel(),output.stat().st_size,'bytes')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    compile_sky(args.folder,args.output)
