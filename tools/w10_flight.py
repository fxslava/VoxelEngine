"""Build and check a Mountain replay against the actual L0 height lattice."""
from pathlib import Path
import json
import numpy as np
import argparse


def route(runtime, out, valley=False):
    height=np.memmap(runtime/'Mountain.grass.f32',dtype='<f4',mode='r',shape=(4097,4097))
    def ceiling(a,b,padding):
        # A bilinear patch is bounded above by its four corners. Include
        # every touched footprint across the complete swept segment.
        lower=np.floor((np.minimum(a,b)+1000-padding)*2.048).astype(int)
        upper=np.ceil((np.maximum(a,b)+1000+padding)*2.048).astype(int)
        if lower.min()<0 or upper.max()>4096: raise ValueError('Outside Mountain')
        return float(height[lower[1]:upper[1]+1,lower[0]:upper[0]+1].max())
    t=np.linspace(0,1,109)
    t=t*t*(3-2*t)
    xz=np.column_stack((-105.47+96*t,9+15*t))
    if valley:
        xz=np.column_stack((-105.47-38*t+4*np.sin(t*np.pi*2),9+45*t))
    ground=np.array([ceiling(q,q,0) for q in xz])
    # Smooth before the safety clamp to anticipate ridges in both directions.
    smoothed=np.convolve(np.pad(ground,6,mode='edge'),np.ones(13)/13,'valid')
    y=np.maximum(smoothed+(5.2+2.4*np.exp(-30*t) if valley else 7.6),[ceiling(xz[max(0,i-1)],xz[min(108,i+1)],1)+3 for i in range(len(t))])
    y[0]=39
    feet=[min(y[i],y[i+1])-ceiling(xz[i],xz[i+1],1) for i in range(len(t)-1)]
    if not min(feet)>=3: raise ValueError('Insufficient terrain clearance')
    poses=np.round(np.column_stack((xz[:,0],y,xz[:,1])),5).tolist()
    actions=[]
    for f,order in [(52,poses),(166,poses[::-1]),(280,poses)]:
        for i,p in enumerate(order):
            actions.append(dict(op='teleport',atFrame=f+i,eye=p))
    out.mkdir(parents=True,exist_ok=True)
    (out/'path.json').write_text(json.dumps(actions,indent=1))
    (out/'outbound.json').write_text(json.dumps(actions[:len(poses)],indent=1))
    rays=[dict(op='ray',atFrame=48+i,origin=p,direction=[0,-1,0],min=3,far=64) for i,p in enumerate(poses)]
    (out/'rays.json').write_text(json.dumps(rays,indent=1))
    print(dict(minSweptClearance=min(feet),minEyeClearance=min(y-ground),
               maxY=max(y),originalEndClearance=39-ground[-1]))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--valley',action='store_true')
    a=parser.parse_args()
    route(Path('out/dev/src/editor'),a.out,a.valley)
