"""Distribution oracle, independent of generator morphology. Python 3.12 + NumPy."""
import argparse, importlib.util, json
from pathlib import Path
import numpy as np
from w12_palette import compile_modes, normalize, modes, colors, emit

def test(path):
    spec=importlib.util.spec_from_file_location('reference',path)
    ref=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    assert normalize([(1,2),(4,0),(1,3)])==((1,1.),)
    assert normalize([(2,1),(3,.001)])[1][1]>0
    assert (Path(__file__).parents[1]/'src/shaders/geoModes.hlsli').read_text()==emit()
    spans,rows=compile_modes()
    assert len(set(spans))<len(spans)
    rng=np.random.default_rng(12)
    hashed=rng.integers(0,2**32,250000,dtype=np.uint32)
    hashed[:6]=[0,2**32-1,2**31,2**30,3*2**30,1]
    u=(hashed>>8).astype('f')*np.float32(2**-24)
    assert 0<=u.min() and u.max()<1
    results=[]
    for ridge in [1,5]:
      for c in range(4):
        bank={i:ref.normalized(mode[c]) for i,mode in enumerate(modes)}
        bank[1]=bank[ridge]
        cases=[(0,0,0,0),(.25,.25,0,0),(.25,.25,.25,.25),(1,0,0,0),(0,0,1,0),
               (0,0,0,1),(0,1,1,0),(.021,.4,0,.57),(.1,.2,.3,.4)]
        for weights in cases:
            active=ref.active(enumerate(weights,1))
            p=ref.flat(active,bank)
            truth=np.zeros(len(colors))
            for i,f in p: truth[i]=f
            def pick(divide):
                # Single independent uniform per object. Default interval comes last.
                r=u*np.float32(max(1,sum(weights)))
                out=np.full(len(r),-1)
                reads=np.zeros(len(r),dtype=int)
                order=[(m,np.float32(w)) for m,w in enumerate([*weights,max(0,1-sum(weights))]) if w]
                for n,(index,width) in enumerate(order):
                    mask=(out<0)&((r<width)|(n==len(order)-1))
                    residual=r[mask]/width if divide else r[mask]
                    material=(index+1)%5
                    offset,count=spans[(ridge if material==1 else material)*4+c]
                    mode=rows[offset:offset+count]
                    cdf=np.array([v for _,v in mode],'f')
                    k=np.minimum(count-1,np.searchsorted(cdf if divide else cdf*width,residual,side='right'))
                    out[mask]=np.array([i for i,_ in mode])[k]
                    reads[mask]=k+1
                    r-=width
                return out,reads
            ids,reads=pick(False)
            div,_=pick(True)
            flat=np.array([i for i,_ in p])[np.searchsorted(np.cumsum([v for _,v in p]),u,side='right')]
            assert np.array_equal(ids,pick(False)[0]) and set(ids)<=set(np.nonzero(truth)[0])
            errors=[float(abs(np.bincount(a,minlength=len(colors))/len(a)-truth).max()) for a in (ids,div,flat)]
            assert max(errors)<.005
            results.append(dict(ridge=ridge,component=c,weights=weights,active=len(p),meanModeEntries=reads.mean(),
                     rgbPerObject=1,maxAbsError=errors,divideDifferent=int((ids!=div).sum())))
    print(json.dumps(dict(objectsPerCase=len(u),canonical=len(colors),modes=len(set(spans)),cases=results),indent=2))

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('reference',type=Path)
    test(args.parse_args().reference)
