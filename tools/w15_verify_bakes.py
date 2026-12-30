"""Inspect GPU readbacks in persisted Wave 15 assets (Python 3.12, cbor2 and numpy)."""
from pathlib import Path
import cbor2, json
import numpy as np

def verify(path):
    d=cbor2.loads(path.read_bytes())
    assert d['version'] in (1,2) and d['uri']=='dist://'+path.stem
    tris=[]
    for level,m in enumerate(d['models'][:3]):
        vertices=np.frombuffer(m['vertices'],dtype='<f4').reshape(-1,12)
        sidecar=Path('Wave15Vegetation')/path.stem/f'lod{level}.json'
        tint=np.array(json.loads(sidecar.read_text())['tint'])
        corners=[int(v.split('/')[0])-1 for line in sidecar.with_suffix('.obj').read_text().splitlines()
                 if line.startswith('f ') for v in line.split()[1:]]
        assert np.allclose(tint[corners],vertices[:,3])
        assert len(corners)%3==0 and np.isclose(vertices[:,1].min(),0,atol=1.e-6)
        assert np.isfinite(vertices[:,:10]).all()
        tris.append(len(corners)//3)
    assert tris[0]>tris[1]>tris[2]>0
    m=d['models'][3]
    assert len(m['vertices'])==(12 if d['mode']==2 else 6)*48
    w,h=m['w'],m['h']
    assert w==d['views']*h and h==d['resolution']
    depth=np.frombuffer(m['depth'],dtype='<f4').reshape(h,w)
    nt=np.frombuffer(m['normals'],dtype='u1').reshape(h,w,4)
    tex=np.frombuffer(m['color'],dtype='u1').reshape(h,w,4)
    active=tex[:,:,3]>0
    coverage=[int(np.count_nonzero(a)) for a in np.hsplit(active,d['views'])]
    assert min(coverage)>0 and max(coverage)<h*h
    assert np.all((depth[active]>0)&(depth[active]<1))
    assert np.allclose(np.linalg.norm(nt[active,:3]/127.5-1,axis=1),1,atol=.008)
    weights=nt[active,3]
    assert weights.max()>0 and (path.stem=='Rock' or np.ptp(weights)>1)
    return dict(triangles=tris,mode=d['mode'],views=d['views'],texels=coverage,
        weight=[int(weights.min()),int(weights.max())],depth=[float(depth[active].min()),float(depth[active].max())])

if __name__=='__main__':
    root=Path.cwd().parent
    records={p.stem:verify(p) for p in (root/'Wave15Vegetation/library').glob('*.isodist')}
    assert len(records)==9 and {r['mode'] for r in records.values()}=={1,2,3}
    (root/'reports/bakes.json').write_text(json.dumps(records,indent=2))
    print(sum(r['views'] for r in records.values()),'GPU views checked across',len(records),'assets')
