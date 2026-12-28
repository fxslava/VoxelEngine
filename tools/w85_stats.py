from pathlib import Path
import pandas as pd
import numpy as np
base=Path(__file__).resolve().parents[2]/'reports'
def frames(p):
    d=pd.read_csv(p/'profile.csv.frames.csv')
    origin=pd.read_csv(p/'profile.csv.origins.csv').set_index('frame').origin_ns/1e6
    assert origin.index.is_unique
    t=d[(d.lane=='GPU Graphics (D3D12)')&(d.depth==0)]
    g=t.groupby('frame').agg(first=('start_ms','min'),last=('end_ms','max'),count=('scope','nunique'))
    g=g[g['count']==3]
    g['gpu']=g['last']-g['first']
    g['end']=origin+g['last']
    g['interval']=g.end.diff()
    g['gap']=g.interval-g.gpu
    def zone(lane,pat,depth=None):
        rows=d[(d.lane==lane)&d.scope.str.fullmatch(pat)]
        if depth is not None:rows=rows[rows.depth==depth]
        return rows.groupby('frame').duration_ms.sum().reindex(g.index,fill_value=0)
    g['cpu']=zone('CPU','Frame')
    g['present']=zone('Render','Present')
    g['geoCPU']=zone('Main Thread','DX12 geometry|VoxelWorld::extractForCamera')
    g['cuda']=zone('GPU Compute (CUDA)','.*',0)
    for k,v in dict(shell='Render_Voxel_Shells_And_Tiles',light='Lighting_Pass',ao='CineDepth.*|CineHorizon|CineAO',post='CineBloom.*|TAA_Pass|Tonemap_Pass',material='Material_Residency').items():
        g[k]=zone('GPU Graphics (D3D12)',v,1)
    g=g[g.index>=32]
    assert (g.interval>0).all() and (np.diff(g.index)==1).all()
    return g
def stats(k,phase,g):
    return dict(arm=k,phase=phase,n=len(g),fps=1000/g.interval.mean(),p50=g.interval.median(),p95=g.interval.quantile(.95,interpolation='higher'),**g.drop(columns=['first','last','end','count']).mean().to_dict())
def compare(mode):
    rows=[]
    for k in 'ABCD':
        sets=[]
        for case in ('Flight','Cave','Edit'):
            p=base/mode/k/case
            if not (p/'run.json').exists():continue
            g=frames(p)
            sets.append(g)
            rows.append(stats(k,case,g))
            bounds={'Flight':[32,100,150,220,270,330,390],'Cave':[32,65,85,102,148,183,240],'Edit':[32,75,185,231,276,320]}[case]
            for a,b in zip(bounds,bounds[1:]):
                rows.append(stats(k,f'{case}{a}',g.loc[a:b-1]))
        if len(sets)==3:rows.append(stats(k,'Total',pd.concat(sets)))
    t=pd.DataFrame(rows)
    t.to_csv(base/(mode+'.csv'),index=False,float_format='%.5f')
    print(t[t.phase.isin(['Flight','Cave','Edit','Edit75','Total'])].round(2).to_string(index=False))
if __name__=='__main__':
    import sys
    compare(sys.argv[1] if len(sys.argv)>1 else 'perf')
