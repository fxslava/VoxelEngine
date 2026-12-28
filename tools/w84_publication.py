"""Compare simultaneous retired terrain publication and raster probes across diagnostic pairs."""
import argparse
from collections import defaultdict
from pathlib import Path
from vg84_geometry import rows
from w84_path import write_rows


def history(folder):
    masks = {int(r['frame']):int(r['tick']) for r in rows(folder/'timeline.csv.masks.csv')
             if r['pass']=='GBuffer terrain'}
    args = defaultdict(set)
    for r in rows(folder/'compute.csv.pages.csv'):
        if r['kind']!='waiting' and int(r['draw']):
            args[int(r['frame'])].add(tuple(r[x] for x in ('lod','x','y','z','revision','body','draw')))
    lod = {int(r['frame']):r for r in rows(folder/'lod.csv')}
    return {f:(args[t],lod.get(f),t) for f,t in masks.items() if f>=32}


def compare(root):
    data=[]
    for base,test in [('RefImages','FinalImages'),('CineRef','CineReview')]:
        for path in sorted((root/test).glob('*/times.json')):
            name=path.parent.name
            a,b=[history(root/side/name) for side in (base,test)]
            for f in sorted(a.keys() & b.keys()):
                x,u,s=a[f]
                y,v,t=b[f]
                r=dict(side=test,route=name,frame=f,tickA=s,tickB=t,
                       pagesA=len(x),pagesB=len(y),onlyA=len(x-y),onlyB=len(y-x),
                       same_page_keys_and_counts=int(x==y))
                if u and v:
                    r.update(coverage_delta=int(v['terrain'])-int(u['terrain']),
                             center_changed=int(any(u[k]!=v[k] for k in ('centerX','centerY','centerZ'))),
                             same_view_A=int(u['sameView']),same_view_B=int(v['sameView']),
                             lost_A=int(u['lost']),lost_B=int(v['lost']))
                data.append(r)
    if data:
        write_rows(root/'publication.csv',data)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports',type=Path)
    compare(parser.parse_args().reports)
