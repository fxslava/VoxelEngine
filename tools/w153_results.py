"""Wave 15.3 numerical checks. Read S07 controls without rewriting their traces."""
from pathlib import Path
import json
import numpy as np
from w152_stats import reports, stats, images, rows, rgb

reference=reports.parent.parent/'S07/reports'

def probes():
    results={}
    for case in ('chamber','reload'):
        folder=reports/f'production-auto-{case}-visual'
        for k,f in images(folder).items():
            a=rgb(folder/f)
            cover,geometry,valid=np.mean(a,axis=(0,1),dtype=np.float64)
            results[k]=dict(cover=cover,geometry=geometry,valid=valid,nonzero=int((a[:,:,0]>0).sum()))
    for k in ('clear','ceiling','undo'):
        assert results[k]['valid']>.99 and results[k]['nonzero']==0, (k,results[k])
    for k in ('outdoor','paint','redo','reload'):
        assert results[k]['geometry']>.01, k
    assert abs(results['redo']['cover']-results['reload']['cover'])<.005
    scene=reports/'production-auto-chamber-visual/Chamber.scene'
    assignment=json.loads(scene.read_text(encoding='utf-8-sig'))['proceduralMaterials']['distributions']
    assert sum(row.get('exterior',False) for row in assignment)==10
    return results

def coverage():
    folder=reports/'raking-auto-focus-visual'
    frames=images(folder)
    result={}
    for density in (100,25):
        values={}
        for pos in ('near','mid','far','vista'):
            key=pos+'x'+str(density)
            world=rgb(folder/frames['world'+key])
            x,z=(world[...,:2]*20.-10.).transpose(2,0,1)
            mask=(abs(x)<5)&(abs(z)<3)&(world[:,:,2]>.25)
            bins=(np.floor(z[mask]+3)*10+np.floor(x[mask]+5)).astype(int)
            counts=np.bincount(bins,minlength=60)
            assert (counts>0).all()
            image=rgb(folder/frames['coverage'+key])
            projected,geometry=[float((np.bincount(bins,weights=ch[mask])/counts).mean()) for ch in image.transpose(2,0,1)[:2]]
            prev=json.loads((reference/f'raking-auto-visual/surveyx{density}.json').read_text())[pos]
            values[pos]=dict(control=prev['coverage'],cover=projected,geometry=geometry,samples=int(mask.sum()))
        result[density]=values
    return result

def timing():
    result={}
    def anchors(folder):
        return {int(r['frame']):tuple(r[k] for k in ('anchorCount','anchorXor','anchorSum'))
                for r in rows(folder/'grass.csv') if 35<=int(r['frame'])<=110}
    for height in (1080,1440):
        label='compare-auto-full-'+str(height)
        current=reports/(label+('-final' if height==1080 else ''))
        old=reference/label
        group={}
        for name,folder in [('control',old),('vista',current)]:
            d=stats(folder)
            assert d['uncapped'] and d['intervalZero']
            group[name]={k:d[k] for k in ('cpu','gpu','composition','localMiB','pages','billboards','materialUs','geometryDraws','meshDraws')}
            group[name]['fps']=1000/d['cpu'][0]
        a,b=anchors(old),anchors(current)
        group['anchorMatches']=sum(a[i]==b.get(i) for i in a)
        assert group['anchorMatches']==76
        result[height]=group
    return result

if __name__=='__main__':
    data=dict(excavation=probes(),matched=timing(),coverage=coverage())
    (reports/'qualification.json').write_text(json.dumps(data,indent=2))
    print('Excavation and independent assignment checks passed')
    for h,d in data['matched'].items():
        print(h,d['anchorMatches'],d['vista'])
    for k,v in data['coverage'].items():
        print(k,[round(a['cover']*100,2) for a in v.values()])
