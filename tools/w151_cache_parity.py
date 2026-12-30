"""Check GPU placement after bounded recovery against empty vegetation caches.
Run after final-151-on-cache-{add,erase,cut,csg} in w151_stall.py.
"""
import csv
import json
from pathlib import Path
import sys

DIGEST = ('anchorCount','anchorXor','anchorSum','s7','meshRuleSum',
          'islandRoots','islandUp','islandDown','downwardBlades')
DRAW = ('draw0','draw1','draw2','mesh0','mesh1','mesh2','billboards','meshTriangles')

def check(folder):
    with (folder/'grass.csv').open() as f:
        frames = {int(r['frame']):r for r in csv.DictReader(f)}
    receipt = json.loads((folder/'run.json').read_text())
    assert receipt['exit']==0 and receipt['settings']['ISOLITH_GRASS_AUDIT']=='1'
    assert receipt['settings']['ISOLITH_GRASS_COLD_FRAME']=='300'
    def values(i,keys=DIGEST):
        return {k:int(frames[i][k]) for k in keys}
    def work(lo,hi):
        return {k:sum(int(frames[i][k]) for i in range(lo,hi)) for k in ('composed','s1','cubeEvictions')}
    # The cold restart keeps terrain and camera intact. Compare the same
    # 16 jitter phases after each settle, prior to shutdown readback loss.
    for f in range(265,281):
        for a in (f,f+176):
            assert not any(values(a,('composed','s1','deferred','downwardBlades')).values()), (folder,a)
            assert values(a)==values(265), (folder,a,values(a),values(265))
        assert values(f,DRAW)==values(f+176,DRAW), (folder,f,values(f,DRAW),values(f+176,DRAW))
    name=folder.name.split('-')[-1]
    before,first,after,cold=map(values,(65,155,275,451))
    assert before['islandRoots']==0
    if name in ('add','erase','csg'):
        assert min(first[k] for k in ('islandUp','islandDown'))>0
    if name=='erase':
        assert after==before
    else:
        assert after!=before
    incremental=work(165 if name=='erase' else 70,300)
    full=work(300,457)
    assert 0<incremental['s1']<full['s1']
    assert full['composed']>=int(frames[451]['surfacePages'])
    return dict(before=before,first=first,after=after,cold=cold,incremental=incremental,full=full)

def stress(reports):
    def read(case):
        folder=reports/('final-151-on-drag-'+case)
        receipt=json.loads((folder/'run.json').read_text())
        assert receipt['exit']==0
        with (folder/'grass.csv').open() as f:
            return receipt,{int(r['frame']):r for r in csv.DictReader(f)}
    limited,g=read('tiny-long-light')
    default,h=read('r3')
    assert limited['scene']==default['scene']
    assert int(limited['settings']['ISOLITH_GRASS_BRUSH_CUBES'])==2
    assert max(int(g[i]['s1']) for i in range(70,max(g)+1))<=2
    assert min(int(g[i]['s1']) for i in range(70,180))==2
    last=max(i for i,r in g.items() if any(int(r[k]) for k in ('deferred','s1','composed','cubeEvictions')))
    assert last<1632
    for i in range(16):
        for k in ('s6','s7','anchorCount','anchorXor','anchorSum')+DRAW:
            assert g[1632+i][k]==h[400+i][k], (i,k)
    print('Two-cube stress matched 16 phases. Last busy frame',last)

if __name__=='__main__':
    reports=Path(sys.argv[1] if len(sys.argv)>1 else '../reports')
    if len(sys.argv)<3 and (reports/'final-151-on-drag-tiny-long-light').is_dir():
        stress(reports)
    results={}
    for name in ('add','erase','cut','csg'):
        m=results[name]=check(reports/((sys.argv[2] if len(sys.argv)>2 else 'final')+'-151-on-cache-'+name))
        print(name, 'island',*[m[k]['islandRoots'] for k in ('before','first','after')],
              'cubes',m['incremental']['s1'],m['full']['s1'])
    (reports/('parity.json' if len(sys.argv)<3 else 'parity-'+sys.argv[2]+'.json')).write_text(json.dumps(results,indent=2))
