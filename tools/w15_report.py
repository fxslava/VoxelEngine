"""Summarize private Wave 15 editor runs and build the local, offline comparison."""
from collections import defaultdict
from pathlib import Path
import csv, json, re, statistics, math, sys
from w15_paint import analyze

root=Path.cwd()
slot=root.parent
reports=slot/'reports'
def read(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def dist(values):
    v=sorted(values)
    if not v: return None
    return dict(median=round(statistics.median(v),4),p95=round(v[math.ceil(.95*len(v))-1],4),
                peak=round(v[-1],4),mean=round(statistics.mean(v),4))

def record(name):
    folder=reports/name
    receipt=json.loads((folder/'run.json').read_text())
    assert receipt['exit']==0,name
    log=(folder/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    trace=read(folder/'grass.csv')
    return receipt,log,trace

def flights(suffix):
    results=[]
    camera=None
    for variant in ['142','grass','meadow']:
        name=variant+suffix
        receipt,log,trace=record(name)
        script=(reports/name/'actions.json').read_bytes()
        settings={k:v for k,v in receipt['settings'].items()
                  if k not in ('ISOLITH_GRASS_TRACE','ISOLITH_ASSET_MAP','ISOLITH_MEADOW','ISOLITH_DISTRIBUTIONS')}
        moves=re.findall(r'teleport ok=true frame (.+)',log)
        assert len(moves)==len(json.loads(script)),name
        identity=(moves,script,receipt['map'],settings,receipt['command'][3],receipt['command'][6:-2])
        if camera is None: camera=identity
        assert identity==camera, name+' camera or settings mismatch'
        scopes=defaultdict(lambda:defaultdict(float))
        frames=range(36,111)
        for row in read(reports/name/'profile.csv.frames.csv'):
            f=int(row['frame'])
            if f not in frames:continue
            if row['lane']=='GPU Graphics (D3D12)' or (row['lane']=='CPU' and row['scope']=='Frame'):
                scopes[row['scope']][f]+=float(row['duration_ms'])
        assert all(len(scopes[k])==len(frames) for k in ('Frame','Scene','Grass_Render'))
        zones={k:dist(scopes[k].values()) for k in ('Frame','Scene','Grass_Render','Distribution meshes',
               'Vegetation visibility','Vegetation mesh','Vegetation billboard','Grass placement','Grass geometry')}
        rows=[r for r in trace if int(r['frame']) in frames]
        assert len(rows)==len(frames)
        def series(keys):return [sum(int(r.get(k,0)) for k in keys) for r in rows]
        patches=series(['draw0','draw1','draw2'])
        meshes=series(['mesh0','mesh1','mesh2','billboards'])
        lods=[series([k]) for k in ('mesh0','mesh1','mesh2','billboards')]
        local=[int(m) for m in re.findall(r'DXGI local (\d+) MiB',log)]
        assert local and min(patches)>0
        if variant=='meadow':
            assert all(max(v)>0 for v in lods) and min(meshes)>0
        changes=[abs(b-a) for a,b in zip(meshes,meshes[1:])]
        results.append(dict(name=name,commit=receipt['commit'],zones=zones,
            fps=round(1000/statistics.mean(scopes['Frame'].values()),2),
            patches=dist(patches),instances=dist(meshes),localMiB=max(local),
            meshMiB=round(max(series(['meshBytes']))/2**20,3),
            lods=lods,step=dist(changes),passSeries=[round(scopes['Grass_Render'][f],3) for f in frames]))
    return results

def brush(name):
    receipt,log,trace=record(name)
    brushes=analyze(reports/name/'input.csv')
    for key in ('density','color'):
        rows=[r for r in trace if int(r[key+'Pages'])]
        assert rows and all(not int(r['s2']) for r in rows)
        if key=='color': assert not any(int(r['admissionChunks']) for r in rows)
        brushes[key].update(changed_pages=dist(int(r[key+'Pages']) for r in rows),
            regional_chunks=dist(int(r['admissionChunks']) for r in rows),
            geometry_chunks=sum(sum(int(r[k]) for k in ('s16','s17','s18')) for r in rows),
            processing_us=dist(float(r['fieldUpdateUs']) for r in rows if 'fieldUpdateUs' in r))
    return brushes

def publish():
    result={'Mountain':flights('-flight'),'MountainCaves':flights('-caves-flight'),
        'painting':brush('paint-timed'),'cavePainting':brush('paint-caves-timed')}
    for name in ['paint-caves-visual','paint-visual','meadow-lod','142-visual','import-visual','reload-visual',
                 'inspect-visual','meadow-caves-visual','meadow-caves-entrance-visual',
                 '142-caves-visual','142-caves-entrance-visual','excavate-visual']:
        record(name)
    (reports/'summary.json').write_text(json.dumps(result,indent=2))
    page=(root/'tools/w15_gallery.html').read_text(encoding='utf8')
    (slot/'index.html').write_text(page.replace('/*METRICS*/{}',json.dumps(result)),encoding='utf8')

if __name__=='__main__':
    if len(sys.argv)==1:publish()
    else:
        for name in sys.argv[1:]:
            data=flights(name) if name.startswith('-') else brush(name)
            if isinstance(data,list):
                for item in data:
                    item.pop('passSeries')
                    item['lods']=[dist(x) for x in item['lods']]
            print(json.dumps(data))
