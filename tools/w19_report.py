"""Check runtime observations and calculate nearest-rank percentiles. Python 3.11+."""
from pathlib import Path
import csv, json, math, sys, re
from collections import defaultdict

def percentile(values, p=95):
    v=sorted(values)
    return round(v[math.ceil(p*len(v)/100)-1],5) if v else None

def rows(path):
    with path.open(encoding='utf-8-sig') as f: yield from csv.DictReader(f)

def measure(folder):
    events=defaultdict(list)
    frames=list(rows(folder/'frames.csv'))
    ticks=list(rows(folder/'frames.csv.ticks'))
    run=json.loads((folder/'run.json').read_text())
    log=(folder/'engine.log').read_text(encoding='utf8',errors='replace')
    assert run['returncode']==0 and 'Frame limit reached' in log and not re.search(r'\[(?:error|critical)\]|ok=false',log),folder
    assert len(frames)==int(run['command'][run['command'].index('--exit-after-frame')+1])
    gpu=defaultdict(float)
    start=max(45,len(frames)-384)
    for row in rows(folder/'profile.json.frames.csv'):
        if int(row['frame'])<start: continue
        if row['lane']=='GPU Graphics (D3D12)' and row['depth']=='0':
            gpu[row['frame']]+=float(row['duration_ms'])
        if row['lane']=='CPU' and row['scope']=='Frame':
            events['frame'].append(float(row['duration_ms']))
    # Only use completed GPU queries. D3D12 supplies the last two a frame later.
    if (folder/'present.csv').exists():
        for r in rows(folder/'present.csv'):
            if r['event']=='present' and int(r['profiler_frame'])>=start and int(r['qpc_wait_begin']):
                events['wait'].append((int(r['qpc_wait_end'])-int(r['qpc_wait_begin']))*1000/int(r['qpc_hz']))
    for t in ticks:
        events['solve'].append(float(t['physicsMs']))
        events['car'].append(float(t['vehicleMs']))
        events['total'].append(float(t['physicsMs'])+float(t['vehicleMs']))
    for f in frames:
        for key in ('generateMs','insertMs','queueMs'):
            if float(f[key])>0: events[key].append(float(f[key]))
    f=frames[-1]
    result=dict(name=folder.name,frames=len(frames),ticks=len(ticks),first=start,
        **{'p'+str(p):percentile(events['frame'],p) for p in (50,95,99)},
        gpu=percentile(gpu.values()),wait=percentile(events['wait']),
        solve=percentile(events['solve']),car=percentile(events['car']),total=percentile(events['total']),
        runtime=percentile(float(x['cpuMs']) for x in frames[start:]),
        cook=percentile(events['generateMs']),install=percentile(events['insertMs']),queue=percentile(events['queueMs']),
        peakMiB=round(max(int(x['bytes']) for x in frames)/1048576,2),
        maxPending=max(int(x['pending']) for x in frames),guarded=sum(int(x['ready'])==0 for x in frames) if ticks else 0,
        evictions=max(int(x['evictions']) for x in frames),
        pages=percentile((int(x['visualPages']) for x in frames[start:]),50),
        peakKmh=round(max(abs(float(x['speed'])) for x in frames)*3.6,2),
        displacement=round(math.dist([float(frames[0][k]) for k in 'xz'],[float(f[k]) for k in 'xz']),2),
        divergence=float(f['divergence']),sha256=run['sha256'])
    assert result['peakMiB']<=128 and result['maxPending']<=8
    for tick in ticks:
        assert all(math.isfinite(float(v)) for v in tick.values())
    if folder.name in ('straight','slalom','incline','downhill','rough','jump'):
        assert f['contacts']=='4' and min(float(t['y']) for t in ticks)>300
        assert result['ticks']==2*len(frames)
    if folder.name=='straight':
        assert result['peakKmh']>90 and abs(float(f['speed']))<.1
    if folder.name=='slalom':
        assert result['displacement']>60 and abs(float(f['x']))>5
    if folder.name=='incline':
        assert max(float(t['y']) for t in ticks)>305 and float(f['z'])>70
    if folder.name=='downhill':
        assert max(float(t['vz']) for t in ticks)>4 and abs(float(f['speed']))<.1
    if folder.name=='rough':
        assert float(f['z'])>50 and any(t['contacts']!='15' for t in ticks[240:720])
    if folder.name=='jump':
        assert any(float(t['y'])>303 and t['contacts']=='0' for t in ticks)
    if folder.name=='reload':
        assert frames[20]['possessed']=='1' and f['tick']=='0' and '[Drive] stop' in log
    if folder.name=='lifecycle':
        assert log.count('[Drive] start')==log.count('[Drive] stop')==8
    if folder.name=='controls':
        assert frames[8]['possessed']=='1' and frames[55]['tick']==frames[65]['tick']
        assert int(frames[66]['tick'])==int(frames[65]['tick'])+1 and frames[77]['tick']==frames[66]['tick']
        assert frames[142]['possessed']=='0' and frames[162]['possessed']=='1'
        assert float(frames[166]['y'])-float(frames[165]['y'])>.9
        assert int(frames[192]['tick'])==2 and frames[208]['tick']=='0'
        assert frames[226]['possessed']=='0' and frames[226]['tick']=='2' and frames[248]['tick']=='0'
    if folder.name=='sculpt':
        assert len(re.findall(r'\[TerrainScript\].*?ok=true',log))==6
        assert frames[71]['tick']==frames[164]['tick'] and max(int(x['stale']) for x in frames)>0
        assert min(float(x['y']) for x in frames[166:240])<float(frames[164]['y'])-.5
        assert float(f['x'])<-190 and f['ready']=='1'
    if folder.name=='boundary':
        assert result['displacement']>10 and f['ready']=='1'
    if folder.name=='fast':
        assert result['peakKmh']>110 and result['evictions']>100 and result['displacement']>150
    if folder.name=='sim':
        assert result['displacement']<1 and float(f['speed'])<.2 and f['possessed']=='0'
    if folder.name=='cave':
        assert float(f['y']) < -30 and result['displacement']>10 and max(int(x['contacts']) for x in frames)>=3
    if folder.name=='eject':
        assert f['possessed']=='0' and result['displacement']>50
    if folder.name=='replay':
        assert f['paused']=='1' and len(ticks)>500 and result['divergence']<5
    return result

def report(root):
    results=[]
    for path in sorted(root.glob('*/run.json')):
        r=measure(path.parent)
        results.append(r)
        print(r['name'],r['ticks'],r['peakKmh'],r['displacement'],r['divergence'])
    assert results
    with (root/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    if (root/'record').is_dir() and (root/'replay').is_dir():
        a,b=(list(rows(root/n/'frames.csv.ticks')) for n in ('record','replay'))
        assert len(a)==len(b) and all(t['tick']==r['tick'] for t,r in zip(a,b))
        def vec(row,keys): return [float(row[k]) for k in keys]
        def peak(keys): return max(math.dist(vec(t,keys),vec(r,keys)) for t,r in zip(a,b))
        def angle(t,r):
            keys=('qx','qy','qz','qw')
            q,p=vec(t,keys),vec(r,keys)
            chord=min(math.dist(q,p),math.dist(q,[-v for v in p]))
            return math.degrees(4*math.asin(chord/2))
        print('Replay peaks',peak('xyz'),'m',peak(('vx','vy','vz')),'m/s',
              max(angle(t,r) for t,r in zip(a,b)),'degrees',
              sum(t['contacts']!=r['contacts'] for t,r in zip(a,b)),'wheel mask differences')
    if (root/'edit').is_dir() and (root/'sim').is_dir():
        a,b=([r['visualPages'] for r in rows(root/name/'frames.csv')] for name in ['edit','sim'])
        print('Matched edit and simulation pages',sum(x==y for x,y in zip(a,b)),min(len(a),len(b)),
              'max delta',max(abs(int(x)-int(y)) for x,y in zip(a,b)))
if __name__=='__main__':
    for name in sys.argv[1:]: report(Path(name))

