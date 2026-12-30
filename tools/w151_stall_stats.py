"""Analyze native editor traces. All windows use zero-based renderer frames."""
from collections import defaultdict
from pathlib import Path
import csv,json,math,re,statistics,sys

def dist(data):
    s=sorted(data)
    if not s:return None
    return [round(n,4) for n in (statistics.median(s),s[math.ceil(.95*len(s))-1],s[math.ceil(.99*len(s))-1],s[-1])]

def rows(d,name):
    path=d/(name+'.csv')
    if path.exists():
        with path.open() as f: yield from csv.DictReader(f)

def analysis(d):
    log=(d/'engine.log').read_text(errors='replace')
    if '-long' in d.name or '-idle' in d.name or '-views' in d.name or '-cache' in d.name or '[error]' in log or 'Frame limit reached' not in log: return {}
    drag='-drag' in d.name
    start=150 if '-settled' in d.name else 70
    stop=start+(109 if drag else 189)
    worker=[float(t) for t in re.findall(r'voxel ok=true ([.0-9]+) ms',log)]
    previews=[dict((k,int(n)) for k,n in re.findall(r'(\w+)=(\d+)',s)) for s in log.splitlines() if '[SculptPreview]' in s]
    result=dict(job=worker,previews=len(previews),window=[start,stop])
    if previews:
        result['pressToPreview']=dist((r['published_us']-r['input_us'])/1000 for r in previews)
        result['previewFirst']={k:round(v/1000,4) for k,v in previews[0].items() if k.endswith('_us') and v<1e9}
    if not (d/'timeline.csv').exists():return result
    trace=defaultdict(dict)
    details=defaultdict(list)
    threads={}
    for r in rows(d,'timeline'):
        f=int(r['frame'])
        k=r['name']
        b,e=int(r['begin_us']),int(r['end_us'])
        if f==0 and k not in ('Brush fence','Sampler fence','Voxel kernel + copy','Density sample + copy'):continue
        if r['lane'] in ('Marker','Detail','GPU Brush','GPU Sampler') and k not in ('Stage admission','Stage refresh'):
            threads[k,b,e]=r["thread"]
            details[k].append((f,b,e,int(r['value'])))
        if f<20:continue
        t=trace[f]
        t[k]=(e-b)/1000
        if k=='Frame':t['begin'],t['end']=b,e
        if k=='Invalidate':t['revision']=int(r['value'])
        if k=='Geometry tick':t['tick']=int(r['value'])
        if k in ('GBuffer terrain','Grass_Render','Present'):t[k+'End']=e
        if r['lane'].startswith('GPU Graphics') and r['depth']=='0':
            t['gs']=min(t.get('gs',b),b)
            t['ge']=max(t.get('ge',e),e)
            t['graphics']=(t['ge']-t['gs'])/1000
    if not trace[start].get('begin'):return {}
    stop=min(stop,max(f for f,t in trace.items() if 'Frame' in t))
    result['window']=[start,stop]
    origin=trace[start]['begin']
    returns={int(r['profiler_frame']):1000*int(r['qpc_end'])/int(r['qpc_hz'])
             for r in rows(d,'present') if r['event']=='present'}
    for f in returns:
        if f-1 in returns:trace[f]['returnInterval']=returns[f]-returns[f-1]
        if f-1 in trace and 'begin' in trace[f] and 'begin' in trace[f-1]:
            trace[f]['startInterval']=(trace[f]['begin']-trace[f-1]['begin'])/1000
    def windows(lo,hi):
        return {k:dist(trace[i][k] for i in range(lo,hi+1) if k in trace[i])
                for k in ('Frame','graphics','Present','returnInterval','startInterval','Editor actions','Await brush preview','DX12 geometry',
                          'Scene graph','Grass_Render','Grass surface density','Grass placement','Grass geometry',
                          'Grass page preparation','Grass rank and tag','Grass pool plan','Grass composition recording','Queue submission')}
    result.update(pre=windows(start-20,start-1),active=windows(start,stop),after=windows(stop+1,stop+40),
                  worstFrame=max(range(start,stop+1),key=lambda f:trace[f]['Frame']))
    grass={int(r['frame']):{k:int(v) for k,v in r.items() if k in ('composed','retired','s1','draw0','draw1','draw2','cubeEvictions','deferred','s6','mesh0','anchorXor','surfacePages','anchorSum')} for r in rows(d,'grass')}
    changed=next((f for f in range(start,stop+1) if trace[f].get('revision',1)>trace[start-1].get('revision',1)),None)
    if not changed:return result
    result['notice']=changed
    cap=start+155 if drag else stop
    tickmap={v.get('tick'):k for k,v in trace.items() if v.get('tick')}
    sec={tickmap[int(r['tick'])]:r for r in rows(d,'section') if int(r['tick']) in tickmap}
    mat={int(r['frame'])-1:r for r in rows(d,'materials')}
    raster={int(r['frame']):r for r in rows(d,'raster')}
    cap=min(cap,max(raster)-2,max(mat)-2,max(grass)-2 if grass else cap)
    if '-full' in d.name or '-repeat' in d.name:cap=min(cap,start+56)
    def key(k):return tuple(float(raster[k]['center'+axis]) for axis in 'XYZ')
    def shifted(f):
        ref=start-1-(start-1-f)%16
        return float(raster[f]['centerMarker'])>1.5 and math.dist(key(f),key(ref))>.01
    first=next((f for f in range(changed,cap) if shifted(f) and shifted(f+1)),None)
    def elapsed(f,key='end'):
        if f is not None and key in trace[f]:return [f,round((trace[f][key]-origin)/1000,3)]
    result['centerGPU']=elapsed(first,'GBuffer terrainEnd')
    result['centerPresentReturn']=elapsed(first,'PresentEnd')
    result['centerEnd']=key(cap)
    geo=[(tickmap[int(r['frame'])],r) for r in rows(d,'geometry') if int(r['frame']) in tickmap and int(r['incoming'])>0]
    result['incoming']=[(tickmap[int(r['frame'])],int(r['incoming'])) for r in rows(d,'geometry')
                        if r['stage']=='density' and int(r['incoming'])>0 and changed<=tickmap.get(int(r['frame']),0)<=cap]
    result['genGpuMs']={k:round(sum(float(r['duration_us']) for f,r in geo if changed<=f<=cap and r['stage']==k)/1000,4) for k in ('density','classify','emission')}
    result['refreshes']=int(sec[cap]['refreshes_total'])-int(sec[changed-1]['refreshes_total'])
    result['uncovered']=max(int(sec[f]['uncovered']) for f in range(changed,cap+1))
    result['matPeakPending']=max(int(mat[f]['pending']) for f in range(changed,cap+1))
    result['matEdits']=sum(int(mat[f]['edit_regions']) for f in range(changed,cap+1))
    result['matPeakUncovered']=max(int(mat[f]['uncovered_pixels']) for f in range(changed,cap+1))
    # Require the final quiet interval through the fixed end, including hidden work.
    def quiet(f):
        return (all(int(sec[f][k])==0 for k in ('dirty_draws','dirty_wanted','uncovered','fallback','refresh_lods')) and
                all(int(mat[f][k])==0 for k in ('visible_dirty','dirty_remaining','pending','boundary_pending','hidden_pending','uncovered_pixels')) and
                all(grass.get(f,{}).get(k,0)==0 for k in ('composed','s1','cubeEvictions','deferred')))
    last=max([changed]+[f for f in range(changed,cap+1) if not quiet(f) or any(f==i for i,r in geo)])
    result['queuesQuiet']=elapsed(last+1,'ge') if last+3<=cap else None
    result['backgroundLastGenerated']=int(mat[cap]['generated'])
    result['activeWork']={k:sum(r.get(k,0) for f,r in grass.items() if start<=f<=stop)
                          for k in ('s1','composed','retired','cubeEvictions')}
    result['activeWork']['nearMin']=min((r['draw0'] for f,r in grass.items() if start<=f<=stop),default=None)
    result['activeWork']['maxBatch']=max((r['s1'] for f,r in grass.items() if start<=f<=stop),default=None)
    result['peakMaterialMs']=max(float(mat[f]['gpu_us']) for f in range(changed,cap+1))/1000
    result['firstPreviewWait']=trace[start].get('Await brush preview')
    result['firstFrame']=trace[start]['Frame']
    result['firstGpu']=trace[start].get('graphics')
    result['materialGeneratedAtEnd']=int(mat[cap]['generated'])
    result['fullQuiescence']=None # No global idle event for temporal streaming.
    result['contact']=[tuple(map(int,row)) for row in re.findall(
        r'\[Contact\] frame=(\d+) .*?pending=(\d+).*?generated=(\d+).*?replacements=(\d+)',log)]
    result['graphicsRingWaitPeak']=max([0]+[(v-u)/1000 for i,u,v,_ in details['Graphics ring wait'] if start<=i<=stop])
    result['GI']=[(int(f)-1,int(p)) for f,p in re.findall(r'\[Lighting\] frame (\d+).*?pending (\d+)',log)
                  if start<=int(f)-1<=stop+(45 if drag else 0)]
    result['GIQuietSample']=next((elapsed(f,'ge') for f,n in result['GI'] if result['queuesQuiet']
                     and f>=result['queuesQuiet'][0] and all(m==0 for j,m in result['GI'] if j>=f)),None)
    if grass:
        g=[grass[f] for f in range(changed,cap+1)]
        result['grassWork']={k:sum(r.get(k,0) for r in g) for k in ('s1','composed','retired','cubeEvictions')}
        result['grassWork'].update(nearBefore=grass[changed-1]['draw0'],nearMin=min(r['draw0'] for r in g),nearEnd=g[-1]['draw0'],end=g[-1])
        # Require <=1% variation vs settled counts in all blade LODs and no work.
        def ready(f):
            r=grass[f]
            ref=grass[cap-(cap-f)%16] if cap-15>=changed else g[-1]
            return (not any(r.get(k) for k in ('s1','deferred','composed','cubeEvictions')) and
                    all(abs(r[k]-ref[k])<=max(2,.01*ref[k]) for k in ('draw0','draw1','draw2','mesh0','s6')))
        last=max([changed-1]+[f for f in range(changed,cap+1) if not ready(f)])
        result['grassReady']=elapsed(last+1,'Grass_RenderEnd') if last+3<=cap else None
    if details.get('Script execute'):
        _,b,e,_=details['Script execute'][0]
        tid=threads['Script execute',b,e]
        def inside(k,u,v):return b<=u<=v<=e and (threads[k,u,v]==tid or k in ('Voxel kernel + copy','Density sample + copy'))
        result['workerMs']={k:round(sum(v-u for i,u,v,z in entries if inside(k,u,v))/1000,4)
                     for k,entries in details.items() if any(inside(k,u,v) and v>u for i,u,v,z in entries)}
    if '-retail' in d.name and not grass:
        # The trace has no residency counters to establish recovery.
        result['activeWork']=None
        result['queuesQuiet']=result['GIQuietSample']=None
    if result['queuesQuiet']:
        result['releaseOrEditToQuiet']=round(result['queuesQuiet'][1]-(trace[start+110]['begin']-origin)/1000,3) if drag else result['queuesQuiet'][1]
    if drag and previews:
        result['lastPreviewFrame']=previews[-1]['input_frame']
        result['releaseToQuiet']=round(result['queuesQuiet'][1]-(trace[start+110]['begin']-origin)/1000,3) if result['queuesQuiet'] else None
    return result

if __name__=='__main__':
    reports=Path(sys.argv[1]).resolve()
    full={}
    for d in sorted(reports.iterdir()):
        if not (d/'engine.log').exists() or not (d/'timeline.csv').exists():continue
        if len(sys.argv)>2 and not any(s in d.name for s in sys.argv[2:]):continue
        a=analysis(d)
        if not a:continue
        print(d.name,a['job'],a['active']['Frame'],a['active']['graphics'],a.get('centerGPU'),a.get('grassReady'),a.get('queuesQuiet'))
        full[d.name]=a
    if len(sys.argv)==2:(reports/'latency.json').write_text(json.dumps(full,indent=2))
