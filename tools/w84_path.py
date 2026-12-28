"""Wave 8.4 DX12 trace replay. Preserve the 8.2.1 offline viewer's node contract."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shutil
import statistics

from vg821_first import rows
from vg821_path import page_index, requests

# Only these markers start a stage. Allocation and command counters are observations.
STAGES = {'Geometry tick', 'Invalidate', 'Vista demand', 'Consume feedback', 'Dependencies',
          'Residency plan', 'Publication gate', 'Apply admissions', 'LOD handoff',
          'Record compute', 'Compute submit', 'Compute ready queued', 'Geometry return'}
WAITS = {'Compute ring wait', 'Graphics ring wait', 'Sampler fence', 'Brush fence', 'Preview join'}


def exclusive(scopes, cuts=()):
    """Split at every endpoint. Prefer the deepest, then shortest enclosing span."""
    starts, stops = defaultdict(list), defaultdict(list)
    for i, (name, a, b, depth, value) in enumerate(scopes):
        if b > a:
            starts[a].append((i, (depth, a-b, i, name, value)))
            stops[b].append(i)
    points = sorted(set(starts) | set(stops) | set(cuts))
    active = {}
    for a, b in zip(points, points[1:]):
        for i in stops[a]:
            del active[i]
        active.update(starts[a])
        if active:
            *_, name, value = max(active.values())
            yield name, a, b, value


def reconstruct(path, warmup=32):
    frames, compute = defaultdict(list), defaultdict(list)
    for r in rows(path/'timeline.csv'):
        frames[int(r['frame'])].append((r['lane'],r['name'],int(r['begin_us']),int(r['end_us']),
                                        int(r['depth']),int(r['value']),r['thread']))
    for r in rows(path/'compute.csv'):
        compute[int(r['frame'])].append((r['stage'],round(float(r['start_us'])),round(float(r['end_us']))))
    nodes, tail, done, hand, feedback, consumed = [], {}, {}, {}, {}, {}
    barriers, samples, counters, issues = [], {}, {}, Counter()
    origin, done_by_signal, tick_to_frame, starts = None, {}, {}, {}
    for f, frame in sorted(frames.items()):
        spans = {n:(a,b,v) for l,n,a,b,d,v,t in frame if l in ('Main','Marker','Main Thread','Render')}
        if not {'Frame','Geometry tick','Compute submit','Graphics submit','Swap present'} <= spans.keys():
            issues['missing_markers'] += 1
            continue
        tick = spans['Geometry tick'][2]
        tick_to_frame[tick] = f
        starts[f] = spans['Frame'][0]
        gfx = [(n,a,b,d,v) for l,n,a,b,d,v,t in frame if l.startswith('GPU Graphics')]
        if tick not in compute or not gfx:
            issues['unretired_frames'] += 1
            continue
        if spans.get('Graphics calibrated',(0,0,1))[2] == 0:
            raise ValueError(f'Cannot align uncalibrated graphics in {path} frame {f}')
        if f < warmup:
            continue
        a0, end, _ = spans['Frame']
        if origin is None:
            origin = a0
        main = next(t for l,n,a,b,d,v,t in frame if l=='Main' and n=='Frame')
        counters[f] = {n:v for l,n,a,b,d,v,t in frame if l=='Pipeline' or
                       (l=='Marker' and n.endswith(('bytes','calls','commands','dispatches','draws',
                                                   'limit','barriers','updates','grants')))}
        def op(lane,name,a,b,needs=(),value=0,tid=''):
            prior = tail.get(lane)
            deps = list(dict.fromkeys(i for i in needs if i is not None and i != prior))
            early = max([nodes[i][4] for i in deps] + [nodes[prior][4] if prior is not None else 0])
            start,stop = a-origin,b-origin
            if early > start:
                issues['clock_or_edge_overlap'] += 1
                issues['max_overlap_us'] = max(issues['max_overlap_us'],early-start)
            idx = len(nodes)
            nodes.append([f,lane,name,start,stop,prior,deps,value,early,start-early,None,False,tid])
            tail[lane] = idx
            return idx

        # Worker submissions are keyed by both thread and private fence sequence.
        kernels = {(l[4:],t,v):(n,a,b) for l,n,a,b,d,v,t in frame if l in ('GPU Brush','GPU Sampler')}
        workers = [(n,a,b,d,v,t) for l,n,a,b,d,v,t in frame if l=='Brush' and a0<=a<=b<=end]
        brush = workers[0][-1] if workers else None
        jobs, submits = {}, {}
        scopes = [(n,a,b,d+(100 if l=='Detail' else 1),v)
                  for l,n,a,b,d,v,t in frame if t==main and l in ('Detail','Main Thread','Render')
                  and a0<=a<=b<=end]
        scopes.append(('CPU between scopes',a0,end,-1,0))
        stages = [(a,n,v) for l,n,a,b,d,v,t in frame
                  if l=='Marker' and t==main and n in STAGES and a0<=a<=end]
        for (a,n,v),(b,_,_) in zip(stages,stages[1:]):
            scopes.append((n,a,b,50,v))
        if workers and 'Play mode + camera' in spans:
            launch = min(a for n,a,b,d,v,t in workers)
            join = max(b for n,a,b,d,v,t in workers)
            camera = spans['Play mode + camera'][1]
            if max(camera,launch) < join <= spans['Geometry tick'][0]:
                scopes.append(('Preview join',max(camera,launch),join,90,0))
        else:
            launch = None

        def record_cpu(lane,tid,ranges,depends=None):
            marks = defaultdict(list)
            for l,n,a,b,d,v,t in frame:
                if l=='Marker' and tid==t and n in ('Brush submit','Sampler submit','Compute submit',
                                                    'Graphics submit','Swap present','Consume feedback'):
                    marks[a].append((n,v))
            if lane=='Main' and launch is not None:
                marks[launch].append(('Brush kick',0))
            for n,a,b,v in exclusive(ranges,marks):
                for event,signal in marks[a]:
                    needs = [consumed.get(f-1)] if event=='Consume feedback' else []
                    ref = op(lane,event,a,a,needs+[depends],signal,tid)
                    depends = None
                    if event=='Brush kick':
                        work = [(name,x,y,d,val) for name,x,y,d,val,t in workers]
                        work.extend((name,x,y,100,val) for l,name,x,y,d,val,t in frame
                                    if t==brush and l=='Detail' and launch<=x<=y<=join)
                        record_cpu('Brush',brush,work,ref)
                    elif event in ('Sampler submit','Brush submit'):
                        queue = event.split()[0]
                        key = queue,tid,signal
                        if key in kernels:
                            jobs[key] = op('GPU '+queue,*kernels[key],[ref],signal)
                        else:
                            issues['unmatched_submit'] += 1
                    else:
                        submits[event] = ref
                if n in WAITS:
                    if n=='Graphics ring wait':
                        target = done.get(f-1)
                    elif n=='Compute ring wait':
                        target = hand.get(v)
                    elif n=='Preview join':
                        target = tail.get('Brush')
                    else:
                        target = jobs.get((n.split()[0],tid,v))
                    # The measured fence interval may overlap the producer. Charge only
                    # the return lag after max(previous CPU end, producer end).
                    ret = op(lane,n+' return',b,b,[target,depends],v,tid)
                    barriers.append([f,n,v,a-origin,b-origin,target,ret])
                else:
                    req = [depends]
                    if n=='Read PageID':
                        req.append(feedback.get(v))
                    elif n=='Retire mesh readback':
                        req.append(hand.get(v))
                    idx = op(lane,n,a,b,req,v,tid)
                    if n=='Read PageID':
                        consumed[f] = idx
                depends = None

        record_cpu('Main',main,scopes)
        if 'Compute submit' not in submits or 'Graphics submit' not in submits:
            raise ValueError(f'Missing submit boundaries in {path} frame {f}')
        wait = spans['Compute submit'][2]
        for j,(n,a,b) in enumerate(compute[tick]):
            req = [submits['Compute submit'],done_by_signal.get(wait)] if not j else []
            hand[tick] = op('Compute',n,a,b,req)
        for j,(n,a,b,v) in enumerate(exclusive(gfx)):
            done[f] = op('Graphics',n,a,b,[submits['Graphics submit'],hand[tick]] if not j else [])
            if n=='PageId_Feedback':
                feedback[f] = done[f]
        if f not in done:
            raise ValueError(f'Empty graphics timestamps in {path} frame {f}')
        done_by_signal[spans.get('Graphics signal queued',(0,0,tick))[2]] = done[f]
        samples[f] = [a0-origin,end-origin,min(a for n,a,b,d,v in gfx)-origin,nodes[done[f]][4],
                      compute[tick][0][1]-origin,compute[tick][-1][2]-origin]
    if not samples:
        raise ValueError(f'No completed graphics in {path} after warmup={warmup}')
    issues['skipped_interior_frames'] = max(samples)-min(samples)+1-len(samples)
    finish = max(nodes[tail[l]][4] for l in ('Main','Graphics'))
    op('End','CPU + graphics complete',finish+origin,finish+origin,[tail['Main'],tail['Graphics']])
    nodes[-1][0] = max(samples)
    return dict(nodes=nodes,barriers=barriers,samples=samples,origin=origin,issues=issues,
                counters=counters,warmup=warmup,tick_to_frame=tick_to_frame,starts=starts)


def analyze(data):
    nodes, samples, issues = data['nodes'], data['samples'], data['issues']
    links, operations = [], []
    for frame,lane,name,a,b,p,deps,v,e,g,*_ in nodes:
        links.append(([] if p is None else [p]) + deps)
        operations.append((lane,name,b-a,max(0,g)))
    # Signed residuals reproduce the observed clock. Resolve ties deterministically
    # to one path for attribution, keeping the zero-slack alternatives inspectable.
    slack, chain = [None]*len(nodes), {len(nodes)-1}
    slack[-1] = 0
    for i in reversed(range(len(nodes))):
        nodes[i][10:12] = [slack[i], i in chain]
        if slack[i] is None:
            continue
        ready = nodes[i][8]
        if i in chain and links[i]:
            chain.add(max(links[i],key=lambda j:nodes[j][4]))
        for j in links[i]:
            delay = slack[i]+ready-nodes[j][4]
            slack[j] = min(slack[j],delay) if slack[j] is not None else delay
    wall = nodes[-1][4]
    assert sum(nodes[i][4]-nodes[i][3]+nodes[i][9] for i in chain)==wall
    issues['observed_us'] = wall
    issues['critical_work_us'] = sum(nodes[i][4]-nodes[i][3] for i in chain)
    issues['critical_residual_us'] = wall-issues['critical_work_us']

    totals, critical, residual, free = (defaultdict(Counter) for _ in range(4))
    other_queue = Counter()
    for f,l,n,a,b,p,deps,v,e,g,s,cp,t in nodes:
        if b>a:
            totals[l,n][f] += b-a
            if l=='Graphics' and f+1 in samples:
                other_queue[l,n] += overlap(a,b,*samples[f+1][4:6])
            if l=='Compute' and f-1 in samples:
                other_queue[l,n] += overlap(a,b,*samples[f-1][2:4])
            if s is not None:
                free[l,n][f] = min(free[l,n].get(f,s),s)
            if cp:
                critical[l,n][f] += b-a
        if cp:
            residual[l,n][f] += g

    def replay(target):
        finishes = []
        for (lane,name,duration,gap),prev in zip(operations,links):
            ready = max((finishes[j] for j in prev),default=0)
            finishes.append(ready+gap+(duration*.5 if (lane,name)==target else duration))
        return finishes[-1]

    base = issues['causal_replay_us'] = replay(None)
    ranking, scenarios = [], {}
    labels = set(totals) | {k for k,g in residual.items() if any(g.values())}
    for key in sorted(labels,key=lambda k:(-sum(critical[k].values()),-sum(totals[k].values()),k)):
        lane,name = key
        values = sorted(totals[key][i]/1000 for i in samples)
        frame_ms = sum(critical[key].values())/len(samples)/1000
        # Sensitivity is a replay diagnostic. Skip tiny passes to bound export time.
        delta = None
        if statistics.mean(values)>=.1 and frame_ms>0:
            delta = (base-replay(key))/len(samples)/1000
            scenarios[lane+' · '+name] = round(delta*100000*len(samples)/base,3)
        ranking.append(dict(lane=lane,operation=name,frames=len(samples),active=len(totals[key]),
                            p50_ms=statistics.median(values),p95_ms=values[(95*len(values)-1)//100],
                            mean_ms=statistics.mean(values),max_ms=max(values),critical_ms=frame_ms,
                            critical_residual_ms=sum(residual[key].values())/len(samples)/1000,
                            critical_pct=sum(critical[key].values())*100/wall,
                            other_queue_overlap_ms=other_queue[key]/len(samples)/1000 if lane in ('Compute','Graphics') else None,
                            active_min_slack_p50_ms=statistics.median(free[key].values())/1000 if free[key] else None,
                            half_cost_delta_ms=delta))
    reconstructed = sum(x['critical_ms'] + x['critical_residual_ms'] for x in ranking)
    assert abs(reconstructed*1000*len(samples)-wall) < .001
    data.update(sim=scenarios,ranking=ranking)


def write_rows(path,records):
    fields = list(dict.fromkeys(k for r in records for k in r))
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def overlap(a,b,c,d):
    return max(0,min(b,d)-max(a,c))


def export(path,out,key,warmup):
    data = reconstruct(path,warmup)
    analyze(data)
    out.mkdir(exist_ok=True,parents=True)
    nodes, samples = data['nodes'],data['samples']
    with (out/(key+'.csv')).open('w',newline='',encoding='utf-8') as stream:
        w=csv.writer(stream)
        w.writerow('id frame lane operation start_us end_us resource_previous dependencies value earliest_us residual_us slack_us critical thread duration_us blocked_on_dependency_us blocked_on_lane_us overlap_us'.split())
        for i,row in enumerate(nodes):
            f,l,n,a,b,prior,deps,v,e,*_=row
            r=nodes[prior][4] if prior is not None else 0
            d=max([nodes[j][4] for j in deps]+[0])
            ov=overlap(a,b,*samples[f-1][2:4]) if l=='Compute' and f-1 in samples else 0
            w.writerow([i,*row,b-a,max(0,d-r) if prior is not None else '',max(0,r-d) if deps else '',ov])
    write_rows(out/(key+'.passes.csv'),data['ranking'])
    frame_rows = {}
    for f,(a,b,c,d,x,y) in samples.items():
        prev=samples.get(f-1)
        frame_rows[f] = dict(frame=f,cpu_ms=(b-a)/1000,graphics_ms=(d-c)/1000,compute_ms=(y-x)/1000,
                             completion_interval_ms=(d-prev[3])/1000 if prev else None,
                             compute_prev_graphics_overlap_ms=overlap(x,y,*prev[2:4])/1000 if prev else None,
                             compute_exposed_ms=None, critical_ms=0, critical_residual_ms=0,
                             **data['counters'][f])
    for f,n,v,a,b,_,_ in data['barriers']:
        col=n+' ms'
        frame_rows[f][col]=frame_rows[f].get(col,0)+(b-a)/1000
    for f,l,n,a,b,p,deps,v,e,g,s,cp,t in nodes:
        if cp:
            frame_rows[f]['critical_ms'] += (b-a)/1000
            frame_rows[f]['critical_residual_ms'] += g/1000
        if l=='Main' and n=='Graphics submit' and f-1 in samples:
            frame_rows[f]['compute_exposed_ms']=max(0,samples[f][5]-max(samples[f-1][3],a))/1000
        if l=='Main' and n=='Present':
            frame_rows[f]['present_exclusive_ms']=frame_rows[f].get('present_exclusive_ms',0)+(b-a)/1000
    write_rows(out/(key+'.frames.csv'),list(frame_rows.values()))
    del data['counters']
    starts, mapping = data.pop('starts'),data.pop('tick_to_frame')
    (out/(key+'.json')).write_text(json.dumps({k:v for k,v in data.items() if k!='nodes'}),encoding='utf-8')
    data['pages']=page_index(path) if (path/'compute.csv.pages.csv').exists() else {}
    if any(tick!=f+1 for tick,f in mapping.items()):
        for tag,history in data['pages'].items():
            data['pages'][tag]=[[mapping[lo+1],mapping[hi+1],*state] for lo,hi,*state in history
                                if lo+1 in mapping and hi+1 in mapping]
    # Keep warmup decisions assigned to their real frames, even when omitted from the DAG.
    all_frames={'origin':0,'samples':{f:[a] for f,a in starts.items()}}
    data['decisions']=requests(path,all_frames) if (path/'events.csv').exists() else {}
    with (out/(key+'.js')).open('w',encoding='utf-8') as stream:
        stream.write('register('+json.dumps(key)+',')
        json.dump(data,stream,separators=(',',':'))
        stream.write(');')
    print(key,len(samples),'frames',data['issues'],list(data['sim'].items())[:5],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('side')
    ap.add_argument('cases',nargs='*')
    ap.add_argument('--warmup',type=int,default=32)
    ap.add_argument('--output',type=Path,help='Separate root for a read-only replay of existing reports')
    args=ap.parse_args()
    root=args.output or args.root
    out=root/'paths'
    cases=args.cases or sorted(d.name for d in (args.root/args.side).iterdir() if (d/'compute.csv').is_file())
    if not cases:
        ap.error('No traces found')
    for k in cases:
        export(args.root/args.side/k,out,args.side+'-'+k,args.warmup)
    # Store separate side and case names because both may contain hyphens.
    catalog=out/'catalog.js'
    prefix='const catalog='
    index=json.loads(catalog.read_text(encoding='utf-8')[len(prefix):-1]) if catalog.exists() else {}
    if not isinstance(index,dict):
        index={}
    for k in cases:
        index[args.side+'-'+k]=[args.side,k]
    catalog.write_text(prefix+json.dumps(index,sort_keys=True)+';',encoding='utf-8')
    shutil.copyfile(Path(__file__).with_suffix('.html'),root/'Timeline.html')
