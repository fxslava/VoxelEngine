"""Reconstruct the native per-queue paths. The trace never drives the renderer."""
import argparse
from bisect import bisect_right
from collections import defaultdict, Counter
import csv
import json
from pathlib import Path
import shutil

from vg821_first import rows


def traces(path):
    frames, compute = defaultdict(list), defaultdict(list)
    for r in rows(path/'timeline.csv'):
        f = int(r['frame'])
        frames[f].append((r['lane'],r['name'],int(r['begin_us']),int(r['end_us']),int(r['value']),r['thread']))
    for r in rows(path/'compute.csv'):
        compute[int(r['frame'])-1].append((r['stage'],round(float(r['start_us'])),round(float(r['end_us']))))
    return frames, compute


def reconstruct(path):
    frames, compute = traces(path)
    nodes, tail, done, hand, feedback, consumed = [], {}, {}, {}, {}, {}
    barriers = []
    issues = Counter()
    origin = None
    samples = {}
    for f, frame in sorted(frames.items()):
        spans = {name:(a,b,v) for lane,name,a,b,v,t in frame if not lane.startswith('GPU')}
        if 'Geometry tick' not in spans or 'Frame' not in spans or f not in compute:
            continue
        a0, end, _ = spans['Frame']
        if origin is None:
            origin = a0
        threads = {lane:tid for lane,n,a,b,v,tid in frame if lane in ('Main','Brush')}
        def op(lane,name,a,b,needs=(),value=0):
            prior = tail.get(lane)
            deps = list(dict.fromkeys(i for i in needs if i is not None and i != prior))
            resource = nodes[prior][4] if prior is not None else 0
            ready = max((nodes[i][4] for i in deps),default=0)
            early = max(resource,ready)
            start,stop = a-origin,b-origin
            if early > start:
                issues['clock_or_edge_overlap'] += 1
                issues['max_overlap_us'] = max(issues['max_overlap_us'],early-start)
            idx = len(nodes)
            nodes.append([f,lane,name,start,stop,prior,deps,value,early,start-early,0,False,
                          threads.get(lane,'')])
            tail[lane] = idx
            return idx

        tick = spans['Geometry tick'][0]
        action = spans.get('Editor actions',(a0,a0,0))
        op('Main','Frame boundary',a0,a0)
        op('Main','Input + UI',a0,action[0])
        pick = spans.get('Pick',(action[1],))[0]
        split = max(action[0],min(pick,action[1]))
        parent = op('Main','Editor actions',action[0],split)
        if split < action[1]:
            op('Main','Actions after kick',split,action[1])
        play = spans.get('Play mode + camera',(action[1],action[1],0))
        op('Main','Camera',action[1],play[1])
        join = None
        for lane,name,a,b,v,t in frame:
            if lane != 'Brush' or a < a0 or b > end:
                continue
            cursor = a
            for l,n,x,y,z,tid in frame:
                if tid != t or l!='Marker' or n not in ('Sampler submit','Brush submit') or not a<=x<b:
                    continue
                queue = n.split()[0]
                kernel = next((q for q in frame if q[0]=='GPU '+queue and q[4]==z and q[-1]==t),None)
                fence = next((q for q in frame if q[1]==queue+' fence' and q[4]==z and q[-1]==t),None)
                if not fence or not kernel:
                    issues['unmatched_submit']+=1
                    continue
                sub = op('Brush',name+' → '+n,cursor,x,[parent] if join is None else [],z)
                job = op('GPU '+queue,kernel[1],kernel[2],kernel[3],[sub],z)
                op('Brush',queue+' enqueue',x,fence[2])
                cursor = fence[3]
                join = op('Brush',queue+' fence return',cursor,cursor,[job],z)
                barriers.append([f,queue+' fence',z,fence[2]-origin,cursor-origin,job,join])
            join = op('Brush',name,cursor,b,[parent] if join is None else [],v)
        op('Main','Preview join',tick,tick,[join])
        marks = [(a,n,v) for l,n,a,b,v,t in frame if l=='Marker' and tick<=a<=end and t==threads['Main']]
        for l,n,a,b,v,t in frame:
            if l=='Detail' and t==threads['Main'] and tick<=a<=end:
                marks.extend([(a,n,v),(b,n+' end',v)])
        marks.append((end,'End',0))
        marks.sort(key=lambda q:q[0])
        sub = gfx = None
        for (x,n,v),(y,_,_) in zip(marks,marks[1:]):
            needs=[]
            if n == 'Retire mesh readback':
                needs=[hand.get(v-1)]
            if n == 'Read PageID':
                needs=[feedback.get(v)]
            if n == 'Consume feedback':
                needs=[consumed.get(f-1)]
            if n in ('Compute ring wait','Graphics ring wait'):
                key = hand.get(f-2) if n.startswith('Compute') else done.get(f-1)
                i = op('Main',n+' return',y,y,[key],v)
                barriers.append([f,n,v,x-origin,y-origin,key,i])
                continue
            if n in ('Compute submit','Graphics submit'):
                i = op('Main',n,x,x,[],v)
                if n.startswith('Compute'):
                    sub = i
                else:
                    gfx = i
                n += ' API'
            if n.endswith(' end'):
                n='CPU between scopes'
            i=op('Main',n,x,y,needs,v)
            if n=='Read PageID':
                consumed[f]=i
        for name,a,b in compute[f]:
            hand[f]=op('Compute',name,a,b,[sub,done.get(f-2)] if f not in hand else [])
        passes = sorted((a,b,n) for l,n,a,b,v,t in frame if l.startswith('GPU Graphics') and n!='Scene')
        for x,y,n in passes:
            done[f]=op('Graphics',n,x,y,[gfx,hand.get(f)] if f not in done else [])
            if n=='PageId_Feedback':
                feedback[f]=done[f]
        if passes:
            samples[f] = [a0-origin,end-origin,passes[0][0]-origin,max(y for x,y,n in passes)-origin,
                          compute[f][0][1]-origin,compute[f][-1][2]-origin]
    if not done:
        raise ValueError(f'No completed graphics in {path}')
    sink = done[max(done)]
    # d_i=max(d_j) + residual_i + duration_i. A negative residual is a
    # calibration discrepancy. Keep it signed only for observed reconstruction.
    nodes=nodes[:sink+1]
    finish=nodes[sink][4]
    slack=[None]*len(nodes)
    slack[sink]=0
    for i in reversed(range(len(nodes))):
        f,l,n,a,b,p,ds,v,e,g,*_=nodes[i]
        nodes[i][10]=slack[i]
        nodes[i][11]=slack[i]==0
        if slack[i] is None:
            continue
        for j in ds+([] if p is None else [p]):
            s=slack[i]+e-nodes[j][4]
            slack[j]=min(s,slack[j]) if slack[j] is not None else s
    def simulate(scenario):
        ends=[]
        for f,l,n,a,b,p,ds,v,e,g,*_ in nodes:
            start=max([ends[j] for j in ds]+[ends[p] if p is not None else 0])
            duration=b-a
            if n==scenario:
                duration*=.5
            if scenario=='Private launch' and l in ('GPU Sampler','GPU Brush') and n.endswith(' + copy'):
                g/=2
            ends.append(start+max(g,0)+duration)
        return ends[-1]
    base = simulate('')
    simulations = {name:round(100*(base-simulate(name))/base,3) for name in
                   ('copy_survivors','emit_caps','allocation','Render_Voxel_Shells_And_Tiles','Lighting_Pass','Private launch')}
    issues['observed_us']=finish
    issues['causal_replay_us']=base
    return dict(nodes=nodes,barriers=barriers,samples=samples,origin=origin,issues=issues,sim=simulations)


def page_index(path):
    pages=defaultdict(list)
    for r in rows(path/'compute.csv.pages.csv'):
        tag='L'+r['lod']+'/'+'/'.join(r[k] for k in 'xyz')
        state=[int(r['revision']),int(r['slot']),r['kind'],int(r['draw']),int(r['body']),int(r['offset']),int(r['buffer'])]
        history=pages[tag]
        f=int(r['frame'])-1
        if history and history[-1][1]==f-1 and history[-1][2:]==state:
            history[-1][1]=f
        else:
            history.append([f,f,*state])
    return pages


def requests(p,data):
    """Keep ordered admission decisions, not just already-allocated pages."""
    starts=[s[0]+data['origin'] for s in data['samples'].values()]
    frames=list(data['samples'])
    result=defaultdict(list)
    last=None
    with (p/'events.csv').open() as stream:
        for line in stream:
            if ',vista' not in line:
                continue
            us,event,l,x,y,z,rank,bits=line.rstrip().split(',')
            if event=='vistaTie' and last is not None:
                last[-2]=int(bits)
            elif event=='vistaOwner' and last is not None:
                last[-1]=bits  # 64-bit key, never rounded through a JS number
            elif event in ('vistaRefresh','vistaAdd'):
                u=int(bits)
                f=frames[max(0,bisect_right(starts,int(us))-1)]
                last=[f,event[5:],int(rank),u>>32,(u>>24)&255,(u>>16)&255,
                      (u>>8)&255,u&1,(u>>6)&1,0,'']
                result['L'+l+'/'+x+'/'+y+'/'+z].append(last)
    return result


def export(p,out,key):
    data = reconstruct(p)
    out.mkdir(exist_ok=True,parents=True)
    nodes=data['nodes']
    with (out/(key+'.csv')).open('w',newline='') as stream:
        w=csv.writer(stream)
        w.writerow('id frame lane operation start_us end_us resource_previous dependencies value earliest_us residual_us slack_us critical thread duration_us blocked_on_dependency_us blocked_on_lane_us overlap_us'.split())
        for i,row in enumerate(nodes):
            f,l,n,a,b,prior,deps,v,e,*_=row
            r=nodes[prior][4] if prior is not None else 0
            d=max([nodes[j][4] for j in deps]+[0])
            # Only compare waits when two competing constraints exist.
            overlap=0
            if l=='Compute' and f-1 in data['samples']:
                x,y=data['samples'][f-1][2:4]
                overlap=max(0,min(b,y)-max(a,x))
            w.writerow([i,*row,b-a,max(0,d-r) if prior is not None else '',max(0,r-d) if deps else '',overlap])
    (out/(key+'.json')).write_text(json.dumps({k:v for k,v in data.items() if k!='nodes'}))
    data['pages']=page_index(p)
    data['decisions']=requests(p,data)
    latency=out.parent/'detail'/key.split('-')[0]/'latency-events.csv'
    if latency.exists():
        data['inputs']=[[int(r['input_frame']),int(r['draw_frame']),'L0/'+r['center'].replace(',','/'),
                         int(r['revision']),int(r['cover_revision']),r['match'],r['draw_delay_frames'],
                         r['input_to_preview_ms'],r['preview_to_plan_ms'],r['input_to_terrain_ms'],
                         r.get('input_to_pixel_ms','')] for r in rows(latency)
                        if r['case']==p.name and r['draw_frame']]
    with (out/(key+'.js')).open('w') as stream:
        stream.write('register('+json.dumps(key)+',')
        json.dump(data,stream,separators=(',',':'))
        stream.write(');')
    print(key,len(nodes),data['issues'],data['sim'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('side')
    ap.add_argument('cases',nargs='*')
    args=ap.parse_args()
    out=args.root/'paths'
    for k in args.cases or sorted(d.name for d in (args.root/args.side).iterdir() if (d/'compute.csv').is_file()):
        export(args.root/args.side/k,out,args.side+'-'+k)
    (out/'catalog.js').write_text('const catalog='+json.dumps(sorted(p.stem for p in out.glob('*-*.js')))+';')
    template=Path(__file__).with_suffix('.html')
    if template.exists():
        shutil.copyfile(template,args.root/'Timeline.html')
