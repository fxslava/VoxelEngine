"""Audit one bounded Canyon decision stream. Never infer GPU thread order or pixel coverage."""
import collections
import itertools
import json
from pathlib import Path
import sys


def parents(k):
    l, x, y, z = k
    for i in range(1, 11-l):
        yield (l+i, x >> i, y >> i, z >> i)


def audit(folder):
    run = json.loads((folder/'run.json').read_text())
    cuda = run['backend']=='cu'
    counts = collections.Counter()
    first = {}
    protected, halos, retired = set(), set(), set()
    queue, submitted, deferred, demands = [], [], set(), {}
    ages, levels = collections.Counter(), collections.Counter()
    census, selected, gpu = {}, {}, collections.defaultdict(dict)
    previous, due, touched, last, closed = {}, {}, {}, {}, set()
    mesh_requests, mesh_done = collections.Counter(), collections.Counter()
    previous_gpu, rev_by_frame = {}, {}
    seen, pending, plan, tick, frame = set(), (0,0), 0, 0, 1
    examples = []
    installed = collections.Counter()
    sent = collections.Counter()
    first_edit = last_edit = 0
    holes = []
    max_age = 0

    def flag(reason, *detail):
        counts[reason] += 1
        first.setdefault(reason, [frame, plan, *detail])

    def check_plan():
        nonlocal max_age
        expected = []
        for lane in ('Add','Refresh'):
            work = [q for q in queue if q[0]==lane]
            by_key = {}
            for _, k, rank, packed in work:
                l,x,y,z=k
                p, batch = packed>>24 & 255, packed>>32
                if k in by_key or rank!=len(by_key):
                    flag('duplicate_or_rank', lane,k,rank)
                dist = demands[k]
                # Positive IEEE distance words preserve numeric order.
                parent = ()
                if packed&128:
                    counts['sibling_candidates']+=1
                    if lane!='Refresh' or cuda or p!=255 or l or not packed&4:
                        flag('invalid_sibling_tie',k)
                    parent = (z>>1,y>>1,x>>1)
                tie = (parent,dist,z,y,x)
                by_key[k] = ((p,-l,not packed&16,*tie) if lane=='Add' else
                             (p,batch,l,not packed&4,not packed&8,*tie))
                if (k in protected)!=(p==0):
                    flag('priority_mismatch',lane,k,p)
                if lane=='Refresh' and p==0:
                    counts['p0_max_queue_age']=max(counts['p0_max_queue_age'],plan-batch)
                if lane=='Refresh':
                    max_age=max(max_age,plan-batch)
                    ages[plan-batch]+=1
                if packed&2:
                    counts['progress_grants']+=1
                    if plan%8 or plan-batch<8 or not packed&1:
                        flag('invalid_progress',k)
                if packed&64:
                    counts['focus_grants']+=1
                    if lane!='Refresh' or cuda or p or l or rank>=8 or not plan%2 or packed&5!=5:
                        flag('invalid_focus_grant',k)
                if packed&32:
                    counts['cover_grants']+=1
                    if not (packed&4 and packed&1 and l and l==((packed>>8)&255)):
                        flag('invalid_cover',k)
                if packed&1 and (lane,k) not in deferred:
                    expected.append((p,lane,k))
            normal=[q[1] for q in work if not q[3]&98]
            ordered=sorted(normal,key=by_key.get)
            if ordered!=normal:
                i=next(i for i,k in enumerate(ordered) if k!=normal[i])
                flag('queue_inversion',lane,i,normal[i],ordered[i])
            grants=[bool(q[3]&1) for q in work]
            if grants!=sorted(grants,reverse=True):
                flag('grant_inversion',lane)
        expected.sort(key=lambda q:q[0])
        wanted=[(lane,k) for p,lane,k in expected]
        if wanted!=submitted:
            a,b=next((a,b) for a,b in itertools.zip_longest(wanted,submitted) if a!=b)
            flag('dispatch_inversion',a,b)
        active=[(lane,k) for p,lane,k in expected if p==0]
        if len(active)>1 and len(examples)<5:
            examples.append([frame,plan,active])
        for lane,k in active:
            counts['p0_'+lane]+=1
            levels[lane+str(k[0])]+=1

    def check_cut(old,new,reason,n):
        for fine,coarse,split in [(old,new,False),(new,old,True)]:
            for k in fine.keys()-coarse.keys():
                for a in parents(k):
                    if a not in coarse:
                        continue
                    src,dst=(a,k) if split else (k,a)
                    if dst in due and new[dst]<min(old[src],due[dst]):
                        flag(reason,n,src,old[src],dst,new[dst],due[dst])
                    break

    with (folder/'events.csv').open('rb') as f:
        next(f)
        for line in f:
            _,event,l,x,y,z,slot,value=line.rstrip().split(b',')
            if event in (b'root',b'feedback',b'need',b'request',b'dirtyNeed',b'interest'):
                continue
            e=event.decode()
            counts[e]+=1
            k=tuple(map(int,(l,x,y,z)))
            v,s=int(value),int(slot)
            if e=='present':
                check_plan()
                check_cut(previous,selected,'stale_handoff',frame)
                rev_by_frame[frame]=dict(due)
                leaves=set(census.values())
                parents_in_use={next(parents(k)) for k in leaves if k[0]<10}
                exclusions=(leaves-parents_in_use) & (halos if cuda else protected)
                counts['protected_leaf_ticks']+=len(exclusions)
                if (frame<420 and (2,29,6,35) in selected) != ((2,29,6,35) in previous) and frame<420:
                    counts['fringe_turnover']+=1
                previous,selected=selected,{}
                frame+=1
                queue.clear()
                submitted.clear()
                deferred.clear()
                demands.clear()
                census.clear()
            elif e=='coverage' and v:
                holes.append(frame)
            elif e=='vistaPlan':
                plan=v
            elif e=='vistaSnapshot':
                protected.clear()
                halos.clear()
                pending=(s,v)
            elif e=='vistaProtected' and not v:
                protected.add(k)
                if s: counts['coarsened_key_ticks']+=1
            elif e=='densityProtected' and not v:
                halos.add(k)
            elif e=='vistaStamp':
                for yy in range(k[2],s+1):
                    touched[(k[0],k[1],yy,k[3])]=v
            elif e=='preview':
                if not first_edit: first_edit=frame
                last_edit=frame
            elif e in ('vistaAdd','vistaRefresh'):
                queue.append((e[5:],k,s,v))
                if e=='vistaAdd':
                    if k in retired: counts['rerequest_rows']+=1
                    if k in retired and k not in seen:
                        seen.add(k)
                        counts['rerequest_keys']+=1
            elif e=='vistaTie':
                demands[k]=s
            elif e in ('deferRefresh','deferAdd'):
                deferred.add((e[5:],k))
            elif e in ('dispatchRefresh','dispatchAdd'):
                submitted.append((e[8:],k))
                sent[(e[8:],k,v)]+=1
            elif e in ('completeRefresh','completeAdd'):
                installed[(e[8:],k,v)]+=1
            elif e in ('meshDispatchAdd','meshDispatchRefresh'):
                mesh_requests[k,v]+=1
            elif e in ('meshCompleteAdd','meshCompleteRefresh'):
                mesh_done[k,v]+=1
            elif e=='resident':
                if s in census and census[s]!=k: flag('duplicate_slot',s,census[s],k)
                census[s]=k
                if k in (halos if cuda else protected):
                    counts['protected_resident_ticks']+=1
            elif e=='dirty':
                due[k]=v
            elif e in ('add','publish','installEmpty','installRefresh','installAdd'):
                if not (e=='add' and not cuda):
                    last[k]=v
            elif e=='draw':
                selected[k]=v
            elif e=='gpuTick':
                tick=v
            elif e=='gpuDraw':
                gpu[frame if cuda else tick][k]=v
            elif e in ('evict','densityEvict'):
                if e=='evict': retired.add(k)
                if k in (halos if e=='densityEvict' else protected):
                    flag('p0_eviction',e,k)
                if e=='evict' and k in due: closed.add(k)
    if mesh_requests!=mesh_done:
        flag('mesh_completion_difference',sum((mesh_requests-mesh_done).values()),sum((mesh_done-mesh_requests).values()))
    for n,new in sorted(gpu.items()):
        due=rev_by_frame.get(n,{})
        check_cut(previous_gpu,new,'stale_gpu_handoff',n)
        previous_gpu=new
    due=rev_by_frame.get(frame-1,{})
    if sent!=installed:
        flag('completion_difference',sum((sent-installed).values()),sum((installed-sent).values()))
    if pending!=(0,0): flag('pending_at_exit',pending)
    if counts['vistaRegister']!=counts['vistaRelease']: flag('leaked_handle')
    if not counts['vistaPlan'] or not counts['gpuDraw'] or not first_edit:
        flag('missing_observations')
    ridge={}
    for n in range(115,132):
        ridge[n]=[(k,v) for k,v in gpu[n].items() if
                  any(k[1:]==(119>>k[0],y>>k[0],128>>k[0]) for y in (24,25))]
    held=[n for n in holes if first_edit<=n<=last_edit]
    if held: flag('coverage_gaps',held[:4])
    if 'vista' in folder.name and counts['feedbackLoss']!=5: flag('missed_injection')
    affected_gpu=collections.Counter()
    for n,packet in gpu.items():
        if first_edit<=n<=last_edit:
            for k,v in packet.items():
                if k in due and v>1: affected_gpu[k[0]]+=1
    with (folder/'keys.csv').open('w') as f:
        print('lod,x,y,z,stamp,dirty,installed,evicted,re_requested',file=f)
        for k in sorted(touched.keys() | due.keys() | retired):
            print(*k,touched.get(k,''),due.get(k,''),last.get(k,''),int(k in retired),int(k in seen),sep=',',file=f)
    result=dict(revision=run['revision'],counts=counts,first=first,levels=levels,
                touched=len(touched),dirty=len(due),edited_gpu_draw_levels=affected_gpu,retired_dirty=len(closed),max_queue_age=max_age,
                final_snapshot=pending,held_holes=len(held),all_gap_frames=holes,
                ridge=ridge if 'ridge' in folder.name else None,examples=examples)
    (folder/'priority.json').write_text(json.dumps(result,indent=2))
    print(folder.name,'P0',counts['p0_Add'],counts['p0_Refresh'],'age',max_age,'first',first,flush=True)
    return not first


if __name__=='__main__':
    raise SystemExit(int(not all([audit(Path(p)) for p in sys.argv[1:]])))

