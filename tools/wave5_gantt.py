"""Build offline Wave 5 GPU timelines from paired Nsight Systems SQLite exports."""
from __future__ import annotations

import argparse
import base64
from bisect import bisect_right
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import sqlite3
import statistics
import subprocess


def capture(folder, count, cuda, *, args=None, scene_path=None):
    db = sqlite3.connect((folder / "cap.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    if args is None:
        args = json.loads((folder / "args.json").read_text())
    gpu = db.execute("select name from TARGET_INFO_GPU where id=0").fetchone()[0]
    if "RTX 5070" not in gpu:
        raise ValueError(f"Unexpected adapter {gpu}")
    scene = json.loads(Path(scene_path or args[args.index("--scene")+1]).read_text(encoding="utf-8-sig"))
    route = args[args.index("--scene"):]
    route = [Path(s).name if s.endswith((".scene", ".json")) else s for s in route]
    assert int(args[args.index("--exit-after-frame")+1]) == count
    with (folder / "events.csv").open(newline="", encoding="utf-8-sig") as file:
        starts, quality, frame = [], [], Counter()
        for row in csv.reader(file):
            event = row[1]
            if event == "presentBegin":
                starts.append(int(row[0])*1000)
            elif event == "present":
                quality.append(frame)
                frame = Counter()
            elif event == "coverage":
                frame["holes"] += int(row[7])
            elif event == "draw":
                frame["draw"] += 1
                frame["fine"] += int(row[2] == "0")
            elif event in ("refresh", "publish", "preview"):
                frame[event] += 1
    assert len(starts) == len(quality) >= count
    presents = list(db.execute("""select start,end,globalTid from DXGI_API join StringIds on nameId=id
                     where value like '%::Present' order by start"""))[-len(starts):]
    assert len(presents) == len(starts) and len({p[2] for p in presents}) == 1
    delta = [p[0]-t for p, t in zip(presents, starts)]
    baseline = statistics.median(delta)
    jitter = max(abs(d-baseline) for d in delta)
    if jitter > 500000:
        raise ValueError(f"{folder.name} Present alignment uncertain, peak residual {jitter} ns")
    presents,quality = presents[:count],quality[:count]
    host = presents[0][2]
    base, end = presents[0][1], presents[-1][1]
    boundaries = [b for a,b,_ in presents]
    events, links = [], {}
    def add(a,b,lane,label,kind="host",stream=None,tag=None,size=0,aux=""):
        if b>base and a<end and b>a:
            events.append((a,b,lane,label,kind,stream,tag,size,aux))
    for a,b,_ in presents:
        add(a,b,3,"DXGI Present")
    fence = []
    for a,b,tid,name,c,q in db.execute("""select start,end,globalTid,value,correlationId,commandListType
            from DX12_API a join StringIds b on nameId=b.id where end>? and start<?""",(base,end)):
        name = name.split("::")[-1]
        if name == "SetEventOnCompletion" and tid == host:
            fence.append(a)
        if name == "ExecuteCommandLists":
            add(a,b,4 if tid==host else 2,"Submit "+("compute" if q==2 else "direct"),
                tag=("dx", c),stream=None if tid==host else tid)
        elif tid == host and name in ("Signal","Wait","CopyBufferRegion","Map","Unmap","Dispatch"):
            add(a,b,8 if name in ("Signal","Wait") else 6,name)
    fence.sort()
    for a,b,name in db.execute("""select start,end,value from OSRT_API join StringIds on nameId=id
                   where globalTid=? and start>? and end<=? and value like '%Wait%'""",(host,base,end)):
        idx = bisect_right(fence, a)
        fenced = idx and a-fence[idx-1] < 100000
        add(a,b,9,"Frame fence wait" if fenced else "Win32 wait")
    for a,b,q,c,s,tid in db.execute("""select start,end,commandListType,correlationId,shortContextId,globalTid
                                 from DX12_WORKLOAD where end>? and start<?""",(base,end)):
        lane = {0:10, 2:11 if tid==host else 13, 3:18}[q]
        title = {0:"Direct", 2:"Compute", 3:"Copy"}[q]
        add(a,b,lane,title+" queue","DX12 workload","Q"+str(s),("dx",c))
    geometry_stream = None
    if cuda:
        prefix = "CUPTI_ACTIVITY_KIND_"
        for a,b,tid,name,c in db.execute(f"""select start,end,globalTid,value,correlationId
                from {prefix}RUNTIME join StringIds on nameId=id where end>? and start<?""",(base,end)):
            lane = 2 if tid!=host else 5 if "Launch" in name else 7 if "EventRecord" in name else (
                8 if "Wait" in name or "Query" in name or "Semaphore" in name else
                9 if "Synchronize" in name else 6)
            add(a,b,lane,name,tag=("cu",c),stream=None if tid==host else tid)
        for wait,record,generation in db.execute(f"""select s.correlationId,e.correlationId,e.eventSyncId
                from {prefix}SYNCHRONIZATION s join {prefix}CUDA_EVENT e
                on s.eventSyncId=e.eventSyncId and s.eventId=e.eventId and s.contextId=e.contextId
                where s.start>? and s.end<=? and s.syncType in (1,2) and e.eventSyncId>0""",(base,end)):
            links["cu",wait] = (("cu",record),generation)
        # Select the actual MC stream for this run, independent of stream numbering.
        geometry_stream = db.execute(f"""select streamId from {prefix}KERNEL join StringIds on shortName=id
                where value='mc_estimate_batched_kernel' and start>? and start<? limit 1""",(base,end)).fetchone()
        geometry_stream = geometry_stream[0] if geometry_stream else None
        for kind, fields in [("KERNEL","value,0"),("MEMCPY","copyKind,bytes"),("MEMSET","0,bytes")]:
            join = "join StringIds on shortName=id" if kind=="KERNEL" else ""
            for a,b,s,c,k,n in db.execute(f"""select start,end,streamId,correlationId,{fields}
                  from {prefix}{kind} {join} where end>? and start<?""",(base,end)):
                if kind=="KERNEL":
                    lane,name = (12 if s==geometry_stream else 13), k
                elif kind=="MEMSET":
                    lane,name = 18,"Memset"
                else:
                    lane,name = {1:(16,"H2D"),2:(17,"D2H"),8:(18,"D2D")}.get(k,(18,"Copy "+str(k)))
                add(a,b,lane,name,kind,"S"+str(s),("cu",c),n)
    db.close()
    if not any(e[2]==10 for e in events) or not any(e[2]==(12 if cuda else 11) for e in events):
        raise ValueError(f"{folder.name} lacks measured rendering or geometry workloads")
    # Group contiguous DXGI Present intervals. Frame 1 has no earlier editor Present.
    steps = []
    events.sort(key=lambda e:(e[0],-e[1]))
    cursor = 0
    for start in range(1,count,5):
        times = boundaries[start-1:start+5]
        while cursor<len(events) and events[cursor][1]<=times[0]:
            cursor += 1
        segment = []
        for j in range(cursor,len(events)):
            e = events[j]
            if e[0] >= times[-1]: break
            if e[1] > times[0]: segment.append(e)
        steps.append(schedule(segment,links,times,start+1,quality[start:start+5]))
    return dict(steps=steps, alignment_ns=jitter, route=route, trailing=len(starts)-count,
                geometry_stream=geometry_stream, gpu=gpu), scene


def schedule(events, links, times, forward, quality):
    """Build a bounded Max-Plus schedule. No graphics-to-host join without
    a matching temporal window and a preceding fence completion request."""
    base, wall = times[0], times[-1]-times[0]
    rows, submissions, streams = {}, {}, {}
    previous, physical, waits = 0, [], []
    def finish(n):
        return rows[n][1] if n else 0
    def node(a,b,lane,name,kind=None,stream=None,ref=0,amount=0,note="",parents=()):
        i = len(rows)+1
        l = bisect_right(times,a+base)-1
        rows[i] = [a,b,lane,l,None,False,name,note,stream,ref,amount,kind,[p for p in parents if p]]
        return i
    skipped = 0
    for start,end,lane,name,kind,s,tag,size,note in events:
        a,b = max(start-base,0),min(end-base,wall)
        if kind=="host":
            if lane!=2:
                if a<finish(previous):
                    skipped += 1  # nested API already charged to its inclusive parent
                    continue
                if a>finish(previous):
                    previous = node(finish(previous),a,1,"Between traced calls",parents=[previous])
            ref = 0
            if tag in links:
                record,gen = links[tag]
                ref = submissions.get(record,0)
                note = f"Event generation {gen}" + ("" if ref else " · external record")
            n = node(a,b,lane,name,ref=ref,note=note,parents=[] if lane==2 else [previous])
            if tag: submissions[tag] = n
            if lane!=2: previous = n
            if name=="Frame fence wait": waits.append(n)
            continue
        ref = submissions.get(tag,0)
        if not ref:
            note = "Submission outside view or unresolved"
        # A workload can begin before its submitting API returns.
        pred = [ref] if ref and finish(ref)<=a else []
        if ref and not pred:
            pred.extend(rows[ref][12])
            note = "Overlaps submit API"
        stream = (kind=="DX12 workload",s)
        prior = streams.get(stream)
        if prior and finish(prior)<=a:
            pred.append(prior)
        elif prior:
            note += " · overlapping timestamp"
        if lane==10 and ref:
            # EditorDX12 places a graphics-queue wait on this frame's geometry
            # fence. Match only a preceding compute submission in the same frame.
            for j in reversed(physical):
                p=rows[j]
                if p[2]==11 and p[9] and rows[p[9]][2]==4 and rows[p[9]][3]==rows[ref][3] and p[1]<=a:
                    pred.append(j)
                    note += " · inferred compute fence"
                    break
        pred = list(dict.fromkeys(pred))
        ready = max(map(finish,pred),default=0)
        if ready<a:
            gap = node(ready,a,21 if lane==10 else 22 if lane in (11,12,13) else 23,
                       "Fitted release delay",stream=s,note="Before "+name,parents=pred)
            pred = [gap]
        # Charge transfer bytes at the start only, including split-window copies.
        n=node(a,b,lane,name,kind,s,ref,size if start>=base else 0,note,pred)
        streams[stream]=n
        physical.append(n)
    host_rows = [r for r in rows.values() if r[2] in (1,3,4,5,6,7,8,9)]
    for i,r in enumerate(host_rows):
        if r[2]==1 and i+1<len(host_rows):
            r[7]=(host_rows[i-1][6] if i else "Window start")+" → "+host_rows[i+1][6]
    if finish(previous)!=wall: raise ValueError("Present sink missing")
    joins = 0
    for w in waits:
        r = rows[w]
        candidates = [i for i in physical if rows[i][2]==10 and r[0]<finish(i)<r[1]]
        if len(candidates)==1:
            # Keep full API duration in [10], model the blocking tail once.
            r[10],r[0] = r[0],finish(candidates[0])
            r[7]="Inferred direct-queue fence join"
            r[12].append(candidates[0])
            joins += 1
    # Positive durations and nonoverlapping predecessors imply a topological
    # order by completion. Recompute makespan, then total float to Present.
    order = sorted(rows,key=finish)
    replay, winner = {0:0}, {}
    for i in order:
        r=rows[i]
        p=max(r[12] or [0],key=replay.get)
        winner[i]=p
        replay[i]=replay[p]+r[1]-r[0]
        if r[2]!=2 and replay[i]!=r[1]:
            raise ValueError(f"unreplayed schedule {r}, reconstructed end={replay[i]}")
        # A worker has an external release and no measured predecessor.
        if r[2]==2: replay[i]=r[1]
    rows[previous][4]=0
    for i in reversed(order):
        a,b,_,_,slack,*_=rows[i]
        if slack is None: continue
        for p in rows[i][12]:
            delta=slack+a-finish(p)
            assert delta>=0
            if rows[p][4] is None or rows[p][4]>delta: rows[p][4]=delta
    n=previous
    while n:
        r=rows[n]
        r[5]=True
        assert r[4]==0
        n=winner[n]
    assert sum(r[1]-r[0] for r in rows.values() if r[5]) == wall
    # Sweep physical timestamps once. No stacked semantic lane contributes
    # to the busy union, even if a copy overlaps multiple kernels.
    edges = [(0,0),(wall,0)]
    for i in physical:
        edges.extend([(rows[i][0],i),(rows[i][1],-i)])
    cursor,active,idle,overlap = 0,set(),[],[]
    for x,i in sorted(edges):
        if cursor<x:
            if not active: idle.append([cursor,x,max(i,0)])
            elif len(active)>1:
                a,b=sorted(active)[:2]
                overlap.append([cursor,x,a,b])
        if i>0: active.add(i)
        elif i<0: active.remove(-i)
        cursor=x
    assert not active
    scopes=[[a-base,b-base] for a,b in zip(times,times[1:])]
    return dict(forward=forward,wall=wall,rows=rows,idle=idle,overlap=overlap,
                scopes=scopes,quality=quality,joins=joins,nested=skipped)


def analyze(data, output, label):
    def metric(case, key):
        return sum(f[key] for f in case)
    def mean(case, key):
        return metric(case,key)/len(case)
    frames=[]
    for step in data["steps"]:
        rows=step["rows"]
        for i,(start,end) in enumerate(step["scopes"]):
            quality=step["quality"][i]
            sample=Counter({k:quality[k] for k in ("draw","fine","holes","preview","refresh","publish")})
            sample.update({k:0 for k in ("gpu","fit","cpu","path_wait","host_wait","api","graphics","compute",
                                        "kernel","copies","h2d","d2h","clear","launch","dispatch","map","copy_api","compact","streamwait_query_gap")})
            sample.update(frame=step["forward"]+i,wall=end-start)
            def clip(a,b):
                return max(0,min(end,b)-max(start,a))
            for field in ("idle","overlap"):
                sample[field]=sum(clip(a,b) for a,b,*_ in step[field])
            for a,b,lane,_,_,on,name,note,s,ref,amount,kind,pred in rows.values():
                duration=clip(a,b)
                if lane==9: sample["host_wait"]+=clip(amount or a,b)
                if on:
                    bucket="gpu" if kind else "fit" if lane>=21 else (
                        "cpu" if lane==1 else "path_wait" if lane==9 else "api")
                    sample[bucket]+=duration
                if kind:
                    bucket={10:"graphics",11:"compute",12:"kernel",13:"kernel" if kind=="KERNEL" else "compute"}.get(lane,"copies")
                    sample[bucket]+=duration
                if lane==1:
                    # The next host call can follow several interleaved worker operations.
                    if note=="cuStreamWaitEvent → cuEventQuery":
                        sample["streamwait_query_gap"]+=duration
                if kind=="KERNEL" and name=="compact_mesh_blocks_kernel":
                    sample["compact"]+=duration
                if start<=a<end:
                    if lane==16: sample["h2d"]+=amount
                    if lane==17: sample["d2h"]+=amount
                    if kind=="MEMSET": sample["clear"]+=1
                    if lane==5: sample["launch"]+=1
                    if name=="Dispatch": sample["dispatch"]+=1
                    if name=="Map": sample["map"]+=1
                    if name=="CopyBufferRegion": sample["copy_api"]+=1
            assert sum(sample[k] for k in ("gpu","fit","cpu","path_wait","api"))==end-start
            assert sample["idle"]+sample["overlap"]<=end-start
            frames.append(sample)
    with (output/(label+".csv")).open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=frames[0].keys())
        writer.writeheader()
        writer.writerows(frames)
    def stats(case):
        durations=sorted(f["wall"] for f in case)
        return dict(frames=len(case), p_ms=[round(durations[(q*len(case)-1)//100]/1e6,4) for q in (50,95,99)],
                    mean_ms={k:round(mean(case,k)/1e6,5) for k in
                             ("wall","idle","overlap","graphics","compute","kernel","copies","host_wait","compact","streamwait_query_gap")},
                    mean_path_ms={k:round(mean(case,k)/1e6,5) for k in ("cpu","api","gpu","fit","path_wait")},
                    count={k:metric(case,k) for k in ("preview","refresh","publish","h2d","d2h","clear","launch","dispatch","map","copy_api")},
                    mean_selected=round(mean(case,"draw"),2), mean_selected_l0=round(mean(case,"fine"),2),
                    uncovered_frames=sum(f["holes"]>0 for f in case))
    summary=stats(frames)
    m,p=summary["mean_ms"],summary["mean_path_ms"]
    data["timings"]=[len(frames)]+[f"{v:.3f} ms" for v in summary["p_ms"]]+[
        f"{v:.3f} ms" for v in (m["idle"],m["overlap"],m["host_wait"],p["fit"],p["gpu"])]
    data["selection"]=[summary[k] for k in ("mean_selected","mean_selected_l0","uncovered_frames")]+[
            metric(frames,k) for k in ("preview","refresh")]+[
            metric(frames,k) if label.startswith("cu") else "—" for k in ("d2h","h2d")]
    # Input and script ticks count completed Presents. CSV labels the
    # closing Present. Keep the older diagnostic windows for reproducibility.
    windows=[(56,165),(55,164)] if label.endswith(("height","voxel")) else [(136,165),(251,280),(135,164),(250,279)]
    return dict(all=summary,trailing=data["trailing"],alignment_ns=data["alignment_ns"],fence_joins=sum(s["joins"] for s in data["steps"]),
                nested_calls=sum(s["nested"] for s in data["steps"]),
                windows={f"{lo}-{hi}":stats([f for f in frames if lo<=f["frame"]<=hi]) for lo,hi in windows})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("routes",nargs="+",choices=["travel","height","voxel"])
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    for route in args.routes:
        page=Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
        data,summary={},{}
        travel=route=="travel"
        for arm in ("cu","dx"):
            folder=args.source/(arm+"-nsys-"+route)
            data[arm],scene=capture(folder,390 if travel else 300,arm=="cu")
            data[arm]["budget"]=str(scene["voxelWorld"]["meshCacheBudgetMB"])+" MiB scene mesh"
            if arm=="cu": first_scene=scene
            else: assert scene==first_scene
            summary[arm]=analyze(data[arm],args.output,arm+"-"+route)
        assert data["cu"]["gpu"]==data["dx"]["gpu"]
        assert data["cu"]["route"]==data["dx"]["route"]
        assert data["cu"]["route"][3:5]==["960","540"]
        page=page.replace("@@TITLE@@","Camera streaming" if travel else f"Continuous {route} sculpt")
        page=page.replace("@@ROUTE@@","Camera cuts after Presents 135 and 250." if travel else
                          "Held inputs 55–164. See intervals ending at Presents 56–165.")
        payload=gzip.compress(json.dumps(data,separators=(",",":")).encode(),mtime=0)
        dest=args.output/(route+".html")
        dest.write_text(page.replace("@@GZIP@@",base64.b64encode(payload).decode()),encoding="utf-8")
        (args.output/(route+".json")).write_text(json.dumps(summary,indent=2),encoding="utf-8")
        if args.check:
            subprocess.run(["node",str(Path(__file__).with_name("test_wave5_gantt.cjs")),str(dest)],check=True)
        print(dest)


if __name__=="__main__":
    main()
