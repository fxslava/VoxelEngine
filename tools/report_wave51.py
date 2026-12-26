"""Replay the captured decisions and verify render-cache convergence independently of elapsed time."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import subprocess
from analyze_wave41 import dist, table


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def summary(folder, release):
    run=read(folder/"run.json")
    press=run["input_tick"]
    end=press+110
    out=folder/"analysis"
    result=read(out/"sculpt.json")
    if release:
        manifest=read(release/"build-manifest.json")
        package="Portable" if run["backend"]=="cuda" else "DX12"
        if run["revision"]!=manifest["commit"]:
            raise ValueError(f"{folder} mismatched build")
        for exe, values in manifest["packages"][package]["binaries"].items():
            if exe in ("EditorApp.exe", "EditorCuda.exe" if package=="Portable" else "EditorDx12.exe") and values["sha256"].lower()!=run["identities"][exe]:
                raise ValueError(exe)
    with (out/"frames.csv").open(newline="") as stream:
        frames=list(csv.DictReader(stream))
    with (out/"inputs.csv").open(newline="") as stream:
        inputs=list(csv.DictReader(stream))
    held=frames[press:end]
    if len(held)!=110 or len(inputs)!=110:
        raise ValueError("Incomplete held input")
    last=None
    draw=set()
    stable=0
    before=0
    activity=False
    n=1
    counts=defaultdict(Counter)
    identities=defaultdict(set)
    due={}
    latest={}
    retired=set()
    held_dirty=set()
    stale=set()
    with (folder/"events.csv").open(newline="") as stream:
        rows=csv.reader(stream)
        next(rows)
        for t,event,l,x,y,z,slot,revision in rows:
            if event=="present":
                if n<=press:
                    ok=draw and last==draw and not activity and frames[n-1]["holes"]=="0"
                    stable=stable+1 if ok else 0
                    if n==press:
                        before=len(draw)
                last,draw=draw,set()
                activity=False
                n+=1
                continue
            if event in ("add","evict","densityAdd","densityEvict","refresh","publish","estimateReject"):
                activity=True
            if event not in ("draw","dirty","dirtyNeed","add","evict","refresh","publish","estimateReject"):
                continue
            key=(int(l),int(x),int(y),int(z))
            v=int(revision)
            if event=="draw":
                draw.add(key)
            if press<n<=end:
                counts[key[0]][event]+=1
                identities[key[0],event].add(key)
                if event=="dirty":
                    held_dirty.add(key)
                if event=="dirtyNeed":
                    due[key]=max(due.get(key,0),v)
                    retired.discard(key)
                if event=="refresh" and key in due and v<due[key]:
                    stale.add(key)
            if event=="evict" and key in due:
                retired.add(key)
            if event in ("publish","add") and n>press:
                latest[key]=max(v,latest.get(key,0))
    if n-1!=len(frames):
        raise ValueError("Inconsistent Present count")
    missing={k for k,v in due.items() if latest.get(k,-1)<v and k not in retired}
    levels=[]
    for level in range(11):
        row={"lod":level}
        for e in ("draw","dirty","dirtyNeed","refresh","publish","estimateReject","add","evict"):
            row[e]=counts[level][e]
            row[e+"_keys"]=len(identities[level,e])
        for name,keys in (("pending_after_drain",missing),("retired",retired),
                          ("stale_submit",stale),("dormant",held_dirty-due.keys())):
            row[name]=sum(k[0]==level for k in keys)
        levels.append(row)
    table(out/"cascades.csv",levels)
    (out/"pending.json").write_text(json.dumps(sorted(missing)))
    quiet=stable>=60
    no_fine=not any(int(r["lod0"]) for r in frames[:end])
    ok=result["deadline_gate"] and result["retained_gate"] and result["changed_center_before_release"]>0
    ok=ok and not any(int(r["holes"]) for r in held)
    if run["phase"] not in ("cold","moving"):
        ok=ok and quiet
    if run["mesh_mib"]==384:
        ok=ok and no_fine
    if run["decisions"]:
        ok=ok and bool(due) and not missing and not stale and all(
            r["publish_keys"]>0 for r in levels if r["dirtyNeed_keys"]>0)
    row=dict(case=folder.name,revision=run["revision"],pass_checks=bool(ok),trace=run["decisions"],
             stable_before=stable,keys_before=before,converged=quiet,press=press,
             first_l0=next((int(r["frame"]) for r in frames if int(r["lod0"])),None),
             no_l0_through_hold=no_fine,
             l0_at_release=int(held[-1]["lod0"]),l0_at_end=int(frames[-1]["lod0"]),
             on_time=result["published_by_next_present"],changed=result["changed"],
             exact=result["changed_center_present"],inclusive=result["changed_inclusive_present"],
             before_release=result["inclusive_before_release"],gaps=sum(int(r["holes"])>0 for r in held),
             submitted=sum(int(r["refresh"]) for r in held),pending=len(missing),stale=len(stale))
    for label,times in (
        ("interval",dist(int(r["interval_us"]) for r in held)),
        ("publication",dist(int(r["preview_us"])-int(r["input_us"]) for r in inputs)),
        ("exact",result["changed_input_to_center_present_us"]),
        ("inclusive",result["changed_input_to_inclusive_present_us"])):
        for q in ("p50","p95","max"):
            row[f"{label}_{q}_ms"]=round(times[q]/1000,3) if times else None
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench",type=Path)
    parser.add_argument("--release",type=Path)
    args=parser.parse_args()
    if args.release:
        head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
        if head!=read(args.release/"build-manifest.json")["commit"]:
            raise ValueError("Package revision differs from HEAD")
    rows=[summary(p.parent,args.release) for p in sorted(args.bench.glob("*/run.json"))]
    if not rows:
        raise ValueError("No runs")
    table(args.bench/"summary.csv",rows)
    (args.bench/"summary.json").write_text(json.dumps(rows,indent=2)+"\n")
    for r in rows:
        print(r["case"],r["pass_checks"],r["stable_before"],r["first_l0"],r["exact"],
              r["inclusive_p50_ms"],r["inclusive_p95_ms"],r["pending"],r["stale"])
    return int(any(not r["pass_checks"] for r in rows))


if __name__=="__main__":
    raise SystemExit(main())
