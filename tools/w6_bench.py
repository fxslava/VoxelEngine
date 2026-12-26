"""Run serial ISOLITH Wave 6 editor experiments, preserving raw evidence."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from PIL import Image, ImageChops, ImageStat

ARMS = {"cu": ("Portable", "cuda", "EditorCuda.exe", "CUDA"),
        "dx": ("DX12", "dx12", "EditorDx12.exe", "DX12 Compute")}
VIEWS = "shaded base roughness gradient microheight metallic ao coat coatrough emission transmission latent active misses normals lod".split()
POSES = {"ridge": [28, 406, -564, .62, 395], "overview": [34, 688, -687, .85, 870], "far": [92, 378, -940, .36, 670], "mid": [92, 243, -570, .21, 280],
         "close": [92, 188, -308, .18, 15], "detail": [92, 186, -298, .18, 5]}
CASES = list(POSES) + VIEWS + "off on cut reopen travel gain freeze lod5 lod6 lod7 height voxel".split()
FIELDS = "frame requested active hits generated pending misses gpu_us latent_bytes decoded_bytes index_bytes scratch_bytes traffic_bytes feedback_overflow".split()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stats(values):
    a = sorted(values)
    if a:
        return dict(n=len(a), mean=round(sum(a)/len(a), 4), peak=a[-1],
                    **{f"p{p}": a[math.ceil(p*len(a)/100)-1] for p in (50, 95, 99)})


def read_geometry(path):
    rows, seen, prior, last = [], set(), set(), None
    turnover, holes, transitions = 0, None, 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        if next(reader) != "us,event,lod,x,y,z,slot,revision".split(","):
            raise ValueError("Invalid page trace header")
        for t, event, lod, x, y, z, slot, revision in reader:
            if event == "draw":
                seen.add((int(lod), int(x), int(y), int(z)))
            elif event == "coverage":
                holes = (holes or 0)+int(revision)
            elif event in ("add", "evict", "densityAdd", "densityEvict", "refresh", "publish"):
                turnover += 1
            elif event == "present":
                # Count changed finer regions overlapping an ancestor in the other set.
                transitions = sum(any((l+d, x>>d, y>>d, z>>d) in b for d in range(1,11-l))
                                  for a,b in ((seen,prior),(prior,seen)) for l,x,y,z in a-b)
                rows.append(dict(frame=len(rows)+1, dt=int(t)-last if last is not None else None,
                                 selected=len(seen), same=seen==prior, holes=holes, churn=turnover,
                                 transitions=transitions))
                prior, seen, last, turnover, holes = seen, set(), int(t), 0, None
    return rows


def analyze(folder, enabled, frames):
    g = read_geometry(folder/"events.csv")
    if len(g) < frames:
        raise ValueError(f"Only {len(g)} Present samples for {frames} frames")
    g = g[:frames]
    if enabled:
        with (folder/"materials.csv").open(newline="", encoding="utf-8-sig") as f:
            trace = list(csv.DictReader(f))
        if not trace or set(FIELDS)-trace[0].keys():
            raise ValueError("Missing material trace columns")
        for r in trace:
            m = {k: (float(r[k]) if k=="gpu_us" else int(r[k])) for k in FIELDS}
            if not math.isfinite(m["gpu_us"]) or any(v<0 for k,v in m.items() if k!="gpu_us"):
                raise ValueError("Invalid material counters")
            if (m["frame"]<1 or m["hits"]+m["misses"]!=m["requested"] or
                    m["generated"]+m["pending"]!=m["misses"] or
                    m["active"]*1024>m["decoded_bytes"]):
                raise ValueError("Invalid frame, cache accounting or decoded payload")
            if m["frame"]<=frames:
                row = g[m["frame"]-1]
                if "active" in row:
                    raise ValueError("Duplicate frame")
                row.update(m)
        if not any(r.get("generated",0) for r in g) or not any(r.get("active",0) for r in g):
            raise ValueError("No generation or residency observed")
    stable = 0
    for r in g:
        ok = r["selected"] and r["same"] and r["holes"]==0 and not r["churn"]
        if enabled:
            ok = ok and r.get("requested") and r["active"] and not (
                r["pending"] or r["misses"] or r["generated"] or r["feedback_overflow"]) and r["hits"]==r["requested"]
        stable = stable+1 if ok else 0
        r["stable"] = stable
    with (folder/"frames.csv").open("w", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in g for k in r)))
        writer.writeheader()
        writer.writerows(g)

    def report(rows):
        if not rows:
            return None
        dt = [r["dt"] for r in rows if r["dt"] is not None]
        first_covered = next((i for i,r in enumerate(rows) if r["holes"]==0 and r["selected"]),None)
        out = dict(first=rows[0]["frame"], last=rows[-1]["frame"], frame_us=stats(dt),
                   missing_coverage=sum(r["holes"] is None for r in rows),
                   hole_frames=sum(bool(r["holes"]) for r in rows),
                   holes_after_coverage=sum(bool(r["holes"]) for r in rows[first_covered:])
                       if first_covered is not None else None,
                   lod_transitions=sum(r["transitions"] for r in rows),
                   changed_draw_sets=sum(not r["same"] for r in rows[1:]))
        m = [r for r in rows if "active" in r]
        if m:
            demand=sum(r["requested"] for r in m)
            timed=[r for r in m if r["gpu_us"]>0]
            total=sum(r["gpu_us"] for r in timed)
            complete=bool(total and sum(r["generated"] for r in m)==sum(r["generated"] for r in timed))
            out.update(material_frames=len(m), cache_hit_rate=sum(r["hits"] for r in m)/demand if demand else None,
                       feedback_overflow=sum(r["feedback_overflow"] for r in m),
                       feedback_overflow_frames=sum(r["feedback_overflow"]>0 for r in m),
                       generated_bricks=sum(r["generated"] for r in m),
                       gpu_decode_us=stats(r["gpu_us"] for r in timed),
                       gpu_bricks_s=round(sum(r["generated"] for r in timed)*1e6/total,2) if complete else None,
                       traffic_bytes=sum(r["traffic_bytes"] for r in m),
                       miss_frames=sum(r["misses"]>0 for r in m),
                       miss_intervals_us=sum(r["dt"] or 0 for r in m if r["misses"]),
                       active_payload_fraction=stats(r["active"]*1024/r["decoded_bytes"]
                                                      for r in m if r["decoded_bytes"]),
                       **{k: stats(r[k] for r in m) for k in
                          "active requested misses pending latent_bytes decoded_bytes index_bytes scratch_bytes".split()})
        return out

    # Last fixed 60 frames after 60-frame uninterrupted stable pre-roll.
    warm = g[-60:] if stable>=120 and len(g)>=180 else []
    return dict(cold=report(g[:60]), full=report(g), stable_tail=stable,
                converged=bool(warm), warm=report(warm))


def terrain(case):
    if case=="travel":
        return [dict(op="teleport", atFrame=f, eye=eye)
                for f,eye in [(80,[92,260,-400]),(120,[92,235,-330]),(160,[-540,180,120]),
                              (220,[92,235,-330]),(275,POSES["mid"][:3])]]
    ray=dict(op="ray",origin=[92,185,-308],direction=[0,0,1],far=40)
    before=dict(ray,min=12,max=18)
    after=dict(ray,min=25,max=33)
    if case=="reopen":
        return [after]
    if case=="cut":
        return [before,dict(op="voxel", atFrame=95, dabs=[
            dict(tool="subtract",center=[92,185,z],radius=5,hardness=1,strength=1)
            for z in range(-295,-280,2)]), after,dict(op="undo",atFrame=155),before,
                dict(op="redo",atFrame=190),after]
    return []


def delta(a,b):
    with Image.open(a) as ia, Image.open(b) as ib:
        if ia.size!=ib.size:
            raise ValueError("Unmatched resolutions")
        d=ImageChops.difference(ia.convert("RGB"),ib.convert("RGB"))
        s=ImageStat.Stat(d)
        return dict(mae_rgb8=round(sum(s.mean)/3,5),peak=max(x[1] for x in s.extrema),
                    identical=d.getbbox() is None)


def run(args, arm, case):
    package,backend,impl,expected=ARMS[arm]
    work=args.release/package if args.release else Path(__file__).resolve().parents[1]
    app=(work if args.release else work/f"out/w4-{arm}/src/editor")/"EditorApp.exe"
    src=work/"assets/scenes"/(args.scene+".scene") if args.release else args.source
    if case=="reopen":
        src=args.out/f"{arm}-cut"/"Section.scene"
    folder=args.out/f"{arm}-{case}"
    folder.mkdir()
    doc=json.loads(src.read_text(encoding="utf-8-sig"))
    layer=src.with_suffix(".layers")/doc["voxelSnapshot"]["id"]/"terrain.vta"
    paths=[app,app.with_name(impl),src,layer]
    sidecar=src.with_suffix(".w6.json")
    field=args.field
    if sidecar.exists():
        paths.append(sidecar)
        rel=json.loads(sidecar.read_text(encoding="utf-8-sig")).get("field")
        if rel and not field:
            field=src.parent/rel
    if field:
        paths.append(field)
    hashes={p.name:digest(p) for p in paths}
    name=case if case in POSES else "close" if case in ("cut","reopen","voxel","height") else "mid"
    x,y,z,pitch,pivot=POSES[name]
    n=args.frames
    cmd=[app,"--backend",backend,"--scene",src,"--headless-size",*args.size,"--exit-after-frame",n,
         "--headless-camera",x,y,z,"--headless-pitch",pitch,"--headless-pivot",pivot]
    actions=terrain(case)
    if actions:
        write(folder/"terrain.json",actions)
        cmd+=["--terrain-script",folder/"terrain.json"]
    if case=="cut":
        cmd+=["--save-scene",folder/"Section.scene","--save-after",265]
    if case in ("height","voxel"):
        cmd+=["--exercise-sculpt-live",case,"--stationary-sculpt","--sculpt-start",85]
    capture=case not in ("off","on")
    if capture:
        cmd+=["--capture-dir",folder]
    cmd=list(map(str,cmd))
    settings=dict(ISOLITH_ADAPTIVE=1,ISOLITH_DECISIONS=0,ISOLITH_PAGE_TRACE=folder/"events.csv",
                  ISOLITH_MATERIALS=int(case!="off"),ISOLITH_MATERIAL_TRACE=folder/"materials.csv",
                  ISOLITH_MATERIAL_VIEW=VIEWS.index(case) if case in VIEWS else 0,
                  ISOLITH_MATERIAL_LOD=int(case[-1]) if case in ("lod5","lod6","lod7") else 5,
                  ISOLITH_MATERIAL_GAIN=.6 if case=="gain" else 1.)
    if args.dump:
        settings["ISOLITH_MATERIAL_DUMP"]=folder/"samples.bin"
    if args.field:
        settings["ISOLITH_MATERIAL_FIELD"]=args.field.resolve(strict=True)
    if case=="freeze":
        settings["ISOLITH_MATERIAL_FREEZE"]=n-80
    env={k:v for k,v in os.environ.items() if not k.startswith("ISOLITH_MATERIAL")}
    env.update({k:str(v) for k,v in settings.items()})
    env["LOCALAPPDATA"]=str(folder/"profile")
    (folder/"profile").mkdir()
    write(folder/"run.json",dict(command=cmd,work=str(work),env={k:env[k] for k in settings},sha256=hashes))
    start=time.time()
    with (folder/"backend.txt").open("wb") as err,(folder/"stdout.txt").open("wb") as stdout:
        result=subprocess.run(cmd,cwd=work,env=env,stderr=err,stdout=stdout,
                              creationflags=subprocess.CREATE_NO_WINDOW,timeout=300)
    log=work/"logs/engine.log"
    if log.stat().st_mtime<start-1:
        raise RuntimeError("Stale engine log")
    shutil.copyfile(log,folder/"engine.log")
    text=log.read_text(encoding="utf-8-sig",errors="replace")
    selection=(folder/"backend.txt").read_text(errors="replace")
    if result.returncode or f"[Backend] {expected} (forced)" not in selection or "retrying" in selection:
        raise RuntimeError(f"Backend failed {result.returncode} {selection}")
    if "Frame limit reached" not in text or re.search(r"\[error\]|overflow [1-9]|broken chains [1-9]|ok=false",text):
        raise RuntimeError("Editor failure, inspect engine.log")
    if case!="off" and field and not re.search(r"\[Materials\] Scene .*? field '[^']+'",text):
        raise RuntimeError("Missing material source in editor log")
    if actions and len(re.findall(r"\[TerrainScript\] \d+ \w+ ok=true",text))!=len(actions):
        raise RuntimeError("Incomplete terrain command sequence")
    if any(digest(p)!=hashes[p.name] for p in paths):
        raise RuntimeError("Inputs changed")
    if case=="cut" and not (folder/"Section.scene").is_file():
        raise RuntimeError("Missing saved cut")
    out=analyze(folder,case!="off",n)
    out.update(capture_overhead=capture,pose=POSES[name])
    if capture:
        final=folder/f"frame-{n}.png"
        with Image.open(final) as im:
            out["size"]=im.size
            out["rgb_stddev"]=ImageStat.Stat(im.convert("RGB")).stddev
        if n>300:
            out["change_since_300"]=delta(folder/"frame-300.png",final)
        if case=="cut":
            out["change_since_85"]=delta(folder/"frame-85.png",final)
    if case=="freeze":
        with (folder/"frames.csv").open(newline="") as f:
            rows=list(csv.DictReader(f))
        out["freeze_verified"]=bool(out["converged"] and all(r["generated"]=="0" and
            r["misses"]=="0" and int(r["hits"])>0 for r in rows[-80:]))
    write(folder/"metrics.json",out)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    src=p.add_mutually_exclusive_group(required=True)
    src.add_argument("--release",type=Path)
    src.add_argument("--source",type=Path,help="Local build, absolute or relative scene path")
    p.add_argument("--dump",action="store_true",help="Include the first GPU job batch and its resident results")
    p.add_argument("--field",type=Path,help="Explicit latent field path")
    p.add_argument("--scene",default="MountainVirtual",help="Packaged scene stem")
    p.add_argument("--arms",choices=ARMS,nargs="+",default=list(ARMS))
    p.add_argument("--cases",choices=CASES,nargs="+",default="off on far mid close detail cut reopen".split())
    p.add_argument("--frames",type=int,default=420)
    p.add_argument("--size",type=int,nargs=2,default=(1280,720))
    args=p.parse_args()
    args.out=args.out.resolve()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.release:
        args.release=args.release.resolve()
    else:
        args.source=args.source.resolve()
    if args.frames<1:
        p.error("Expected a positive frame count")
    if args.frames<300 and set(args.cases)&{"cut","travel","freeze","height","voxel"}:
        p.error("Stress and cut cases require at least 300 frames")
    metrics={}
    errors={}
    compare={}
    for arm in args.arms:
        for case in args.cases:
            key=f"{arm}-{case}"
            try:
                print("Running",key,flush=True)
                m=metrics[key]=run(args,arm,case)
                print(key,"stable tail",m["stable_tail"],"warm",m["warm"] and m["warm"]["frame_us"],flush=True)
                for other in (f"cu-{case}",f"{arm}-mid",f"{arm}-cut"):
                    if other!=key and other in metrics and metrics[other]["pose"]==m["pose"] and all(
                            metrics[k]["capture_overhead"] for k in (key,other)):
                        compare[other+" vs "+key]=delta(*(args.out/k/f"frame-{args.frames}.png" for k in (other,key)))
            except Exception as exc:
                errors[key]=str(exc)
                print("FAIL",key,str(exc),flush=True)
            write(args.out/"summary.json",dict(metrics=metrics,errors=errors,comparisons=compare))
    raise SystemExit(int(bool(errors)))
