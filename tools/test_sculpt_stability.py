"""Run under isolith_slot.ps1 benchmark. Use a fresh --out for each comparison."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from analyze_wave41 import records
from check_wave5_sculpt import audit
from audit_sculpt_geometry import audit as geometry
from test_clay import CAMERAS, snapshot


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pressure_copy(scene, out):
    target = out / "pressure" / scene.name
    if not target.exists():
        target.parent.mkdir(exist_ok=True)
        doc = json.loads(scene.read_text(encoding="utf-8-sig"))
        doc["voxelWorld"]["meshCacheBudgetMB"] = 384
        shutil.copytree(scene.with_suffix(".layers"), target.with_suffix(".layers"))
        if scene.with_suffix(".w6.json").exists():
            for asset in (scene.with_suffix(".w6.json"), scene.parent / "Mountain.w6f"):
                shutil.copyfile(asset, target.parent / asset.name)
        write(target, doc)
    if snapshot(target) != snapshot(scene):
        raise ValueError("Pressure fixture differs from source")
    return target


def coverage(folder, press):
    with (folder/"analysis/frames.csv").open(newline="") as stream:
        frames = list(csv.DictReader(stream))
    draw, previous, stable, active = set(), set(), 0, False
    with (folder/"events.csv").open(newline="") as stream:
        n = 0
        for row in csv.reader(stream):
            event = row[1]
            if event == "draw":
                draw.add(tuple(row[2:6]))
            if event in ("add","evict","densityAdd","densityEvict","refresh","publish","estimateReject"):
                active = True
            if event == "present":
                quiet = draw and draw == previous and not active and frames[n]["holes"] == "0"
                stable = stable+1 if quiet else 0
                previous, draw, active = draw, set(), False
                n += 1
                if n == press:
                    break
    held = frames[press:press+110]
    return dict(stable=stable, lod0=max(int(f["lod0"]) for f in held),
                held_holes=sum(int(f["holes"] or 0)>0 for f in held), last_holes=frames[-1]["holes"])


def check(folder, case, backend, phase, press, trace):
    data = (folder/"engine.log").read_text(errors="replace")
    fail = []
    def require(ok, reason):
        if not ok:
            fail.append(reason)
    require("Frame limit reached" in data and not re.search(
        r"\[error\]|overflow [1-9]|broken chains [1-9]|ok=false",data), "editor")
    limits = re.findall(r"DX12 mesh .*?effective (\d+) MiB" if backend=="dx" else
                        r"Geometry cache ON: \d+ vertices per buffer at (\d+) MiB", data)
    require(limits and int(limits[-1])*(1 if backend=="dx" else 2)==(384 if phase=="pressure" else 1024), "budget")
    gestures = [r["event"] for r in records(data,"SculptGesture")]
    previews = records(data,"SculptPreview")
    frames = [int(r["input_frame"])-press for r in previews]
    gaps = [int(r["input_frame"])-press for r in records(data,"SculptGap")]
    ids = sorted({r.get("stroke") for r in previews})
    cells = sorted({r["center_key"] for r in previews})
    smooth = [r for r in previews if r.get("tool")=="smooth"]
    changes = sum(int(r["fine"])>0 for r in smooth)
    commits = len(records(data,"SculptCommit"))
    states = records(data,"StrokeState")
    history = re.findall(r"\[Sculpt\] (Undone|Redone)",data)
    empty = case in ("pending-click","escape","idle")
    expected = 0 if empty else 2 if case=="double" else 1
    require(commits==expected, "commit count")
    require(history==([] if empty else ["Undone","Redone"]), "history")
    require(gestures==([] if case=="idle" else ["press","cancel"] if case=="escape" else
                       ["press","release"]*(2 if case=="double" else 1)), "gesture ownership")
    require(len(states)==4, "state checkpoints")
    if len(states)==4:
        start, _, undo, redo = states
        if empty:
            require(start["generation"]==redo["generation"] and start["pages"]==redo["pages"], "aborted edit")
        elif case!="double":
            require(start["pages"]==undo["pages"] and int(redo["generation"])==int(start["generation"])+3,
                    "single undo restoration and redo")
    loss = case in ("vista","mixed","release","escape","outside","outside-release","moving","docked","live","hit","height","cut")
    held = 76 if case in ("release","outside-release") else 75 if case=="escape" else 110
    lost = list(range(73,min(78,held))) if loss else []
    if case=="pending":
        lost = list(range(5))
    if case in ("idle","pending-click","click","burst","double"):
        expected_frames = {"idle":[],"pending-click":[],"click":[0],"burst":[0],"double":[0,*range(2,12)]}[case]
        if case=="pending-click":
            lost=[0]
    else:
        expected_frames = [i for i in range(held) if i not in lost]
    require(frames==expected_frames, "preview sequence")
    revisions=[int(r["revision"]) for r in previews]
    require(all(b>a for a,b in zip(revisions,revisions[1:])), "revision order")
    terminals=records(data,"SculptTerminal")
    require(len(terminals)==gestures.count("press") and len({r["stroke"] for r in terminals})==len(terminals),
            "terminal count")
    require(sum(r["reason"]=="commit" for r in terminals)==commits, "terminal disposition")
    if case=="escape":
        require(any(r["reason"]=="cancel" for r in terminals), "escape rollback")
    require(gaps==lost, "suspension sequence")
    require(not previews or len(ids)==(2 if case=="double" else 1), "stroke identity")
    if case in ("mixed","docked","moving","live","hit","cut","height","outside","pending","navigation","focus","release","outside-release","escape"):
        require(len(cells)>1, "boundary crossing")
        require([int(r["input_frame"])-press for r in smooth] ==
                [i for i in expected_frames if 32<=i<55 or 85<=i<95], "temporary Smooth")
        require(changes>0, "Smooth changed no pages")
        require(all(r.get("tool")==("other" if case=="height" else "clay") for r in previews
                    if r.get("tool")!="smooth"), "restore tool")
    if case in ("ridge","far"):
        require(changes>0 and len(smooth)==33,"temporary Smooth on new geometry")
    if case in ("direct","shift"):
        require(len(smooth)==110 and changes>0,"effective Smooth")
    if case=="vista":
        radii=[float(r["radius"]) for r in previews]
        require(radii and max(radii)>radii[0] and len(cells)>1,"live radius and motion")
    if case=="ridge":
        require(any(c.split(",")[1]=="25" for c in cells),"new vertical owner")
    if case=="cut":
        y=[int(r["center_key"].split(",")[1]) for r in previews]
        require(y and y[0]==y[-1]==24 and 25 in y,"build into empty owner and cut back")
        require(any(r.get("invert")=="true" for r in previews),"cut")
    report = dict(gestures=gestures, commits=commits, history=history, checkpoints=states,
                  previews=len(frames), stroke_ids=ids, cells=cells, gaps=gaps, smooth=len(smooth),
                  smooth_changes=changes, normals=len({r.get("normal") for r in previews}), failures=fail)
    if case in ("mixed","hit"):
        require(report["normals"]==1,"locked orientation changed")
    if case in ("mixed","hit","live") and "[ClayReplay] alpha=Strata " in data:
        require(all(r.get("normal")!="0,0,0" for r in previews), "empty projected normal")
    if case=="focus":
        require(any(r["focus"]=="false" and r["lmb"]=="true" and int(r["frame"])==press
                    for r in records(data,"SculptPress")), "focus acquisition")
    if case=="live":
        require(report["normals"]>1,"live normal")
    if case in ("mixed","idle","moving","cut","ridge","far","vista","direct"):
        if previews and commits==1:
            metrics=audit(folder,folder/"analysis",press)
            report["latency"]=metrics
            require(metrics["retained_gate"],"retained slots")
            require(metrics["published_by_next_present"]==len(frames),"publication deadline")
            require(metrics["changed_center_before_release"],"matching drawn center")
            report.update(coverage(folder,press))
            if phase!="cold":
                require(report["stable"]>=60,"unsettled start")
            if phase=="pressure":
                require(report["lod0"]==0,"fine pages selected")
            require(report["last_holes"]=="0","coverage after drain")
        if trace:
            g=geometry(folder/"events.csv")
            write(folder/"geometry.json",g)
            if case=="far":
                require(g["interests"], "no spatial interest")
            require(not (g["lost"] or g["queued"] or g["stale_submissions"] or g["install_regressions"]), "geometry drain")
    return report


def run(args, token):
    backend,name,phase,case = token.split("-" ,3)
    binary = "EditorCuda.exe" if backend=="cu" else "EditorDx12.exe"
    package = args.packages and args.packages/("Portable" if backend=="cu" else "DX12")
    work = (package or args.root).resolve()
    if backend not in ("cu","dx") or phase not in ("cold","warm","pressure"):
        raise ValueError(f"Unknown backend or cache state in {token}")
    exe = (work/binary if package else work/"out"/("dual" if backend=="cu" else "native")/"src/editor"/binary)
    scene = ((work/"assets/scenes" if package else args.scenes) /
             ("MountainVirtual.scene" if name=="Mountain" else "Canyon.scene")).resolve(strict=True)
    if phase=="pressure":
        scene = pressure_copy(scene,args.out)
    folder = args.out/token
    profile = folder/"profile"
    profile.mkdir(parents=True)
    press = 55 if phase=="cold" else args.warm
    x,y,z,pitch,pivot,radius = CAMERAS[name]
    # Tile (119,128) peaks at 487.881 m, just below the next empty
    # vertical owner at 488.28125 m. Far starts with a coarser camera root.
    if case in ("ridge","cut"):
        x,y,z,pitch,pivot,radius = -166.0156,517,4.94,1.45,30,10
    if case=="cut":
        # The surface here starts 0.6 m below the y=25 owner. The
        # shorter additive pass must cross it before inversion at tick 55.
        z=-1.5
    if case=="far":
        x,y,z,pitch,pivot,radius = 0,594,-106,.55,125,10
    mask = 8 if case in ("hit","live") or (name=="Mountain" and case!="idle") else 0
    cmd = [exe,"--no-splash","--scene",scene,"--headless-size",960,540,"--headless-camera",x,y,z,
           "--headless-pitch",pitch,"--headless-pivot",pivot,"--exercise-clay",mask,radius,
           "--exercise-stroke",case,"--sculpt-start",press,"--exit-after-frame",press+260]
    if case in ("moving","vista"):
        cmd.append("--sculpt-travel")
    if case=="direct" and phase=="warm":
        cmd.append("--stationary-sculpt")
    if args.save and case in ("mixed","ridge","far","cut"):
        cmd += ["--save-scene",folder/"after.scene","--save-after",press+242]
    if not args.no_capture:
        cmd += ["--capture-dir",folder]
    trace = args.decisions and case in ("vista","direct","mixed","idle","cut","moving","ridge","far")
    settings=dict(APPDATA=str(profile),LOCALAPPDATA=str(profile),ISOLITH_ADAPTIVE="1",
                  ISOLITH_DECISIONS=str(int(trace)),ISOLITH_TRACE_INPUT="1",ISOLITH_PAGE_TRACE=str(folder/"events.csv"))
    if case=="vista":
        settings["ISOLITH_VISTA_LOSS_AT"]=str(press+73)
    if case in ("pending","pending-click"):
        settings["ISOLITH_PENDING_PICKS"]="5"
    env={k:v for k,v in os.environ.items() if not k.startswith("ISOLITH_")}
    env.update(settings)
    rev=(json.loads((work/"config/wave6.json").read_text(encoding="utf-8-sig"))["revision"] if package else
         subprocess.check_output(["git","rev-parse","HEAD"],cwd=work,text=True).strip())
    cmd=list(map(str,cmd))
    write(folder/"run.json",dict(revision=rev,args=cmd,cwd=str(work),env=settings,keymap="factory (fresh profile)",
          binary=digest(exe),scene=digest(scene),terrain=snapshot(scene),backend=backend))
    start=time.time()
    with (folder/"output.txt").open("wb") as stream:
        result=subprocess.run(cmd,cwd=work,env=env,stdout=stream,stderr=stream,timeout=300)
    log=work/"logs/engine.log"
    if log.stat().st_mtime<start-1:
        raise RuntimeError("no fresh log")
    shutil.copyfile(log,folder/"engine.log")
    if result.returncode:
        raise RuntimeError(f"editor exit {result.returncode:#x}")
    report=check(folder,case,backend,phase,press,trace)
    manifest=json.loads((folder/"run.json").read_text())
    if snapshot(scene)!=manifest["terrain"] or digest(scene)!=manifest["scene"]:
        report["failures"].append("source mutated")
    if not args.no_capture and not all((folder/f"frame-{press+i}.png").exists() for i in (0,32,55,153,198,260)):
        report["failures"].append("missing captures")
    if args.save and case in ("mixed","ridge","far","cut") and not (folder/"after.scene").is_file():
        report["failures"].append("save")
    if case in ("direct","shift"):
        journal, = profile.glob("ISOLITH/Recovery/*/terrain.vta")
        report["journal"]=digest(journal)
        pair="shift" if case=="direct" else "direct"
        other=args.out/f"{backend}-{name}-{phase}-{pair}"/"verdict.json"
        if other.exists() and json.loads(other.read_text())["journal"]!=report["journal"]:
            report["failures"].append("direct and Shift terrain differ")
    write(folder/"verdict.json",report)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--scenes",type=Path,default=Path("../fixture"))
    parser.add_argument("--packages",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--warm",type=int,default=420)
    parser.add_argument("--save",action="store_true")
    parser.add_argument("--decisions",action="store_true")
    parser.add_argument("--no-capture",action="store_true")
    parser.add_argument("cases",nargs="*",help="e.g. dx-Canyon-cold-mixed")
    args=parser.parse_args()
    args.out=args.out.resolve()
    args.out.mkdir(parents=True)
    results={}
    for token in args.cases or [f"{b}-{s}-{p}-mixed" for p in ("cold","warm","pressure")
                               for s in CAMERAS for b in ("dx","cu")]:
        try:
            r=run(args,token)
            results[token]=r["failures"]
            print(token,r["previews"],r["smooth_changes"],r.get("stable"),r.get("lod0"),results[token],flush=True)
        except Exception as exc:
            results[token]=[repr(exc)]
            print(token,exc,flush=True)
        write(args.out/"results.json",results)
    raise SystemExit(int(any(results.values())))
