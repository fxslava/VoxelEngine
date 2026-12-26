"""Serial editor benchmarks. Keep raw logs, arguments, journals and both framebuffer captures."""
from pathlib import Path
import argparse
import os
import shutil
import json
import subprocess
import sys
import time
import re

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("out",type=Path)
parser.add_argument("scene",type=Path,help="Wave 4 Canyon snapshot")
parser.add_argument("cases",nargs="+")
parser.add_argument("--baseline",type=Path,help="Instrumented Wave 4 tree")
parser.add_argument("--packages",type=Path)
parser.add_argument("--recovery",type=Path,help="Fresh isolated recovery directory per case, optionally on another volume")
parser.add_argument("--wave5",action="store_true",help="Stationary live input, scene mesh budget and preview gates")
parser.add_argument("--nsys",type=Path,help="Nsight Systems executable. Capture individual GPU workloads.")
parser.add_argument("--decisions",action="store_true")
parser.add_argument("--mesh",type=int,default=384)
args = parser.parse_args()
out = args.out.resolve()
out.mkdir(parents=True,exist_ok=True)
original=args.scene.resolve()
low=out/"pressure.scene"
if not low.exists():
    content=json.loads(original.read_text(encoding="utf-8-sig"))
    content["voxelWorld"]["meshCacheBudgetMB"]=args.mesh
    shutil.copytree(original.with_suffix(".layers"),low.with_suffix(".layers"))
    low.write_text(json.dumps(content))
    (out/"travel.json").write_text(json.dumps([
        dict(op="teleport",atFrame=135,eye=[96,556,-48]),
        dict(op="teleport",atFrame=250,eye=[0,556,-48])]))
    (out/"history.json").write_text(json.dumps([
        dict(op="undo",atFrame=90),dict(op="redo",atFrame=180)]))


if json.loads(low.read_text())["voxelWorld"]["meshCacheBudgetMB"]!=args.mesh:
    raise ValueError("Use a fresh output directory for another budget")

def run(case):
    backend,variant,task=case.split("-",2)
    dx=backend=="dx"
    capture=variant not in ("timed","ssd","profile","nsys","decisions","baseline")
    before=variant in ("before","baseline")
    working=args.baseline.resolve() if before else root
    build="w4-dx" if dx else "w4-cu"
    app=working/"out"/build/"src/editor/EditorApp.exe"
    if args.packages and variant=="package":
        working=args.packages.resolve()/("DX12" if dx else "Portable")
        app=working/"EditorApp.exe"
    d=out/case
    d.mkdir()
    scene=low if args.wave5 or task in ("travel","moving","moving-control") else original
    frames=390 if task=="travel" else 300
    extra=[]
    eye=["0","556","-48","--headless-pitch","0.55","--headless-pivot","54"]
    if task=="rapid":
        script=d/"rapid.json"
        script.write_text(json.dumps([dict(op="teleport",atFrame=70+3*i,
            eye=[(i*32)%512-256,556,-48]) for i in range(50)]+[dict(op="teleport",atFrame=222,eye=[0,556,-48])]))
        extra=["--terrain-script",script]
    elif task=="travel":
        extra=["--terrain-script",out/"travel.json"]
    elif task=="short":
        extra=["--exercise-sculpt"]
    elif task in ("height","voxel","cancel-height","cancel-voxel","moving","moving-control"):
        if task!="moving-control":
            extra=["--exercise-sculpt-live",task if task!="moving" else "height"]
        if task in ("moving","moving-control"): extra+=["--sculpt-travel"]
        if capture and task in ("height","voxel","cancel-height","cancel-voxel"):
            extra+=["--save-scene",d/"edited.scene","--save-after","210"]
    elif task.startswith("history-"):
        scene=out/(("cu" if dx else "dx")+"-"+variant+"-"+task[8:])/"edited.scene"
        extra=["--terrain-script",out/"history.json","--save-scene",d/"edited.scene","--save-after","240"]
    elif task in ("mountain","legacy"):
        scene=working/"assets/scenes"/("Mountain.scene" if task=="legacy" else "MountainVirtual.scene")
        if not scene.exists() and task=="mountain": scene=out.parent/"mountain/MountainVirtual.scene"
        eye=["0","240","-800","--headless-pitch","0.35","--headless-pivot","840"]
    elif task!="control":
        raise ValueError(case)
    if args.wave5 and not before and "--exercise-sculpt-live" in extra:
        extra+=["--stationary-sculpt"]
    recovery=args.recovery.resolve()/case if args.recovery else d/"session"
    recovery.mkdir(parents=True)
    (d/"recovery.txt").write_text(str(recovery))
    env=dict(os.environ,LOCALAPPDATA=str(recovery),ISOLITH_PAGE_TRACE=str(d/"events.csv"),
             ISOLITH_ADAPTIVE="0" if variant=="fixed" else "1")
    cmd=list(map(str,[app,"--backend","dx12" if dx else "cuda","--scene",scene,
        "--headless-size",960,540,"--exit-after-frame",frames,*(["--capture-dir",d] if capture else []),
        "--headless-camera",*eye,*([] if task in ("mountain","legacy") else ["--show-sculpt"]),*extra]))
    if args.decisions: env["ISOLITH_DECISIONS"]="1"
    if args.nsys:
        impl=app.with_name("EditorDx12.exe" if dx else "EditorCuda.exe")
        cmd=[str(args.nsys),"profile","--sample=none","--trace=dx12,cuda","--dx12-wait-calls=true",
             "--export=sqlite","-o",str(d/"cap"),str(impl),*cmd[3:]]
    if args.wave5 and before:
        # Keep prior packages and their existing logs intact.
        working=d/"work"
        working.mkdir()
        (working/"engineConfig.json").write_text(json.dumps({"voxelMemory":{"meshPoolMB":args.mesh//2}}))
        shutil.copytree(root/"assets/branding",working/"assets/branding")
        # Content discovery begins at the module path. Isolate that too.
        shutil.copytree(app.parent,working,dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("*.pdb","CMakeFiles","*.cmake"))
        cmd[0]=str(working/app.name)
    (d/"args.json").write_text(json.dumps(cmd,indent=2))
    t=time.time()
    with (d/"backend.txt").open("w") as err,(d/"stdout.txt").open("w") as stdout:
        code=subprocess.run(cmd,cwd=working,env=env,stderr=err,stdout=stdout,
                            creationflags=subprocess.CREATE_NO_WINDOW,timeout=240).returncode
    log=working/"logs/engine.log"
    if log.stat().st_mtime < t-1: raise RuntimeError("Missing new log")
    shutil.copyfile(log,d/"engine.log")
    text=(d/"engine.log").read_text(encoding="utf8",errors="replace")
    selection=(d/"backend.txt").read_text()
    if args.nsys:
        if not (d/"cap.sqlite").exists() or ("DX12 geometry" if dx else "PingPongMeshCache") not in text:
            raise RuntimeError("Missing GPU capture or wrong backend")
        selection="DX12 Compute" if dx else "CUDA"
    if code or ("DX12 Compute" if dx else "CUDA") not in selection or "retrying" in selection:
        raise RuntimeError(f"Launcher failed {code} {selection}")
    if args.wave5 and task not in ("legacy","mountain"):
        limits=re.findall(r"DX12 mesh .*?effective (\d+) MiB" if dx else
                          r"Geometry cache ON: \d+ vertices per buffer at (\d+) MiB",text)
        if not limits or int(limits[-1])*(1 if dx else 2)!=args.mesh:
            raise RuntimeError(f"Unmatched mesh allocation {limits}")
    if (capture and not (d/f"frame-{frames}.png").exists()) or re.search(r"\[error\]|overflow [1-9]|broken chains [1-9]|ok=false",text):
        raise RuntimeError("Runtime or capture failure")
    if task!="legacy" and ("Frame limit reached" not in text or not (d/"events.csv").exists()):
        raise RuntimeError("Missing trace or incomplete run")
    if "--save-scene" in extra and not (d/"edited.scene").exists(): raise RuntimeError("Missing save")
    if "--exercise-sculpt-live" in extra:
        if text.count("[SculptPreview]")<2: raise RuntimeError("Missing incremental previews")
        if task.startswith("cancel"):
            if "[SculptCommit]" in text or "[Sculpt] Cancelled" not in text: raise RuntimeError("Cancel failed")
        elif "[SculptCommit]" not in text:
            raise RuntimeError("Missing commit")
        if args.wave5 and not before and task in ("height","voxel"):
            frames_hit=list(map(int,re.findall(r"SculptPreview\].*?input_frame=(\d+)",text)))
            if frames_hit!=list(range(55,165)):
                raise RuntimeError(f"stationary publication frames {len(frames_hit)}/110")
    if "--terrain-script" in extra and text.count("ok=true")<2: raise RuntimeError("Incomplete script")
    if task.startswith("cancel-"):
        def snapshot(path):
            return json.loads(path.read_text(encoding="utf-8-sig"))["voxelSnapshot"]
        if snapshot(scene)["files"]!=snapshot(d/"edited.scene")["files"]:
            raise RuntimeError("Cancellation changed durable payload")
    if task.startswith("history-"):
        history=[int(x) for x in re.findall(r"TerrainScript\] \d+ (?:undo|redo) ok=true .*?revision (\d+)",text)]
        if history!=[3,4]: raise RuntimeError(f"History sequence {history}")
    return code


failed=[]
for case in args.cases:
    try:
        run(case)
        print("PASS",case,flush=True)
    except Exception as e:
        print("FAIL",case,e,flush=True)
        failed.append(case)
sys.exit(bool(failed))
