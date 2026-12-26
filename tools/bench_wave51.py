"""Serial Wave 5.1 EditorApp runs. Store exact commands, input identities and raw observations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from check_wave5_sculpt import audit

ROOT = Path(__file__).resolve().parents[1]
ARMS = {"cu": ("Portable", "cuda", "EditorCuda.exe"), "dx": ("DX12", "dx12", "EditorDx12.exe")}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")


def scene_file(src, folder, mib):
    doc=json.loads(src.read_text(encoding="utf-8-sig"))
    layer=Path(doc["voxelSnapshot"]["id"])/"terrain.vta"
    origin=src.with_suffix(".layers")/layer
    if doc["voxelWorld"]["meshCacheBudgetMB"] == mib:
        return src,origin
    target=folder/f"Canyon-{mib}.scene"
    snapshot=target.with_suffix(".layers")/layer
    doc["voxelWorld"]["meshCacheBudgetMB"]=mib
    if not target.exists():
        snapshot.parent.mkdir(parents=True)
        shutil.copyfile(origin,snapshot)
        write(target,doc)
    if json.loads(target.read_text())!=doc or digest(snapshot)!=digest(origin):
        raise RuntimeError("Scene or budget changed in an existing evidence folder")
    return target,snapshot


def run(args, name):
    arm, phase, brush = name.split("-")
    if phase not in ("cold","warm","pressure","cascade","moving","coarse") or brush not in ("height","voxel"):
        raise ValueError(name)
    package,backend,impl=ARMS[arm]
    work=args.release/package if args.release else ROOT
    app=(work if args.release else ROOT/f"out/w4-{arm}/src/editor")/"EditorApp.exe"
    src=work/"assets/scenes/Canyon.scene" if args.release else args.canyon
    mib=384 if phase in ("pressure","coarse") else 1024
    trace=phase in ("cascade","coarse")
    scene,layer=scene_file(src,args.out,mib)
    press=55 if phase in ("cold","moving") else args.warm
    folder=args.out/name
    folder.mkdir()
    cmd=list(map(str,[app,"--backend",backend,"--scene",scene,"--headless-size",960,540,
                      "--exit-after-frame",press+245,"--headless-camera",0,556,-48,
                      "--headless-pitch",0.55,"--headless-pivot",54,"--show-sculpt",
                      "--exercise-sculpt-live",brush,"--stationary-sculpt","--sculpt-start",press]))
    if phase=="moving":
        cmd.append("--sculpt-travel")
    hashes={p.name:digest(p) for p in (app,app.with_name(impl),scene,layer)}
    if args.release:
        for p in (app,app.with_name(impl)):
            build=ROOT/f"out/w4-{arm}/src/editor"/p.name
            if digest(build)!=hashes[p.name]:
                raise RuntimeError(f"Package differs from build {p}")
    write(folder/"args.json",cmd)
    write(folder/"run.json",dict(revision=args.rev, identities=hashes, input_tick=press,
          decisions=trace,backend=backend,mesh_mib=mib,phase=phase,working_directory=str(work)))
    env=dict(os.environ,ISOLITH_PAGE_TRACE=str(folder/"events.csv"),
             ISOLITH_DECISIONS="1" if trace else "0",ISOLITH_ADAPTIVE="1")
    # Only disposable per-run recovery scratch lives under this fresh directory.
    # No previous session, asset, evidence or working tree is a cleanup target.
    with tempfile.TemporaryDirectory(dir=folder,prefix="session-") as session:
        env["LOCALAPPDATA"]=session
        t=time.time()
        with (folder/"backend.txt").open("wb") as err,(folder/"stdout.txt").open("wb") as stdout:
            result=subprocess.run(cmd,cwd=work,env=env,stdout=stdout,stderr=err,
                                  creationflags=subprocess.CREATE_NO_WINDOW,timeout=240)
        log=work/"logs/engine.log"
        if log.stat().st_mtime < t-1:
            raise RuntimeError("Missing new engine log")
        shutil.copyfile(log,folder/"engine.log")
    text=(folder/"engine.log").read_text(encoding="utf-8",errors="replace")
    selection=(folder/"backend.txt").read_text(errors="replace")
    expected="DX12 Compute" if arm=="dx" else "CUDA"
    limits=re.findall(r"DX12 mesh .*?effective (\d+) MiB" if arm=="dx" else
                      r"Geometry cache ON: \d+ vertices per buffer at (\d+) MiB",text)
    if not limits or int(limits[-1])*(1 if arm=="dx" else 2)!=mib:
        raise RuntimeError("Effective mesh budget mismatch")
    if result.returncode or expected not in selection or "retrying" in selection or "Frame limit reached" not in text:
        raise RuntimeError(f"Editor failed {result.returncode} {selection}")
    if re.search(r"\[error\]|overflow [1-9]|broken chains [1-9]|ok=false",text):
        raise RuntimeError("Runtime error in log")
    out=folder/"analysis"
    result=audit(folder,out,press)
    print(name,result["published_by_next_present"],"on time",result["changed_center_present"],
          "exact",result["changed_input_to_inclusive_present_us"],flush=True)
    if not (result["deadline_gate"] and result["retained_gate"] and result["changed_center_before_release"]):
        raise RuntimeError("Incomplete publication, slot changes or no interactive center responses")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("cases",nargs="+")
    src=parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--release",type=Path)
    src.add_argument("--canyon",type=Path,help="Local test build only")
    parser.add_argument("--warm",type=int,default=420)
    args=parser.parse_args()
    args.out=args.out.resolve()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.release:
        args.release=args.release.resolve()
    else:
        args.canyon=args.canyon.resolve()
    args.rev=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    failed=[]
    for case in args.cases:
        try:
            run(args,case)
        except Exception as e:
            print("FAIL",case,e,flush=True)
            failed.append(case)
    raise SystemExit(int(bool(failed)))
