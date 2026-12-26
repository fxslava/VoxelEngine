"""Exercise the real packaged launchers with only Windows directories on PATH."""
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
from PIL import Image, ImageStat


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def check(root, out, package, launcher, arm, scene, frames):
    work=root/package
    installed=package=="Installer/portable"
    name=f"{work.parent.name if installed else package}-{launcher}-{arm}"
    case=out/name
    case.mkdir()
    cmd=[os.environ["COMSPEC"],"/d","/c",f"Launch{launcher}.cmd","--headless-size","960","540",
         "--exit-after-frame",str(frames),"--capture-dir",str(case)]
    if launcher in ("Canyon","Mountain"):
        cmd+=["--backend",arm]
    record=dict(package=package,scene=scene,cmd=cmd,launcher_sha256=sha(work/"EditorApp.exe"))
    win=os.environ["SystemRoot"]
    with tempfile.TemporaryDirectory(prefix="user-",dir=case) as local:
        env=dict(os.environ,LOCALAPPDATA=local,PATH=win+"\\System32;"+win)
        runtime=Path(local)/"ISOLITH/Editor" if installed else work
        start=time.time()
        with (case/"launcher.txt").open("wb") as stream:
            run=subprocess.run(cmd,cwd=work,env=env,stdout=stream,stderr=subprocess.STDOUT,
                               creationflags=subprocess.CREATE_NO_WINDOW,timeout=240)
        text=(case/"launcher.txt").read_text(errors="replace")
        record["exit"]=run.returncode
        if arm=="unavailable":
            if run.returncode!=3 or "CUDA unavailable" not in text:
                raise RuntimeError(f"Unexpected CUDA-only request result {run.returncode}")
            return record
        log=runtime/"logs/engine.log"
        if not log.exists() or log.stat().st_mtime<start-1:
            raise RuntimeError("No current engine log")
        shutil.copyfile(log,case/"engine.log")
        body=log.read_text(encoding="utf-8",errors="replace")
        engine="cuda" if "[Backend] CUDA" in text else "dx12" if "[Backend] DX12 Compute" in text else None
        if run.returncode or not engine or (arm!="auto" and arm!=engine) or "retrying" in text:
            raise RuntimeError(f"Backend selection or startup failed {run.returncode}")
        if "Frame limit reached" not in body or re.search(r"\[error\]|overflow [1-9]|broken chains [1-9]",body):
            raise RuntimeError("Rendering failed")
        if re.search(r"(?i)[a-z]:[\\/]ISOLITH(?:4|41|5|51)[\\/]",body) and not re.search(r"(?i)[a-z]:[\\/]ISOLITH51[\\/]",str(work)):
            raise RuntimeError("Unexpected temporary checkout in log")
        source=runtime/f"assets/scenes/{scene}.scene"
        payload=(work/"seed" if installed else work)/f"assets/scenes/{scene}.scene"
        if sha(source)!=sha(payload):
            raise RuntimeError("Scene seed mismatch")
        if scene!="Foundry":
            snap=json.loads(source.read_text(encoding="utf-8-sig"))["voxelSnapshot"]
            rel=Path(snap["id"])/"terrain.vta"
            if sha(source.with_suffix(".layers")/rel)!=sha(payload.with_suffix(".layers")/rel):
                raise RuntimeError("Layer seed mismatch")
            if "[Terrain]" not in body:
                raise RuntimeError("Terrain counters missing")
        image=case/f"frame-{frames}.png"
        with Image.open(image) as raw:
            deviation=max(ImageStat.Stat(raw.convert("RGB")).stddev)
            if raw.size!=(960,540) or deviation<=1:
                raise RuntimeError(f"Unexpected capture {raw.size}, deviation {deviation}")
        record.update(backend=engine,frame=frames,capture_sha256=sha(image),stddev=deviation,
                      scene_sha256=sha(source),executable_sha256=sha(work/("EditorCuda.exe" if engine=="cuda" else "EditorDx12.exe")))
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--seed-only",action="store_true")
    args=parser.parse_args()
    root=args.release.resolve()
    out=(args.out or root/"Logs"/"Launch").resolve()
    out.mkdir(parents=True)
    jobs=[("Installer/portable","CUDA","cuda","Foundry",85),("Installer/portable","Mountain","dx12","MountainVirtual",125)]
    if not args.seed_only:
        for folder,arm in [("Portable","cuda"),("DX12","dx12")]:
            jobs.extend([(folder,"Editor","auto","Foundry",85),(folder,arm.upper(),arm,"Foundry",85),
                         (folder,"Canyon",arm,"Canyon",300),(folder,"Mountain",arm,"MountainVirtual",300)])
        jobs.extend([("Portable","DX12","dx12","Foundry",85),("DX12","CUDA","unavailable","Foundry",1)])
    results=[]
    for job in jobs:
        try:
            row=check(root,out,*job)
            print("PASS",job,flush=True)
        except Exception as e:
            row=dict(failed=job,reason=str(e))
            print("FAIL",job,e,flush=True)
        results.append(row)
        (out/"launch.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    return int(any("failed" in row for row in results))


if __name__=="__main__":
    raise SystemExit(main())
