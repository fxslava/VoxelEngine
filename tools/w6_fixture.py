"""Run controlled crystal and mixed-layer fixtures in the two actual editors."""
from pathlib import Path
import argparse, csv, hashlib, json, os, shutil, subprocess
from PIL import Image, ImageStat

def fixture(mode, args, folder, lod, components, surface):
    backend = "cuda" if mode == "cu" else "dx12"
    work = Path.cwd()
    binary = work / f"out/w4-{mode}/src/editor/EditorApp.exe"
    src = args.canyon.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(LOCALAPPDATA=str(folder/"profile"), ISOLITH_MATERIALS="1",
               ISOLITH_MATERIAL_DUMP=str(folder/"samples.bin"),
               ISOLITH_MATERIAL_TRACE=str(folder/"materials.csv"),
               ISOLITH_MATERIAL_LOD=str(lod), ISOLITH_MATERIAL_COMPONENTS=str(components),
               ISOLITH_MATERIAL_FIELD=str(args.field.resolve()) if surface else "",
               ISOLITH_MATERIAL_FREEZE=str(args.frames-36), ISOLITH_ADAPTIVE="1")
    cmd=[binary,"--backend",backend,"--scene",src,"--headless-size",960,540,
         "--headless-camera",-90,700,-260,"--headless-pitch",1.20,"--headless-pivot",54,
         "--exit-after-frame",args.frames,"--capture-dir",folder]
    cmd=list(map(str,cmd))
    (folder/"run.json").write_text(json.dumps(dict(command=cmd,env={k:v for k,v in env.items() if k.startswith("ISOLITH_")}),indent=2))
    with (folder/"backend.txt").open("wb") as err:
        proc=subprocess.run(cmd,env=env,stderr=err,timeout=150,creationflags=subprocess.CREATE_NO_WINDOW)
    shutil.copyfile("logs/engine.log",folder/"engine.log")
    if proc.returncode: raise RuntimeError(f"Editor failed {proc.returncode}, see {folder}")
    with (folder/"materials.csv").open() as f:
        rows=sorted(csv.DictReader(f),key=lambda r:int(r["frame"]))
    if not rows or not any(int(r["generated"]) for r in rows): raise RuntimeError("No generation")
    if not (folder/"samples.bin").stat().st_size: raise RuntimeError("No readback")
    if not all(int(r["active"]) and not int(r["generated"]) for r in rows[-30:]): raise RuntimeError("Freeze failed")
    with Image.open(folder/f"frame-{args.frames}.png") as im:
        if max(ImageStat.Stat(im.convert("RGB")).stddev)<2: raise RuntimeError("Empty frame")
    print(folder.name,len(rows),rows[-1],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("canyon",type=Path)
    p.add_argument("field",type=Path)
    p.add_argument("--modes",nargs="+",default=["dx","cu"])
    p.add_argument("--frames",type=int,default=180)
    p.add_argument("--quick",action="store_true")
    args=p.parse_args()
    for mode in args.modes:
        for lod,components,surface in [(5,32,False),(6,256,True),(7,32,True)]:
            fixture(mode,args,args.out.resolve()/f"{mode}-{lod}",lod,components,surface)
            if args.quick: break

