"""Run from integration inside the benchmark lock, using a private baseline if supplied."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
from w9_run import run
from w13_pages import EYE

runtime=Path("out/dev/src/editor").resolve()


def preview(out, binary, detached):
    prefs=out.parent/(out.name+"-prefs")
    prefs.mkdir(parents=True)
    layout=("[Window][Material Preview]\nPos=488,163\nSize=610,522\nCollapsed=0\n\n"
            "[Isolith][Workspace]\nPanels=11110111000000000010\nProcedural=1 0 6 0 0 7\n"
            f"DetachedPreview={int(detached)}\n")
    (prefs/"material.ini").write_text(layout)
    os.environ.update(ISOLITH_DRED='1',ISOLITH_MATERIAL_STRESS="0")
    # Select the private ImGui layout used by viewport qualification, with
    # the scripted window resize sequence explicitly disabled.
    if detached:
        os.environ["ISOLITH_GEO_RESIZE_TEST"]="0"
    if not run(binary,out,"assets/scenes/Mountain.scene",65,EYE,shots=True,
               section_input="stress",prefs=prefs):
        raise RuntimeError(out)
    if not (out/"frame-65.png.ui.png").exists():
        raise RuntimeError("Missing material editor screenshot")
    if detached:
        import re
        log=(out/"engine.log").read_text(encoding="utf-8-sig",errors="replace")
        widths=re.findall(r"\[Material preview\].*width=(\d+)",log)
        if not widths or max(map(int,widths))<500:
            raise RuntimeError("Preview did not expand into the requested dock")


def spline(out):
    prefs=out/"prefs"
    prefs.mkdir(parents=True)
    env={k:v for k,v in os.environ.items() if not k.startswith("ISOLITH_")}
    env.update(APPDATA=str(prefs),LOCALAPPDATA=str(prefs),ISOLITH_DRED="1",ISOLITH_VSYNC="0",
               ISOLITH_ASSET_MAP=str(runtime/"assets.tsv"))
    cmd=[runtime/"EditorDx12.exe","--no-splash","--scene","assets/scenes/MountainVirtual.scene",
         "--headless-size","1280","720","--headless-camera","92","185","-344",
         "--headless-pitch","0","--headless-pivot","40","--exercise-spline-gizmos","--capture-dir",out]
    with (out/"console.log").open("wb") as stream:
        result=subprocess.run(cmd,cwd=runtime,env=env,stdout=stream,stderr=stream,timeout=240)
    shutil.copyfile(runtime/"logs/engine.log",out/"engine.log")
    result.check_returncode()
    if "[SplineGizmo] PASS" not in (out/"engine.log").read_text(encoding="utf-8-sig",errors="replace"):
        raise RuntimeError("Incomplete spline replay")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--splines",action="store_true")
    parser.add_argument("--detached",action="store_true")
    args=parser.parse_args()
    base=args.out.resolve()
    if args.detached:
        preview(base/"detached",runtime,True)
    elif args.splines:
        spline(base/"spline")
    else:
        if args.baseline:
            preview(base/"before",args.baseline.resolve(),False)
        preview(base/"embedded",runtime,False)
        preview(base/"detached",runtime,True)
