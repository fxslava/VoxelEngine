"""Run from the integration checkout under isolith_slot.ps1 benchmark."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import psutil

runtime = Path("out/dev/src/editor").resolve()
columns = {"Mountain": (2048, 2048), "MountainCaves": (2976, 1344)}


def execute(name, folder, reload=False):
    mode = "reload" if reload else "create"
    folder.mkdir(parents=True, exist_ok=True)
    stage = folder / mode
    stage.mkdir(exist_ok=False)
    private = stage / "private"
    private.mkdir()
    scene = folder / (name + ".scene")
    x, z = columns[name]

    def check(step, frame=0, **kw):
        return dict(op="geometryTest", directory=str(folder), step=step, atFrame=frame, **kw)

    script = [check("reload", 15, preview=True)] if reload else [
        check("locate", x=x, z=z),
        check("extract", 48),
        check("import"),
        check("before"),
        check("subtract", 88),
        dict(op="sceneUndo"),
        check("undo"),
        dict(op="sceneRedo"),
        check("after"),
        check("coarse", lod=1)
    ]
    script_path = stage / "commands.json"
    script_path.write_text(json.dumps(script, indent=2))
    cmd = [runtime / "EditorDx12.exe", "--no-splash", "--scene",
           scene if reload else f"assets/scenes/{name}.scene",
           "--headless-camera", 0, 70, -30, "--headless-pitch", .76, "--headless-pivot", 18,
           "--headless-size", 960, 600, "--exit-after-frame", 50 if reload else 132,
           "--terrain-script", script_path, "--capture-dir", stage]
    if not reload:
        cmd += ["--save-scene", scene, "--save-after", 101]
    run_editor(cmd, stage, name, mode)
    if reload:
        assert (folder / "after.obj").read_bytes() == (folder / "reload.obj").read_bytes()
    else:
        assert scene.exists()
        assert (folder / "before.obj").read_bytes() == (folder / "undo.obj").read_bytes()
        assert (folder / "before.obj").read_bytes() != (folder / "after.obj").read_bytes()


def run_editor(cmd, stage, name, mode, **extra):
    private = stage / "private"
    env = {k:v for k,v in os.environ.items() if not k.startswith("ISOLITH_")}
    env.update(TEMP=str(private), TMP=str(private), LOCALAPPDATA=str(private), APPDATA=str(private),
               ISOLITH_ASSET_MAP=str(runtime / "assets.tsv"), ISOLITH_PROFILE="integrated",
               ISOLITH_MESH_MIB="512", ISOLITH_CAMERA_LIGHT="1", ISOLITH_VG_ALLOCATOR="2")
    env.update(extra)
    start = time.monotonic()
    peak = 0
    with (stage / "console.txt").open("wb") as stream:
        with subprocess.Popen(list(map(str, cmd)), cwd=runtime, env=env, stdout=stream, stderr=stream,
                              creationflags=subprocess.CREATE_NO_WINDOW) as child:
            proc = psutil.Process(child.pid)
            while child.poll() is None:
                try:
                    peak = max(peak, getattr(proc.memory_info(), 'peak_wset', proc.memory_info().rss))
                except psutil.NoSuchProcess:
                    break
                time.sleep(.25)
    shutil.copyfile(runtime / "logs/engine.log", stage / "engine.log")
    text = (stage / "engine.log").read_text(encoding="utf8", errors="replace")
    gpu = [int(a)+int(b) for a,b in re.findall(r"DXGI local (\d+) MiB nonlocal (\d+) MiB", text)]
    stats = dict(seconds=time.monotonic()-start, peakWorkingSet=peak, maxLoggedDXGIMiB=max(gpu, default=0),
                 exitCode=child.returncode, scene=name, mode=mode)
    print(stats, flush=True)
    (stage / "run.json").write_text(json.dumps(stats, indent=2))
    if child.returncode or "Frame limit reached" not in text or "[error]" in text:
        raise RuntimeError(f"Check {stage}/engine.log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("scene", choices=columns)
    parser.add_argument("--reload-only", action="store_true")
    args = parser.parse_args()
    folder = args.out.resolve() / args.scene
    if not args.reload_only:
        execute(args.scene, folder)
    # No imported file may be used for the reopen test.
    originals = [folder / name for name in ("isolated.obj", "isolated.isomesh")]
    moved = []
    try:
        for path in originals:
            path.rename(path.with_suffix(path.suffix+".offline"))
            moved.append(path)
        execute(args.scene, folder, True)
    finally:
        for path in moved:
            path.with_suffix(path.suffix+".offline").rename(path)


if __name__ == "__main__":
    main()
