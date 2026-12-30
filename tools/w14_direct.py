"""DX12 Placer workflow and unsimplified Direct Mesh cost. Run under the slot adapter lock."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import median

from w14_roundtrip import columns, run_editor, runtime


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def record(path, data):
    path.write_text(json.dumps(data, indent=2))
    print(path, data, flush=True)


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def session(folder, stage, name, commands, frames, pose, replay=False, save=False, reload=False, trace=False):
    out = folder / stage
    (out / "private").mkdir(parents=True)
    (out / "actions.json").write_text(json.dumps(commands, indent=2))
    scene = folder / (name+".scene")
    cmd = [runtime / "EditorDx12.exe", "--no-splash", "--scene",
           scene if reload else f"assets/scenes/{name}.scene", "--initial-camera", *pose,
           "--exit-after-frame", frames, "--terrain-script", out / "actions.json",
           "--capture-dir", out, "--profile-dump", out / "profile.csv"]
    env = dict(ISOLITH_VSYNC="0", ISOLITH_FIXED_REPLAY="1")
    if replay:
        env.update(ISOLITH_PLACER_INPUT="1", ISOLITH_GEO_DIRECT="1", ISOLITH_FIELDS_PANEL="1",
                   ISOLITH_TRACE_INPUT="1", ISOLITH_SECTION_INPUT_TRACE=str(out / "input.csv"))
    else:
        cmd.extend(["--headless-size", 960, 600])
    if trace:
        env["ISOLITH_VG_TIMELINE"] = str(out / "timeline.csv")
    if save:
        cmd.extend(["--save-after", frames-12, "--save-scene", scene])
    run_editor(cmd, out, name, stage, **env)
    if save:
        check(scene.exists(), "Snapshot missing")


def stats(values):
    seq = sorted(values)
    return dict(n=len(seq), median=median(seq), p95=seq[int(.95*(len(seq)-1))], max=max(seq))


def measure(folder):
    result = {}
    out = folder/"stress"
    starts = {}
    pages = []
    current = None
    with (out/"timeline.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["lane"] == "Main" and row["name"] == "Frame":
                starts[int(row["frame"])] = int(row["begin_us"])
            if row["name"] == "Direct begin":
                current = row["thread"]
                pages.append([])
            if row["name"] == "Direct end":
                current = None
            if row["thread"] == current and row["lane"] == "GPU Sampler":
                pages[-1].append((int(row["end_us"])-int(row["begin_us"]))/1000)
    check([len(p) for p in pages] == [16, 16], f"Missing queue timestamps {pages}")
    for label, samples in zip(("base", "direct"), pages):
        data = read(folder/(label+".json"))
        result[label] = dict(gpuDensityCopyMs=stats(samples), wallMs=stats(data["pageMs"]),
                             probe=data["density"], chunk=data["key"])
    with (out/"profile.csv.frames.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    for label, low, high in (("original", 35, 70), ("placed", 103, 138), ("moving", 145, 180)):
        selected = [r for r in rows if low <= int(r["frame"]) < high and r["depth"] == "0"]
        gpu = {}
        for r in selected:
            if r["lane"] == "GPU Graphics (D3D12)":
                gpu.setdefault(r["frame"], []).extend((float(r["start_ms"]), float(r["end_ms"])))
        elapsed = [(starts[f+1]-starts[f])/1000 for f in range(low,high)]
        result[label] = dict(gpuFrameMs=stats([max(v)-min(v) for v in gpu.values()]),
                             intervalMs=stats(elapsed), fps=1000*len(elapsed)/sum(elapsed))
    record(folder/"performance.json", result)


def verify(folder, name):
    text = (folder/"place/engine.log").read_text(encoding="utf8", errors="replace")
    commits = re.findall(r"\[Placer\] commit geometry://(\S+) angle=(\S+)", text)
    asset = read(folder/"validation.json")["id"]
    check([c[0] for c in commits] == [asset, asset] and abs(float(commits[1][1]))>.25, f"Placer {commits}")
    history = [int(x) for x in re.findall(r"\[Placer\] frame=\d+ history=(\d+)", text)]
    check(len(history)==3 and history[0]==history[1]+1==history[2], f"History {history}")
    with (folder/"place/input.csv").open() as stream:
        modes = {int(r["frame"]):int(r["mode"]) for r in csv.DictReader(stream)}
    check(modes[45]==modes[98]==3 and modes[132]==0, "Global Placer mode")
    runs = {}
    for step in ("before","union","cut","undo","after","reload"):
        pages = read(folder/(step+"-collision.json"))
        runs[step] = dict(occupied=sum(p["occupied"] for p in pages), faces=sum(p["triangles"] for p in pages),
                          surface=hashlib.sha256((folder/(step+".obj")).read_bytes()).hexdigest())
    record(folder/"placement.json", dict(asset=asset, history=history, commits=commits, probes=runs))
    check(runs["union"]==runs["undo"] and runs["cut"]==runs["after"]==runs["reload"], "History or scene mismatch")
    check(runs["before"]["occupied"] < runs["union"]["occupied"] > runs["cut"]["occupied"], "Union or subtraction failed")
    check(runs["before"]["faces"] != runs["union"]["faces"] != runs["cut"]["faces"], "Collision unchanged")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("name", choices=[*columns, "wide"])
    parser.add_argument("--wide", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--reload-only", action="store_true")
    args = parser.parse_args()
    folder = args.out.resolve()/args.name
    name = "MountainCaves" if args.name=="wide" else args.name
    x,z = columns[name]
    pose = [0,140,-14,.76,18] if name=="Mountain" else [453.125,29.89,-357.75,.76,18]

    def step(kind, at=0, **kw):
        return dict(op="geometryTest", step=kind, atFrame=at, directory=str(folder), **kw)

    def probe(label, at):
        return step("probe", at, label=label)

    if args.name=="wide":
        if not args.verify_only:
            check(args.wide and args.wide.is_file(), "Pass original wide.obj with --wide")
            digest = hashlib.sha256(args.wide.read_bytes()).hexdigest()
            check(digest=="de6e0f37c8fb44e17c16302eaa0b508ed9ef26108498935b38202160d306615d", "Unexpected input")
            actions = [step("locate", x=x, z=z), step("sample", 22, label="base", solid=False),
                       step("wide", 75, file=str(args.wide.resolve())), step("sample", 98, label="direct", solid=True)]
            actions.extend(dict(op="geometryMotion", atFrame=f) for f in range(142,182))
            session(folder, "stress", name, actions, 196, pose, trace=True)
        measure(folder)
        return
    if not args.verify_only:
        if not args.reload_only:
            actions = [step("locate", x=x, z=z), dict(op="capture", label="Isolation Box", atFrame=22),
                       step("extract", 24), step("import"), probe("before", 35), probe("union", 56),
                       probe("cut", 114), probe("undo", 140), probe("after", 148)]
            session(folder, "place", name, actions, 176, pose, replay=True, save=True)
        moved = []
        try:
            for file in ("isolated.obj","isolated.isomesh"):
                path = folder / file
                path.rename(path.with_suffix(path.suffix+".offline"))
                moved.append(path)
            session(folder, "reopen", name, [probe("reload", 18)], 70, pose, reload=True)
        finally:
            for path in moved:
                path.with_suffix(path.suffix+".offline").rename(path)
    verify(folder, name)


if __name__=="__main__":
    main()
