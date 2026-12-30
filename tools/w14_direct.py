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
    print(path, flush=True)


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def session(folder, stage, name, commands, frames, pose, replay=False, save=False, reload=False, trace=False, static=False):
    out = folder / stage
    (out / "private").mkdir(parents=True)
    (out / "actions.json").write_text(json.dumps(commands, indent=2))
    scene = folder / (name+".scene")
    cmd = [runtime / "EditorDx12.exe", "--no-splash", "--scene",
           scene if reload else f"assets/scenes/{name}.scene", "--initial-camera", *pose,
           "--exit-after-frame", frames, "--terrain-script", out / "actions.json",
           "--capture-dir", out, "--profile-dump", out / "profile.csv"]
    env = dict(ISOLITH_VSYNC="0", ISOLITH_FIXED_REPLAY="1")
    if static:
        env["ISOLITH_GEO_STATIC"] = "1"
    if replay:
        # Scripted teleports can cross terrain. Keep camera contact from stopping
        # them mid-flight. Collision probes still run the native DX12 emitter.
        env.update(ISOLITH_CONTACT="off", ISOLITH_PLACER_INPUT="1", ISOLITH_GEO_DIRECT="1", ISOLITH_FIELDS_PANEL="1",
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
    for label, low, high in (("original", 48, 82), ("placed", 130, 164), ("moving", 171, 205)):
        selected = [r for r in rows if low <= int(r["frame"]) < high and r["depth"] == "0"]
        gpu = {}
        for r in selected:
            if r["lane"] == "GPU Graphics (D3D12)":
                gpu.setdefault(r["frame"], []).extend((float(r["start_ms"]), float(r["end_ms"])))
        elapsed = [(starts[f+1]-starts[f])/1000 for f in range(low,high)]
        result[label] = dict(gpuFrameMs=stats([max(v)-min(v) for v in gpu.values()]),
                             intervalMs=stats(elapsed), fps=1000*len(elapsed)/sum(elapsed))
    record(folder/"performance.json", result)


def verify(folder, name, static):
    text = (folder/"place/engine.log").read_text(encoding="utf8", errors="replace")
    commits = re.findall(r"\[Placer\] commit geometry://(\S+) angle=(\S+)", text)
    asset = read(folder/("static.json" if static else "validation.json"))["id"]
    check([c[0] for c in commits] == [asset, asset] and abs(float(commits[1][1]))>.25, f"Placer {commits}")
    history = [int(x) for x in re.findall(r"\[Placer\] frame=\d+ history=(\d+)", text)]
    check(len(history)==3 and history[0]==history[1]+1==history[2], f"History {history}")
    with (folder/"place/input.csv").open() as stream:
        modes = {int(r["frame"]):int(r["mode"]) for r in csv.DictReader(stream)}
    check(modes[45]==modes[98]==3 and modes[132]==0, "Global Placer mode")
    document = read(folder/(name+".scene"))
    if static:
        entities = [e for e in document["entities"] if e.get("mesh",{}).get("meshUri")=="geometry://"+asset]
        check(len(entities)==2 and len(document["geometry"])==2 and all("meshSolid" not in e for e in entities),
              "Static mesh and solid should remain distinct")
        for step in ("union","cut","undo","after","reload"):
            for ext in (".obj","-collision.json"):
                check((folder/(step+ext)).read_bytes()==(folder/("before"+ext)).read_bytes(), "Static mesh affected density")
        record(folder/"placement.json", dict(asset=asset, history=history, commits=commits,
                                             staticTransforms=[e["transform"] for e in entities]))
        return
    poses = {e["uuid"]:e["transform"] for e in document["entities"] if e.get("meshSolid")==asset}
    layers = [e["proceduralLayer"] for e in document["entities"] if e.get("proceduralLayer",{}).get("content") in poses]
    check(len(poses)==2 and asset in document["geometry"] and sorted(layer["blendMode"] for layer in layers)==[0,1],
          "Expected one embedded asset and two distinct instances with union and subtraction")
    check(all(len(set(p["scale"]))>1 and any(p["rotation"]) for p in poses.values()), "Missing local transforms")
    runs = {}
    for step in ("before","union","cut","undo","after","reload"):
        pages = read(folder/(step+"-collision.json"))
        runs[step] = dict(occupied=sum(p["occupied"] for p in pages), faces=sum(p["triangles"] for p in pages),
                          surface=hashlib.sha256((folder/(step+".obj")).read_bytes()).hexdigest())
    record(folder/"placement.json", dict(asset=asset, history=history, commits=commits, poses=poses, layers=layers, probes=runs))
    check(runs["union"]==runs["undo"] and runs["cut"]==runs["after"]==runs["reload"], "History or scene mismatch")
    check(runs["before"]["occupied"] < runs["union"]["occupied"] > runs["cut"]["occupied"], "Union or subtraction failed")
    check(runs["before"]["faces"] != runs["union"]["faces"] != runs["cut"]["faces"], "Collision unchanged")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("name", choices=[*columns, "wide"])
    parser.add_argument("--static", action="store_true")
    parser.add_argument("--wide", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--reload-only", action="store_true")
    args = parser.parse_args()
    folder = args.out.resolve()/args.name
    name = "MountainCaves" if args.name=="wide" else args.name
    x,z = columns[name]
    pose = [0,104.11328,-14,.76,18] if name=="Mountain" else [453.125,29.89,-357.75,.76,18]

    def step(kind, at=0, **kw):
        return dict(op="geometryTest", step=kind, atFrame=at, directory=str(folder), **kw)

    def probe(label, at):
        return step("probe", at, label=label)

    if args.name=="wide":
        if not args.verify_only:
            check(args.wide and args.wide.is_file(), "Pass original wide.obj with --wide")
            digest = hashlib.sha256(args.wide.read_bytes()).hexdigest()
            check(digest=="de6e0f37c8fb44e17c16302eaa0b508ed9ef26108498935b38202160d306615d", "Unexpected input")
            actions = [step("locate", x=x, z=z), dict(op="isolation", enabled=False), step("sample", 22, label="base", solid=False),
                       step("wide", 90, file=str(args.wide.resolve())), step("sample", 117, label="direct", solid=True)]
            actions.extend(dict(op="geometryMotion", atFrame=f) for f in range(168,208))
            session(folder, "stress", name, actions, 225, pose, trace=True)
        measure(folder)
        return
    if not args.verify_only:
        if not args.reload_only:
            actions = [step("locate", x=x, z=z), dict(op="capture", label="Isolation Box", atFrame=22),
                       step("extract", 24), step("import", includeStatic=args.static), probe("before", 35), probe("union", 56),
                       probe("cut", 114), probe("undo", 140), probe("after", 148)]
            session(folder, "place", name, actions, 176, pose, replay=True, save=True, static=args.static)
        moved = []
        try:
            for file in ("isolated.obj","isolated.isomesh","surface.obj"):
                path = folder / file
                path.rename(path.with_suffix(path.suffix+".offline"))
                moved.append(path)
            session(folder, "reopen", name, [probe("reload", 18)], 70, pose, reload=True)
        finally:
            for path in moved:
                path.with_suffix(path.suffix+".offline").rename(path)
    verify(folder, name, args.static)


if __name__=="__main__":
    main()
