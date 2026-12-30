"""Build a file:// timing explorer from independent ISOLITH replay folders."""
from argparse import ArgumentParser
from bisect import bisect_right
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re

PROFILE = "profile.csv.frames.csv"
GRAPHICS = "GPU Graphics (D3D12)"
NAMES = {
    ("CPU", "Frame"): "CPU frame",
    ("Render", "Present"): "Present",
    ("Main Thread", "Editor actions"): "Editor actions",
    ("Main Thread", "DX12 geometry"): "DX12 geometry",
    (GRAPHICS, "Grass_Render"): "Vegetation",
}
MARKERS = ["Geometry tick", "Invalidate", "Vista demand", "Consume feedback", "Dependencies",
           "Residency plan", "Publication gate", "Apply admissions", "LOD handoff", "Record compute",
           "Compute submit", "Compute ready queued", "Geometry return"]


def lines(path):
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if None not in row.values():
                    yield row


def text(path):
    return path.read_text(encoding="utf-8-sig", errors="replace") if path.is_file() else ""


def document(path, default):
    try:
        return json.loads(text(path))
    except ValueError:
        return default


def merged_gaps(intervals, limit):
    last = 0
    for a, b in sorted(intervals):
        if a > last:
            yield last, min(limit, a)
        last = max(last, b)
        if last >= limit:
            return
    if last < limit:
        yield last, limit


def read_run(folder, root):
    log = text(folder/"engine.log")
    if re.search(r"\[(error|critical)\]", log, re.IGNORECASE):
        raise ValueError("Engine error or critical message")
    receipt = document(folder/"run.json", {})
    warnings = []
    if receipt and receipt.get("exit") != 0:
        raise ValueError("No successful exit in run receipt")
    if not receipt:
        warnings.append("No run receipt")
    if '-retail' in folder.name:
        warnings.append("No vegetation CSV or layer profiling")
    if '-tiny' in folder.name:
        warnings.append("Two-cube brush budget")
    if "ok=false" in log:
        raise ValueError("Script failed")
    if "--capture-dir" in receipt.get("command", []) or any(folder.glob("frame-*.png")):
        warnings.append("Capture run contains readback overhead")
    drops = re.search(r"dropped events (\d+)", text(folder/"profile.csv"))
    if drops and int(drops[1]):
        warnings.append(drops[0])
    durations = defaultdict(dict)
    stages = defaultdict(list)
    labels = {}
    main = defaultdict(list)
    graphics = defaultdict(list)
    submit_end, present_start = {}, {}

    def add(f, key, number):
        if math.isfinite(number):
            durations[key][f] = durations[key].get(f, 0) + number

    def bar(f, lane, name, a, b):
        if b <= a:
            return
        label = (lane, name)
        stages[f].append([labels.setdefault(label, len(labels)), round(a*1000), round(b*1000)])

    for row in lines(folder/PROFILE):
        f = int(row["frame"])
        lane, name = row["lane"], row["scope"]
        a, b = float(row["start_ms"]), float(row["end_ms"])
        depth = int(row["depth"])
        if lane == "Render" and name == "Queue submission":
            submit_end[f] = b
        elif lane == "Render" and name == "Present":
            present_start[f] = a
        if not depth:
            if lane == GRAPHICS:
                graphics[f].append((a, b))
            elif lane in ("Main Thread", "Render"):
                main[f].append((a, b))
        axis = "Graphics" if lane == GRAPHICS else lane
        key = NAMES.get((lane, name), axis+" · "+name)
        add(f, key, float(row["duration_ms"]))
        bar(f, axis, name, a, b)
    frames = sorted(durations["CPU frame"])
    if not frames:
        raise ValueError("No CPU frame scopes")
    if frames[0]:
        warnings.append(f"Profiler ring begins at frame {frames[0]}")
    for f in frames:
        if f in submit_end and f in present_start:
            a, b = submit_end[f], present_start[f]
            if b >= a:
                add(f, "Queue submission to Present", b-a)
                bar(f, "Render gap", "After submission", a, b)
        gaps = list(merged_gaps(main[f], durations["CPU frame"][f]))
        add(f, "CPU outside scopes", sum(b-a for a, b in gaps))
        for a, b in gaps:
            bar(f, "CPU gap", "Unscoped", a, b)
        if g := graphics[f]:
            add(f, "GPU graphics span", max(b for a, b in g)-min(a for a, b in g))

    # Main time is steady_clock in microseconds. A background job may retain
    # frame zero or its input's index. Attribute it by actual start time.
    origin, end, ticks, calibrated = {}, {}, {}, {}
    submitted = defaultdict(list)
    timeline = []
    for r in lines(folder/"timeline.csv"):
        lane, name, f = r["lane"], r["name"], int(r["frame"])
        a, b = int(r["begin_us"]), int(r["end_us"])
        if lane == "Main" and name == "Frame":
            origin[f], end[f] = a, b
        elif lane == "Marker":
            if name == "Geometry tick":
                ticks[int(r["value"])] = f
            elif name == "Graphics calibrated":
                calibrated[f] = int(r["value"])
            if name in MARKERS:
                submitted[f].append((a, name))
        elif lane not in ("Pipeline", "Main Thread", "Render", GRAPHICS) and b > a:
            timeline.append((lane, name, a, b, r["thread"]))
    for f, start in origin.items():
        if f-1 in origin:
            add(f, "CPU start interval", (start-origin[f-1])/1000)
            add(f, "Between CPU frames", (start-end[f-1])/1000)
        if f-1 in origin and calibrated.get(f) and calibrated.get(f-1) and graphics[f] and graphics[f-1]:
            add(f, "Graphics end interval", (start-origin[f-1])/1000 +
                max(b for a,b in graphics[f])-max(b for a,b in graphics[f-1]))
        marks = sorted(submitted[f])
        for (a, name), (b, _) in zip(marks, marks[1:]):
            add(f, "Geometry CPU · "+name, (b-a)/1000)
            bar(f, "Geometry CPU", name, (a-start)/1000, (b-start)/1000)
    order = sorted((a, f) for f, a in origin.items())
    starts = [a for a, f in order]
    threads = {}
    for lane, name, a, b, tid in timeline:
        pos = bisect_right(starts, a)-1
        if pos < 0:
            continue
        start, f = order[pos]
        thread = threads.setdefault(tid, len(threads)+1)
        bar(f, lane+" / T"+str(thread), name, (a-start)/1000, (b-start)/1000)
        add(f, lane+" · "+name, (b-a)/1000)
    # The splash loop can issue thousands of presents stamped frame zero.
    # Keep the last present per profiler frame and measure adjacent returns.
    presents = {}
    for r in lines(folder/"present.csv"):
        if r.get("event") == "present" and r.get("profiler_frame"):
            presents[int(r["profiler_frame"])] = r
    for f, r in presents.items():
        scale = 1000/int(r["qpc_hz"])
        for event, title in (("call", "DXGI call"), ("wait", "Buffer wait")):
            a, b = (int(r["qpc_"+event+"_"+k])*scale for k in ("begin", "end"))
            if a and b >= a:
                add(f, title, b-a)
                if f in origin:
                    bar(f, "Present QPC", title, a-origin[f]/1000, b-origin[f]/1000)
        if f-1 in presents:
            delta = int(r["qpc_end"])-int(presents[f-1]["qpc_end"])
            add(f, "Present return interval", delta*scale)
    if not origin:
        warnings.append("No main timeline clock for worker or compute alignment")
    for r in lines(folder/"materials.csv"):
        f=int(r['frame'])-1
        for key in ("hidden_pending","visible_dirty","boundary_pending","pending","generated","uncovered_pixels"):
            if key in r:add(f,"Count · material "+key,int(r[key]))
        if 'gpu_us' in r:add(f,"Material GPU",float(r['gpu_us'])/1000)
    for f,p in re.findall(r"\[Lighting\] frame (\d+).*?pending (\d+)",log):
        add(int(f)-1,"Count · GI pending (sampled)",int(p))
    for f,p in re.findall(r"\[Contact\] frame=(\d+) .*?pending=(\d+)",log):
        add(int(f)-1,"Count · contact pending (sampled)",int(p))
    for r in lines(folder/"section.csv"):
        f = ticks.get(int(r['tick']))
        if f is not None:
            add(f, "Vista CPU", float(r["vista_us"])/1000)
            for k in ("dirty_draws","dirty_wanted","uncovered","missing_requests","resident","coverage_grants"):
                if k in r:
                    add(f, "Count · "+k, int(r[k]))
    unknown = set()
    compute = defaultdict(list)
    for r in lines(folder/"geometry.csv"):
        tick = int(r["frame"])
        f = ticks.get(tick)
        if f is None or f not in origin:
            unknown.add(tick)
            continue
        a, b = [(float(r[key])-origin[f])/1000 for key in ("start_us","end_us")]
        compute[f].append((a,b))
        bar(f, "Compute GPU", r["stage"], a, b)
        add(f, "Compute GPU · "+r["stage"], float(r["duration_us"])/1000)
    for f, spans in compute.items():
        add(f, "GPU compute span", max(b for a,b in spans)-min(a for a,b in spans))
    if unknown:
        warnings.append(f"{len(unknown)} unmapped compute ticks omitted")
    for r in lines(folder/"grass.csv"):
        f = int(r["frame"])
        for key in ("discoverUs", "fieldUpdateUs", "surfacePages", "composed", "tested", "retired",
                    "cubeEvictions", "admissionChunks", "empty", "deferred", "anchorCount", "s1", "s2", "draw0", "draw1", "draw2", "islandRoots", "downwardBlades"):
            if r.get(key):
                if key.endswith("Us"):
                    add(f, "Grass CPU · "+key[:-2], float(r[key])/1000)
                else:
                    label = {"s1":"generated cubes", "s2":"generated lanes"}.get(key, key)
                    add(f, "Count · "+label, int(r[key]))

    actions = document(folder/"actions.json", [])
    events = []
    captures = sorted(int(p.stem[6:])-1 for p in folder.glob("frame-*.png")
                      if p.stem[6:].isdecimal())
    drag = "drag" in folder.name.lower()
    if drag:
        press = 150 if "settled" in folder.name else 70
        events.extend([[press, "Drag start"], [press+110, "Release"]])
    if isinstance(actions, list):
        for action in actions:
            if isinstance(action, dict) and action.get("op") not in ("teleport", "capture") and "atFrame" in action:
                events.append([int(action["atFrame"]), str(action.get("op","Script"))])
    if not events and "single" in folder.name.lower():
        events.append([70, "Single edit"])
    if "-cache" in folder.name:events.append([300,"Cold vegetation rebuild"])
    jobs = []
    for index, name, status, ms in re.findall(r"\[TerrainScript\] (\d+) (\S+) ok=(\S+) ([\d.]+) ms", log):
        i = int(index)
        at = actions[i].get("atFrame") if isinstance(actions,list) and i < len(actions) else None
        jobs.append([at, name, status, float(ms)])
    for match in re.finditer(r"\[SculptPreview\][^\n]+", log):
        fields = dict(re.findall(r"(\w+)=(\d+)", match[0]))
        if {"input_frame","input_us","published_us"} <= fields.keys():
            f = int(fields["input_frame"])
            a, b = int(fields["input_us"]), int(fields["published_us"])
            add(f, "Preview input to publish", (b-a)/1000)
            for key in ("queue", "pick", "stage", "dispatch", "filter", "preview", "sample_wait", "dispatch_wait"):
                if key+"_us" in fields:
                    add(f, "Preview · "+key, int(fields[key+"_us"])/1000)
            if f in origin:
                bar(f, "Preview", "Input to publish", (a-origin[f])/1000, (b-origin[f])/1000)
    values = {key: [round(seq[f],6) if f in seq else None for f in frames]
              for key, seq in durations.items()}
    files = [name for name in (PROFILE, "timeline.csv","geometry.csv","grass.csv","engine.log",
                                "actions.json","run.json","present.csv","section.csv") if (folder/name).is_file()]
    return dict(name=folder.relative_to(root).as_posix(), frames=frames, series=values, stages=stages,
                labels=list(labels), captures=captures, calibrated=[f for f in frames if calibrated.get(f)], warnings=warnings, events=events, jobs=jobs, files=files,
                revision=receipt.get("commit","")[:10], drag=drag)


def build(root):
    paths = sorted(root.glob("*/"+PROFILE)) + sorted(root.glob("exact/*/"+PROFILE))
    cases = []
    for path in paths:
        if '-views' in path.parent.name:continue
        try:
            case = read_run(path.parent, root)
        except (KeyError, ValueError, OSError, csv.Error) as err:
            print("Skipped", path, err)
            continue
        cases.append(case)
        print(case["name"], len(case["frames"]), "frames", *case["warnings"])
    if not cases:
        raise SystemExit("No completed profiles")
    payload = json.dumps(cases, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    output = root.parent/"timing.html"
    output.write_text(template.replace("/*CASES*/", payload), encoding="utf-8")
    print(output, len(cases), "cases")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, default=Path("../reports"), nargs="?")
    build(parser.parse_args().reports.resolve())
