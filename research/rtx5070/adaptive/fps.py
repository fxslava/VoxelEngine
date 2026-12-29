"""Audit CPU, GPU and retirement intervals from existing 1280x720 scripted trials."""
import argparse
import csv
import gzip
import io
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "fps.csv.gz"


def cases():
    for shader in ("P7a", "P14b"):
        for scene in ("Mountain", "MountainCaves"):
            for pool in (256, 512):
                for texels in ("0.5", "1"):
                    yield f"validated/integrated/224-{scene}-{pool}-{texels}-1-{shader}", 260
            for budget in ((2048, 4096, 8192, 16384, 32768, 65536) if scene == "Mountain" else (4096, 16384)):
                yield f"validated/sweep/{scene}-{budget}-1-{shader}", 308
        for path in ("original1", "gpu1", "gpu2", "gpu4", "gpu8"):
            yield f"feedback/timed/{shader}-{path}", 308


def extract(folder, name, end):
    run = json.loads((folder/"run.json").read_text())
    command = run["command"]
    size = command.index("--headless-size")+1
    log = (folder/"engine.log").read_text(errors="replace")
    if (not run["ok"] or command[size:size+2] != ["1280", "720"]
            or not all(key in log for key in ("RTX 5070", "syncInterval=0", "frameLimiter=none"))):
        raise ValueError(f"Unverified replay in {folder}")
    cpu, present, gpu = {}, {}, defaultdict(dict)
    with (folder/"profile.csv.frames.csv").open(newline="") as src:
        for e in csv.DictReader(src):
            i, scope = int(e["frame"])+1, e["scope"]
            if e["lane"] == "CPU" and scope == "Frame":
                cpu[i] = float(e["duration_ms"])
            elif e["lane"] == "Render" and scope == "Present":
                present[i] = float(e["duration_ms"])
            elif e["lane"] == "GPU Graphics (D3D12)" and e["depth"] == "0":
                gpu[i][scope] = float(e["start_ms"]), float(e["end_ms"])
    with (folder/"materials.csv").open(newline="") as src:
        rows = {int(r["frame"]): r for r in csv.DictReader(src)}
    previous = None
    for i in range(1, end+1):
        m, g = rows[i], gpu[i]
        if not {"Scene", "Editor UI", "Thumbnails"} <= g.keys():
            raise ValueError(f"Incomplete GPU frame in {folder} at {i}")
        duration = max(b for a, b in g.values()) - min(a for a, b in g.values())
        stamp = int(m["elapsed_us"])
        if previous is not None and stamp <= previous:
            raise ValueError(f"Unordered timestamps in {folder} at {i}")
        yield dict(run=name, frame=i, elapsed_us=stamp, interval_us=stamp-previous if previous else "",
                   cpu_us=round(cpu[i]*1000), gpu_us=round(duration*1000), present_us=round(present[i]*1000),
                   cpu_plan_us=m["cpu_plan_us"], generated=m["generated"])
        previous = stamp


def freeze(root):
    buffer = io.StringIO()
    writer = None
    for name, end in cases():
        for row in extract(root/name, name, end):
            if writer is None:
                writer = csv.DictWriter(buffer, list(row))
                writer.writeheader()
            writer.writerow(row)
    DATA.write_bytes(gzip.compress(buffer.getvalue().encode(), compresslevel=3, mtime=0))


def p95(values):
    return sorted(values)[(95*len(values)-1)//100]


def report(phase):
    records = defaultdict(list)
    with gzip.open(DATA, "rt", newline="") as f:
        for row in csv.DictReader(f):
            records[row.pop("run")].append({k: int(v) if v else None for k, v in row.items()})
    print("run,wall_fps,wall_ms_p50,wall_ms_p95,jitter_p95,cpu_mean,gpu_mean,present_mean,"
          "cpu_plan_mean,generated_mean,count_9to11,time_9to11_ms,rolling_hits,rolling_ends,rolling_fps_low,rolling_fps_high")
    for run, end in cases():
        source = records[run]
        if [r["frame"] for r in source] != list(range(1, end+1)):
            raise ValueError(f"Missing frame in {run}")
        lo, hi = {"still": (2, 224), "tail": (161, 224), "near": (225, 248),
                  "flight": (249, 260), "extended": (261, 308)}[phase]
        if end < hi:
            continue
        rows = source[lo-1:hi]
        intervals = [r["interval_us"] for r in rows]
        jitter = [abs(b-a) for a,b in zip(intervals, intervals[1:])]
        near = [t for t in intervals if 9000 <= t <= 11000]
        speeds = {i: 120e6/(source[i-1]["elapsed_us"]-source[i-121]["elapsed_us"])
                  for i in range(121,225)}
        hits = [i for i,fps in speeds.items() if 95 <= fps <= 105]
        def avg(key):
            return st.mean(r[key] for r in rows)
        print(run, f"{1e6/st.mean(intervals):.2f}", st.median(intervals)/1000, p95(intervals)/1000,
              p95(jitter)/1000, *(round(avg(k)/1000,3) for k in ("cpu_us","gpu_us","present_us","cpu_plan_us")),
              round(avg("generated"),1), len(near), sum(near)/1000, len(hits), f"{min(hits)}-{max(hits)}" if hits else "",
              round(min(speeds.values()),2), round(max(speeds.values()),2), sep=",")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--capture-root", type=Path, help="Re-extract from the slot's raw rtx5070 report directory")
    cli.add_argument("--phase", choices=("still", "tail", "near", "flight", "extended"), default="tail")
    args = cli.parse_args()
    if args.capture_root:
        freeze(args.capture_root)
    report(args.phase)
