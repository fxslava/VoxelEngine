"""Report nonblocking --profile-dump samples for matched Wave 8 and 8.1 runs.

Usage: python -B tools/cine_perf.py ROOT [--warmup 60]
ROOT/{baseline,cinematic}/{dx12,cuda}/{540,1080,1440,travel,editing}/
    profile.csv, profile.csv.frames.csv, engine.log
"""
import argparse
import csv
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

GPU = "GPU Graphics (D3D12)"
CASES = ("540", "1080", "1440", "travel", "editing")
BUILDS = ("baseline", "cinematic")
BACKENDS = ("dx12", "cuda")
MIB = 1024**2


def stats(seq):
    x = sorted(seq)
    if not x:
        return {}
    return {"n": len(x), "median": statistics.median(x),
            "p95": x[math.ceil(.95 * len(x)) - 1], "mean": statistics.fmean(x), "peak": x[-1]}


def parse_events(path, warmup):
    """Sum repeated zones per frame, forming groups before taking percentiles."""
    events = defaultdict(lambda: defaultdict(float))
    spans = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            frame = int(row["frame"])
            if frame < warmup:
                continue
            lane, depth, scope = row["lane"], int(row["depth"]), row["scope"]
            ms = float(row["duration_ms"])
            if not math.isfinite(ms) or ms < 0:
                raise ValueError(f"{path} frame {frame} invalid duration {ms}")
            if lane == GPU:
                if depth == 0:
                    spans[frame].append((scope, float(row["start_ms"]), float(row["end_ms"])))
                    events[frame]["GPU " + scope] += ms
                elif depth == 1:
                    events[frame]["Pass " + scope] += ms
                    if scope.startswith(("CineDepth", "CineAO", "CineHorizon")):
                        events[frame]["Group GTAO"] += ms
                    if scope.startswith("CineBloom"):
                        events[frame]["Group bloom"] += ms
                    if scope in ("EyeAdaptation", "LuminanceHistogram"):
                        events[frame]["Group metering"] += ms
            elif lane == "Render":
                events[frame]["CPU " + scope] += ms
            elif lane == "CPU":
                events[frame]["CPU total"] += ms
            elif lane == "GPU Compute (CUDA)" and depth == 0:
                events[frame]["CUDA " + scope] += ms

    samples = defaultdict(list)
    for frame, captured in spans.items():
        names = {name for name, _, _ in captured}
        if not {"Thumbnails", "Scene", "Editor UI"} <= names:
            continue
        values = events[frame]
        values["GPU frame"] = max(t[2] for t in captured) - min(t[1] for t in captured)
        for key, ms in values.items():
            samples[key].append(ms)
    return {key: stats(values) for key, values in samples.items()}


def parse_log(path, first, last):
    samples = defaultdict(list)
    dense, sparse = [], []
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        # Log maxima span the run, including startup. Histories are already
        # part of persistent bytes. Do not sum unrelated maxima across samples.
        if "[GraphMemory]" in line:
            d = dict(re.findall(r"(\w+) (\d+)", line.split("[GraphMemory]")[-1]))
            if "local" in d:
                samples["Memory DXGI local"].append(int(d["local"]) / MIB)
            for label in ("transient", "persistent", "histories"):
                samples["Memory " + label].append(int(d[label]) / MIB)
            samples["Memory graph"].append((int(d["transient"]) + int(d["persistent"])) / MIB)
        if m := re.search(r"DXGI local ([\d.]+) MiB nonlocal ([\d.]+) MiB", line):
            samples["Memory DXGI legacy"].append(float(m[1]))
            samples["Memory DXGI nonlocal"].append(float(m[2]))
        if "[LightingStats]" in line:
            nums = line.split("[LightingStats]")[-1].split()
            dense.append((int(nums[0]), *map(float, nums[5:10])))
        if "[Lighting]" in line and "shadowMs" in line:
            nums = line.split("[Lighting]")[-1].split()
            data = dict(zip(nums[::2], nums[1::2]))
            sparse.append((int(data["frame"]), *[float(data[k]) for k in
                           ("atlasBytes", "depthBytes", "shadowMs", "giMs", "composeMs")]))
    if "Memory DXGI legacy" in samples:
        samples.setdefault("Memory DXGI local", samples.pop("Memory DXGI legacy"))
    for frame, atlas, shadow, shadow_ms, gi_ms, compose_ms in dense or sparse:
        samples["Memory atlas"].append(atlas / MIB)
        samples["Memory CSM"].append(shadow / MIB)
        if first <= frame <= last:
            for label, ms in (("CSM", shadow_ms), ("GI", gi_ms), ("composition", compose_ms)):
                if ms >= 0 and math.isfinite(ms):
                    samples["Lighting " + label].append(ms)
    return {key: stats(values) for key, values in samples.items()}


def read_run(folder, warmup, warnings):
    profile = folder / "profile.csv"
    meta = profile.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    m = re.fullmatch(r"frames (\d+) \((\d+)\.\.(\d+)\)", meta[0])
    if not m:
        raise ValueError(f"{profile} missing frame range")
    first = max(warmup, int(m[2]))
    last = int(m[3])
    if first > last:
        raise ValueError(f"{profile} no frames after warmup")
    if meta[2] != "dropped events 0":
        warnings.append(meta[2])
    raw = folder / "profile.csv.frames.csv"
    if raw.exists():
        metrics = parse_events(raw, warmup)
        if "GPU frame" not in metrics:
            warnings.append("no complete frames with GPU timestamps")
        elif metrics["GPU frame"]["n"] < 60:
            warnings.append("fewer than 60 complete GPU frames")
    else:
        # Legacy reports have no distribution. Do not infer percentiles by
        # adding averages or combining maxima from unrelated frames.
        warnings.append("aggregate only, warmup filter unavailable for pass means")
        metrics = {}
        for row in csv.DictReader(meta[4:]):
            if row["lane"] not in (GPU, "Render"):
                continue
            prefix = "CPU " if row["lane"] == "Render" else "GPU " if row["depth"] == "0" else "Pass "
            metrics[prefix + row["scope"]] = {"n": int(row["calls"]), "mean": float(row["avg_ms"]),
                                               "peak": float(row["max_ms"])}
    log = folder / "engine.log"
    if log.exists():
        metrics.update(parse_log(log, first, last))
    else:
        warnings.append("missing engine.log")
    return metrics


def render_report(root, warmup, runs, warnings):
    lines = ["# Rendering performance", "",
             "All durations are in milliseconds. Each run uses the final 120-frame profiler ring "
             f"after excluding frame indices below {warmup}. N counts complete graphics frames. "
             "P95 is the nearest-rank 95th percentile. A dash marks missing evidence.", "",
             "GPU frame spans the D3D12 queue timestamps from thumbnails through editor UI. "
             "Scene excludes those two UI stages. Neither measure includes asynchronous CUDA work, "
             "CPU waits, nor presentation. CPU graph covers recording. Submit covers the queue call scope. "
             "Changes are cinematic minus baseline, matched by backend and case.", "",
             "| Backend | Case | Build | N | GPU median | GPU P95 | Change | Scene median | CPU graph | Submit |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]

    def fmt(x):
        return "—" if x is None else f"{x:.3f}"

    def cell(data, metric, key="median"):
        return fmt(data.get(metric, {}).get(key))

    def row(*values):
        lines.append("| " + " | ".join(map(str, values)) + " |")

    for (backend, case, build), data in runs.items():
        gpu = data.get("GPU frame", {})
        ref = runs.get((backend, case, "baseline"), {}).get("GPU frame", {}).get("median")
        diff = gpu["median"] - ref if ref is not None and build == "cinematic" and "median" in gpu else None
        row(backend, case, build, gpu.get("n", "—"), fmt(gpu.get("median")), fmt(gpu.get("p95")),
            fmt(diff), cell(data, "GPU Scene"), cell(data, "CPU Scene graph"), cell(data, "CPU Queue submission"))

    lines += ["", "## Sampled memory peaks in MiB", "",
              "Each column is a sampled high-water mark including startup. Graph totals use concurrent "
              "transient and persistent bytes. History is included in persistent. CSM and atlas are "
              "reported separately. DXGI local is sampled process usage, which includes resources "
              "outside the graph. These independent peaks cannot be summed.", "",
              "| Backend | Case | Build | Graph | Transient | Persistent | History | CSM | Atlas | DXGI local |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, data in runs.items():
        row(*key, *(cell(data, "Memory " + label, "peak") for label in
                    ("graph", "transient", "persistent", "histories", "CSM", "atlas", "DXGI local")))
    if warnings:
        lines += ["", "## Coverage notes", ""] + ["- " + warning for warning in warnings]

    lines += ["", "## GPU breakdown", "",
              "Group rows sum pass times within each frame before taking medians. Lighting rows are "
              "delayed nested timestamps sampled from the engine log. The graph already includes those "
              "costs. Pass scopes exclude their entry barriers. Counts, means, peaks, individual mip "
              "timings and CPU scopes are in [Performance.csv](Performance.csv)."]
    columns = ["Lighting CSM", "Lighting GI", "Lighting composition", "Group GTAO",
               "Group bloom", "Group metering", "Pass TAA_Pass", "Pass Tonemap_Pass"]
    lines += ["", "| Backend | Case | Build | CSM | GI | Compose | GTAO | Bloom | Meter | TAA | Tone |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, data in runs.items():
        row(*key, *(cell(data, label) for label in columns))

    (root / "Performance.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    with (root / "Performance.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        measures = ("n", "median", "p95", "mean", "peak")
        writer.writerow(["backend", "case", "build", "metric", "unit", *measures])
        for key, data in runs.items():
            for metric, values in sorted(data.items()):
                unit = "MiB" if metric.startswith("Memory ") else "ms"
                writer.writerow([*key, metric, unit, *(values.get(m, "") for m in measures)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--warmup", type=int, default=60, help="first included frame index")
    args = parser.parse_args()
    runs, warnings = {}, []
    for backend in BACKENDS:
        for case in CASES:
            for build in BUILDS:
                folder = args.root / build / backend / case
                label = f"{backend} {case} {build}"
                if not (folder / "profile.csv").is_file():
                    warnings.append(label + " missing profile")
                    continue
                notes = []
                runs[backend, case, build] = read_run(folder, args.warmup, notes)
                warnings.extend(label + " " + note for note in notes)
    if not runs:
        parser.error("no profiles found")
    render_report(args.root, args.warmup, runs, warnings)
    print(f"{len(runs)} profiles, {len(warnings)} notes. See {args.root / 'Performance.md'}")


if __name__ == "__main__":
    main()
