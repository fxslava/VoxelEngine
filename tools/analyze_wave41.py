"""Audit per-editor ISOLITH_PAGE_TRACE captures without importing the engine.

python tools/analyze_wave41.py path/to/bench [--output path/to/results]

Each child contains events.csv and engine.log from ONE camera route, one
scene with a terrain-only revision namespace and one process. Do not mix
scenes, trace numbering, or VXD generations. Frame bins end at Present
return, including pacing and captures. CPU packet selection is evidence
of submission, not pixel visibility or scanout. Wait samples overlap
other intervals. Never sum them to obtain total GPU cost.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re


def dist(samples):
    """Nearest-rank quantiles, no extrapolation of missing observations."""
    s = sorted(samples)
    if not s:
        return None
    d = {"n": len(s), "mean": round(sum(s)/len(s), 3), "max": s[-1]}
    for p in (50, 95, 99):
        d[f"p{p}"] = s[math.ceil(p*len(s)/100)-1]
    return d


def table(path, rows):
    fields = dict.fromkeys(k for row in rows for k in row)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        if fields:
            writer.writeheader()
            writer.writerows(rows)


def records(log, name):
    return [dict(re.findall(r"(\w+)=([^\s]+)", line))
            for line in log.splitlines() if f"[{name}]" in line]


def pressure(log, out):
    series = []
    for line in log.splitlines():
        if "[Adaptive]" not in line:
            continue
        backend, frame, *pairs = line.split("[Adaptive] ")[1].split()
        row = dict(backend=backend, frame=int(frame))
        for k, v in zip(pairs[::2], pairs[1::2]):
            if "/" in v:
                used, cap = map(int, v.split("/"))
                row[k], row[k+"_cap"] = used, cap
                if cap:
                    row[k+"_fraction"] = round(used/cap, 6)
            elif v in ("true", "false"):
                row[k] = int(v == "true")
            else:
                row[k] = float(v)
        series.append(row)
    table(out/"pressure.csv", series)
    samples = {k: dist(row[k] for row in series if k in row)
               for k in sorted({k for row in series for k in row} - {"frame", "backend"})}
    for key, pattern in (
            ("dxgi_local_mib", r"DXGI local (\d+) MiB"),
            ("dx12_mesh_mib", r"Mesh budget .*?effective (\d+) MiB"),
            ("cuda_mesh_mib_per_buffer", r"\[PingPongMeshCache\] 2 x (\d+) MiB"),
            ("terrain_ram_peak_bytes", r"\[Terrain\].*?RAM \d+ B peak (\d+) B"),
            ("terrain_evictions", r"\[Terrain\].*?evictions (\d+)"),
            ("dx12_planning_us", r"(\d+) us planning"),
            ("cuda_compaction_peak_us", r"Compaction: .*?(\d+) us peak")):
        values = list(map(int, re.findall(pattern, log)))
        if values:
            samples[key] = dist(values)
    return samples


def coverage(log, per_frame):
    dx = {int(i): int(n) for i, n in re.findall(
        r"(?:Frame|\[Vista\]) (\d+) \| requested .*?uncovered (\d+)", log)}
    cu = list(map(int, re.findall(r"Render list .*? (\d+) HOLE\(s\)", log)))
    if per_frame:
        holes = per_frame
        source = "trace coverage"
    elif dx:
        holes = [dx[i] for i in sorted(dx)]
        source = "DX12 sampled reports plus admission/gap frames"
    else:
        holes = cu
        source = "CUDA sampled reports"
    samples = {"source": source, "reports": len(holes)}
    if holes:
        first = next((i for i, n in enumerate(holes) if n == 0), None)
        samples.update(initial=holes[0], peak=max(holes), last=holes[-1],
                       first_zero_report=first+1 if first is not None else None,
                       nonzero_reports_after_first_zero=sum(n>0 for n in holes[first:])
                       if first is not None else None)
    # This signal is distinct from CPU traversal holes. Only logged on
    # pressure/failure, so absence of the message is not a measured zero.
    rejected = re.findall(r"replaced visible (\d+) rejected visible (\d+) overflow (\d+)", log)
    samples["gpu_pressure_reports"] = len(rejected)
    if rejected:
        for i,k in enumerate(("replaced", "rejected", "overflow")):
            samples[k] = sum(int(r[i]) for r in rejected)
    return samples


class Churn:
    def __init__(self):
        self.adds = Counter()
        self.evictions = Counter()
        self.last = {}
        self.reloads = Counter()
        self.delay = []
        self.previously_selected = Counter()

    def evict(self, key, frame, previous):
        self.evictions[key] += 1
        self.last[key] = frame
        if key in previous:
            self.previously_selected[key[0]] += 1

    def add(self, key, frame):
        self.adds[key] += 1
        if key in self.last:
            self.delay.append(frame - self.last.pop(key))
            self.reloads[key] += 1
            return 1
        return 0

    def summary(self):
        return dict(adds=sum(self.adds.values()), evictions=sum(self.evictions.values()),
                    reloads=len(self.delay), reloaded_keys=len(self.reloads),
                    max_reloads_per_key=max(self.reloads.values(), default=0),
                    reloads_within_30_frames=sum(t<=30 for t in self.delay),
                    reload_delay_frames=dist(self.delay),
                    evicted_after_selection_by_lod=dict(self.previously_selected))


def transitions(finer, other, counts, direction):
    """Dyadic overlap is containment. Count once per finer subvolume.

    Ignore disocclusions/exits and identical levels. A transition covering
    four fine pages contributes four events. No volume expansion at high LOD.
    """
    total = 0
    for key in finer - other:
        l, x, y, z = key
        for parent in range(l+1, 11):
            x, y, z = x//2, y//2, z//2
            if (parent, x, y, z) in other:
                counts[key][direction] += 1
                total += 1
                break
    return total


def sculpt(log, previews, matches, published, hits, fine_hits, center_hits, counts, out):
    gestures = records(log, "SculptGesture")
    commits = records(log, "SculptCommit")
    ends = [int(g["time_us"]) for g in gestures if g["event"] in ("release","cancel")]
    updates = []
    stages = defaultdict(list)
    for entry in records(log, "SculptPreview"):
        v, start = int(entry["revision"]), int(entry["input_us"])
        stamp = previews.get(v)
        update = dict(revision=v, mode=entry["mode"], dabs=int(entry["dabs"]),
                      center_key=entry.get("center_key"), input_us=start, preview_us=stamp, submissions=matches[v],
                      publications=published[v], status="unobserved")
        for key in ("queue","pick","stage","dispatch","filter","preview","sample_wait","dispatch_wait"):
            stages[key].append(int(entry[key+"_us"]))
        stages["input_to_worker_published"].append(int(entry["published_us"])-start)
        if stamp is not None and v in hits:
            submit, accept, draw, present, key, frame = hits[v]
            if start <= stamp <= submit <= accept <= draw <= present:
                last = next((t for t in ends if t>=start), None)
                update.update(status="matched", key=str(key), submit_us=submit,
                              accept_us=accept, draw_us=draw, present_us=present, frame=frame,
                              before_release=present<last if last is not None else None)
                if v in center_hits:
                    issue, accepted, selected, shown, center_key, center_frame = center_hits[v]
                    update.update(center_frame=center_frame, center_page=str(center_key),
                                  center_before_release=shown<last if last is not None else None)
                    for k, dt in (("input_to_center_present",shown-start),
                                  ("latest_input_to_center_present",shown-int(entry["latest_us"])),
                                  ("preview_to_center_submit",issue-stamp),
                                  ("center_submit_to_accept",accepted-issue),
                                  ("center_accept_to_draw",selected-accepted),
                                  ("center_draw_to_present",shown-selected)):
                        stages[k].append(dt)
                        update[k+"_us"] = dt
                if v in fine_hits:
                    _, _, _, fine_present, fine_key, fine_frame = fine_hits[v]
                    update.update(fine_frame=fine_frame, fine_key=str(fine_key),
                                  input_to_fine_present_us=fine_present-start,
                                  fine_before_release=fine_present<last if last is not None else None)
                    stages["input_to_fine_present"].append(fine_present-start)
                for k, dt in (("input_to_present",present-start),
                              ("latest_input_to_present",present-int(entry["latest_us"])),
                              ("preview_to_submit",submit-stamp),
                              ("submit_to_accept",accept-submit),
                              ("accept_to_draw",draw-accept), ("draw_to_present",present-draw)):
                    stages[k].append(dt)
                    update[k+"_us"] = dt
        updates.append(update)
    table(out/"updates.csv", updates)
    for c in commits:
        stages["commit"].append(int(c["commit_us"]))
    dabs = sum(u["dabs"] for u in updates)
    preview_submissions = sum(u["submissions"] for u in updates)
    return dict(previews=len(updates), dabs=dabs, commits=len(commits),
                gestures=[g["event"] for g in gestures], withdrawals=counts["withdraw"],
                submitted_for_preview_revisions=preview_submissions,
                preview_refreshes_per_dab=round(preview_submissions/dabs,4) if dabs else None,
                center_samples=sum(bool(u["center_key"]) for u in updates),
                matched_center_updates=len(stages.get("input_to_center_present",[])),
                center_before_release_updates=sum(u.get("center_before_release") is True for u in updates),
                fine_before_release_updates=sum(u.get("fine_before_release") is True for u in updates),
                all_refresh_submissions_per_dab=round(counts["refresh"]/dabs,4) if dabs else None,
                matched_updates=sum(u["status"]=="matched" for u in updates),
                before_release_updates=sum(u.get("before_release") is True for u in updates),
                stages_us={k: dist(v) for k,v in sorted(stages.items())})


def analyze(folder, out):
    out.mkdir(exist_ok=True, parents=True)
    log = (folder/"engine.log").read_text(encoding="utf-8-sig",errors="replace")
    churn, density = Churn(), Churn()
    previous, selected = set(), set()
    regions = defaultdict(Counter)
    preview, inflight, ready, hits = {}, {}, {}, {}
    pending, fine_hits, center_hits = [], {}, {}
    centers = {int(r["revision"]): tuple(map(int,r["center_key"].split(",")))
               for r in records(log,"SculptPreview") if "center_key" in r}
    matches, published = Counter(), Counter()
    frames, coverage_trace = [], []
    waits, unique = defaultdict(list), defaultdict(set)
    last_revisions = {}
    reversals = 0
    counts, frame_counts, lod_counts = Counter(), Counter(), Counter()
    checked, changed, repeated = 0, 0, 0
    refreshed = set()
    begin = last = None
    with (folder/"events.csv").open(newline="",encoding="utf-8-sig") as f:
        rows = csv.reader(f)
        if next(rows,None) != "us,event,lod,x,y,z,slot,revision".split(","):
            raise ValueError(f"{folder}: invalid trace header")
        for row in rows:
            t, event, lod, x, y, z, slot, revision = row
            t, v, slot = int(t), int(revision), int(slot)
            key = int(lod),int(x),int(y),int(z)
            frame = len(frames)+1
            counts[event] += 1
            frame_counts[event] += 1
            if event == "refreshStats":
                counts["slotChecks"] += slot
                counts["refreshDeferred"] += v
            if event == "preview":
                preview[v] = t
            elif event == "evict":
                churn.evict(key,frame,previous)
                inflight.pop(key,None)
                ready.pop(key,None)
                last_revisions.pop(key,None)
            elif event == "add":
                frame_counts["reload"] += churn.add(key,frame)
            elif event == "densityAdd":
                density.add(key,frame)
            elif event == "densityEvict":
                density.evict(key,frame,previous)
            elif event == "refresh":
                matches[v] += 1
                inflight[key] = v,t,slot
                repeated += key in refreshed
                refreshed.add(key)
            elif event == "publish":
                published[v] += 1
                job = inflight.pop(key,None)
                if job and job[0] == v:
                    checked += 1
                    changed += slot != job[2]
                    ready[key] = v,job[1],t
            elif event == "draw":
                selected.add(key)
                lod_counts[key[0]] += 1
                unique[key[0]].add(key)
                if v < last_revisions.get(key,0):
                    reversals += 1
                last_revisions[key] = v
                want = v not in hits or (not key[0] and v not in fine_hits) or (v in centers and v not in center_hits)
                if v in preview and want and key in ready and ready[key][0]==v:
                    _, submit, accept = ready[key]
                    if preview[v] <= submit <= accept <= t:
                        pending.append((v,submit,accept,t,key))
            elif event.endswith("Wait"):
                waits[event].append(v)
                frame_counts["wait_us"] += v
            elif event == "coverage":
                coverage_trace.append(v)
                frame_counts["holes"] += v
                frame_counts["requests"] += slot
            elif event == "presentBegin":
                begin = t
            elif event == "present":
                for rev, submit, accept, draw, k in pending:
                    hits.setdefault(rev,(submit,accept,draw,t,k,frame))
                    if rev in centers and tuple(c >> k[0] for c in centers[rev]) == k[1:]:
                        center_hits.setdefault(rev,(submit,accept,draw,t,k,frame))
                    if not k[0]:
                        fine_hits.setdefault(rev,(submit,accept,draw,t,k,frame))
                pending.clear()
                finer = transitions(selected, previous, regions, "refine")
                coarser = transitions(previous, selected, regions, "coarsen")
                frames.append(dict(frame=frame, us=t, interval_us=t-last if last is not None else None,
                                   present_us=t-begin if begin is not None else None,
                                   holes=frame_counts["holes"] if frame_counts["coverage"] else None,
                                   requests=frame_counts["requests"] if frame_counts["coverage"] else None,
                                   refine=finer, coarsen=coarser, selected=len(selected),
                                   lod0=sum(k[0]==0 for k in selected),
                                   **{e:frame_counts[e] for e in ("add","evict","reload","refresh",
                                      "publish","densityAdd","densityEvict","fenceWait","wait_us")}))
                previous, selected, last, begin = selected, set(), t, None
                refreshed.clear()
                frame_counts.clear()
    if not frames:
        if "DX12 session finished" in log:
            return dict(frames=None, events=dict(counts), coverage=coverage(log,coverage_trace),
                        note="Legacy renderer has no editor Present instrumentation")
        raise ValueError(f"{folder}: no Present returns")
    table(out/"frames.csv", frames)
    spatial = [dict(lod=k[0],x=k[1],y=k[2],z=k[3],refine=regions[k]["refine"],
                    coarsen=regions[k]["coarsen"],adds=churn.adds[k],evictions=churn.evictions[k],
                    reloads=churn.reloads[k]) for k in sorted(regions.keys()|churn.adds.keys()|churn.evictions.keys())]
    table(out/"regions.csv", spatial)
    args_path = folder/"args.json"
    args = json.loads(args_path.read_text(encoding="utf-8-sig")) if args_path.is_file() else []
    limit = int(args[args.index("--exit-after-frame")+1]) if "--exit-after-frame" in args else len(frames)
    return dict(frames=len(frames), requested_frames=limit, events=dict(counts),
                requested_interval_us=dist(r["interval_us"] for r in frames[1:limit]),
                requested_refreshes=sum(r["refresh"] for r in frames[:limit]),
                requested_lod0_per_frame=dist(r["lod0"] for r in frames[:limit]),
                frame_us=dist(r["interval_us"] for r in frames[1:]),
                present_us=dist(r["present_us"] for r in frames if r["present_us"] is not None),
                waits_us={k: dict(distribution=dist(v), total=sum(v)) for k,v in waits.items()},
                pressure=pressure(log,out), coverage=coverage(log,coverage_trace),
                pages=churn.summary(), density=density.summary() if density.adds else None,
                selected_by_lod=dict(lod_counts),
                unique_selected_by_lod={l:len(keys) for l,keys in unique.items()},
                fine_pages_per_frame=dist(r["lod0"] for r in frames),
                fine_pages_last_60_frames=dist(r["lod0"] for r in frames[-60:]),
                frames_with_fine=sum(r["lod0"]>0 for r in frames),
                retained_draw_revision_regressions=reversals,
                refine=sum(r["refine"] for r in frames),coarsen=sum(r["coarsen"] for r in frames),
                changing_regions=sum(r["refine"]+r["coarsen"]>0 for r in spatial),
                bidirectional_regions=sum(bool(r["refine"] and r["coarsen"]) for r in spatial),
                matched_refresh_slot_checks=checked, matched_slot_changes=changed if checked else None,
                slot_change_alarms=counts["slotChange"] if counts["refresh"] else None,
                repeated_refresh_in_present_interval=repeated if counts["refresh"] else None,
                sculpt=sculpt(log,preview,matches,published,hits,fine_hits,center_hits,counts,out),
                logged_errors=log.count("[error]"),
                reached_frame_limit="Frame limit reached" in log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.bench
    results = {}
    for folder in sorted(args.bench.iterdir()):
        if not (folder/"events.csv").is_file():
            continue
        if not (folder/"engine.log").exists():
            print(folder.name, "missing engine.log, skipping incomplete run")
            continue
        result = analyze(folder,output/"analysis"/folder.name)
        results[folder.name] = result
        if result["frames"] is None:
            print(folder.name, result["note"])
            continue
        print(folder.name, result["frames"], "frames", result["pages"]["reloads"], "reloads",
              result["refine"]+result["coarsen"], "LOD changes",result["sculpt"]["matched_updates"],
              "matched preview updates")
    if not results:
        raise ValueError("No events.csv traces found")
    (output/"summary.json").write_text(json.dumps(results,indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
