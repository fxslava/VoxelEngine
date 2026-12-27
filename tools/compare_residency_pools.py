"""Count physical CUDA work independently of Vista queue and draw nominations."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re

RESOURCES = ("", "density", "mesh", "table", "staging", "interop")
COPIES = {"cudaH2D", "cudaD2H", "cudaD2D", "cudaKernelD2D"}
WORK = set("""densityLoad densityEvict densityAdd fillWindow fillComposed fillDecoded fillEdit
physicalMapping meshBind meshClear meshRelocate bakeRefresh bakeAdd runRefresh runAdd
add publish evict meshEmpty estimateReject stagingPending request dirtyNeed feedbackConsumed
meshLoad meshGovernor meshCold densityCold meshReplacement scratchDenied meshDenied
tableMismatch slotChange cascadeInvalid""".split())


def raster(folder, tail):
    with (folder / "raster.csv").open(newline="") as src:
        rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(src)]
    if not rows or any(a["frame"] >= b["frame"] for a, b in zip(rows, rows[1:])):
        raise ValueError(f"{folder} has no ordered raster sequence")

    def interval(samples):
        fixed = [s for s in samples if s["sameView"]]
        changed = [s for s in fixed if s["changed"]]
        return dict(frames=len(samples), alignedFixed=len(fixed), changedFrames=len(changed),
                    firstChange=changed[0] if changed else None,
                    untagged=sum(s["untagged"] for s in samples),
                    adjacent=sum(max(0, s["adjacentChanged"]) for s in samples),
                    aligned=sum(max(0, s["changed"]) for s in samples),
                    fixed={k: sum(s[k] for s in fixed) for k in ("changed", "gained", "lost")},
                    end=samples[-1])
    return dict(all=interval(rows), tail=interval(rows[-tail:]) if tail else None)


def measure(folder, tail=0):
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8-sig"))
    expected = int(re.search(r"--exit-after-frame (\d+)", meta["args"])[1])
    pixels = raster(folder, tail)
    if meta["backend"] != "cu":
        return dict(run=meta, raster=pixels)
    counts, levels, traffic = Counter(), defaultdict(Counter), defaultdict(Counter)
    first, frames = {}, [Counter() for _ in range(expected)]
    seen, released, returns = set(), set(), set()
    frequency = defaultdict(Counter)
    fills, bakes, owners, handles, grants, mapped = set(), set(), {}, {}, set(), {}
    frame = occupied = capacity = 0

    def mark(name):
        counts[name] += 1
        levels[lod][name] += 1
        frames[frame][name] += 1
        if name in ("repeatRequest", "repeatBake", "repeatFill", "densityEvict", "evict",
                    "meshGovernor", "returnRows", "slotReassigned"):
            frequency[name][key] += 1
        if name not in first:
            first[name] = dict(frame=frame + 1, key=key, slot=slot, value=value)

    with (folder / "events.csv").open("rb") as src:
        if next(src).strip() != b"us,event,lod,x,y,z,slot,revision":
            raise ValueError("unexpected page trace")
        for row in src:
            event = row.split(b",", 2)[1].decode("ascii")
            if event == "present":
                frame += 1
                continue
            if event.startswith("cuda") or event in ("fenceWait", "publicationWait"):
                _, _, _, status, _, _, slot, value = row.split(b",")
                pool = RESOURCES[int(slot)] if event.startswith("cuda") else "graphics"
                stats = traffic[pool]
                stats[event + "Calls"] += 1
                stats[event + ("Bytes" if event in COPIES else "Us")] += int(value)
                if event.startswith("cuda") and int(status):
                    busy = event == "cudaEventPoll" and int(status) == 600
                    stats["notReady" if busy else "errors"] += 1
                continue
            if event not in WORK:
                continue
            _, _, lod, x, y, z, slot, value = row.split(b",")
            key = tuple(map(int, (lod, x, y, z)))
            lod, slot, value = key[0], int(slot), int(value)
            mark(event)
            if event == "densityLoad":
                capacity = slot
                if occupied != value:
                    mark("ledgerDisagreement")
            elif event == "meshLoad":
                if slot and counts["meshLimit"] not in (0, slot):
                    mark("limitChanged")
                counts["meshLimit"] = slot
                counts["peakLive"] = max(counts["peakLive"], value)
            elif event in ("request", "dirtyNeed"):
                if key in seen:
                    mark("repeatRequest")
                seen.add(key)
                if key in released:
                    returns.add(key)
                    mark("returnRows")
            elif event == "evict":
                released.add(key)
            elif event in ("add", "publish"):
                if key in released:
                    mark("returnedMesh")
                    released.remove(key)
            elif event == "densityAdd":
                if key in grants:
                    mark("regrant")
                if slot in owners and owners[slot] != key:
                    mark("slotReassigned")
                owners[slot] = key
                grants.add(key)
                occupied += 1
            elif event == "densityEvict":
                if occupied < capacity:
                    mark("evictedWithSlack")
                    first["evictedWithSlack"].setdefault("free", capacity - occupied)
                occupied -= 1
            elif event.startswith("fill"):
                if (key, value) in fills:
                    mark("repeatFill")
                    mark("repeat" + event[0].upper() + event[1:])
                fills.add((key, value))
            elif event.startswith("bake"):
                if (key, value) in bakes:
                    mark("repeatBake")
                bakes.add((key, value))
            elif event.startswith("run"):
                if slot in handles and handles[slot] != key:
                    mark("handleReassigned")
                handles[slot] = key
            elif event == "physicalMapping":
                if value < 0xfffffffb:
                    mark("mapSet")
                    if key in mapped and mapped[key] != value:
                        mark("remappedSlot")
                    mapped[key] = value
                else:
                    mark("mapClear")
    if frame != expected:
        raise ValueError(f"{folder} recorded {frame}/{expected} presents")
    if meta["decisions"]:
        counts.update(uniqueRequests=len(seen), uniqueReturns=len(returns))
    quiet = sum(frames[-tail:], Counter()) if tail else None
    if tail:
        r = pixels["tail"]
        if (len(frames) < tail or r["alignedFixed"] != tail or r["untagged"]
                or any(r["fixed"].values()) or not r["end"]["terrain"]
                or (counts["feedbackConsumed"] and not quiet["feedbackConsumed"])
                or any(quiet[k] for k in WORK - {"meshLoad", "densityLoad", "feedbackConsumed",
                                                 "request", "dirtyNeed", "stagingPending"})):
            raise ValueError(f"{folder} did not converge over {tail} frames")
    peaks = {name: dict(distinct=len(hist), mostFrequent=hist.most_common(5))
             for name, hist in frequency.items()}
    return dict(run=meta, counts=counts, first=first, perLod=levels, traffic=traffic, peaks=peaks,
                raster=pixels, tail=quiet, frames=frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--tail", type=int, default=0, help="require stable final N frames")
    parser.add_argument("--quiet-range", type=int, nargs=2, metavar=("START", "END"),
                        help="check 1-based inclusive unedited interval for churn before sculpt")
    args = parser.parse_args()
    runs = {p.name: measure(p, args.tail) for p in args.runs}
    if len(runs) != len(args.runs):
        parser.error("run names must be distinct")
    def workload(m):
        return (m["scene"], m["terrain"], m["decisions"],
                re.sub(r"--capture-dir \S+", "", m["args"]).strip())
    if len({workload(r["run"]) for r in runs.values()}) != 1:
        parser.error("mismatched workload, scene or decision mode")
    args.output.write_text(json.dumps(runs, indent=2), encoding="utf-8")
    if args.quiet_range:
        start, end = args.quiet_range
        for name, run in runs.items():
            if not 1 <= start <= end <= len(run["frames"]):
                parser.error("invalid unedited interval")
            window = sum(run["frames"][start-1:end], Counter())
            events = "densityAdd densityEvict bakeRefresh bakeAdd evict request dirtyNeed physicalMapping"
            if any(window[e] for e in events.split()):
                raise ValueError(f"{name} churn or unresolved work in {start}..{end}: {window}")
    for name, result in runs.items():
        print(name, dict(result.get("counts", {})), result["raster"]["all"]["fixed"])


if __name__ == "__main__":
    main()
