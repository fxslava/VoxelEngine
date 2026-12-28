"""Audit one DX12 ISOLITH_VG_TRACE capture. See docs/vg-allocation.md for assumptions."""
import argparse
import csv
import json
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from analyze_wave41 import dist, table

STRIDE = 60
EMPTY, DEFERRED = 0xffffffff, 0xfffffffe
CLASSES = [base + base*i//4 for power in range(6, 18)
           for base in [1 << power] for i in range(4) if base + base*i//4 <= 131072]


def read_stages(path):
    frames = {}
    timings = defaultdict(dict)
    with path.open(newline="") as stream:
        for r in csv.DictReader(stream):
            n, name = int(r["frame"]), r["stage"]
            if name in timings[n] or int(r["gpu_end"]) < int(r["gpu_begin"]):
                raise ValueError(f"Bad stage {n} {name}")
            timings[n][name] = float(r["duration_us"])
            frames[n] = {k: int(r[k]) for k in ("frame", "capacity", "emitted", "required",
                                                "incoming", "reuse", "scratch_bytes", "minimum_lod", "uncovered")}
    if not frames or list(frames) != list(range(1, len(frames)+1)):
        raise ValueError("Expected contiguous compute frames from 1")
    if any("diagnostics" not in t or "density" not in t for t in timings.values()):
        raise ValueError("Incomplete timestamp sequence")
    return frames, timings


class Append:
    """Replay the same admitted pages with a tail cursor, packing only on pressure."""
    def __init__(self):
        self.cursor = 0
        self.live = {}

    def step(self, r, current):
        # A surviving cap may change even if its length is unchanged. Assume
        # replacement of the whole capped run on every non-reuse tick.
        kept = {key: run for key, run in current.items()
                if run[2] == "survivor" and key in self.live and self.live[key][:2] == run[:2]
                and (not run[3] or r["reuse"])}
        retain = sum(run[1] for run in kept.values())
        appended = r["emitted"] - retain
        compact = self.cursor + appended > r["capacity"]
        self.cursor = r["emitted"] if compact else self.cursor + appended
        self.live = current
        r.update(append_swap=int(compact), append_hole_bytes=(self.cursor-r["emitted"])*STRIDE,
                 append_copy_bytes=retain*STRIDE if compact else 0,
                 append_payload_bytes=appended*STRIDE)


def inspect(r, pages, stages, model):
    copied = relocated = avoided = classes = oversized = 0
    padding = packed = 0
    body = drawn = caps = waiting = deferred = empty = 0
    runs, intervals, slots = {}, [], set()
    for p in pages:
        slot, offset, old, size, draw = map(int, (p["slot"], p["offset"], p["previous_offset"],
                                                p["body"], p["draw"]))
        kind = p["kind"]
        if slot in slots or int(p["capacity"]) != r["capacity"]:
            raise ValueError(f"Bad binding at frame {r['frame']}, slot {slot}")
        slots.add(slot)
        if offset >= DEFERRED:
            waiting += kind == "waiting"
            empty += offset == EMPTY and kind != "waiting"
            deferred += offset == DEFERRED
            if draw:
                raise ValueError("Invalid slice submitted to draw")
            continue
        length = max(size, draw)  # hidden bodies stay resident, caps exist only on visible runs
        key = tuple(p[k] for k in ("lod", "x", "y", "z"))
        if key in runs or not length or (draw and draw < size):
            raise ValueError(f"Bad physical run {key}")
        runs[key] = (p["revision"], length, kind, length-size)
        reserved = int(p.get("reserved", length))
        if reserved < length:
            raise ValueError(f"Undersized reservation {key}")
        padding += reserved-length
        packed |= int(p.get("packed", 0))
        intervals.append((offset, offset+reserved))
        body += size
        drawn += draw
        caps += length - size
        cls = next((c for c in CLASSES if c >= length), None)
        if cls is None:
            oversized += 1
        else:
            classes += cls - length
        if kind == "survivor" and old < DEFERRED:
            requested = int(p.get("copied", size if "copy_survivors" in stages else 0))
            if requested not in (0, size) or (requested and "copy_survivors" not in stages):
                raise ValueError(f"Invalid copy size {key}")
            if requested:
                copied += size
                if old != offset:
                    relocated += size
            elif r["reuse"] or "copied" in p:
                avoided += size
            elif size:
                raise ValueError("Unaccounted survivor payload")
    head, holes = 0, []
    for first, last in sorted(intervals):
        if first < head or last > r["capacity"]:
            raise ValueError(f"Overlapping or out-of-range slice at {r['frame']}")
        holes.append(first-head)
        head = last
    if body + caps != r["emitted"]:
        raise ValueError(f"Slice and emit totals differ at {r['frame']}")
    tail = r["capacity"] - head
    free = tail + sum(holes)
    largest = max([tail, *holes])
    r.update(resident=len(slots), runs=len(runs), waiting=waiting, deferred=deferred, empty=empty,
             pair_bytes=2*r["capacity"]*STRIDE, occupied_bytes=r["emitted"]*STRIDE,
             drawn_bytes=drawn*STRIDE, cap_bytes=caps*STRIDE, hidden_bytes=(body+caps-drawn)*STRIDE,
             copy_bytes=copied*STRIDE, relocated_bytes=relocated*STRIDE,
             same_offset_copy_bytes=(copied-relocated)*STRIDE, reuse_saved_bytes=avoided*STRIDE,
             internal_bytes=padding*STRIDE, packed=packed, holes_bytes=sum(holes)*STRIDE, free_bytes=free*STRIDE,
             largest_free_bytes=largest*STRIDE, external_fraction=round(1-largest/free, 6) if free else 0,
             class_padding_bytes=classes*STRIDE, class_oversize=oversized,
             class_over_budget=int(r["emitted"]+classes > r["capacity"]),
             compute_us=round(sum(stages.values()), 3))
    model.step(r, runs)


def analyze(path, out, window=None):
    frames, stages = read_stages(path)
    first, last = window or (1, len(frames))
    if not 1 <= first <= last <= len(frames):
        raise ValueError(f"Invalid frame range for {len(frames)} frames")
    model = Append()
    with Path(str(path)+".pages.csv").open(newline="") as stream:
        groups = groupby(csv.DictReader(stream), lambda p: int(p["frame"]))
        n, pages = next(groups, (None, None))
        for tick, row in frames.items():
            inspect(row, pages if tick == n else (), stages[tick], model)
            if tick == n:
                n, pages = next(groups, (None, None))
        if n is not None:
            raise ValueError("Unmatched allocation frames")
    selected = [r for tick, r in frames.items() if first <= tick <= last]
    stage_us = defaultdict(list)
    for r in selected:
        for k, v in stages[r["frame"]].items():
            stage_us[k].append(v)
    summary = dict(first=first, last=last,
                   totals={k: sum(r[k] for r in selected) for k in (
                       "copy_bytes", "relocated_bytes", "same_offset_copy_bytes", "reuse_saved_bytes",
                       "append_swap", "append_copy_bytes", "append_payload_bytes", "class_over_budget", "reuse")},
                   metrics={k: dist(r[k] for r in selected) for k in selected[0] if k != "frame"},
                   stage_us={k: dist(values) for k, values in stage_us.items()})
    out.mkdir(parents=True, exist_ok=True)
    table(out/"allocator.csv", selected)
    (out/"allocator.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--frames", type=int, nargs=2, metavar=("FIRST", "LAST"))
    args = parser.parse_args()
    result = analyze(args.trace, args.output or args.trace.parent, args.frames)
    print(json.dumps(result["totals"]))
