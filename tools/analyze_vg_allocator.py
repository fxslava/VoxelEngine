"""Audit one DX12 ISOLITH_VG_TRACE capture. See docs/vg-allocation.md for assumptions."""
import argparse
import csv
import json
import re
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
    def __init__(self, stride=STRIDE):
        self.cursor = 0
        self.live = {}
        self.stride = stride

    def step(self, r, current):
        stride = self.stride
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
        r.update(append_swap=int(compact), append_hole_bytes=(self.cursor-r["emitted"])*stride,
                 append_copy_bytes=retain*stride if compact else 0,
                 append_payload_bytes=appended*stride)


def inspect(r, pages, stages, model, history=None):
    stride = model.stride
    active, passive = history if history is not None else ({}, {})
    target = {}
    copied = relocated = avoided = classes = oversized = 0
    padding = packed = moved = allocated = 0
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
        owner = key, p["revision"], size
        prior = passive.get(slot)
        if history is not None:
            target[slot] = owner, offset, reserved, kind
            allocated += not prior or prior[1:3] != (offset, reserved)
            moved += kind == "survivor" and old < DEFERRED and old != offset
            if "copied" in p and kind == "survivor" and size and int(p["copied"]) == 0:
                # Matching lengths alone would accept a stale body after a
                # same-sized rebake, slot reassignment or deferred handle.
                src = active.get(slot)
                if (not prior or prior[:2] != (owner, offset) or not src or
                        src[:2] != (owner, old) or src[3] != "survivor"):
                    raise ValueError(f"Unproven mirror reuse at frame {r['frame']}, slot {slot}")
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
    if history is not None:
        history[:] = target, active
    r.update(resident=len(slots), runs=len(runs), waiting=waiting, deferred=deferred, empty=empty,
             reservations_changed=allocated, survivor_offset_changes=moved, stride=stride,
             pair_bytes=2*r["capacity"]*stride, occupied_bytes=r["emitted"]*stride,
             drawn_bytes=drawn*stride, cap_bytes=caps*stride, hidden_bytes=(body+caps-drawn)*stride,
             copy_bytes=copied*stride, relocated_bytes=relocated*stride,
             same_offset_copy_bytes=(copied-relocated)*stride, reuse_saved_bytes=avoided*stride,
             internal_bytes=padding*stride, packed=packed, holes_bytes=sum(holes)*stride, free_bytes=free*stride,
             largest_free_bytes=largest*stride, external_fraction=round(1-largest/free, 6) if free else 0,
             class_padding_bytes=classes*stride, class_oversize=oversized,
             class_over_budget=int(r["emitted"]+classes > r["capacity"]),
             compute_us=round(sum(stages.values()), 3))
    model.step(r, runs)


def analyze(path, out, window=None, stride=None):
    frames, stages = read_stages(path)
    first, last = window or (1, len(frames))
    if not 1 <= first <= last <= len(frames):
        raise ValueError(f"Invalid frame range for {len(frames)} frames")
    if stride is None:
        receipt = path.with_name("run.json")
        env = json.loads(receipt.read_text()).get("env", {}) if receipt.exists() else {}
        log = path.with_name("engine.log")
        logged = re.findall(r"DX12 terrain stride (\d+) bytes", log.read_text(errors="replace")) if log.exists() else []
        stride = int(env.get("ISOLITH_VERTEX_BYTES", logged[0] if logged else STRIDE))
        if any(int(v) != stride for v in logged):
            raise ValueError(f"Vertex stride mismatch in {path}")
    if stride not in (16, 24, 32, 48, 60):
        raise ValueError(f"Unexpected stride {stride}")
    model = Append(stride)
    history = [{}, {}]
    with Path(str(path)+".pages.csv").open(newline="") as stream:
        groups = groupby(csv.DictReader(stream), lambda p: int(p["frame"]))
        n, pages = next(groups, (None, None))
        for tick, row in frames.items():
            inspect(row, pages if tick == n else (), stages[tick], model, history)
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
                       "reservations_changed", "survivor_offset_changes", "packed",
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
    parser.add_argument("--stride", type=int, help="Override run.json terrain vertex bytes (legacy default 60)")
    args = parser.parse_args()
    result = analyze(args.trace, args.output or args.trace.parent, args.frames, args.stride)
    print(json.dumps(result["totals"]))
