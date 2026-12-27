"""Replay normalized ISOLITH queue snapshots. See tests/residency_replay.md."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
from collections import Counter

MASK = (1 << 20) - 1
FIELDS = ("requests", "victims", "admit", "exchange", "retire", "retain", "refresh", "defer")


def key(x, y=0, z=0, lod=0):
    if not 0 <= lod < 11 or any(not -(1 << 19) <= c < (1 << 19) for c in (x, y, z)):
        raise ValueError(f"unrepresentable input key {x,y,z,lod}")
    return lod << 60 | (z & MASK) << 40 | (y & MASK) << 20 | (x & MASK)


def coord(k):
    def signed(n):
        return ((n & MASK) ^ (1 << 19)) - (1 << 19)
    return signed(k), signed(k >> 20), signed(k >> 40), k >> 60


def ancestor(k, level):
    x, y, z, lod = coord(k)
    d = level - lod
    return key(x >> d, y >> d, z >> d, level)


def snapshot(name, tick):
    return dict(case=name, tick=tick, reset=False, admit=24, dispatch=32, refresh=8,
                slack=True, selected=[], pending=[], need=[], dirty=[], live=[], empty=[],
                feedback=[], root=[], interest=[])


def captures(path, limit):
    """Import phase-one dirty membership before the later owner census."""
    seen, block = 0, None
    context = dict(feedback=[], root=[], interest=[], dirtyNeed=[])
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            event = row["event"]
            if event not in context and not event.startswith("replay"):
                continue
            slot, rev = int(row["slot"]), int(row["revision"])
            k = key(*(int(row[a]) for a in ("x", "y", "z", "lod")))
            if event in context:
                context[event].append([k, rev])
            elif event == "replayStart":
                if block is not None:
                    raise ValueError("nested replay block")
                block = snapshot(path.stem, None)
                block.update(context, reset=seen == 0, frame=rev, admit=slot, recorded=[])
                context = dict(feedback=[], root=[], interest=[], dirtyNeed=[])
            elif block is None:
                raise ValueError(f"{event} before replayStart")
            elif event == "replayGrouped":
                block["grouped"] = slot
            elif event in ("replayAdmit", "replayRefresh"):
                block["recorded"].append([slot, event[6:].lower(), k])
            elif event == "replayFree":
                block.update(free=slot, dispatch=rev)
            elif event == "replayClock":
                block.update(slack=bool(slot), tick=rev)
            elif event == "replayFocus":
                block["focus"] = k
            elif event == "replayLive":
                block["live"].append([k, rev, slot])
            elif event == "replayNeed":
                distance, = struct.unpack("<f", struct.pack("<I", rev))
                block["need"].append([k, distance, bool(slot)])
            elif event == "replaySelected":
                block["selected"].append(k)
            elif event == "replayPending":
                block["pending"].append(k)
            elif event in ("replayDirty", "replayEmpty"):
                block[event[6:].lower()].append([k, rev])
            elif event == "replayEnd":
                if block["tick"] is None or "free" not in block:
                    raise ValueError("missing replayClock or replayFree")
                # Geometry can change asynchronously between classification and
                # the census. Only phase-one members were dirty for this decision.
                demanded = {k for k, _, _ in block["need"]}
                before = block.pop("dirtyNeed")
                after = [(k, rev) for k, rev in block["dirty"] if k in demanded]
                if set(map(tuple, before)) != set(after):
                    block["laterDirty"] = after
                block["dirty"] = [d for d in block["dirty"] if d[0] not in demanded] + before
                yield block
                seen += 1
                block = None
                if limit and seen >= limit:
                    return
            else:
                raise ValueError(f"unknown replay field {event}")
    if block is not None or not seen:
        raise ValueError("trace has no complete replay stream")


class Oracle:
    """Independent 6.1.1 contract, after Vista resolution. No production code linkage."""
    def __init__(self):
        self.queue = []
        self.rotation = 0

    def plan(self, p, dx_handoff=False):
        if p["reset"]:
            self.__init__()
        need = {k: (d, g) for k, d, g in p["need"]}
        hot = {k: t for k, t, cost in p["live"]}
        dirty = {k for k, revision in p["dirty"]}
        for k in need.keys() | hot.keys() | dirty | set(p["selected"]):
            if not 0 <= k < (11 << 60):
                raise ValueError(f"unknown cascade for key {k}")
        if not 0 <= p["free"] <= (1 << 20) or min(p["admit"], p["dispatch"], p["refresh"]) < 0:
            raise ValueError("invalid supply or budget")
        if len(need) != len(p["need"]) or len(hot) != len(p["live"]):
            raise ValueError("expected deduplicated planning snapshot")
        if any(not math.isfinite(distance) or distance < 0 for distance, g in need.values()):
            raise ValueError("invalid distance")
        if any(t > p["tick"] for t in hot.values()):
            raise ValueError("temperature is from a future selection")
        parents = {ancestor(k, (k >> 60) + 1) for k in hot if k >> 60 < 10}
        additions = sorted(need.keys() - hot.keys() - dirty,
                           key=lambda k: (-(k >> 60), not need[k][1], need[k][0], k))
        victims = sorted(hot.keys() - need.keys() - parents,
                         key=lambda k: (k >> 60, hot[k], k))
        granted = additions[:min(p["admit"], p["free"] + len(victims))]
        exchanged = victims[:max(0, len(granted) - p["free"])]
        retired = [k for k in victims[len(exchanged):]
                   if not p["slack"] or not hot[k] or p["tick"] - hot[k] > 24]
        retained = sorted(hot.keys() - set(retired + exchanged))

        # Carry unserved work ahead of new revisions. Only service the focus
        # reserve when contested. The last open place belongs to ordinary work.
        work = dirty.intersection(need)
        old = [k for k in self.queue if k in work]
        self.queue = old + sorted(work - set(old), key=lambda k: (need[k][0], -(k >> 60), k))
        count = min(p["refresh"], len(self.queue))
        priority = []
        if "focus" in p and 1 < count < len(self.queue):
            drawn = set(p["selected"])
            family = {k >> 60: k for k in self.queue if ancestor(p["focus"], k >> 60) == k}
            finest = family[min(family)] if family else None
            active = next((k for k in reversed(self.queue) if k in drawn and k in family.values()), None)
            def reserve(k):
                if k is not None and k not in priority and len(priority) < count - 1:
                    priority.append(k)
            reserve(active)
            if dx_handoff:
                # The DX snapshot adapter seeds fresh slots. A hidden dirty
                # child under a selected parent can share a quarter slice.
                tip = coord(p["focus"])
                available = count // 4
                for k in self.queue:
                    level = (k >> 60) + 1
                    if not available or level > 10 or k in priority:
                        continue
                    parent = ancestor(k, level)
                    if parent in drawn and all(abs((a >> level) - b) <= 1
                                               for a, b in zip(tip[:3], coord(parent))):
                        reserve(k)
                        available -= 1
            for k in self.queue:
                if k in drawn:
                    reserve(k)
            reserve(finest)
            if len(priority) < count - 1:
                for i in range(16):
                    level = (self.rotation + i) % 16
                    if level in family and family[level] not in {active, finest}:
                        reserve(family[level])
                        self.rotation = (level + 1) % 16
                        break
        normal = [k for k in self.queue if k not in priority]
        n = count - len(priority)
        refresh, self.queue = normal[:n] + priority, normal[n:]
        pending = set(p["pending"])
        return dict(requests=additions, victims=victims, admit=granted, exchange=exchanged,
                    retire=retired, retain=retained, refresh=refresh,
                    defer=[k for k in granted + refresh if k in pending])


def fixtures():
    # Generate full snapshots, including the state at each decision. Never feed an
    # adapter's decision back to its competitor. Save this exact stream for reruns.
    def walk(name, capacity, visits):
        model = Oracle()
        live = {}
        for i, ids in enumerate(visits):
            p = snapshot(name, i + 1)
            p.update(reset=i == 0, free=capacity-len(live), admit=3,
                     live=[[k, t, 64] for k, t in live.items()],
                     need=[[k, d*d, True] for d, k in enumerate(ids)],
                     feedback=[[k, 0] for k in ids if k in live],
                     root=[[k, 0] for k in ids], selected=[k for k in ids if k in live])
            yield p
            decision = model.plan(p)
            live = {k: (i+1 if k in ids else live.get(k, 0))
                    for k in decision["retain"] + decision["admit"]}

    yield from walk("startup-stationary", 1536, [[key(0), key(1), key(2)]] * 1001)
    yield from walk("slot-pressure", 2, [[1, 2, 3]] * 6 + [[3, 4]] * 3)
    yield from walk("slow-return", 5, [[x, x+1] for x in [*range(9), *reversed(range(9))]])
    yield from walk("teleport", 4, [[1, 2], [301, 302], [1, 2], [101, 102]])

    # Four unconstrained mesh grants against one free density slot, one
    # exchangeable old leaf and a protected neighbour. Roots need no parents.
    roots = [key(i, lod=10) for i in range(6)]
    p = snapshot("density-only", 5)
    p.update(reset=True, free=12, admit=4, need=[[k, 0, True] for k in roots[2:]],
             pending=roots[4:], density=dict(need=roots[2:], free=1, budget=4,
                     live=[[roots[0], 1, 32768], [roots[1], 0, 32768]], protected=[roots[1]]))
    yield p
    p = snapshot("cold-vs-exchange", 30)
    p.update(reset=True, free=1, live=[[key(i), t, 130] for i, t in enumerate([0, 3, 6, 28])],
             need=[[key(5), 1, False], [key(6), 9, True]])
    yield p
    p = snapshot("parent-protected", 10)
    p.update(reset=True, free=0, live=[[key(4), 2, 7], [key(2,lod=1), 0, 19]],
             need=[[key(10), 4, False], [key(6,lod=1), 4, False]])
    yield p
    p = snapshot("pending-dependency", 2)
    p.update(reset=True, free=3, live=[[1, 1, 150]], need=[[1, 0, True], [2, 1, True]],
             dirty=[[1, 2]], pending=[1, 2])
    yield p
    for t in range(1, 7):
        p = snapshot("moving-edit", t)
        p.update(reset=t == 1, free=2, refresh=3, focus=key(3+t%2),
                 selected=[key(3), key(4)], live=[[key(i), t-1, 66] for i in range(8)],
                 need=[[key(i), (t-i)**2, True] for i in range(8)],
                 interest=[[key(3), t], [key(4), t]], dirty=[[key(i), t] for i in range(8)])
        yield p
    p = snapshot("coarse-coverage", 25)
    p.update(reset=True, free=2, admit=2,
             need=[[key(5), 1, True], [key(1,lod=2), 8, False], [key(2,lod=1), 2, True]],
             root=[[key(2,lod=1), 0]], feedback=[[key(5), 0]])
    yield p
    p = snapshot("measured-empty", 6)
    p.update(reset=True, free=0, empty=[[key(8), 3]], dirty=[[key(8), 5]],
             need=[[key(8), 1, True]])
    yield p
    # A tight dispatch leaves fewer CUDA refresh places than independent DX staging.
    p = snapshot("bounded-dispatch", 2)
    p.update(reset=True, free=1, admit=1, dispatch=1, live=[[1, 1, 64]],
             need=[[1, 0, True], [2, 1, True]], dirty=[[1, 2]])
    yield p


def compare(p, expected, actual, keep_idle):
    """Diagnose the first differing decision. Physical slot numbers are separate."""
    reason = dict(requests="missing-key classification or Vista/distance ordering",
                  victims="leaf protection or temperature ranking",
                  admit="free supply or admission limit", exchange="replacement pairing",
                  retire="retention threshold or selection clock", retain="ownership after retirement",
                  refresh="dirty queue, focus or age order", defer="dependency readiness")
    if "recorded" in p:
        observed = sorted(p["recorded"])
        computed = [[i, field, k] for i, (field, k) in enumerate(
            (field, k) for field in ("admit", "refresh") for k in actual["cuda"][field])]
        if observed != computed:
            n = next((i for i in range(min(len(observed), len(computed))) if observed[i] != computed[i]),
                     min(len(observed), len(computed)))
            return dict(case=p["case"], frame=p["frame"], field="batch", index=n, backend="cuda",
                        expected=observed[n] if n < len(observed) else None,
                        observed=computed[n] if n < len(computed) else None,
                        kind="capture", cause="recorded CUDA batch differs from reconstructed planner")
    if "density" in p:
        d = p["density"]
        heat = {k: t for k, t, cost in d["live"]}
        parents = {ancestor(k, (k >> 60) + 1) for k in heat if k >> 60 < 10}
        candidates = sorted(heat.keys() - parents - set(d["need"]) - set(d["protected"]),
                            key=lambda k: (k >> 60, heat[k], k))
        requests = sorted(set(d["need"])-heat.keys(), key=lambda k: (-(k >> 60), k))
        funded = requests[:min(d["budget"], d["free"]+len(candidates))]
        expected["density"] = dict(admit=funded, exchange=candidates[:max(0, len(funded)-d["free"])])
        if actual["density"] != expected["density"]:
            return dict(case=p["case"], frame=p["tick"], field="density", backend="cuda",
                        kind="policy", cause="density free supply, protected leaf or grant order")
    for field in FIELDS:
        for backend in ("cuda", "dx12"):
            a, b = expected[field], actual[backend][field]
            if backend == "cuda" and keep_idle:
                if field == "retire":
                    a = []
                if field == "retain":
                    a = sorted(expected["retain"] + expected["retire"])
            if a == b:
                continue
            index = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
            kind, cause = "policy", reason[field]
            if (field == "refresh" and backend == "cuda" and
                    p["dispatch"] - len(expected["admit"]) < len(a) and
                    b == a[:max(0, p["dispatch"] - len(expected["admit"]))]):
                kind, cause = "resource", "CUDA admissions consumed shared dispatch capacity"
            elif field == "refresh" and backend == "dx12" and "focus" in p:
                cause = "inspect DX hidden-child handoff and focus reserve"
            return dict(case=p["case"], frame=p.get("frame", p["tick"]), backend=backend,
                        field=field, index=index, expected=coord(a[index]) if index < len(a) else None,
                        observed=coord(b[index]) if index < len(b) else None, kind=kind, cause=cause,
                        free=p["free"], dispatch=p["dispatch"], refresh=p["refresh"])


def execute(args, stream):
    oracle, native_oracle = Oracle(), Oracle()
    keep_idle = args.cuda_retirement == "keep"
    summary = dict(frames=0, firstDifference=None, firstPolicyDifference=None,
                   cudaRetirement=args.cuda_retirement, unpairedKeeps=0, firstUnpairedKeep=None,
                   firstCaptureMismatch=None, physicalOnly=0, queueOnly=0, cases={}, differences=Counter())
    digest = hashlib.sha256()
    env = dict(os.environ, ISOLITH_ADAPTIVE="1", ISOLITH_PAGE_TRACE="")
    with (args.out / "snapshots.jsonl").open("xb") as inputs, \
         (args.out / "decisions.jsonl").open("x", encoding="utf-8", newline="\n") as log, \
         subprocess.Popen([args.exe, args.cuda_retirement], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as proc:
        try:
            for p in stream:
                expected = oracle.plan(p)
                packet = (json.dumps(p, separators=(",", ":"), allow_nan=False) + "\n").encode()
                digest.update(packet)
                inputs.write(packet)
                proc.stdin.write(packet)
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"adapter stopped at input {summary['frames']+1}")
                actual = json.loads(line)
                diff = compare(p, expected, actual, keep_idle)
                native = actual["dx12"]["adapter"] != "DX12 queue only"
                reference = native_oracle.plan(p, dx_handoff=native)
                if "laterDirty" in p:
                    summary["changedDuringCapture"] = summary.get("changedDuringCapture", 0) + 1
                if diff and diff["backend"] == "dx12" and diff["field"] in ("refresh", "defer"):
                    if all(actual["dx12"][f] == reference[f] for f in FIELDS):
                        diff["cause"] = "DX hidden-child focus service and its carried queue order"
                        summary["verifiedHandoff"] = summary.get("verifiedHandoff", 0) + 1
                idle = set(actual["dx12"]["retire"]).intersection(actual["cuda"]["retain"])
                if keep_idle and idle:
                    summary["unpairedKeeps"] += len(idle)
                    if summary["firstUnpairedKeep"] is None:
                        k = next(k for k in actual["dx12"]["retire"] if k in idle)
                        summary["firstUnpairedKeep"] = dict(case=p["case"], frame=p.get("frame", p["tick"]),
                            key=coord(k), cause="DX retires a cold leaf while CUDA keeps the unpaired run")
                if diff:
                    summary["differences"][diff["kind"]] += 1
                    summary["firstDifference"] = summary["firstDifference"] or diff
                    if diff["kind"] == "capture":
                        summary["firstCaptureMismatch"] = summary["firstCaptureMismatch"] or diff
                    if diff["kind"] == "policy":
                        summary["firstPolicyDifference"] = summary["firstPolicyDifference"] or diff
                elif not idle and actual["cuda"]["slots"] != actual["dx12"]["slots"]:
                    summary["physicalOnly"] += 1
                summary["queueOnly"] += actual["dx12"]["adapter"] == "DX12 queue only"
                summary["frames"] += 1
                case = summary["cases"].setdefault(p["case"], Counter())
                case["frames"] += 1
                for field in ("admit", "exchange", "retire", "refresh", "defer"):
                    case[field] += len(expected[field])
                if p["case"] == "startup-stationary" and p["tick"] > 1:
                    if any(expected[k] for k in ("requests", "admit", "exchange", "retire", "refresh", "defer")):
                        raise AssertionError("stationary oracle did not converge")
                log.write(json.dumps(dict(case=p["case"], tick=p["tick"], oracle=expected,
                                          **actual, dxOracleRefresh=reference["refresh"], difference=diff), separators=(",", ":")) + "\n")
        finally:
            proc.stdin.close()
        if proc.wait() or not summary["frames"]:
            raise RuntimeError("no valid adapter run")
    summary["inputSha256"] = digest.hexdigest()
    result = json.dumps(summary, indent=2)
    (args.out / "summary.json").write_text(result + "\n", encoding="utf-8")
    print(result)
    if not args.trace and not args.input:
        if bool(summary["unpairedKeeps"]) != keep_idle:
            raise AssertionError("CUDA idle retirement mode did not affect the cold-leaf fixture")
        first = summary["firstDifference"]
        if not first or first["case"] != "bounded-dispatch" or summary["differences"] != {"resource": 1}:
            raise AssertionError("expected exactly one deliberate dispatch difference")
    return int(summary["firstPolicyDifference"] is not None or summary["differences"]["capture"] > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cuda-retirement", choices=("keep", "cold"), default="keep",
                        help="post-queue idle run handling (cold for original 6.1.1)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--trace", type=Path, help="CUDA ISOLITH_DECISIONS CSV with replay blocks")
    source.add_argument("--input", type=Path, help="lossless snapshots.jsonl from a prior run")
    parser.add_argument("--limit", type=int, default=0, help="maximum CSV snapshots (zero for all)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.input:
        with args.input.open(encoding="utf-8") as file:
            return execute(args, map(json.loads, file))
    return execute(args, captures(args.trace, args.limit) if args.trace else fixtures())


if __name__ == "__main__":
    raise SystemExit(main())
