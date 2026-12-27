"""Audit an instrumented Canyon CUDA trace starting with an empty ledger."""
import argparse
import collections
import csv
import json
from pathlib import Path


def check(path, expected, stationary):
    slots, owners, heat = {}, {}, {}
    seen = collections.Counter()
    errors = collections.Counter()
    first = {}
    capacity = None
    cover = 0
    draws = set()
    previous = None
    tail = collections.Counter()
    frame = 1

    def fail(reason):
        errors[reason] += 1
        first.setdefault(reason, dict(frame=frame, key=key, event=event, slot=slot))

    with path.open(newline="", encoding="utf-8-sig") as src:
        reader = csv.reader(src)
        if next(reader) != "us,event,lod,x,y,z,slot,revision".split(","):
            raise ValueError("unexpected page trace schema")
        for _, event, lod, x, y, z, s, r in reader:
            key = (lod, x, y, z)
            slot, value = int(s), int(r)
            seen[event] += 1
            if stationary and frame > expected-1000:
                tail[event] += 1
            if event == "densityLoad":
                capacity = slot
                if len(owners) != value:
                    fail("ledgerCensus")
            elif event == "densityAdd":
                if key in owners or slot in slots or capacity is None or slot >= capacity:
                    fail("duplicateOrInvalidGrant")
                owners[key] = slot
                slots[slot] = key
            elif event == "densityEvict":
                if len(owners) != capacity:
                    fail("evictionWithFreeSupply")
                if owners.pop(key, None) != slot or slots.pop(slot, None) != key:
                    fail("wrongVictim")
                heat.pop(key, None)
            elif event in ("resident", "densityUpload", "densityCompose", "densityCopy"):
                if owners.get(key) != slot:
                    fail("wrongSlot")
                if event == "resident":
                    if heat.get(key, 0) > value:
                        fail("temperatureRegression")
                    heat[key] = value
            elif event in ("slotChange", "tableMismatch", "cascadeInvalid"):
                fail(event)
            elif event == "draw":
                if key in draws:
                    fail("duplicateDraw")
                if slot != 0xffffffff and owners.get(key) != slot:
                    fail("drawLedgerMismatch")
                draws.add(key)
            elif event == "coverage":
                cover += 1
                if stationary and frame > expected-1000 and (value or not slot):
                    fail("stationaryCoverage")
            elif event == "present":
                if cover != 1:
                    fail("coverageCount")
                if stationary and frame > expected-1000 and (not draws or draws != previous):
                    fail("stationaryDrawChange")
                previous, draws, cover = draws, set(), 0
                frame += 1
    if frame != expected+1 or draws or cover or not seen["densityLoad"] or not seen["densityAdd"]:
        raise ValueError("expected complete instrumented CUDA run from cold start")
    quiet = "densityAdd densityEvict densityUpload densityCopy densityCompose scratchAdd scratchRefresh meshCommit meshEmpty meshDenied add evict refresh publish".split()
    if stationary:
        if expected < 1001 or tail["present"] != 1000 or not tail["feedbackConsumed"]:
            raise ValueError("expected 1,000 active stationary frames following startup")
        errors.update({e: tail[e] for e in quiet if tail[e]})
    return dict(frames=expected, capacity=capacity, occupied=len(owners), first=first, errors=errors,
                last1000={e: tail[e] for e in quiet + ["present", "feedbackConsumed"]} if stationary else None,
                endLod=collections.Counter(k[0] for k in previous), events=seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--stationary", action="store_true")
    args = parser.parse_args()
    result = check(args.trace, args.frames, args.stationary)
    print(json.dumps(result, indent=2))
    raise SystemExit(int(bool(result["errors"])))
