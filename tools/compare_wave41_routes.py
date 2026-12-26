"""Compare camera control and edit replays. Use the same first 300 presents even during save."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys


def trace(folder):
    events = Counter()
    draws = set()
    last = set()
    covered = False
    gaps = []
    holes = None
    frame = 1
    with (folder / "events.csv").open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            event = row["event"]
            if event in ("add", "evict", "densityAdd", "densityEvict", "draw"):
                key = tuple(int(row[x]) for x in ("lod", "x", "y", "z"))
                if event == "draw":
                    draws.add(key)
                else:
                    events[frame, event, key] += 1
            if event == "coverage":
                holes = int(row["revision"])
            if event == "present":
                if holes is None:
                    raise ValueError(f"{folder} has no coverage for frame {frame}")
                if not holes:
                    covered = True
                elif covered:
                    gaps.append(dict(frame=frame, holes=holes, lost_previous_keys=len(last-draws),
                                     previous=len(last), current=len(draws)))
                last, draws, holes = draws, set(), None
                if frame == 300:
                    return events, gaps
                frame += 1
    raise ValueError(f"{folder} incomplete")


def keys(events):
    counts = Counter()
    for (_, event, key), count in events.items():
        counts[event, key] += count
    return counts


def compare(bench, controls=None):
    controls = controls or bench
    results = {}
    for backend in ("cu", "dx"):
        for control, tasks in (("control", ["height", "voxel"]), ("moving-control", ["moving"])):
            reference = controls / f"{backend}-final-{control}"
            variant = "final"
            if not (reference / "engine.log").exists():
                variant = "profile"
                reference = controls / f"{backend}-{variant}-{control}"
                if not (reference / "engine.log").exists():
                    continue
            base, _ = trace(reference)
            for task in tasks:
                case = f"{backend}-{variant}-{task}"
                edits, gaps = trace(bench / case)
                timed = (base-edits)+(edits-base)
                net = (keys(base)-keys(edits))+(keys(edits)-keys(base))
                # Locate each unmatched key in both runs. Two asynchronous
                # controls can differ before input begins. Keep signed evidence.
                timelines = []
                for event, key in sorted(net):
                    def occurrences(stream):
                        return sorted(f for (f, e, k), n in stream.items()
                                      if event == e and key == k for _ in range(n))
                    timelines.append(dict(event=event, key=key, control=occurrences(base), edit=occurrences(edits)))
                results[case] = dict(frame_event_key_differences=sum(timed.values()),
                                     first_timing_delta=min((f for f, _, _ in timed), default=None),
                                     unmatched=timelines,
                                     before_press=sum(n for (i, _, _), n in timed.items() if i < 55),
                                     unordered_event_key_differences={
                                         kind: sum(n for (e, _), n in net.items() if e == kind)
                                         for kind in ("add", "evict", "densityAdd", "densityEvict")},
                                     post_convergence_gaps=gaps)
    return results


if __name__ == "__main__":
    root = Path(sys.argv[1])
    output = json.dumps(compare(root, Path(sys.argv[2]) if len(sys.argv)>2 else None), indent=2)
    (root / "paired.json").write_text(output+"\n")
    print(output)
