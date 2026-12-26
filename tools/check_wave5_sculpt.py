"""Audit live Canyon frame publication and exact revision-to-Present matches.

Pass a single non-cancel --exercise-sculpt-live case containing events.csv
and engine.log. The scene must use the terrain-only revision namespace.
Results are a software proxy. Present return cannot certify actual pixel
visibility, display scanout, or the absence of an occluder.
"""
import argparse
import csv
import json
from pathlib import Path
import re
from analyze_wave41 import analyze, dist, records, table


def audit(case, out, press=55):
    metrics = analyze(case, out)
    log = (case / "engine.log").read_text(encoding="utf-8-sig", errors="replace")
    down = [int(f) for f in re.findall(r"\[SculptInput\] (\d+) mouse .*? left true", log)]
    previews = records(log, "SculptPreview")
    frames = [int(row.get("input_frame", -1)) for row in previews]
    revisions = [int(row["revision"]) for row in previews]
    with (out / "updates.csv").open(newline="", encoding="utf-8") as f:
        updates = {int(row["revision"]): row for row in csv.DictReader(f)}
    with (out / "frames.csv").open(newline="", encoding="utf-8") as f:
        presents = {int(r["frame"]): int(r["us"]) for r in csv.DictReader(f)}
    rows = []
    latencies = []
    before_release = 0
    for preview, rev in zip(previews, revisions):
        update = updates[rev]
        changed = int(preview["fine"]) > 0
        center = update.get("input_to_center_present_us")
        if changed and center:
            latencies.append(int(center))
            before_release += update["center_before_release"] == "True"
        # processSculptInput receives frameCount (already completed Presents).
        # The return of the next Present is a generous publication deadline.
        frame = int(preview.get("input_frame", -1))
        deadline = presents.get(frame+1)
        on_time = bool(deadline and update["preview_us"] and
                       int(update["input_us"]) <= int(update["preview_us"]) <= deadline)
        rows.append(dict(input_frame=frame, published_in_interval=on_time, changed=changed,
                         seconds=preview.get("seconds"), **update))
    # For one unbroken stroke a later preview contains the earlier edits.
    # Preserve the exact-identity metric separately. Only credit a later
    # matched center when its selected page also contains the older center.
    inclusive = []
    matches = [r for r in rows if r.get("input_to_center_present_us")]
    for row in rows:
        if not row["changed"]:
            continue
        coords = tuple(map(int, row["center_key"].split(",")))
        candidates = []
        for later in matches:
            if int(later["revision"]) < int(row["revision"]):
                continue
            lod, *key = map(int, re.findall(r"-?\d+", later["center_page"]))
            if [x >> lod for x in coords] != key:
                continue
            end = int(later["input_us"]) + int(later["input_to_center_present_us"])
            candidates.append((end, later["revision"], later["center_before_release"]))
        if candidates:
            end, v, held = min(candidates)
            delay = end - int(row["input_us"])
            row.update(covering_revision=v, covering_present_us=end,
                       input_to_covering_present_us=delay, covering_before_release=held)
            inclusive.append(delay)
    table(out / "inputs.csv", rows)
    d = dist(latencies)
    frame_gate = (down == list(range(press, press+110)) and frames == down and
                  all(b > a for a, b in zip(revisions, revisions[1:])) and
                  all(int(row["rays"]) == 1 and float(row["seconds"]) > 0 for row in previews)
                  and metrics["events"].get("preview") == len(frames)
                  and metrics["sculpt"]["commits"] == 1)
    retained_gate = (bool(metrics["matched_refresh_slot_checks"]) and
                     metrics["matched_slot_changes"] == metrics["slot_change_alarms"] ==
                     metrics["repeated_refresh_in_present_interval"] ==
                     metrics["retained_draw_revision_regressions"] == 0)
    changed = sum(row["changed"] for row in rows)
    on_time = sum(r["published_in_interval"] for r in rows)
    result = dict(frame_gate=frame_gate, retained_gate=retained_gate, pressed=len(down),
                  published_by_next_present=on_time,
                  deadline_gate=frame_gate and on_time == len(down),
                  published=len(frames), missing=sorted(set(down)-set(frames)),
                  changed=changed, unchanged=len(rows)-changed,
                  changed_center_present=len(latencies), changed_center_before_release=before_release,
                  changed_without_exact_center_match=changed-len(latencies),
                  changed_input_to_center_present_us=d,
                  changed_inclusive_present=len(inclusive),
                  inclusive_before_release=sum(r.get("covering_before_release") == "True" for r in rows),
                  changed_input_to_inclusive_present_us=dist(inclusive),
                  matched_sample_objective=bool(d and d["p50"] < 33000 and d["p95"] < 50000),
                  visibility="Selected exact revision and center or ancestor through Present return. "
                             "Unmatched changes stay in the denominator. No scanout or pixel proof.")
    (out / "sculpt.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = audit(args.case, args.out)
    print(json.dumps(result, indent=2))
    if not (result["deadline_gate"] and result["retained_gate"] and result["changed_center_before_release"]):
        raise SystemExit(1)
