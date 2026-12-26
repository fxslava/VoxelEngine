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


def audit(case, out):
    metrics = analyze(case, out)
    log = (case / "engine.log").read_text(encoding="utf-8-sig", errors="replace")
    down = [int(f) for f in re.findall(r"\[SculptInput\] (\d+) mouse .*? left true", log)]
    previews = records(log, "SculptPreview")
    frames = [int(row.get("input_frame", -1)) for row in previews]
    revisions = [int(row["revision"]) for row in previews]
    with (out / "updates.csv").open(newline="", encoding="utf-8") as f:
        updates = {int(row["revision"]): row for row in csv.DictReader(f)}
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
        rows.append(dict(input_frame=int(preview.get("input_frame", -1)), changed=changed,
                         seconds=preview.get("seconds"), **update))
    table(out / "inputs.csv", rows)
    d = dist(latencies)
    frame_gate = (down == list(range(55, 165)) and frames == down and
                  all(b > a for a, b in zip(revisions, revisions[1:])) and
                  all(int(row["rays"]) == 1 and float(row["seconds"]) > 0 for row in previews)
                  and metrics["events"].get("preview") == len(frames)
                  and metrics["sculpt"]["commits"] == 1)
    retained_gate = (bool(metrics["matched_refresh_slot_checks"]) and
                     metrics["matched_slot_changes"] == metrics["slot_change_alarms"] ==
                     metrics["repeated_refresh_in_present_interval"] ==
                     metrics["retained_draw_revision_regressions"] == 0)
    changed = sum(row["changed"] for row in rows)
    result = dict(frame_gate=frame_gate, retained_gate=retained_gate, pressed=len(down),
                  published=len(frames), missing=sorted(set(down)-set(frames)),
                  changed=changed, unchanged=len(rows)-changed,
                  changed_center_present=len(latencies), changed_center_before_release=before_release,
                  changed_without_exact_center_match=changed-len(latencies),
                  changed_input_to_center_present_us=d,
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
    if not (result["frame_gate"] and result["retained_gate"] and result["changed_center_before_release"]):
        raise SystemExit(1)
