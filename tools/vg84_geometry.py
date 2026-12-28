"""Join per-pass command masks to retired, post-cut DX12 draw arguments.

Run with ISOLITH_PIPELINE_STATS=1, ISOLITH_VG_TIMELINE=<run>/timeline.csv,
ISOLITH_VG_TRACE=<run>/compute.csv, --profile-dump and optional
ISOLITH_RASTER_TRACE=<run>/lod.csv. Do not rank timing using these runs.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def collect(folder):
    # The producer's tick is explicit. Never attribute a retired readback
    # to the frame which mapped it. Waiting pages have no argument slot.
    commands = defaultdict(list)
    for row in rows(folder / "compute.csv.pages.csv"):
        if row["kind"] != "waiting":
            commands[int(row["frame"])].append(int(row["draw"]))

    pipeline = {}
    for row in rows(folder / "timeline.csv"):
        if row["lane"] == "Pipeline":
            pipeline[int(row["frame"]), row["name"]] = int(row["value"])
    lod = folder / "lod.csv"
    surface = {int(r["frame"]): r for r in rows(lod)} if lod.exists() else {}

    seen = defaultdict(set)
    for row in rows(folder / "timeline.csv.masks.csv"):
        frame, tick, name = int(row["frame"]), int(row["tick"]), row["pass"]
        pixels = int(row["pixels"])
        args = commands[tick]
        if len(args) != len(row["mask"]) or not set(row["mask"]) <= set("012346"):
            raise ValueError(f"{folder} tick {tick}: invalid or unmatched argument mask")
        submitted = {i for i, flag in enumerate(row["mask"]) if flag in "13"}
        nonzero = {i for i, count in enumerate(args) if count}
        visible = {i for i in nonzero if row["mask"][i] in "236"}
        submitted.update(i for i in visible if row["mask"][i] == "6")
        actual = submitted & nonzero
        repeated = actual & seen[frame]
        seen[frame] |= actual

        def vertices(indices):
            return sum(args[i] for i in indices)

        def counter(key):
            return pipeline.get((frame, name + " " + key))

        count = vertices(actual)
        samples = counter("passed samples")
        pitch = counter("pitch um")
        camera = surface.get(frame) if name == "GBuffer terrain" else None
        coverage = int(camera["terrain"]) if camera else None
        hw = counter("IA vertices")
        yield dict(frame=frame, tick=tick, name=name, pixels=pixels,
                   gpu_compact=int(bool(set(row["mask"]) & set("46"))),
                   resident=int(row["resident"]), selected_pre_cut=int(row["selected"]),
                   argument_slots=len(args), nonempty_post_cut=len(nonzero),
                   submitted_slots=len(submitted), zero_slots=len(submitted-actual),
                   submitted_pages=len(actual), vertices=count, triangles=count//3,
                   in_bounds_pages=len(visible), in_bounds_vertices=vertices(visible),
                   rejectable_pages=len(actual-visible), rejectable_vertices=vertices(actual-visible),
                   repeated_pages=len(repeated), repeated_vertices=vertices(repeated),
                   indirect_calls=counter("indirect calls"), indirect_limit=counter("indirect limit"),
                   ia_vertices=hw, ia_primitives=counter("IA primitives"),
                   ia_vertex_delta=None if hw is None else hw-count,
                   clip_in=counter("clip input"), clip_out=counter("clip output"),
                   ps_invocations=counter("PS invocations"), passed_samples=samples,
                   passed_samples_per_pixel=None if samples is None else samples/pixels,
                   terrain_pixels=coverage,
                   triangles_per_terrain_pixel=count/(3*coverage) if coverage else None,
                   triangles_per_target_pixel=count/(3*pixels),
                   metres_per_texel=pitch/1e6 if pitch else None)


def summarize(folder, warmup=32):
    data = list(collect(folder))
    if not data:
        raise ValueError(f"{folder}: no terrain passes recorded")
    with (folder / "geometry.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    grouped = defaultdict(list)
    for row in data:
        if row["frame"] >= warmup:
            grouped[row["name"]].append(row)
    report = dict(warmup=warmup, notes=[
        "GPU-compacted membership is reconstructed from matching CPU bounds and GPU draw arguments. Check hardware IA deltas.",
        "Pre-cut selection includes empty pages. Submitted pages are nonzero post-cut commands.",
        "In-bounds is conservative, using jittered camera or light clip and two cells of padding. GI keeps exterior XZ columns at every height.",
        "Repeated counts previous submissions of each argument in frame order. Reuse across passes can be necessary.",
        "Clip output can exceed input after splitting. Passed samples include overdraw. Neither measures unique shadow texels.",
        "Terrain pixels are unique tagged camera pixels from the optional raster readback.",
        "Missing hardware queries and raster readbacks are blank. Inspect IA deltas before interpreting counts."
    ], passes={})
    for name, group in grouped.items():
        fields = {}
        for key in group[0]:
            if key in ("frame", "tick", "name"):
                continue
            values = [r[key] for r in group if r[key] is not None]
            fields[key] = median(values) if values else None
        report["passes"][name] = dict(frames=len(group),
            hw_frames=sum(r["ia_vertices"] is not None for r in group),
            hw_mismatches=sum(r["ia_vertex_delta"] not in (0, None) for r in group),
            median=fields)
    (folder / "geometry.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--warmup", type=int, default=32)
    opts = parser.parse_args()
    for folder in opts.folders:
        for name, item in summarize(folder, opts.warmup)["passes"].items():
            m = item["median"]
            print(folder, name, "submitted", m["submitted_pages"], "pages", m["vertices"],
                  "vertices, rejectable", m["rejectable_vertices"], "IA mismatches", item["hw_mismatches"])
