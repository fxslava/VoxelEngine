"""Write graphs.html, graphs.json and one admission.csv per Wave 14 flight."""
import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


REVISIONS = {"14": "14", "141": "14.1", "142": "14.2"}
CASES = {
    "flight": ("Matched · simplified", "Simplified lighting with grass off across revisions."),
    "launch": ("Launcher defaults", "Wave 14 and 14.2 use simplified lighting. Wave 14.1 uses full "
               "lighting and automatic grass. This comparison combines workload and engine changes."),
    "fullFlight": ("Matched · full", "Full lighting with grass off across revisions."),
    "fixed": ("Fixed grant", "Simplified lighting with a fixed camera page limit."),
}
PHASES = {"all": "Whole run", "still": "Initial hold", "motion": "Movement", "recovery": "Recovery"}
SETTINGS = ("width", "height", "uma", "generator", "policy", "target_us", "pool_slots",
            "density", "tiling", "auto_lod", "tpp", "lod_bias", "refinement", "octaves", "reduction")
PAGES = ("requested", "generated", "pending", "camera_grant", "camera_jobs", "edit_grant",
         "edit_jobs", "direct_published", "evicted", "active", "dirty_remaining", "current_misses",
         "retained_misses", "raw_grant", "limit_grant", "deadband_grant", "ramped_grant", "supply",
         "request_keys", "misses", "recent_rebake")
PIXELS = ("visible_pixels", "exact_pixels", "fallback_pixels", "uncovered_pixels")
COSTS = ("camera_bake_us", "shared_detail_us", "edit_bake_us", "edit_dispatch_us",
         "camera_charge_us", "gpu_plan_us", "estimate_us")
PROFILE_SCOPES = {"Material decode": "profile_decode_ms", "Geology gradients and AO": "profile_detail_ms",
                  "Material GPU planning": "profile_plan_ms", "Material index publication": "profile_publish_ms",
                  "Material_Residency": "profile_residency_ms", "Lighting_Pass": "profile_lighting_ms",
                  "Render_Voxel_Shells_And_Tiles": "profile_shells_ms", "TAA_Pass": "profile_taa_ms"}

# Distance from eye to world position, as partitioned by w6Feedback.hlsl::Inspect.
BANDS = ("0–2 m", "2–5 m", "5–15 m", "15–50 m", "50–200 m", "200 m and up")
BAND_FIELDS = ("visible", "exact", "fine_only", "coarse", "uncovered", "requested_q8",
               "covered_requested_q8", "resolved_q8", "deficit_q8")
NEAR = ("near_share_pct", "near_exact_pct", "near_requested_lod", "near_resolved_lod", "near_deficit_lod")

# Keep the layout in pipeline order. Empty fields denote unavailable measurements.
ADMISSION = (
    "frame", "phase", "t", "cpu_ms", "gpu_ms", "feedback_overflow", "reset", "decode",
    "unique_direct_requests", "direct_hits", "direct_missing", "retained_sources", "retained_dropped",
    "unique_expanded_requests", "hits", "misses", "current_misses", "retained_misses",
    "target_us", "available_us", "estimate_us", "prior_grant", "raw_grant", "limit_grant",
    "deadband_grant", "ramped_grant", "camera_grant", "camera_after_misses", "pool_slots",
    "occupied_before", "supply_free", "supply_evictable", "supply", "camera_jobs",
    "current_jobs", "direct_published", "support_jobs",
    "retained_published", "camera_pending", "edit_regions", "dirty_candidates", "edit_grant",
    "renew_limit", "support_reserve", "edit_jobs", "dirty_evicted", "dirty_remaining", "pending",
    "admitted", "generated", "published", "evicted", "occupied_after", "free_after",
    "same_owner_regenerated", "recent_rebake", "camera_reloads_after_eviction",
    "camera_bake_us", "edit_bake_us", "edit_dispatch_us", "shared_detail_us", "detail_pages",
    "generation_us", "camera_charge_us", "gpu_plan_us", "invalidate_us",
    *PIXELS, "valid_pct", "exact_pct", "fallback_pct", "uncovered_pct", "deficit_lod", *NEAR,
)


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def indexed(path):
    rows = {}
    for record in records(path):
        frame = int(record["frame"])
        if frame in rows:
            raise ValueError(f"{path} has duplicate frame {frame}")
        rows[frame] = record
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def profiler(path):
    """The profiler ring is zero-based. Only accept complete graphics spans."""
    times = defaultdict(dict)
    events = defaultdict(list)
    if path.exists():
        for row in records(path):
            frame = int(row["frame"]) + 1
            scope = row["scope"]
            if row["lane"] == "CPU" and scope == "Frame":
                times[frame]["cpu_ms"] = float(row["duration_ms"])
            if row["lane"].startswith("GPU Graphics"):
                if int(row["depth"]) == 0:
                    events[frame].append(row)
                if scope in PROFILE_SCOPES:
                    times[frame][PROFILE_SCOPES[scope]] = float(row["duration_ms"])
    for frame, rows in events.items():
        if {"Thumbnails", "Scene", "Editor UI"} <= {r["scope"] for r in rows}:
            times[frame]["gpu_ms"] = max(float(r["end_ms"]) for r in rows) - min(
                float(r["start_ms"]) for r in rows)
    return times


def distances(path):
    """Keep integer pixel and Q8 totals until the final division."""
    groups = defaultdict(dict)
    if path.exists():
        for r in records(path):
            f, band = int(r["frame"]), int(r["band"])
            if band in groups[f]:
                raise ValueError(f"{path} has duplicate band {band} at frame {f}")
            groups[f][band] = Counter({k: int(r[k]) for k in BAND_FIELDS if k in r})
    return {f: rows for f, rows in groups.items() if set(rows) == set(range(len(BANDS)))}


def ratio(top, bottom, factor=1):
    return factor * top / bottom if bottom else None


def band_metrics(counts, total):
    visible = counts["visible"]
    covered = visible - counts["uncovered"]
    return dict(visible=visible, share_pct=ratio(visible, total, 100),
                exact_pct=ratio(counts["exact"], visible, 100),
                fine_only_pct=ratio(counts["fine_only"], visible, 100),
                coarse_pct=ratio(counts["coarse"], visible, 100),
                uncovered_pct=ratio(counts["uncovered"], visible, 100),
                requested_lod=ratio(counts["requested_q8"], 256 * visible),
                covered_requested_lod=ratio(counts["covered_requested_q8"], 256 * covered),
                resolved_lod=ratio(counts["resolved_q8"], 256 * covered),
                deficit_lod=ratio(counts["deficit_q8"], 256 * covered))


def distance_summary(rows, bands):
    totals = [Counter() for _ in BANDS]
    for r in rows:
        group = bands.get(r["frame"])
        if not group or any(not set(BAND_FIELDS) <= counts.keys() for counts in group.values()):
            return None
        for i, counts in group.items():
            totals[i].update(counts)
    visible = sum(r["visible_pixels"] for r in rows)
    return {label: band_metrics(counts, visible) for label, counts in zip(BANDS, totals)}


def recovery_thresholds(rows):
    """First crossing only. Count CPU frame wall time including the crossing frame."""
    hold = [r for r in rows if r["phase"] == "recovery"]
    result = {}
    for key in ("exact_pct", "near_exact_pct"):
        result[key] = hits = {}
        elapsed = 0
        for r in hold:
            elapsed = elapsed + r["cpu_ms"] if elapsed is not None and r["cpu_ms"] else None
            for threshold in (50, 90, 99):
                if r[key] is not None and r[key] >= threshold and threshold not in hits:
                    hits[threshold] = dict(frame=r["frame"], cpu_ms=elapsed)
    return result


def distribution(values):
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}

    def quantile(p):
        i = (len(xs) - 1) * p
        a, b = xs[math.floor(i)], xs[math.ceil(i)]
        return a + (b - a) * (i % 1)

    return dict(n=len(xs), mean=statistics.fmean(xs), p50=quantile(.5),
                p95=quantile(.95), p99=quantile(.99), max=xs[-1])


def admission(source, row, previous, folder):
    """Reconcile the retired geoPlan.hlsl and geoPublish.hlsl counters."""
    m = {key: int(source[key]) for key in (
        "reset", "decode", "pool_slots", "exact_requests", "exact_hits", "hits", "retained_pending",
        "capacity_deficit", "current_jobs", "support_jobs", "retained_published", "dirty_candidates",
        "renew_limit", "support_reserve", "dirty_evicted", "refreshed", "admitted", "published",
        "budget", "edit_regions", "detail_pages", "prior_grant")}
    m.update(row)
    camera, edits = m["camera_jobs"], m["edit_jobs"]
    capacity, occupied = m["pool_slots"], m["active"]
    victims, misses = m["evicted"], m["misses"]
    after_misses = min(m["camera_grant"], misses) if m["decode"] else 0

    def check(value, label):
        if not value:
            raise ValueError(f"{folder} has inconsistent {label} at frame {m['frame']}")

    check(m["budget"] == m["camera_grant"] + m["edit_grant"] <= 16384, "job limits")
    check(camera <= m["camera_grant"] and edits <= m["edit_grant"], "grants")
    check(camera + edits == m["generated"] == m["published"] == m["admitted"], "job counts")
    check(m["pending"] == misses - camera + m["dirty_remaining"], "pending count")
    check(m["recent_rebake"] <= edits == m["refreshed"], "edit refreshes")

    # GPScan ranks every empty slot ahead of every eligible occupied victim.
    # Scatter reports post-commit occupancy. Edits renew in place, so only
    # camera jobs without evictions change occupancy. Validate independently
    # against the preceding Scatter (or the empty directory after reset).
    before = occupied - camera + victims
    free = capacity - before
    evictable = m["supply"] - free
    if m["feedback_overflow"]:
        before = free = evictable = after_misses = None
    else:
        check(0 <= before <= occupied <= capacity and 0 <= evictable <= before, "slot supply")
        check(victims == max(0, camera - free), "victim count")
        if m["reset"] or not previous:
            check(before == 0, "initial occupancy")
        elif not previous["feedback_overflow"]:
            check(before == previous["active"], "occupancy between frames")
        check(m["request_keys"] == m["exact_requests"] >= m["exact_hits"], "direct requests")
        check(m["requested"] - m["hits"] == misses == m["current_misses"] + m["retained_misses"],
              "expanded requests")
        check(m["direct_published"] <= m["request_keys"] - m["exact_hits"] <= m["current_misses"],
              "direct misses")
        check(camera == min(after_misses, m["supply"]), "camera admission")
        check(min(camera, m["current_misses"]) == m["current_jobs"] ==
              m["direct_published"] + m["support_jobs"] == camera - m["retained_published"],
              "camera job split")
        check(m["renew_limit"] == (min(m["dirty_candidates"], m["edit_grant"]) if m["decode"] else 0)
              and max(edits, m["support_reserve"]) <= m["renew_limit"], "BrushFirst limit")
        check(m["dirty_candidates"] == edits + m["dirty_remaining"] + m["dirty_evicted"]
              and m["dirty_evicted"] <= victims, "dirty owners")

    row.update(supply_free=free, supply_evictable=evictable)
    m.update(supply_free=free, supply_evictable=evictable, camera_after_misses=after_misses,
             unique_direct_requests=m["request_keys"], direct_hits=m["exact_hits"],
             direct_missing=m["request_keys"] - m["exact_hits"], retained_sources=m["retained_pending"],
             retained_dropped=m["capacity_deficit"], unique_expanded_requests=m["requested"],
             occupied_before=before, occupied_after=occupied, free_after=capacity - occupied,
             camera_pending=misses - camera, same_owner_regenerated=edits,
             camera_reloads_after_eviction=None, available_us=float(source["available_us"]),
             invalidate_us=float(source["invalidate_us"]) if row["gpu_plan_us"] is not None else None)
    if not row["target_us"]:
        for key in ("available_us", "estimate_us", "prior_grant", "raw_grant", "limit_grant",
                    "deadband_grant", "ramped_grant"):
            m[key] = None
    return {k: m[k] for k in ADMISSION}


def summarize(rows, bands=None):
    if not rows:
        return None

    def total(key):
        return sum(r[key] for r in rows)

    visible = total("visible_pixels")
    covered = visible - total("uncovered_pixels")
    timed = [r for r in rows if r["generation_us"] is not None]
    targeted = [r for r in timed if r["target_us"] > 0]
    # CPU frame time is elapsed wall time between Profiler::beginFrame and
    # endFrame. Pair both lanes with the same page counts. Route t is synthetic.
    paired = [r for r in rows if r["cpu_ms"] and r["gpu_ms"]]
    pages = sum(r["generated"] for r in paired)
    cpu_seconds = sum(r["cpu_ms"] for r in paired) / 1000
    gpu_seconds = sum(r["gpu_ms"] for r in paired) / 1000
    stats = dict(first=rows[0]["frame"], last=rows[-1]["frame"], n=len(rows),
                 generated_total=total("generated"), camera_total=total("camera_jobs"),
                 edit_total=total("edit_jobs"), evicted_total=total("evicted"),
                 repeated_edit_64_total=total("recent_rebake"), camera_reloads_after_eviction=None,
                 paired_frames=len(paired), paired_pages=pages, paired_cpu_seconds=cpu_seconds,
                 paired_gpu_seconds=gpu_seconds, pages_per_cpu_second=ratio(pages, cpu_seconds),
                 pages_per_gpu_second=ratio(pages, gpu_seconds),
                 grant_used_pct=ratio(total("camera_jobs"), total("camera_grant"), 100),
                 exact_pct=ratio(total("exact_pixels"), visible, 100),
                 valid_pct=ratio(covered, visible, 100),
                 fallback_pct=ratio(total("fallback_pixels"), visible, 100),
                 uncovered_pct=ratio(total("uncovered_pixels"), visible, 100),
                 mean_deficit_lod=ratio(total("loss"), covered) if all(r["loss"] is not None for r in rows) else None,
                 camera_bake_us_per_page=ratio(sum(r["camera_bake_us"] for r in timed),
                                               sum(r["camera_jobs"] for r in timed)),
                 within_target_pct=ratio(sum(r["camera_charge_us"] <= r["target_us"] for r in targeted),
                                         len(targeted), 100),
                 overflow_frames=sum(bool(r["feedback_overflow"]) for r in rows))
    stats["distance"] = distance_summary(rows, bands) if bands else None
    for key in (*PAGES, "supply_free", "supply_evictable", *COSTS, *PROFILE_SCOPES.values(), *NEAR,
                "generation_us", "deficit_lod",
                "cpu_ms", "gpu_ms", "cpu_step_ms", "gpu_step_ms"):
        stats[key] = distribution(r.get(key) for r in rows)
    return stats


def read_run(folder):
    materials = indexed(folder / "materials.csv")
    camera = indexed(folder / "flight.bin.csv")
    profile = profiler(folder / "profile.csv.frames.csv")
    bands = distances(folder / "materials.csv.bands.csv")
    warnings = []
    frames = sorted(camera)
    if frames[0] != 101 or frames != list(range(101, frames[-1] + 1)):
        raise ValueError(f"{folder} has missing flight samples")
    if min(materials) != 1 or not set(range(1, frames[-1] + 1)) <= materials.keys():
        raise ValueError(f"{folder} has missing material samples")
    route = {}
    rows = []
    admissions = []
    # Exclude the unseen profiler-drain tail. Camera samples already include the lag correction.
    for frame in range(1, frames[-1] + 1):
        m = materials[frame]
        c = camera.get(frame)
        t = float(c["t"]) if c else None
        if c:
            route[frame] = tuple(float(c[k]) for k in ("t", "x", "y", "z", "yaw"))
        phase = "still" if not c else "motion" if t < 15 else "recovery"
        row = dict(frame=frame, phase=phase, t=t, **profile.get(frame, {}))
        for key in ("cpu_ms", "gpu_ms"):
            if c and c.get(key):
                row[key] = float(c[key])
            if row.get(key, 0) <= 0:
                row[key] = None
            before = rows[-1] if rows and rows[-1]["phase"] == phase else {}
            row[key.replace("_ms", "_step_ms")] = (
                abs(row[key] - before[key]) if before.get(key) and row[key] else None)
        for key in (*PAGES, *PIXELS, "feedback_overflow", "stack_bytes"):
            row[key] = int(m[key])
        row["target_us"] = int(m["target_us"])
        visible = row["visible_pixels"]
        covered = visible - row["uncovered_pixels"]
        if covered != row["exact_pixels"] + row["fallback_pixels"]:
            raise ValueError(f"{folder} has inconsistent coverage at frame {frame}")
        # A zero time target normally disables timestamp retirement in MaterialPass.
        timed = row["target_us"] > 0 or any(float(m[k]) for k in ("camera_bake_us", "shared_detail_us"))
        for key in COSTS:
            row[key] = float(m[key]) if timed else None
        group = bands.get(frame)
        loss = sum(c["deficit_q8"] for c in group.values()) / 256 if group else None
        row.update(dict.fromkeys(NEAR))
        if group and all(set(BAND_FIELDS) <= counts.keys() for counts in group.values()):
            counts = sum(group.values(), Counter())
            if (counts["visible"], counts["exact"], counts["fine_only"] + counts["coarse"],
                    counts["uncovered"]) != tuple(row[k] for k in PIXELS):
                raise ValueError(f"{folder} has inconsistent coverage by distance at frame {frame}")
            near = band_metrics(group[0] + group[1] + group[2], visible)
            row.update({k: near[k.removeprefix("near_")] for k in NEAR})
        row.update(generation_us=(row["camera_bake_us"] + row["edit_bake_us"] +
                                  row["shared_detail_us"]) if timed else None,
                   valid_pct=ratio(covered, visible, 100), exact_pct=ratio(row["exact_pixels"], visible, 100),
                   fallback_pct=ratio(row["fallback_pixels"], visible, 100),
                   uncovered_pct=ratio(row["uncovered_pixels"], visible, 100),
                   loss=loss, deficit_lod=ratio(loss, covered) if loss is not None else None)
        admissions.append(admission(m, row, rows[-1] if rows else None, folder))
        rows.append(row)

    moving = [r for r in rows if r["phase"] == "motion"]
    if len(moving) != 240 or any(abs(p[0] - (f - 101)/16) > .0001 for f, p in route.items() if p[0] <= 15):
        warnings.append("Camera samples differ from the expected 240 moving frames at 16 route steps per second.")
    if not any(r["phase"] == "recovery" for r in rows):
        warnings.append("No recovery was recorded.")
    if any(r["feedback_overflow"] for r in rows):
        warnings.append("Feedback or planner error flags were recorded. Treat flagged counts as "
                        "unverified. Derived supply is blank on those frames.")
    if any(r["edit_jobs"] or r["dirty_remaining"] for r in rows):
        warnings.append("Edit or repair work overlapped this flight.")
    if any(r["stack_bytes"] for r in rows):
        warnings.append("The authored shader path was active.")
    if not any(r["visible_pixels"] for r in rows):
        warnings.append("No terrain coverage samples were recorded.")
    if any(r["cpu_ms"] is None or r["gpu_ms"] is None for r in moving):
        warnings.append("Some moving frames lack CPU or GPU measurements.")
    settings = {k: sorted({float(r[k]) for r in materials.values()}) for k in SETTINGS}
    summary = {k: summarize([r for r in rows if k == "all" or r["phase"] == k], bands) for k in PHASES}
    summary.update(settings=settings, warnings=warnings, excluded_tail=len(materials) - len(rows),
                   first_crossings=recovery_thresholds(rows))
    with (folder / "admission.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=ADMISSION)
        writer.writeheader()
        writer.writerows(admissions)
    return rows, summary, route


def compare(root):
    data = {}
    summaries = {}
    for case in CASES:
        baseline = None
        for revision in REVISIONS:
            folder = root / revision / case
            if not (folder / "materials.csv").exists():
                continue
            if not (folder / "flight.bin.csv").exists():
                raise ValueError(f"{folder} lacks flight.bin.csv")
            rows, summary, route = read_run(folder)
            if baseline is not None and baseline != route:
                summary["warnings"].append("Camera coordinates, frame count or route times differ from the first run.")
            else:
                baseline = route
            data.setdefault(case, {})[revision] = rows
            summaries.setdefault(case, {})[revision] = summary
    if not data:
        raise ValueError(f"No material flights under {root}")
    return data, summaries


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mountain · Material streaming | ISOLITH</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:light;--text:#182925;--quiet:#50645f;--line:#d8e1de;--dark:#113b34;
--paper:#f3f6f4;--sea:#006e62;--motion:#e5f4ed;--recovery:#fdf1db}
body{margin:0;color:var(--text);background:var(--paper);font:15px/1.5 system-ui,sans-serif}
main{width:min(1460px,94%);margin:0 auto 4rem}
header{background:var(--dark);padding:30px 3% 24px;color:white}
header>div{max-width:1460px;margin:auto}
header p{max-width:85ch;color:#d4ebe4;margin:8px 0}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(28px,3vw,44px);line-height:1.13;letter-spacing:-.03em}
h2{font-size:21px;letter-spacing:-.025em;margin:28px 0 8px}
h3{font-size:17px}
.eyebrow{letter-spacing:.16em;font-size:12px;font-weight:700;color:#9addc8;margin-bottom:9px}
nav,.flex,.controls{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
nav{margin:22px 0 8px}
button,label{font:inherit;font-weight:600;cursor:pointer}
button{color:var(--quiet);border:1px solid var(--line);border-radius:8px;background:white;padding:7px 12px}
button[aria-pressed=true]{color:white;background:var(--sea);border-color:var(--sea)}
button:hover{border-color:var(--sea)}
button:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #347ac5;outline-offset:3px}
.controls{margin:14px 0;justify-content:space-between}
#legend label{display:flex;gap:5px;align-items:center;padding:4px 8px;border-radius:6px}
#legend input{accent-color:currentColor;width:16px;height:16px;margin:0}
#legend input:disabled{opacity:.55}
.note,#intro,#setup{color:var(--quiet);font-size:14px}
#alerts:empty{display:none}
#alerts{padding:10px 12px;color:#764200;background:#fff2da;border:1px solid #e4cab0;border-radius:6px;margin:10px 0}
.tablebox,article,details{background:white;border:1px solid var(--line);border-radius:12px}
.tablebox{overflow:auto}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap;font-size:14px}
th,td{text-align:right;border-bottom:1px solid var(--line);padding:10px 14px}
tr:last-child td{border-bottom:none}
thead{background:#e8efeb;color:#405650}
th{font-size:12px}
th:first-child,td:first-child{text-align:left}
tbody tr:hover{background:#f6faf8}
.marker{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}
#scrubber{position:sticky;z-index:2;top:0;background:#f3f6f4f7;border-block:1px solid var(--line);
margin:18px 0 14px;padding:10px 0;display:grid;grid-template-columns:1fr minmax(120px,3fr) auto;gap:12px;align-items:center}
#frameReadout{font-weight:650;font-variant-numeric:tabular-nums;font-size:14px;min-width:215px}
#scrub{accent-color:var(--sea);width:100%;cursor:ew-resize}
#pin{font-size:13px;min-width:110px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
article{padding:15px 16px 10px;overflow:hidden}
article .note{min-height:42px}
.charthead{display:flex;justify-content:space-between;align-items:baseline;gap:12px;margin-bottom:3px}
.unit{font-size:13px;font-weight:600;color:var(--quiet);white-space:nowrap}
.readings{display:flex;gap:15px;flex-wrap:wrap;min-height:28px;font-size:13px;margin:6px 0 0;
font-weight:650;font-variant-numeric:tabular-nums}
svg{display:block;width:100%;overflow:visible;cursor:crosshair;touch-action:pan-y}
svg text{font:12px system-ui;fill:#445954;font-variant-numeric:tabular-nums}
.sectionnote{margin:5px 0 12px}
details{margin-top:16px;padding:12px 16px}
summary{font-weight:650;cursor:pointer}
details .tablebox{margin:12px 0}
details p{max-width:105ch;margin-top:8px}
a{color:var(--sea)}
@media(max-width:940px){.grid{grid-template-columns:1fr}#scrubber{grid-template-columns:1fr auto}
#scrub{grid-row:2;grid-column:span 2}#frameReadout{min-width:0}article .note{min-height:0}}
@media(max-width:550px){body{font-size:14px}article{padding:10px}button{padding:6px 9px}
svg text{font-size:15px}th,td{padding:8px}#pin{min-width:95px}}
@media print{header{background:white;color:var(--text)}header p,.eyebrow{color:var(--quiet)}
#scrubber{position:static}article{break-inside:avoid}.tablebox{overflow:visible}table{font-size:10px}th,td{padding:5px}}
</style></head>
<body><header><div><div class="eyebrow">ISOLITH &nbsp; / &nbsp; MOUNTAIN FLIGHT &nbsp; / &nbsp; WAVE 14</div>
<h1>Material streaming through flight</h1>
<p>Follow the work requested, the pages generated and the detail visible on screen. Every point represents one recorded frame.</p>
</div></header>
<main>
<nav id="cases" aria-label="Workload"></nav>
<p id="intro"></p>
<div class="controls"><div id="phases" class="flex" aria-label="Phase"></div>
<div class="flex" id="legend" aria-label="Visible revisions"></div></div>
<p id="setup"></p><div id="alerts"></div>
<h2 id="window"></h2>
<div class="tablebox" id="overview"></div>
<p class="note sectionnote">Page counts are per frame. Grant use divides total camera jobs by total camera grants. Coverage and exact detail are weighted by visible terrain pixels.</p>
<details id="distance"><summary>Detail by distance · selected phase</summary>
<div class="tablebox" id="bands"></div>
<p class="note">Share is the fraction of visible terrain in each distance band. Exact, fine-only, coarser and missing fractions are measured within that band. Fine-only means the fine level was complete but its blend neighbor was missing. Requested LOD uses all visible pixels. Resolved LOD and mean positive deficit use covered pixels. Larger levels are coarser.</p></details>
<details><summary>Recovery from the first stationary frame</summary><div id="crossings" class="tablebox"></div>
<p class="note">The first frame to reach each exact-detail threshold after movement. Time sums the measured CPU frame intervals from the start of the hold through that frame. A dash indicates missing data or a threshold never reached. Detail can fall again after crossing.</p></details>
<div id="scrubber"><output for="scrub" id="frameReadout"></output>
<input id="scrub" type="range" step="1" aria-label="Inspect frame on all charts">
<button id="pin" aria-pressed="false">Pin frame</button></div>
<div class="grid" id="charts"></div>
<h2>Frame stability</h2>
<div class="tablebox" id="stability"></div>
<p class="note sectionnote">The p95 step is the 95th percentile of the absolute change from one frame to the next within each phase. Smaller steps mean steadier timing. CPU and GPU intervals can overlap.</p>
<h2>Generated pages per measured second</h2>
<div class="tablebox" id="throughput"></div>
<p class="note sectionnote">Both rates divide the same total generated pages by summed frame durations. Only frames with both timings count. CPU measures wall time inside the frame, including waits. GPU measures the graphics span for the whole frame. Neither rate uses simulated route time.</p>
<details open><summary>Selected frame · camera limits and work</summary><div id="pipeline" class="tablebox"></div>
<p class="note">The controller turns the cost estimate into a page limit. Deadband suppresses small increases and the ramp bounds larger increases. The final camera grant is a ceiling. Misses and available slots constrain the GPU further. Edits use a separate grant. Empty stages in a fixed run have no adaptive limit.</p></details>
<details><summary>Admission CSV field guide</summary>
<p>Each linked CSV covers the full recorded run through the last camera sample. Direct requests count unique keys in the reduced feedback. Expanded requests include projected support and retained demand. Hits count existing owners, including stale pages. Retained sources can include hits. Dropped retained entries exceeded the request list limit.</p>
<p>Misses are counted before scheduling. Camera jobs take current requests first, then retained misses. Pending counts the remaining misses plus dirty owners awaiting BrushFirst. BrushFirst uses its own edit grant. A dirty owner selected for eviction loses its refresh.</p>
<p>Free slots before admission equal capacity minus occupied slots after publication plus camera jobs minus evictions. Subtracting these free slots from the GPU supply gives evictable owners. The exporter checks this calculation against occupancy on the previous frame and accounts for resets.</p>
<p>Admitted, generated and published share the GPU job counter. They describe the same batch, without an independent completion check. Same-owner regeneration counts every in-place edit. Recent rebakes count the subset with another edit refresh of that owner in the preceding 64 frames. The trace lacks per-key eviction history, so camera reloads after eviction are unknown and stay blank.</p></details>
<details><summary>How to read the traces</summary>
<p>Hover or tap a plot to inspect a frame across all charts. Click to pin it, or focus the slider and use the arrow keys. Select one phase to change the statistics and chart range. Revision checkboxes change which series are drawn.</p>
<p>The initial stationary view occupies frames 1–100. The camera advances at 16 route steps per simulated second through the 15-second movement, then holds the final pose. Route time cannot measure FPS. The graphs use one-based material frames, exclude the profiler drain after the last camera record and leave missing measurements blank.</p>
<p>Valid coverage includes clean fallback. Exact detail requires complete filtering at the requested level or levels. This measures residency at the requested density. It is a proxy for sharpness, independent of lighting and post-processing. Where distance bands exist, the LOD deficit averages positive missing levels over covered pixels.</p>
<p>Generation sums camera and edit bake with the shared gradient and AO repair interval. The adaptive target applies to camera bake and its fraction of shared repair. Planning, index publication and rendering are separate. A zero time target can disable timestamp collection. Broader profiler scopes are shown separately when available.</p>
<p>Camera CPU and GPU timings take precedence. For frames outside the camera trace, the profiler supplies CPU frame duration and complete graphics spans covering Scene, Thumbnails and Editor UI. Its ring may omit earlier frames. Percentiles use linear interpolation.</p>
<div id="configuration" class="tablebox"></div>
<a href="graphs.json">Open the numerical summary</a></details>
<noscript>Enable JavaScript to inspect the embedded traces.</noscript>
</main>
<script>
"use strict";
const {cases,phases,versions,data,summary} = __REPORT__;
const colors={"14":"#006c9d","141":"#b64918","142":"#00745d"};
const byId=id=>document.getElementById(id);
const fmt=(x,d=1)=>Number.isFinite(x)?x.toLocaleString("en-US",{minimumFractionDigits:d,maximumFractionDigits:d}):"—";
const pct=(x,d=1)=>Number.isFinite(x)?fmt(x,d)+"%":"—";
const label=v=>"Wave "+versions[v];
const tag=v=>'<span style="color:'+colors[v]+'"><span class="marker" style="background:currentColor"></span><b>'+label(v)+'</b></span>';
const table=(id,head,body)=>{
  byId(id).innerHTML="<table><thead><tr>"+head.map(x=>"<th>"+x+"</th>").join("")+
    "</tr></thead><tbody>"+body.map(r=>"<tr>"+r.map(x=>"<td>"+x+"</td>").join("")+"</tr>").join("")+"</tbody></table>";
};
let mode=Object.keys(data)[0], phase="all", hidden=new Set(), pinned=false, frame=101;
let runs=[], first=1, last=1, charts=[];
function tabs(id,keys,titles,value,change){
  const box=byId(id);
  box.replaceChildren();
  for(const key of keys){
    const button=document.createElement("button");
    button.textContent=titles(key);
    button.setAttribute("aria-pressed",key===value);
    button.onclick=()=>change(key);
    box.append(button);
  }
}
function controls(){
  tabs("cases",Object.keys(data),k=>cases[k][0],mode,k=>{mode=k;hidden.clear();draw()});
  const available=Object.keys(data[mode]);
  const enabled=Object.keys(phases).filter(p=>available.some(v=>!hidden.has(v)&&summary[mode][v][p]));
  if(!enabled.includes(phase))phase="all";
  tabs("phases",enabled,p=>phases[p],phase,p=>{phase=p;draw()});
  byId("legend").replaceChildren();
  for(const v of available){
    const item=document.createElement("label"), checkbox=document.createElement("input");
    item.style.color=colors[v]; checkbox.type="checkbox";
    checkbox.checked=!hidden.has(v);
    checkbox.disabled=checkbox.checked&&available.length-hidden.size===1;
    checkbox.onchange=()=>{checkbox.checked?hidden.delete(v):hidden.add(v);draw()};
    item.append(checkbox,label(v));byId("legend").append(item);
  }
  runs=available.filter(v=>!hidden.has(v)&&summary[mode][v][phase]).map(v=>{
    const report=summary[mode][v], stats=report[phase];
    return {v,report,stats,rows:data[mode][v].slice(stats.first-1,stats.last)};
  });
  first=Math.min(...runs.map(r=>r.stats.first));last=Math.max(...runs.map(r=>r.stats.last));
  frame=Math.min(last,Math.max(first,frame));
  byId("scrub").min=first;byId("scrub").max=last;
  byId("intro").textContent=cases[mode][1];
  byId("window").textContent=phases[phase]+" · frames "+first+"–"+last;
  byId("alerts").textContent=runs.flatMap(r=>r.report.warnings.map(x=>label(r.v)+" · "+x)).join(" ");
  const common=runs[0].report.settings;
  const same=runs.every(r=>JSON.stringify(r.report.settings)===JSON.stringify(common));
  const names={1:"P14b",2:"P7a"}, strategies={0:"Legacy",1:"ProximityFirst",2:"CoverageFirst",3:"MotionAdaptive"};
  const presets=runs.map(({v,report:{settings:s}})=>[tag(v),s.width+" × "+s.height,names[s.generator]||s.generator,
    strategies[s.policy]||s.policy,+s.target_us?s.target_us+" µs":"Fixed",s.pool_slots,s.tpp,s.refinement,s.density,s.tiling+"×",s.reduction+"×"]);
  byId("setup").textContent=same?presets[0].slice(1,5).join("  ·  ")+"  ·  "+common.tpp+" texel/px  ·  "+common.tiling+"× tiling  ·  "+common.reduction+"× feedback":
    "Settings differ across runs. See the configuration table below.";
  table("configuration",["Revision","Target","Generator","Policy","Camera","Slots","Texel/px","Refinement","Density","Tiling","Feedback"],presets);
  table("overview",["Revision","Generated avg","Pending p95","Grant use","Valid","Exact","Bake µs/page","CPU p95 ms","GPU p95 ms"],
    runs.map(({v,stats:s})=>[tag(v),fmt(s.generated.mean),fmt(s.pending.p95,0),pct(s.grant_used_pct),
      pct(s.valid_pct,3),pct(s.exact_pct,2),fmt(s.camera_bake_us_per_page,3),fmt(s.cpu_ms.p95,2),fmt(s.gpu_ms.p95,2)]));
  const bands=[...new Set(runs.flatMap(r=>Object.keys(r.stats.distance||{})))];
  byId("distance").hidden=!bands.length;
  table("bands",["Distance","Revision","Share","Exact","Fine only","Coarser","Missing","Requested","Resolved","Deficit"],
    bands.flatMap(b=>runs.map(({v,stats:s})=>{
      const d=s.distance?.[b]||{};
      return [b,tag(v),pct(d.share_pct,2),pct(d.exact_pct,3),pct(d.fine_only_pct,3),pct(d.coarse_pct,3),
        pct(d.uncovered_pct,3),fmt(d.requested_lod,3),fmt(d.resolved_lod,3),fmt(d.deficit_lod,3)];
    })));
  table("crossings",["Revision","Terrain","50% exact","90% exact","99% exact"],
    runs.flatMap(({v,report})=>Object.entries(report.first_crossings).map(([k,hits])=>[
      tag(v),k==="exact_pct"?"All distances":"Under 15 m",...[50,90,99].map(q=>{
        const hit=hits[q];
        return hit?"F"+hit.frame+" · "+fmt(hit.cpu_ms,0)+" ms":"—";
      })
    ])));
  table("stability",["Revision","Lane","Samples","Mean ms","p50 ms","p95 ms","p99 ms","Peak ms","p95 step ms"],
    runs.flatMap(({v,stats:s})=>["cpu","gpu"].map(k=>{
      const t=s[k+"_ms"];
      return [tag(v),k.toUpperCase(),t.n,...[t.mean,t.p50,t.p95,t.p99,t.max,s[k+"_step_ms"].p95].map(x=>fmt(x,2))];
    })));
  table("throughput",["Revision","Paired frames","Pages","CPU wall s","GPU s","Pages / CPU s","Pages / GPU s","Full run"],
    runs.map(({v,stats:s})=>[tag(v),s.paired_frames+" / "+s.n,fmt(s.paired_pages,0),fmt(s.paired_cpu_seconds,3),
      fmt(s.paired_gpu_seconds,3),fmt(s.pages_per_cpu_second,0),fmt(s.pages_per_gpu_second,0),
      '<a href="'+v+'/'+mode+'/admission.csv">Admission CSV</a>']));
}
// Each entry controls units, precision and the optional second (dashed) line.
const metrics=[
  ["generated","Pages generated","pages / frame","Camera and edit jobs in the retired GPU batch.",0],
  ["pending","Pending material requests","pages","Unfunded misses plus outstanding dirty owners after scheduling.",0],
  ["camera_jobs","Camera execution","pages / frame","Solid shows jobs executed. Dashed shows the camera grant. Equal lines overlap.",0,"camera_grant"],
  ["evicted","Evictions","pages / frame","Occupied slots reassigned to newly admitted camera jobs.",0],
  ["valid_pct","Valid coverage","% of visible pixels","Includes fallback. The vertical scale expands to show small changes near 100%.",3],
  ["exact_pct","Exact detail","% of visible pixels","Complete filtering at requested density. Higher values indicate sharper residency.",2],
  ["near_exact_pct","Exact detail within 15 m","% of nearby pixels","Gaps indicate no nearby terrain samples. Exactness excludes fallback.",2],
  ["near_resolved_lod","Detail within 15 m","LOD levels","Solid shows resolved levels. Dashed shows requests. Higher values mean coarser detail.",3,"near_requested_lod"],
  ["generation_us","GPU generation","µs / frame","Both bake domains and shared repair. Planning and publication are separate.",1],
  ["camera_charge_us","Camera generation cost","µs / frame","Camera bake plus its share of repair. Dashed shows the soft time target.",1,"target_us"],
  ["cpu_ms","CPU frame","ms","Recorded CPU duration, including time waiting for work to finish.",2],
  ["gpu_ms","GPU frame","ms","Span from the first to last top-level graphics event.",2],
  ["cpu_step_ms","CPU frame variation","ms","Absolute change from the prior frame in the same phase.",2],
  ["gpu_step_ms","GPU frame variation","ms","Absolute change from the prior frame in the same phase.",2],
  ["deficit_lod","Missing detail","LOD levels","Mean positive LOD deficit among covered pixels. Lower is better.",3],
  ["uncovered_pct","Uncovered pixels","% of visible pixels","Visible terrain with no complete footprint at any available level.",4],
  ["gpu_plan_us","GPU planning","µs / frame","Includes region invalidation. The camera generation target excludes this cost.",1],
  ["shared_detail_us","Shared repair","µs / frame","Recompute gradients and ambient occlusion around changed owners.",1],
  ["profile_residency_ms","Material residency pass","ms","Aggregate GPU pass including planning, generation, publication and feedback.",2],
  ["profile_lighting_ms","Lighting pass","ms","GPU lighting pass in the selected rendering mode.",2],
  ["profile_taa_ms","Temporal anti-aliasing","ms","A recorded TAA pass confirms it ran. Timing cannot measure the contribution from image history.",2],
  ["profile_shells_ms","Voxel shells and tiles","ms","GPU time spent rendering terrain shells and tiles.",2],
  ["profile_decode_ms","Profiler · material decode","ms","Broader graphics event for the generation commands.",2],
  ["profile_detail_ms","Profiler · detail","ms","Broader graphics event for repairs, gradients and ambient occlusion.",2],
  ["edit_jobs","Edit execution","pages / frame","Solid shows edit jobs. Dashed shows the separate BrushFirst allowance.",0,"edit_grant"],
  ["active","Occupied pool slots","slots","Includes reserved owners that may still await refresh.",0],
  ["request_keys","Unique requests","pages","Direct keys in reduced feedback. Dashed includes support and retained requests.",0,"requested"],
  ["misses","Missing pages","pages","All expanded requests without owners. Dashed shows current misses alone.",0,"current_misses"],
  ["supply_free","Free slots","slots","Empty slots before the camera batch uses any of them.",0],
  ["supply_evictable","Evictable owners","slots","Occupied slots eligible for replacement after touch and grace checks.",0],
];
const W=600,H=196,L=72,R=13,T=16,B=28;
const x=f=>L+(W-L-R)*(f-first)/Math.max(1,last-first);
function at(run,f){return run.rows[f-run.stats.first]}
function plot([key,title,unit,note,digits,second]){
  if(["profile_decode_ms","profile_detail_ms"].includes(key)&&runs.every(r=>r.stats.generation_us.n>0))return;
  if(second==="target_us"&&runs.every(r=>r.rows.every(row=>!row.target_us)))second=null;
  const keys=second?[key,second]:[key];
  const values=runs.flatMap(r=>r.rows.flatMap(row=>keys.map(k=>row[k]))).filter(Number.isFinite);
  if(!values.length)return;
  const card=document.createElement("article");
  const min=Math.min(...values),max=Math.max(...values);
  let lo=0,hi=max>0?max*1.04:1;
  if(key==="exact_pct"||key==="near_exact_pct")hi=100;
  if(key==="valid_pct"){hi=100;lo=Math.max(0,100-Math.max(.01,(100-min)*1.12))}
  const step=(hi-lo)/4, precision=Math.max(0,Math.min(6,1-Math.floor(Math.log10(step))));
  const y=v=>T+(hi-v)/(hi-lo)*(H-T-B);
  const ax=v=>Math.abs(v)>=10000?fmt(v/1000,1)+"k":fmt(v,precision);
  const background={still:"#f0f3f4",motion:"#e5f4ed",recovery:"#fdf1db"};
  let svg='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="'+title+' by frame">';
  const reference=runs.reduce((a,b)=>a.rows.length>=b.rows.length?a:b);
  for(const p of ["still","motion","recovery"]){
    const segment=reference.rows.filter(r=>r.phase===p);
    if(!segment.length)continue;
    const a=x(Math.max(first,segment[0].frame-.5)),b=x(Math.min(last,segment.at(-1).frame+.5));
    svg+='<rect x="'+a+'" y="'+T+'" width="'+(b-a)+'" height="'+(H-T-B)+'" fill="'+background[p]+'"/>';
    if(phase==="all"&&b-a>35)svg+='<text x="'+((a+b)/2)+'" y="12" text-anchor="middle">'+(p==="recovery"?"Stop":p==="motion"?"Movement":"Still")+'</text>';
  }
  for(let i=0;i<=4;i++){
    const v=lo+i*step,ty=y(v);
    svg+='<path d="M'+L+' '+ty+'H'+(W-R)+'" stroke="#cfdbd6"/>'+
         '<text x="'+(L-8)+'" y="'+(ty+4)+'" text-anchor="end">'+ax(v)+'</text>';
  }
  const ticks=Math.min(5,last-first);
  for(let i=0;i<=ticks;i++){
    const f=first+Math.round((last-first)*i/Math.max(1,ticks));
    svg+='<text x="'+x(f)+'" y="'+(H-7)+'" text-anchor="middle">'+f+'</text>';
  }
  for(const k of keys){
    for(const run of runs){
      let d="",pen=false;
      for(const row of run.rows){
        if(!Number.isFinite(row[k])){pen=false;continue}
        d+=(pen?"L":"M")+x(row.frame).toFixed(2)+" "+y(row[k]).toFixed(2);
        pen=true;
      }
      const dash=k===second?' stroke-dasharray="5 4" stroke-width="1.7"':' stroke-width="1.6"';
      svg+='<path d="'+d+'" stroke="'+colors[run.v]+'" fill="none" stroke-linejoin="round" opacity=".88"'+dash+'/>';
    }
  }
  svg+='<g class="cursor"></g></svg>';
  card.innerHTML='<div class="charthead"><h3>'+title+'</h3><span class="unit">'+unit+'</span></div>'+
    '<p class="note">'+note+'</p><div class="readings"></div>'+svg;
  const graph=card.querySelector("svg"),line=card.querySelector(".cursor"),read=card.querySelector(".readings");
  const pick=e=>{
    const rect=graph.getBoundingClientRect();
    const u=((e.clientX-rect.left)*W/rect.width-L)/(W-L-R);
    seek(Math.round(first+u*(last-first)));
  };
  graph.addEventListener("pointermove",e=>{if(!pinned)pick(e)});
  graph.addEventListener("click",e=>{if(!pinned)pick(e);pin(!pinned)});
  charts.push(f=>{
    let dots='<path d="M'+x(f)+' '+T+'V'+(H-B)+'" stroke="#4e625b" stroke-dasharray="3 2"/>';
    read.innerHTML=runs.map(run=>{
      const row=at(run,f)||{};
      if(Number.isFinite(row[key]))dots+='<circle cx="'+x(f)+'" cy="'+y(row[key])+'" r="3.6" fill="'+colors[run.v]+'" stroke="white"/>';
      return '<span style="color:'+colors[run.v]+'">'+versions[run.v]+' &nbsp; '+keys.map(k=>fmt(row[k],digits)).join(" / ")+'</span>';
    }).join("");
    line.innerHTML=dots;
  });
  byId("charts").append(card);
}
function seek(f){
  frame=Math.min(last,Math.max(first,f));
  byId("scrub").value=frame;
  const row=runs.map(run=>at(run,frame)).find(Boolean);
  byId("frameReadout").textContent="F"+frame+" · "+phases[row.phase]+(row.t==null?"":" · "+fmt(row.t,3)+" s");
  for(const update of charts)update(frame);
  table("pipeline",["Revision","Frame","Raw","Clamped","Deadband","Ramped","Granted","Executed","Current misses","Retained misses","Free","Evictable","Edit jobs"],
    runs.map(run=>{
      const row=at(run,frame)||{};
      return [tag(run.v),frame,...["raw_grant","limit_grant","deadband_grant","ramped_grant","camera_grant","camera_jobs",
        "current_misses","retained_misses","supply_free","supply_evictable","edit_jobs"].map((k,i)=>i<4&&!row.target_us?"—":fmt(row[k],0))];
    }));
}
function pin(value){
  pinned=value;
  byId("pin").setAttribute("aria-pressed",pinned);
  byId("pin").textContent=pinned?"Unpin frame":"Pin frame";
}
function draw(){
  controls();
  byId("charts").replaceChildren();
  charts=[];
  for(const metric of metrics)plot(metric);
  seek(frame);
}
byId("pin").onclick=()=>pin(!pinned);
byId("scrub").oninput=e=>seek(+e.target.value);
draw();
</script></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    args = parser.parse_args()
    root = args.reports.resolve()
    data, summary = compare(root)
    report = dict(cases=CASES, phases=PHASES, versions=REVISIONS, data=data, summary=summary)
    embedded = json.dumps(report, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    (root / "graphs.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    (root / "graphs.html").write_text(HTML.replace("__REPORT__", embedded), encoding="utf-8")
    print(f"Wrote {root / 'graphs.html'}, graphs.json and {sum(map(len, data.values()))} admission CSVs")


if __name__ == "__main__":
    main()
