"""Summarize retired GPU counters and frame samples from the Wave 13 editor replays."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def stats(values):
    xs = sorted(values)
    if not xs:
        return None
    return dict(n=len(xs), median=round(statistics.median(xs), 3),
                p95=round(xs[math.ceil(len(xs)*.95)-1], 3), peak=round(xs[-1], 3))


def report(folder, windows):
    with (folder/'materials.csv').open() as source:
        pages = {int(r['frame']): {k:float(v) for k,v in r.items()} for r in csv.DictReader(source)}
    times, actions, shaded, overlay = {}, {}, {}, {}
    calibrated = "clock calibration available" in (folder/'engine.log').read_text(errors="replace")
    with (folder/'profile.csv.frames.csv').open() as source:
        for r in csv.DictReader(source):
            frame = int(r['frame']) + 1
            if r['scope']=='Editor actions':
                actions[frame] = float(r['start_ms'])
            if calibrated and r['lane'].startswith('GPU Graphics'):
                if r['scope']=='Lighting_Pass':
                    shaded[frame] = float(r['end_ms'])
                if r['scope']=='VolumetricFields':
                    overlay[frame] = float(r['end_ms'])
            if r['lane']=='CPU' and r['scope']=='Frame':
                times[int(r['frame'])+1] = float(r['duration_ms'])
    results = {}
    for name, first, last in windows:
        rows = [pages[i] for i in range(first, last+1)]
        changes = [r for r in rows if r['invalidated']]
        active = [r for r in rows if r['edit_jobs']]
        done = next((i for i in sorted(pages) if i>=last and not pages[i]['dirty_remaining']), None)
        next_edit = next((i for i in sorted(pages) if i>last and pages[i]['invalidated']), None)
        if next_edit and done and next_edit<=done:
            done = None
        result = dict(frame_range=[first,last], frame_ms=stats(times[i] for i in range(first,last+1) if i in times),
                      pages_at_start=pages[first-1]['active'], pages_at_end=rows[-1]['active'],
                      feedback_overflows=sum(r['feedback_overflow'] for r in rows),
                      camera_jobs=sum(r['generated']-r['edit_jobs'] for r in rows),
                      edits=len(changes), visible_same_frame=sum(r['visible_refreshed']>0 and
                      r['published_edit_frame']==r['frame'] for r in changes),
                      dirty_peak=max(r['dirty_remaining'] for r in rows),
                      dirty_at_end=rows[-1]['dirty_remaining'],
                      drained_at=done, convergence_frames=done-last if done else None,
                      convergence_ms=round(sum(times[i] for i in range(last+1,done+1)),2)
                        if done and all(i in times for i in range(last+1,done+1)) else None)
        # Script dispatch is inside Editor actions. This includes queue depth,
        # not desktop composition or monitor scanout. Field overlay timestamps
        # describe the pass, not completeness under artificial cache pressure.
        target = overlay if 'color' in name else shaded
        samples = range(first,last+1) if 'color' in name else (
            int(r['frame']) for r in changes if r['visible_refreshed'] and
            r['published_edit_frame']==r['frame'])
        result['action_to_pass_end_ms'] = stats(target[i]-actions[i] for i in samples
                                                if i in target and i in actions)
        for key in ('invalidated','reinvalidated','recent_rebake','edit_jobs','visible_refreshed','boundary_refreshed'):
            result[key] = sum(r[key] for r in rows)
        for key in ('gpu_plan_us','camera_bake_us','edit_bake_us','shared_detail_us','visible_latency_frames'):
            result[key] = stats(r[key] for r in active)
        result['tag_us'] = stats(r['invalidate_us'] for r in changes)
        result['prep_estimate_us'] = stats(r['invalidate_us']+
                  r['shared_detail_us']*r['edit_jobs']/r['generated'] for r in active)
        result['combined_us'] = stats(r['invalidate_us']+r['shared_detail_us']+
                  r['camera_bake_us']+r['edit_bake_us'] for r in active)
        results[name] = result
    (folder/'metrics.json').write_text(json.dumps(results,indent=2))
    print(folder, json.dumps(results,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--panel',action='store_true')
    args = parser.parse_args()
    report(args.folder, [('paint',151,182)] if args.panel else [
        ('before',110,135), ('ridge',137,146), ('erase_history',148,152),
        ('small_color',242,253), ('large_color',323,332)])
