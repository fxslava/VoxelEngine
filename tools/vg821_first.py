"""First measured barrier and workload ranking. Timestamps may include preemption."""
from pathlib import Path
import csv
import collections
import statistics
import sys


def rows(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def summarize(p,lo,hi):
    groups=collections.defaultdict(list)
    ready,submit,finish,start={}, {}, {}, {}
    for q in rows(p/'timeline.csv'):
        f=int(q['frame'])
        a,b=float(q['begin_us']),float(q['end_us'])
        n=q['name']
        if q['lane']=='Marker' and n=='Graphics submit':
            submit[f]=a
        if q['lane'].startswith('GPU Graphics'):
            start[f]=min(start.get(f,a),a)
            finish[f]=max(finish.get(f,b),b)
            if lo<=f<=hi and n!='Scene':
                groups[n].append((b-a)/1000)
        if q['lane']=='Brush' and n=='Author' and lo<=f<=hi:
            groups['Worker author including GPU waits'].append((b-a)/1000)
    for q in rows(p/'compute.csv'):
        f=int(q['frame'])-1
        ready[f]=max(ready.get(f,0),float(q['end_us']))
        if lo<=f<=hi:
            groups[q['stage']].append(float(q['duration_us'])/1000)
    stalls=[]
    for f in range(lo,hi+1):
        if f in ready and f in submit and f-1 in finish:
            stalls.append(max(0,ready[f]-max(submit[f],finish[f-1]))/1000)
    return groups,stalls


def report(root):
    lines=['# Wave 8.2.1   |   First profiling results',
           'Baseline a354359, instrumented build c63e081. UHD 630, native DX12, integrated preview, 512 MiB mesh pair, 1280 × 720. No changes to scheduling, allocation or filtering in these captures.',
           'The graphics queue waits for completed geometry. Exposed compute is the positive part of compute completion minus the later of graphics submission and previous graphics completion. It is an estimate based on calibrated timestamps, excluding the tail after the final query. Different queues share hardware, so the intervals overlap and must not be added.',
           '## Ranked elapsed costs']
    for case,lo,hi in [('Cave',1,44),('Cave',90,149),('Height',55,164),('Flight',76,184),('Clay',55,164)]:
        p=root/'before'/case
        if not (p/'times.json').exists():continue
        groups,wait=summarize(p,lo,hi)
        lines.append(f'### {case}   |   frames {lo}–{hi}')
        lines.append(f'Exposed geometry median {statistics.median(wait):.2f} ms. Compute was the last prerequisite in {sum(w>0 for w in wait)}/{len(wait)} frames.')
        lines.append('| Operation | Samples | Median ms | Total ms |\n|---|---:|---:|---:|\n'+'\n'.join(
            f'| {key} | {len(vals)} | {statistics.median(vals):.3f} | {sum(vals):.1f} |'
            for key,vals in sorted(groups.items(),key=lambda x:-sum(x[1])) if sum(vals)>1))
    lines.extend(['## Engineering decisions',
        '1. Optimize the large survivor payload first. Test contiguous vector loads with a guarded tail. Preserve the same offsets, command table, vertex order and fixed memory ceiling. The 210-frame Heightfield run requests 21.25 GB of survivor copies. The prefix allocation itself stays on GPU.',
        '2. Test conservative off-screen rejection on the G-buffer draw only. Retain every page for lighting and shadow work. Compare actual raster labels.',
        '3. Investigate long authoring waits, including private sampler and brush fences. Keep the publication gate intact. PageID feedback is read at frame n+2 after the planning step and first eligible at n+3. There is no CPU count-to-allocation round trip.',
        '4. Examine torn neighboring revisions in the exact failing replay. Its three gaps were at 83, 97 and 174. Inspect priority inheritance and preserve older P0 progress.',
        'These are candidate actions. Dispatch elapsed times contain shared-device contention. The final DAG and before/after runs determine the outcome.'])
    return '\n\n'.join(lines)+'\n'


if __name__=='__main__':
    root=Path(sys.argv[1])
    (root/'Intermediate.md').write_text(report(root),encoding='utf-8')
