"""Audit section and PageID telemetry from tools/w111_run.py. No adapter work."""
import csv
import json
from pathlib import Path
import sys


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def check(folder):
    case = folder.name
    failures = []

    def require(ok, message):
        if not ok:
            failures.append(message)

    receipt = json.loads((folder/'run.json').read_text())
    require(receipt['ok'], 'editor failure')
    require('--no-feedback' not in receipt['command'], 'feedback disabled')
    ticks = {}
    feedback = set()
    for row in rows(folder/'timeline.csv'):
        if row['name'] == 'Geometry tick':
            ticks[int(row['value'])] = int(row['frame'])
        if row['name'] == 'PageId_Feedback' and row['lane'] == 'GPU Graphics (D3D12)':
            feedback.add(int(row['frame']))
    frame = {}
    for row in rows(folder/'section.csv'):
        f = ticks[int(row['tick'])]
        frame[f] = {k:float(v) for k,v in row.items()}
    if not frame:
        raise ValueError(f'{folder}: no geometry trace')
    require(bool(feedback), 'no GPU PageID passes')
    require(not any(r['invalid_ids'] for r in frame.values()), 'invalid page requests')
    require(all(r['visible'] <= r['resident'] for r in frame.values()), 'visible set exceeds residency')
    require(all(r['vista_cull'] == int(case != 'unculled') for r in frame.values()), 'Vista mode')
    require(all(r['clipped_ids'] <= r['feedback_ids'] for r in frame.values()), 'feedback counts')
    require(all(b[k]>=a[k] for a,b in zip(list(frame.values()),list(frame.values())[1:])
                for k in ('evictions_total','fills_total','refreshes_total')), 'counter rollback')
    actions = folder/'actions.json'
    if actions.exists():
        # A scripted command can run late during async terrain edits. Verify
        # at a stable sample before the next view and at every sweep step.
        views = [a for a in json.loads(actions.read_text()) if a['op']=='fieldView']
        for i,v in enumerate(views):
            next_frame = views[i+1]['atFrame'] if i+1<len(views) else max(frame)+1
            f = min(next_frame-1, v['atFrame']+3)
            active = v.get('section',True) and not v.get('fieldOnly',False)
            r = frame.get(f)
            require(r and r['axis'] == (v.get('axis',2) if active else -1) and (not active or
                    (abs(r['plane']-v.get('plane',19.53)) < .001 and
                     r['positive']==v.get('keepPositive',True))), f'plane state at frame {f}')
    active = [f for f,r in frame.items() if r['axis']>=0]
    if case in ('normal','normalCave'):
        require(not active, 'section active in baseline')
    if case in ('sweep','caves','unculled'):
        require(all(f in active and f in feedback for f in range(55,127)), 'missing active sweep or feedback')
        require(not any(f>=128 for f in active), 'clip did not turn off')
        require(any(frame[f]['rejected_roots'] for f in active)==(case!='unculled'), 'Vista rejection')
    result = {'frames':len(frame), 'active_frames':len(active), 'feedback_frames':len(feedback),
              'invalid_ids':sum(r['invalid_ids'] for r in frame.values()),
              'peak_uncovered':max(r['uncovered'] for r in frame.values()),
              'failures':failures}
    if case in ('sweep','unculled','caves','fly'):
        # Report time to sustained full coverage rather than counting a
        # single transient frame with no requests as successful recovery.
        end = max(active, default=-1)
        tail = [f for f in frame if f>end]
        bad = [f for f in tail if frame[f]['uncovered'] or not frame[f]['visible']]
        result['recovery_frames'] = max(bad, default=end)-end
        require(len(tail)-result['recovery_frames'] >= 5, 'coverage failed to recover')
        require(any(frame[f]['feedback_ids'] for f in tail), 'no feedback after disable')
    return result


if __name__ == '__main__':
    report = {name:check(Path(name)) for name in sys.argv[1:]}
    print(json.dumps(report,indent=2))
    if not report or any(r['failures'] for r in report.values()):
        raise SystemExit(1)
