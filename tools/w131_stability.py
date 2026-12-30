"""Run serially under the slot adapter lock. Use --verify-only on retained traces."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import statistics

from w13_pages import EYE
from w9_run import run


def verify(folder, cycles):
    record = json.loads((folder/'run.json').read_text())
    log = (folder/'engine.log').read_text(encoding='utf-8-sig', errors='replace')
    console = (folder/'console.log').read_text(encoding='utf-8-sig', errors='replace')
    if not record['ok'] or 'DRED breadcrumbs and page faults enabled' not in log:
        raise RuntimeError(f"Device, validation or startup error in {folder}")
    results = re.findall(r'\[MaterialStress\] frame=(\d+) cycles=(\d+)/(\d+) revision=(\d+) status=(\w+)', console)
    if len(results) != cycles:
        raise RuntimeError(f"Completed {len(results)} of {cycles} edits")
    for n, (frame, i, total, revision, status) in enumerate(results, 1):
        if int(i) != n or int(total) != cycles or status != 'ok':
            raise RuntimeError(f"Draft publication failed at frame {frame}")
    rows = list(csv.DictReader((folder/'materials.csv').open()))
    active = [r for r in rows if int(results[0][0]) <= int(r['frame']) <= int(results[-1][0])+3]
    edits = [r for r in active if int(r['invalidated'])]
    applied = [int(result[0]) for result in results]
    if [int(r['frame']) for r in rows if int(r['invalidated'])] != applied:
        raise RuntimeError("Invalidations did not match the Apply frames")
    if any(int(r['published_edit_frame']) != int(r['frame']) for r in edits):
        raise RuntimeError("Stale edit revision")
    if not any(int(r['edit_jobs']) for r in active):
        raise RuntimeError("No dependent pages regenerated")
    if int(rows[-1]['dirty_remaining']):
        raise RuntimeError(f"Unfinished regeneration after settling, {rows[-1]['dirty_remaining']} pages left")
    settled = 1 + max((int(r['frame']) for r in rows if int(r['dirty_remaining'])),default=applied[-1]-1)
    if any(int(r['feedback_overflow']) or int(r['edit_jobs']) > int(r['edit_grant']) or
           int(r['published']) > int(r['budget']) for r in rows):
        raise RuntimeError('Invalid grants or feedback overflow')
    def stats(key):
        v = sorted(float(r[key]) for r in active)
        return dict(median=statistics.median(v), p95=v[int(.95*len(v))], peak=v[-1])
    summary = dict(exe=record['exe'], cycles=cycles, first=results[0], last=results[-1],
                   invalidating_frames=len(edits), frames=len(rows), settled_frame=settled,
                   final_dirty=int(rows[-1]['dirty_remaining']),
                   camera_us=stats('camera_bake_us'), edit_us=stats('edit_bake_us'),
                   gpu_frame_ms=record.get('events',{}).get('GPU frame'))
    (folder/'stability.json').write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--cycles', type=int, default=64)
    parser.add_argument('--settle', type=int, default=400)
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--slope', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    base = args.out.resolve()
    if not 1 <= args.cycles <= 2000:
        parser.error('cycles must be in [1,2000]')
    if not args.verify_only:
        os.environ.update(ISOLITH_DRED='1', ISOLITH_GEO_AUDIT='1',
                          ISOLITH_MATERIAL_STRESS=str(args.cycles),
                          ISOLITH_VALIDATE_DX12=str(int(args.debug)))
        run(Path('out/dev/src/editor').resolve(), base, 'assets/scenes/Mountain.scene',
            45+8*args.cycles+args.settle, (0,69.94,-30,.30,6) if args.slope else EYE,
            trace=True, shots=True, section_input='stress')
    verify(base, args.cycles)
