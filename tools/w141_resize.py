"""Run from integration inside isolith_slot.ps1 benchmark. Retain the entire output folder."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil

from w13_pages import EYE
from w9_run import run


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def verify(out):
    receipt = json.loads((out/'run.json').read_text())
    log = (out/'engine.log').read_text(encoding='utf-8-sig', errors='replace')
    console = (out/'console.log').read_text(encoding='utf-8-sig', errors='replace')
    check(receipt['ok'] and 'DRED breadcrumbs and page faults enabled' in log, 'DX12 run failed')
    check('[ResizeReplay] restored' in log, 'No minimize/restore transition')
    frames = {int(i): (target, window) for i, target, window in re.findall(
        r'\[ResizeReplay\] frame=(\d+) target=(\d+x\d+) window=(\d+x\d+)', log)}
    windows = {frames[i][1] for i in range(20, 32)}
    docks = {frames[i][0] for i in range(42, 59)}
    check(len(windows) == 12, 'Missing swap-chain size changes')
    check(len(docks) >= 8, 'ImGui splitter did not move continuously')
    expected = ['1279x719', '1281x721', '1365x767', '1919x1079', '1921x1081']*6
    check([frames[i][0] for i in range(61, 91)] == expected, 'Unexpected render size')
    edits = re.findall(r'\[MaterialStress\] frame=(\d+) .*status=ok', console)
    check(len(edits) == 6 and any(61 <= int(f) <= 90 for f in edits), 'No edits during resize')
    with (out/'materials.csv').open() as f:
        materials = list(csv.DictReader(f))
    with (out/'section.csv').open() as f:
        geometry = list(csv.DictReader(f))
    check(materials and not any(int(r['feedback_overflow']) for r in materials), 'Material overflow')
    check(any(int(r['edit_jobs']) for r in materials), 'No regeneration')
    check(any(int(r['feedback_ids']) for r in geometry[-12:]), 'PageID did not resume')
    check(not any(int(r['invalid_ids']) for r in geometry), 'Invalid PageID')
    check(not any(int(r['feedback_ids']) for r in geometry if 62 <= int(r['tick']) <= 91),
          'A previous viewport observation crossed a resize')
    report = dict(exe=receipt['exe'], frames=len(materials), edits=edits, target_sizes=expected[:5],
                  sweeps=6, dock_sizes=len(docks), window_sizes=len(windows), restored=True,
                  invalid_ids=0, feedback_overflows=0, gpu_frame_ms=receipt.get('events', {}).get('GPU frame'))
    (out/'resize.json').write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve()
    if not args.verify_only:
        os.environ.update(ISOLITH_DRED='1', ISOLITH_GEO_AUDIT='1', ISOLITH_GEO_RESIZE_TEST='1',
                          ISOLITH_MATERIAL_STRESS='6', ISOLITH_SECTION_TRACE='1',
                          ISOLITH_MATERIAL_COVERAGE='1', ISOLITH_VALIDATE_DX12=str(int(args.debug)))
        runtime = Path('out/dev/src/editor').resolve()
        ok = run(runtime, out, 'assets/scenes/Mountain.scene', 125, EYE,
                 trace=True, shots=True, section_input='stress')
        if not ok and (runtime/'logs/dx12-errors.log').is_file():
            shutil.copyfile(runtime/'logs/dx12-errors.log', out/'dx12-errors.log')
    verify(out)
