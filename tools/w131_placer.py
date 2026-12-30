"""Run from integration inside the slot benchmark lock. Requires private EditorDx12."""
import argparse
import csv
from pathlib import Path
import re
from w9_run import run


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def verify(out):
    log = (out / 'engine.log').read_text(encoding='utf-8-sig', errors='replace')
    with (out / 'input.csv').open() as stream:
        rows = {int(row['frame']): row for row in csv.DictReader(stream)}
    for frame, mode in [(45, 3), (98, 3), (132, 0), (156, 1)]:
        check(int(rows[frame]['mode']) == mode, f'Wrong editor mode at frame {frame}')
    angles = [float(a) for a in re.findall(r'\[Placer\] commit .*? angle=([^ ]+)', log)]
    check(len(angles) == 2 and angles[0] == 0 and abs(angles[1]) > .25, 'Stamp and rotate commits')
    check(log.count('[Placer] pinned') == 2, 'Second pin never acquired before Escape')
    history = [int(n) for n in re.findall(r'\[Placer\] frame=\d+ history=(\d+)', log)]
    check(len(history) == 3 and history[0] == history[1]+1 == history[2], 'Undo and redo')
    print(f'PASS placed {angles}, history {history}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--save', action='store_true')
    args = parser.parse_args()
    path = args.out.resolve()
    if not args.verify_only:
        check(run(Path('out/dev/src/editor').resolve(), path, 'assets/scenes/Mountain.scene',
                  165, [0, 69.94, -30, .30, 6], section_input='placer', shots=True,
                  save=path/'placed.scene' if args.save else None), 'Editor failed')
    verify(path)
