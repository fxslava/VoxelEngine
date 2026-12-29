"""Verify the six distance-band rows and render actual Inspect samples for selected frames."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

BANDS = ('0–2 m', '2–5 m', '5–15 m', '15–50 m', '50–200 m', '≥200 m')
FIELDS = ('visible', 'exact', 'fine_only', 'coarse', 'uncovered', 'requested_q8',
          'covered_requested_q8', 'resolved_q8', 'deficit_q8', 'max_deficit_q8',
          'coarse_le1', 'coarse_le2')
CHAIN = ('complete_chains', 'ready_chains', 'chain_us')
# Sky, exact, missing blend neighbor, <=1, <=2, >2 coarser levels, uncovered.
PALETTE = np.array([(23, 29, 39), (27, 154, 115), (60, 200, 234), (250, 213, 86),
                    (243, 139, 43), (222, 61, 58), (210, 78, 201)], dtype=np.uint8)


def check(folder):
    """Return one integer dictionary per material frame and band in chronological order."""
    folder = Path(folder)
    with (folder / 'materials.csv').open() as source:
        materials = list(csv.DictReader(source))
    with (folder / 'materials.csv.bands.csv').open() as source:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(source)]
    rows.sort(key=lambda r: (r['frame'], r['band']))
    if not materials or len(rows) != len(materials)*6:
        raise ValueError(f'Incomplete distance trace {folder}')
    for i, record in enumerate(sorted(materials, key=lambda x: int(x['frame']))):
        frame = i+1
        group = rows[i*6:i*6+6]
        if (int(record['frame']) != frame or any(r['frame'] != frame or r['band'] != j
                                                 for j, r in enumerate(group))):
            raise ValueError(f'Band identity mismatch {folder} frame {frame}')
        for r in group:
            visible, exact, fine, coarse, holes, req, valid, resolved, loss, peak, le1, le2 = (r[k] for k in FIELDS)
            if (min(r.values()) < 0 or visible != exact + fine + coarse + holes or
                    not le1 <= le2 <= coarse or not valid <= req <= 3072*visible or
                    req-valid > 3072*holes or max(valid, resolved) > 3072*(visible-holes) or
                    peak > 3072 or not peak <= loss <= coarse*peak or
                    not 0 <= valid + loss - resolved <= fine*256 or
                    not r['complete_chains'] <= r['ready_chains'] or
                    any(r[k] != group[0][k] for k in CHAIN)):
                raise ValueError(f'Invalid distance counters {folder} frame {frame} band {r["band"]}')
        totals = [sum(r[k] for r in group) for k in FIELDS[:5]]
        observed = [int(record[k+'_pixels']) for k in ('visible', 'exact', 'fallback', 'uncovered')]
        if [totals[0], totals[1], totals[2]+totals[3], totals[4]] != observed:
            raise ValueError(f'Distance totals disagree with Inspect {folder} frame {frame}')
    return rows


def decode(folder, frame, rows=None):
    """Check all per-pixel fields against independently wave-reduced counters."""
    path = Path(folder) / f'materials.csv.frame-{frame}.bin'
    raw = np.fromfile(path, dtype='<u4')
    width, height, index = map(int, raw[:3])
    if not width or not height or index != frame or len(raw) != 3+width*height:
        raise ValueError(f'Malformed heatmap {path}')
    pixel = raw[3:].reshape(height, width)
    state = pixel & 7
    band = (pixel >> 3) & 7
    requested = ((pixel >> 6) & 4095).astype(np.int32)
    resolved = (pixel >> 18).astype(np.int32)
    error = resolved - requested
    if np.any((state > 4) | (band >= 6) | ((state == 0) & (pixel != 0)) |
              (requested > 3072) | (resolved > 3072) | ((state == 1) & (error != 0)) |
              ((state == 2) & ((error > 0) | (error < -256))) |
              ((state == 3) & (error < 0)) | ((state == 4) & (resolved != 0)) |
              ((state >= 2) & ((resolved & 255) != 0))):
        raise ValueError(f'Invalid sample in {path}')
    if rows is None:
        rows = check(folder)
    group = [r for r in rows if r['frame'] == frame]
    if len(group) != 6:
        raise ValueError(f'Missing distance rows {frame}')
    for j in range(6):
        valid = (band == j) & (state > 0)
        classes = state[valid]
        counts = np.bincount(classes, minlength=5)
        coarse_loss = error[valid][classes == 3]
        req = requested[valid]
        actual = [len(classes), *counts[1:], req.sum(), req[classes != 4].sum(), resolved[valid].sum(),
                  coarse_loss.sum(), coarse_loss.max(initial=0), np.count_nonzero(coarse_loss <= 256),
                  np.count_nonzero(coarse_loss <= 512)]
        expected = [group[j][k] for k in FIELDS]
        if actual != expected:
            raise ValueError(f'Heatmap mismatch {path} band {j}: {actual} vs {expected}')
    return state, band, requested, resolved


def render(folder, frame, output, rows=None):
    """Render a one-to-one diagnostic PNG without smoothing, interpolation or screen overlays."""
    state, _, requested, resolved = decode(folder, frame, rows)
    level = state.copy()
    level[state == 4] = 6
    level[(state == 3) & (resolved-requested > 256)] = 4
    level[(state == 3) & (resolved-requested > 512)] = 5
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    Image.fromarray(PALETTE[level]).save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--frames', nargs='+', type=int)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    rows = check(args.folder)
    frames = args.frames or sorted(int(path.stem.split('-')[-1])
                                   for path in args.folder.glob('materials.csv.frame-*.bin'))
    for frame in frames:
        render(args.folder, frame, (args.out or args.folder) / f'heat-{frame}.png', rows)
    print(f'Verified {len(rows)//6} material frames and {len(frames)} heatmaps.')


if __name__ == '__main__':
    main()
