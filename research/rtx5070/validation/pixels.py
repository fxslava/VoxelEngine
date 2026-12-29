"""Verify per-pixel source traces. Temporal comparisons assume a stationary camera."""
import argparse
import csv
import hashlib
from pathlib import Path
import struct

import numpy as np
from PIL import Image


class Pixels:
    """Map without loading multi-GB captures. Rings may retire out of order."""

    def __init__(self, folder):
        self.path = Path(folder) / 'materials.csv.pixels'
        with self.path.open('rb') as f:
            self.offsets = {}
            n = self.path.stat().st_size
            shape = None
            while f.tell() < n:
                frame, width, height, words = struct.unpack('<4I', f.read(16))
                if not frame or frame in self.offsets or not width or not height or words not in (1, 2):
                    raise ValueError(f'Bad pixel header {self.path} frame {frame}')
                if shape and shape != (height, width, words):
                    raise ValueError('Unexpected change of capture shape')
                shape = (height, width, words)
                self.offsets[frame] = f.tell()
                f.seek(width*height*words*4, 1)
            if not shape or f.tell() != n:
                raise ValueError('Empty or truncated pixel trace')
        self.shape = shape
        self.depth = words == 2

    def __getitem__(self, frame):
        return np.memmap(self.path, mode='r', dtype='<u4', offset=self.offsets[frame], shape=self.shape)


def delta(row, tag, frame, earlier):
    """Compare only pixels with visible terrain at both instants."""
    names = ('common', 'switch', 'tie_switch', 'near4_switch', 'lod_change',
             'depth_change', 'gained', 'lost', 'root_change', 'coverage_change')
    out = dict.fromkeys(names, None)
    if earlier is not None:
        now = frame[:, :, 0]
        old = earlier[:, :, 0]
        present = now != 0
        prior = old != 0
        common = present & prior
        changed = now ^ old
        switch = common & ((changed & 3) != 0)
        out.update(common=np.count_nonzero(common), switch=np.count_nonzero(switch),
                   lod_change=np.count_nonzero(common & ((changed & 240) != 0)),
                   gained=np.count_nonzero(present & ~prior), lost=np.count_nonzero(prior & ~present),
                   root_change=np.count_nonzero(common & ((changed & 8) != 0)),
                   coverage_change=np.count_nonzero(common & ((changed & 768) != 0)))
        if frame.shape[2] == 2:
            # At either end of the switch, was the runner-up within a few ULP?
            gap = now[switch] >> 10
            prev_gap = old[switch] >> 10
            out.update(tie_switch=np.count_nonzero((gap == 1) | (prev_gap == 1)),
                       near4_switch=np.count_nonzero(((gap > 0) & (gap <= 5)) |
                                                     ((prev_gap > 0) & (prev_gap <= 5))),
                       depth_change=np.count_nonzero(common & (frame[:, :, 1] != earlier[:, :, 1])))
    row.update({tag+'_'+key: value for key, value in out.items()})


def reduce_pixels(folder):
    folder = Path(folder)
    capture = Pixels(folder)
    with (folder / 'materials.csv').open() as f:
        materials = list(csv.DictReader(f))
    by_frame = {int(row['frame']): row for row in materials}
    if set(by_frame) != set(range(1, len(materials)+1)) or by_frame.keys() != capture.offsets.keys():
        raise ValueError('Material and raster frames disagree')
    rows = []
    for frame, record in sorted(by_frame.items()):
        raw = capture[frame]
        pixels = raw[:, :, 0]
        who = pixels & 15
        status = (pixels >> 8) & 3
        lod = (pixels >> 4) & 15
        visible = pixels != 0
        total = np.count_nonzero(visible)
        counts = np.bincount(who.ravel(), minlength=16)
        native = int(counts[1] + counts[5])
        ancestor = int(counts[9] + counts[13])
        detail = int(counts[2] + counts[6])
        if total != native + ancestor + detail or np.any(lod > 10):
            raise ValueError(f'Invalid raster owner or LOD at {frame}')
        actual = np.bincount(status.ravel(), minlength=4)
        if [total, *actual[1:]] != [int(record[k]) for k in
                ('visible_pixels', 'exact_pixels', 'fallback_pixels', 'uncovered_pixels')]:
            raise ValueError(f'Coverage mismatch at frame {frame}')
        row = dict(frame=frame, width=raw.shape[1], height=raw.shape[0], visible=total,
                   native_vista=native, ancestor_vista=ancestor, vista=native+ancestor, detail=detail,
                   backface=int(counts[5]+counts[6]+counts[13]), exact=int(actual[1]),
                   fallback=int(actual[2]), uncovered=int(actual[3]),
                   # Exclude material state and optional depth from the owner digest.
                   raster_sha256=hashlib.sha256(pixels.astype('u1').tobytes()).hexdigest(),
                   overlap=None, ties=None, near4=None, near16=None, vista_won=None, detail_won=None,
                   depth_sha256=None)
        if capture.depth:
            gap = pixels >> 10
            overlap = gap != 0
            depth = raw[:, :, 1]
            if np.any((depth <= 0x3f800000) != visible):
                raise ValueError(f'Depth and visible terrain disagree at frame {frame}')
            row.update(overlap=np.count_nonzero(overlap), ties=np.count_nonzero(gap == 1),
                       near4=np.count_nonzero(overlap & (gap <= 5)),
                       near16=np.count_nonzero(overlap & (gap <= 17)),
                       vista_won=np.count_nonzero(overlap & ((who & 1) != 0)),
                       detail_won=np.count_nonzero(overlap & ((who & 2) != 0)),
                       depth_sha256=hashlib.sha256(depth.tobytes()).hexdigest())
        for label, distance in [('prev', 1), ('phase', 16)]:
            delta(row, label, raw, capture[frame-distance] if frame > distance else None)
        rows.append(row)
    return rows


def render(folder, frame, output):
    """Green detail, blue native Vista, violet coarser Vista, amber overlap, red <=4 ULP."""
    raw = Pixels(folder)[frame]
    pixels = raw[:, :, 0]
    palette = np.zeros((16, 3), dtype='u1')
    palette[0], palette[1], palette[2], palette[9] = (16, 19, 26), (50, 145, 237), (45, 196, 146), (159, 104, 237)
    image = palette[pixels & 15]
    gap = pixels >> 10
    image[gap > 0] = (250, 182, 63)
    image[(gap > 0) & (gap <= 5)] = (246, 64, 59)
    image[(pixels & 4) != 0] = (243, 75, 208)
    Image.fromarray(image).save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--frames', type=int, nargs='*', default=[])
    args = parser.parse_args()
    rows = reduce_pixels(args.folder)
    out = args.out or args.folder / 'pixels.csv'
    with out.open('w', newline='') as f:
        writer = csv.DictWriter(f, rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for frame in args.frames:
        render(args.folder, frame, out.with_name(f'{out.stem}-{frame}.png'))


if __name__ == '__main__':
    main()

