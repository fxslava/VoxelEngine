"""Read one fixed-camera Wave 12 PageID run. Requires Pillow and NumPy.

Example: python tools/w12_footprint.py reports/indirection/Close
The six captures are separate frames. Compare paired LODs from both density
channels in a single frame, which avoids false differences from camera jitter.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


VIEWS = dict(lit=0, requested=24, resolved=25, density=26, chunks=27, parent=28)


def read_frames(folder):
    frames = {}
    view = 0
    for event in json.loads((folder / 'actions.json').read_text(encoding='utf-8-sig')):
        if event['op'] == 'geology':
            view = event.get('view', view)
        label = event.get('label')
        if event['op'] != 'capture' or label not in VIEWS:
            continue
        if label in frames or view != VIEWS[label]:
            raise ValueError(f'Unexpected capture {label} at view {view}')
        frames[label] = event['atFrame'] + 1
    if missing := VIEWS.keys() - frames.keys():
        raise ValueError(f'Missing captures: {sorted(missing)}')
    images = {}
    for key, frame in frames.items():
        with Image.open(folder / f'frame-{frame}.png') as im:
            images[key] = im.convert('RGB')
    if len({im.size for im in images.values()}) != 1:
        raise ValueError('Capture sizes differ')
    return frames, images


def percentiles(values):
    if not values.size:
        return None
    return dict(zip(('min', 'p05', 'p50', 'p95', 'max'),
                    np.percentile(values, [0, 5, 50, 95, 100]).round(5).tolist()))


def percent(mask):
    return round(100 * float(mask.mean()), 4) if mask.size else None


def states(rgb, names):
    # Encoded colors are red, amber (1,.65,0) and green. Black is sky.
    valid = np.any(rgb > 127, axis=2)
    if not valid.any():
        raise ValueError('No terrain in residency capture')
    r, g, _ = rgb[valid].T
    index = np.where(r < 128, 2, np.where(g < 80, 0, 1))
    return {name: dict(pixels=int((index == i).sum()), percent=percent(index == i))
            for i, name in enumerate(names)}


def analyze(images):
    raw = {k: np.asarray(v) for k, v in images.items() if k != 'lit'}
    # w6FootprintDebug inverts the display transfer. Decode the PNG bytes
    # directly, without applying the sRGB transform a second time.
    visible = np.any(raw['requested'] > 100, axis=2)
    valid = np.any(raw['resolved'] > 100, axis=2)
    if not visible.any():
        raise ValueError('No visible terrain in requested LOD capture')
    requested = raw['requested'][:, :, 0] * (12. / 255) - 5
    resolved = raw['resolved'][:, :, 0] * (12. / 255) - 5
    density = raw['density']
    # Blue marks resident pixels independently of the resolved LOD frame.
    resident = density[:, :, 2] > 127
    # A saturated low green channel with no resident blue is identical to sky.
    density_visible = resident | (density[:, :, 1] > 0)
    req = np.exp2(density[:, :, 1][density_visible] * (16. / 255) - 8)
    res = np.exp2(density[:, :, 0][resident] * (16. / 255) - 8)
    # log2(requested tpp / resolved tpp) = resolved LOD - requested LOD.
    delta = (density[:, :, 1][resident].astype(float) - density[:, :, 0][resident]) * (16. / 255)
    return dict(
        terrainPixels=int(visible.sum()), resolvedPixels=int(valid.sum()),
        densityResidentPixels=int(resident.sum()),
        requestedLod=percentiles(requested[visible]), resolvedLod=percentiles(resolved[valid]),
        pairedLodDelta=percentiles(delta), pairedCoarserPercent=percent(delta > 0),
        requestedTexelsPerPixel=percentiles(req), resolvedTexelsPerPixel=percentiles(res),
        resolvedBelowHalfTexelPercent=percent(res < .5),
        chunks=states(raw['chunks'], ['missingChunk', 'missingPage', 'complete']),
        parent=states(raw['parent'], ['uncovered', 'fallback', 'exact']),
        notes=['Signed continuous LOD, quantization step 12/255.',
               'Major-axis texels per pixel, log2 quantization step 16/255, range 1/256 to 256.',
               'Paired LOD delta is decoded from the same density frame to avoid inter-frame jitter. Black (unresolved at the lower density limit) is indistinguishable from sky.',
               'Fallback includes any incomplete adjacent blend, including fine-only resolves.'])


def font(size, bold=False):
    for name in (['segoeuib.ttf', 'DejaVuSans-Bold.ttf'] if bold else ['segoeui.ttf', 'DejaVuSans.ttf']):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def gallery(folder, images, info):
    def stats(key):
        values = info[key]
        return 'No resolved pixels' if not values else '    /    '.join(
            f"{values[p]:.2f}" for p in ('p05', 'p50', 'p95'))

    def rates(key):
        return '    /    '.join(f"{v['percent']:.2f}%" for v in info[key].values())

    labels = [
        ('Lit surface', f"{info['terrainPixels']:,} visible terrain pixels"),
        ('Requested LOD', 'P05   /   P50   /   P95       ' + stats('requestedLod')),
        ('Resolved LOD', 'P05   /   P50   /   P95       ' + stats('resolvedLod')),
        ('Texels per pixel', 'Resolved P05   /   P50   /   P95       ' + stats('resolvedTexelsPerPixel')),
        ('Chunk and page lookup', 'No chunk   /   no page   /   complete       ' + rates('chunks')),
        ('Fallback', 'Uncovered   /   fallback   /   exact       ' + rates('parent')),
    ]
    w = 656
    sw, sh = images['lit'].size
    h = round(w * sh / sw)
    sheet = Image.new('RGB', (2*w + 48, 84 + 3*(h + 86)), '#101720')
    pen = ImageDraw.Draw(sheet)
    heading, title, caption = font(27, True), font(21, True), font(17)
    pen.text((16, 10), f'Page feedback   /   {folder.name}', fill='#faf8f3', font=heading)
    pen.text((16, 48), 'LOD runs from blue (fine) to red (coarse). Density uses red for resolved, green for requested and blue for resident.', font=caption, fill='#b5cfd7')
    for i, key in enumerate(VIEWS):
        x, y = 16 + (i % 2)*(w+16), 84 + (i // 2)*(h+86)
        sheet.paste(images[key].resize((w,h), Image.Resampling.LANCZOS), (x,y))
        name, desc = labels[i]
        pen.text((x,y+h+5), name, font=title, fill='#f7f5ef')
        pen.text((x+w,y+h+9), f"Frame {info['frames'][key]}", anchor='ra', font=caption, fill='#ffd198')
        pen.text((x,y+h+36), desc, font=caption, fill='#b5cfd7')
    sheet.save(folder / 'footprint.jpg', quality=95, subsampling=0)


def main(folder):
    frames, images = read_frames(folder)
    info = dict(case=folder.name, frames=frames, size=images['lit'].size, **analyze(images))
    gallery(folder, images, info)
    (folder / 'footprint.json').write_text(json.dumps(info, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(folder.name, 'resolved texels/pixel', info['resolvedTexelsPerPixel'],
          'exact %', info['parent']['exact']['percent'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    main(parser.parse_args().folder)
