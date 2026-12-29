"""Read the GPU material diagnostics from a static camera, before any camera move."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from w12_palette import colors

ORDER = ['Bedrock', 'Granite', 'Talus', 'Sand', 'Gravel']


def controls(weights):
    """Mirror geoControls and the deposit inputs for the standard granite recipe."""
    _, granite, talus, sand, gravel = weights
    rounded = sand + gravel
    loose = talus + rounded
    contact = 4 * talus * max(0., 1 - loose)
    return dict(loose=loose, roundness=rounded, sand=sand, foliation=granite,
                fractureDepth=1 + 2 * granite + contact, fractureChance=.76 + .24 * contact,
                overlap=.496 * (1 - .5 * contact), stoneGapChance=.41 * (1 - rounded),
                coarseBandGain=max(0., loose - sand), mediumBandGain=loose,
                fillLevel=.103 - .144 * loose + .166 * sand, warp=1., bedding=0.,
                comparisonOffset=-.17 * loose, oldComparisonOffset=.17 * (1 - loose - loose**2))


def sample(images, radius):
    palette = images[36].astype(np.int16)
    h, w, _ = palette.shape
    valid = np.all(palette[..., 1:] >= 253, axis=2)
    ids = np.rint((palette[..., 0] - 3) / 6).astype(int)
    valid &= (ids >= 0) & (ids < len(colors)) & (np.abs(palette[..., 0] - (3 + 6 * ids)) <= 1)
    masks = []
    for view in range(31, 36):
        image = images[view]
        valid &= np.ptp(image, axis=2) <= 1
        masks.append(image[..., 0])
    weights = np.stack(masks, axis=2).astype(float) / 255.
    total = weights.sum(axis=2)
    valid &= np.abs(total - 1.) <= 5 / 255.
    if not valid.any():
        raise ValueError('No valid diagnostic pixels, check camera, exposure and view IDs')
    weights[valid] /= total[valid, None]

    def region(bounds):
        selected = valid[bounds]
        if not selected.any():
            return dict(pixels=0)
        histogram = np.bincount(ids[bounds][selected], minlength=len(colors))
        return dict(pixels=int(histogram.sum()), area=int(selected.size),
                    meanWeights=weights[bounds][selected].mean(axis=0).tolist(),
                    paletteCounts={str(i): int(n) for i, n in enumerate(histogram) if n})

    x, y = w // 2, h // 2
    centre = weights[y, x].tolist() if valid[y, x] else None
    box = np.s_[max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1]
    return dict(order=ORDER, centreXY=[x, y], centreWeights=centre,
                centrePalette=int(ids[y, x]) if centre else None,
                controlsAtCentreWeights=controls(centre) if centre else None,
                radius=radius, centreWindow=region(box), frame=region(np.s_[:, :]))


def report(folder, radius=100):
    view = None
    files = {}
    for action in json.loads((folder/'actions.json').read_text()):
        if action['op'] == 'teleport':
            break
        if action['op'] == 'geology':
            view = action.get('view', view)
        if action['op'] == 'capture' and view in range(31, 37):
            files[view] = f"frame-{action['atFrame']+1}.png"
    if len(files) != 6:
        raise ValueError(f'Need views 31 through 36 before the first move in {folder}')
    images = {}
    for key, name in files.items():
        with Image.open(folder/name) as image:
            images[key] = np.asarray(image.convert('RGB'))
    result = sample(images, radius)
    result['captures'] = files
    result['method'] = ('Weights are decoded from separately captured 8-bit filtered atlas masks. '
                        'Controls are calculated at those weights using the default granite recipe, '
                        'before allowing for nonlinear differences between individual taps. '
                        'Palette counts are nearest resident tap IDs per valid pixel, including repeats '
                        'and any parent fallback. They are area weighted, not independent cell draws.')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='One replay folder or its parent')
    parser.add_argument('-o', '--out', type=Path)
    parser.add_argument('--radius', type=int, default=100)
    args = parser.parse_args()
    if args.radius < 0:
        parser.error('Radius must be nonnegative')
    if (args.folder/'actions.json').is_file():
        data = report(args.folder, args.radius)
    else:
        data = {folder.name: report(folder, args.radius) for folder in args.folder.iterdir()
                if folder.name in ORDER + ['mountain','mixed'] and (folder/'actions.json').is_file()}
        if not data:
            parser.error('No diagnostic folders found')
    text = json.dumps(data, indent=2)
    if args.out:
        args.out.write_text(text + '\n')
    else:
        print(text)
