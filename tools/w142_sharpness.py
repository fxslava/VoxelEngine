"""Spatially paired edge contrast for the separate PNG runs. Process only raw scene captures."""
from pathlib import Path
import numpy as np
from PIL import Image
import csv, json, sys

def load_image(path):
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"), np.float32)
    return rgb @ np.array([.2126, .7152, .0722], dtype=np.float32)


def compare(a, b):
    # Display-space luma. Do not straighten the image or normalize the contrast.
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("The camera frames must use the same scene resolution")
    def gradient(im):
        return np.hypot(*np.gradient(im))
    def detail(im):
        return float(np.mean(gradient(im)))
    def laplacian(im):
        lap = im[:-2,1:-1] + im[2:,1:-1] + im[1:-1,:-2] + im[1:-1,2:] - 4*im[1:-1,1:-1]
        return float(np.sqrt(np.mean(np.square(lap))))
    def blocks(im):
        h,w=im.shape
        return gradient(im).reshape(9,h//9,16,w//16).mean(axis=(1,3))
    diff = np.abs(a-b)
    ref = blocks(a)
    new = blocks(b)
    # Restrict the tile statistic to textured tiles of the original image.
    mask = ref > 1
    ratios = new[mask]/ref[mask]
    return dict(luma_mae=float(np.mean(diff)),luma_delta_p95=float(np.percentile(diff,95)),
                gradient_base=detail(a),gradient=detail(b),
                laplacian_base=laplacian(a),laplacian=laplacian(b),
                tiles=int(mask.sum()),median_tile_ratio=float(np.median(ratios)) if len(ratios) else None,
                tiles_below_90pct=int(np.sum(ratios < .90)),tiles_above_110pct=int(np.sum(ratios > 1.10)))


def phase(frame):
    if frame<=100:return 'stationary'
    if frame<=340:return 'moving'
    return 'recovery'


def images(root,revision,case):
    for frame in range(15,391,15):
        base=root/'14'/case
        other=root/revision/case
        pair=[s/f'frame-{frame}.png' for s in (base,other)]
        if not all(p.is_file() for p in pair):
            raise FileNotFoundError(pair)
        a,b=map(load_image,pair)
        if a.shape!=(720,1280): raise ValueError('Expected a 1280 × 720 scene')
        for area,roi in [('all',np.s_[:,:]),('lower',np.s_[468:,:]),('center',np.s_[234:486,320:960])]:
            yield dict(revision=revision,frame=frame,phase=phase(frame),area=area,**compare(a[roi],b[roi]))


def report(root,case='sequence'):
    prefix='full-' if case=='fullSequence' else ''
    rows=[]
    summary={}
    for rev in ('141','142'):
        if not (root/rev/case/'ok.json').is_file(): continue
        data=list(images(root,rev,case))
        rows.extend(data)
        for area in ('all','lower','center'):
            for group in ('stationary','moving','recovery'):
                entries=[x for x in data if x['area']==area and x['phase']==group]
                def mean(k): return float(np.mean([x[k] for x in entries]))
                summary[f'{rev}/{area}/{group}']=dict(gradient_ratio=mean('gradient')/mean('gradient_base'),
                    laplacian_ratio=mean('laplacian')/mean('laplacian_base'),mae=mean('luma_mae'),
                    fraction_softer=sum(x['tiles_below_90pct'] for x in entries)/sum(x['tiles'] for x in entries),
                    fraction_sharper=sum(x['tiles_above_110pct'] for x in entries)/sum(x['tiles'] for x in entries))
    if not rows: raise ValueError("No complete sequence pairs")
    with (root/(prefix+'edge-metrics.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (root/(prefix+'sharpness.json')).write_text(json.dumps(summary,indent=2))
    for k,v in summary.items():
        if k.endswith('moving'):print(k,{name:round(value,5) for name,value in v.items()})

if __name__=='__main__':
    report(Path(sys.argv[1]),*sys.argv[2:])
