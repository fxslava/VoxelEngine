"""Independent geometric/photometric oracle using only recorded RGB8 captures."""
from pathlib import Path
import json
import re
import sys
import numpy as np
from PIL import Image


def load(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'), dtype=np.float64) / 255.


def lens(w, h):
    # Reconstruct rays from documented camera +Y-up, +Z-forward, FOV 45 deg.
    x = (2 * np.arange(w) + 1 - w) / h * np.tan(np.pi / 8)
    y = (h - 2 * np.arange(h)[:, None] - 1) / h * np.tan(np.pi / 8)
    s, c = np.sin(.08), np.cos(.08)
    return x, c*y-s, c+s*y


def wall_reference(w, h, n):
    """1-bounce transport from sunlit rectangular patch to 49 wall samples.

    Uniform direct source on floor [88,96] x [-263,-255] with no sky.
    Integrate projected solid angle using tensor Gauss-Legendre quadrature.
    Both paths are clear by construction inside the unpartitioned box.
    """
    u, v, z = lens(w, h)
    p = np.linspace(.42,.58,7)
    i, j = np.meshgrid((w*p).astype(int),(h*(p-.08)).astype(int))
    u, v, z = u[i], v[j,0], z[j,0]
    x = 21*u/z
    y = 5+21*v/z
    assert (abs(x) < 9).all() and (y > 1).all() and (y < 10).all()
    q, weights = np.polynomial.legendre.leggauss(n)
    dx = x[...,None,None]-4*q
    dy = y[...,None,None]
    dz = 5 + 4*q[:,None]
    r2 = dx*dx + dy*dy + dz*dz
    kernel = (dy*dz/(r2*r2)) * (16 * weights[:,None] * weights)
    # 4 W/m² white irradiance at zenith, Lambertian emitter and receiver.
    # A perfect diffuse reference omits specular, filtering and energy compensation.
    transfer = kernel.sum(axis=(-2,-1)) * (4*.6/np.pi**2)
    return j, i, transfer[...,None] * np.array([[.80,.03,.03],[.60,.60,.60]])[:,None,None,:]


def oracle(im, frames):
    h, w, _ = im('Open direct').shape
    u, v, z = lens(w,h)
    t = -5/np.where(v==0,1e-8,v)
    x = t*u
    patch = (t > 0) & (np.abs(x) < 4) & (np.abs(t*z-16) < 4)
    blocker = patch & (np.abs(x) < 2)
    def iou(label, expected):
        got = im(label)[:,:,0] > .5
        return float((got & expected).sum() / (got | expected).sum())
    direct = dict(open_iou=iou('Open direct',patch),
                  blocked_iou=iou('Blocked direct',patch & ~blocker),
                  reopened_iou=iou('Reopened direct',patch),
                  closed_max=float(im('Closed direct').max()),
                  restored_max=float(im('Restored direct').max()))
    j, i, ref = wall_reference(w,h,96)
    coarser = wall_reference(w,h,48)[-1]
    result = dict(angular_quadrature_max_delta=float(abs(ref-coarser).max()),
                  direct=direct)
    for k,label in enumerate(['Red bounce','Neutral bounce']):
        rgb = im(label)[j,i]
        result[label] = dict(reference_mean=ref[k].mean((0,1)).tolist(),
                             observed_mean=rgb.mean((0,1)).tolist(),
                             relative_l1=float(abs(rgb-ref[k]).sum()/ref[k].sum()))
    result['indirect_max'] = {s:float(im(s).max()) for s in
        ('Closed indirect','Restored indirect','Recess direct','Recess bounce')}
    result['leakage'] = {}
    for s in ('Closed indirect','Restore bounce 1','Restore bounce 14','Restore bounce 35',
              'Restored indirect','Restore bounce 160','Restore bounce 240'):
        if s in frames:
            leak = im(s)
            result['leakage'][s] = dict(mean=float(leak.mean()), peak=float(leak.max()),
                fraction_over_001=float((leak.max(axis=2) > .001).mean()))
    labels=['First bounce','Second bounce','Early bounce','Bounce 12','Bounce 24','Bounce 48','Bounce 80',
            'Bounce 107','Red bounce','Restore bounce 1','Restore bounce 2','Restore bounce 14','Restore bounce 35','Restored indirect']
    result['wall_red_by_capture'] = {s:float(im(s)[j,i,0].mean()) for s in labels if s in frames}
    result['wall_temporal_mae_12_frames'] = float(abs(
        im('Red bounce')[j,i]-im('Bounce 107')[j,i]).mean())
    return result


def summarize(case):
    manifest = json.loads((case/'run.json').read_text())
    frames = manifest['frames']
    def image(label):
        return load(case/f'frame-{frames[label]}.png')
    log = (case/'engine.log').read_text(encoding='utf-8',errors='replace')
    trace = np.array([list(map(float,row.split())) for row in
                      re.findall(r'\[LightingStats\] ([^\r\n]+)',log)])
    # Ignore startup and isolate the unchanged camera, before any sun motion.
    start = 250 if 'Streaming' in frames else 90
    stationary = trace[(trace[:,0] >= start) & (trace[:,0] < start+44)]
    names = 'frame pages initialized pending updates atlas_B shadows_B shadows_ms GI_ms composition_ms latency_ms'.split()
    if not len(stationary):
        raise ValueError(f'No static GPU timestamps for {case}')
    report = dict(backend=manifest['backend'],sha256=manifest['sha256'],
                  static_frames=len(stationary),
                  median=dict(zip(names,np.median(stationary,axis=0).tolist())),
                  p95=dict(zip(names,np.percentile(stationary,95,axis=0).tolist())))
    if case.name=='chamber':
        report['chamber'] = oracle(lambda label: image(label)**2.2, frames)
        for tag, start in [('opening',141),('closing',595)]:
            window = trace[(trace[:,0] >= start) & (trace[:,0] < start+80)]
            pending = window[window[:,3] > 0]
            complete = window[window[:,3] == 0]
            report[tag] = dict(peak_pending=float(pending[:,3].max(initial=0)),
                               zero_pending_frames=int(complete[0,0]-start+1) if len(complete) else None)

    else:
        report['display_rgb_mae'] = {'shadows_off':float(abs(image('Unshadowed')-image('Sun only')).mean()),
            'sun_motion':float(abs(image('Day')-image('Settled low sun')).mean())}
        if 'All restored' in frames:
            off = trace[(trace[:,0] >= 432) & (trace[:,0] < 476)]
            on = trace[(trace[:,0] >= 554) & (trace[:,0] < 598)]
            def total(rows):
                return np.maximum(rows[:,7:10],0).sum(axis=1)
            a, b = [float(np.median(total(rows))) for rows in [off,on]]
            report['timings'] = dict(off_ms=a, on_ms=b, lighting_overhead_ms=b-a)
        if 'Return' in frames:
            report['display_rgb_mae']['route_return']=float(abs(image('Day')-image('Return')).mean())
        if 'Streaming' in frames:
            report['display_rgb_mae']['streaming']=float(abs(image('Streaming')-image('Day')).mean())
        if 'Underground streaming' in frames:
            # Distinguish missing geometry (sky shader) from bright bounce.
            # The implicit sky is black in the lighting isolation modes.
            height = image('Underground').shape[0]
            y = np.clip((np.arange(height)+.5)/height/.65,0,1)
            sky = np.array([.55,.72,1.])*.35*(.6+1.5*y*y*(3-2*y))[:,None]
            aces = sky*(2.51*sky+.03)/(sky*(2.43*sky+.59)+.14)
            reference = np.clip(aces,0,1)**(1/2.2)
            report['underground_sky_test'] = {}
            for label in ('Underground streaming','Underground'):
                actual = image(label)
                bright = actual.max(axis=2) > 110/255
                sky = abs(actual-reference[:,None]).max(axis=2) <= 2/255
                report['underground_sky_test'][label] = dict(
                    bright_pixels=int(bright.sum()), sky_pixels=int((sky & bright).sum()))
        if 'Underground' in frames:
            report['underground_mean_display_rgb']={s:float(image(s).mean()) for s in
                ('Underground material','Underground direct','Underground bounce','Underground')}
    return report


if __name__=='__main__':
    root = Path(sys.argv[1])
    results = {str(f.parent.relative_to(root).as_posix()):summarize(f.parent)
               for f in sorted(root.glob('*/*/run.json'))}
    if not results:
        raise SystemExit('No captures found')
    print(json.dumps(results,indent=2,allow_nan=False))
