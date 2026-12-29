"""Offline analytic checks of the Wave 12 detail stencil. No device or shader timing."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import re

import numpy as np


AXES = np.eye(3, dtype=np.int32)
DIRECTIONS = np.vstack((AXES, [[1, 1, 0], [1, -1, 0], [1, 0, 1],
                              [1, 0, -1], [0, 1, 1], [0, 1, -1]]))
BASE = 2000./4096/16
RAMP = np.array([.21875, -.125, .09375])


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def unit(x):
    return x/np.linalg.norm(x, axis=-1, keepdims=True)


def normal(n, g, gain=1):
    return unit(n-gain*(g-n*(g*n).sum(axis=-1, keepdims=True)))


def angle(a, b):
    return np.degrees(np.arccos(np.clip((a*b).sum(axis=-1), -1, 1)))


def store(height):
    # The generator maps 32 physical metres to a unit interval in R32_FLOAT.
    return np.clip(.5+height/32, 0, 1).astype(np.float32)


def packing(gradient, visibility):
    xyz = np.rint(np.clip(gradient/4, -1, 1)*127+128).astype(np.uint32)
    a = np.floor(visibility*255+.5).astype(np.uint32)
    words = xyz[:, 0] | (xyz[:, 1]<<8) | (xyz[:, 2]<<16) | (a<<24)
    channels = (words[:, None] >> np.arange(0, 32, 8, dtype=np.uint32)) & 255
    return (channels[:, :3].astype(float)-128)*(4/127), channels[:, 3]/255


def paged(samples, missing):
    # Assign non-spatial slot numbers. Author independent X-fastest (Z,Y,X) tiles.
    offsets = np.array(list(product(range(4), repeat=3)))[:, ::-1]
    owners = np.array(list(product(range(-3, 3), repeat=3)))
    np.random.default_rng(349).shuffle(owners)
    data = samples(4*owners[:, None, :]+offsets)
    table = np.full((6, 6, 6), -1)
    for slot, owner in enumerate(owners):
        if tuple(owner) not in missing:
            table[tuple(owner+3)] = slot

    def load(pos, delta):
        q = (pos & 3)+delta
        local = q & 3
        d = q >> 2
        owner_index = 13+d@np.array([1, 3, 9])
        check(np.all((owner_index >= 0) & (owner_index < 27)), "LDS owner range")
        owner = (pos >> 2)+np.stack([owner_index%n//(n//3)-1 for n in (3, 9, 27)], axis=1)
        check(np.array_equal(owner, (pos+delta)//4), "signed page addressing")
        slots = table[tuple((owner+3).T)]
        return np.where(slots>=0, data[slots, local@np.array([1, 4, 16])], np.nan)
    return load


def detail(pos, load, pitch, radius, quality, legacy=False):
    """CPU stencil. Legacy here denotes the first Wave 12 implementation."""
    h = load(pos, 0)
    check(np.isfinite(h).all(), "absent center")
    grad = np.zeros_like(pos, dtype=np.float32)
    occ = np.zeros(len(h))
    count = 9 if quality==2 else 3
    for j, d in enumerate(DIRECTIONS[:count]):
        spacing = pitch*np.linalg.norm(d)
        pair = np.array([load(pos, d), load(pos, -d)])
        valid = np.isfinite(pair)
        diff = np.where(valid, pair-h, 0.)
        if j<3:
            divisor = 2 if legacy else np.maximum(1, valid.sum(axis=0))
            grad[:, j] = (diff[0]-diff[1])*(32/pitch)/divisor
        if not quality:
            continue
        peaks = np.maximum(0, diff) if legacy else np.where(valid, diff, -np.inf)
        for step in (2, 4):
            if step*spacing <= radius:
                taps = np.array([load(pos, step*d), load(pos, -step*d)])
                peaks = np.fmax(peaks, (taps-h)/step)
        slope = peaks*(32/spacing)
        if legacy:
            occ += (slope/np.hypot(slope, 1)).mean(axis=0)*min(1, radius/spacing)
        else:
            paired = np.where(valid.all(axis=0), np.maximum(0, slope.mean(axis=0)), 0.)
            occ += paired/np.hypot(paired, 1)*min(1, radius/spacing)
    return grad, np.exp(-.23*8*occ/count)


def affine():
    coords = np.array(list(product(range(-4, 4), repeat=3)))
    normals = unit(np.vstack((AXES, -AXES, RAMP, np.random.default_rng(330).normal(size=(250, 3)))))
    stats = []
    for lod in range(8):
        pitch = BASE*(1<<lod)
        samples = lambda p: store((p@RAMP)*pitch)
        load = paged(samples, set())
        grad, ao = detail(coords, load, pitch, 16, 2)
        packed, decoded = packing(grad, ao)
        err = np.abs(grad-RAMP).max()
        check(err < 4e-5, "world derivative varies by pitch")
        check(np.abs(packed-RAMP).max() <= 2/127+4e-5, "gradient quantization")
        check(np.all(decoded==1), "affine self occlusion")
        n = normal(normals, packed[0])
        delta = angle(normal(normals, RAMP), n)
        check(delta.max()<1.6 and np.all((n*normals).sum(axis=-1)>0), "projected normal")
        check(np.allclose(normal(normals, packed[0], 0), normals), "bump disabled")
        check(np.allclose(normal(normals, normals), normals), "normal-aligned gradient")
        _, old_ao = detail(coords, load, pitch, 16, 2, legacy=True)
        stats.append(dict(lod=lod, pitch=pitch, maxGradientError=float(err),
                          packedNormalMaxDegrees=float(delta.max()),
                          legacyRampVisibility=float(old_ao.min()), rampVisibility=float(decoded.min())))
    return stats


def bowl():
    # At the origin h = k*r²/2 gives exactly k*r/2 on every sampled horizon.
    pos = np.zeros((1, 3), dtype=int)
    pitch = .25
    curvature = .5
    samples = lambda p: store(curvature/2*((p*p).sum(axis=-1))*pitch*pitch)
    load = paged(samples, set())
    measured = []
    for quality in (0, 1, 2):
        for radius in (.125, .25, .5, 1., 2., 16.):
            g, ao = detail(pos, load, pitch, radius, quality)
            target = 0.
            for length, weight in ((1, 1 if quality==1 else 1/3), (np.sqrt(2), 2/3 if quality==2 else 0)):
                spacing = pitch*length
                last = 4 if radius >= 4*spacing else 2 if radius >= 2*spacing else 1
                slope = .5*curvature*spacing*last
                target += weight*slope/np.hypot(slope, 1)*min(1, radius/spacing)
            expected = np.exp(-.23*8*target) if quality else 1
            qg, qa = packing(g, ao)
            check(abs(ao[0]-expected)<1e-6 and np.all(qg==0), "bowl horizon")
            check(abs(qa[0]-expected)<=.5/255+1e-6, "AO quantization")
            measured.append(dict(quality=quality, radius=radius, visibility=float(qa[0])))
    return measured


def seams():
    # Compare every output in 64 pages against direct, unpaged sampling.
    pos = np.array(list(product(range(-8, 8), repeat=3)))
    pitch = BASE*8
    phase = np.array([.81, .22, -.46])
    samples = lambda p: store(.36*np.sin((p@phase)*pitch)+.05*np.cos(.43*p[..., 1]))
    load = paged(samples, set())
    checks = 0
    for quality in (0, 1, 2):
        test = detail(pos, load, pitch, 3, quality)
        ref = detail(pos, lambda p, d: samples(p+d), pitch, 3, quality)
        check(all(np.array_equal(a,b) for a,b in zip(test,ref)), "nonlinear page seam")
        checks += len(pos)
    # LOD overlap. Interpolate two shared lattice levels and compare to the exact
    # slope of the sine component, excluding the deliberately voxel-space cosine.
    slope = .36*np.cos((pos@phase)*pitch)[:, None]*phase
    errors = []
    for scale in (1, 2, 4):
        h = lambda p: store(.36*np.sin((p@phase)*pitch*scale))
        coarse = pos//scale
        blend = np.zeros_like(slope)
        for corner in product(range(2), repeat=3):
            f = pos/scale-coarse
            w = np.where(corner, f, 1-f).prod(axis=1)
            g, ao = detail(coarse+corner, lambda p,d: h(p+d), pitch*scale, 1, 0)
            blend += packing(g,ao)[0]*w[:, None]
        errors.append(float(np.abs(blend-slope).max()))
        # Sine central-difference bias is 1-sinc(k*h). Trilinear error is bounded
        # by h^2/8 times the sum of absolute second derivatives in the three axes.
        h = pitch*scale
        truncation = 1-np.sinc(np.max(np.abs(phase))*h/np.pi)
        interpolation = h*h*np.dot(phase, phase)/8 if scale>1 else 0
        bound = .36*np.max(np.abs(phase))*(truncation+interpolation)+2/127+4e-5
        check(errors[-1] <= bound, "coarse interpolated gradient")
    # Encoded range intentionally clips severe gradients, preserving sign and exact neutral.
    sat, ao = packing(np.array([[-8., 0., 8.]]), np.ones(1))
    check(np.array_equal(sat, [[-4., 0., 4.]]) and ao[0]==1, "saturated slope")
    return dict(compared=checks, mismatches=0, interpolatedMaxGradientError=errors)


def gaps():
    pitch = BASE
    exposed = np.array(list(product(range(4), repeat=3)))
    missing = set(product(range(-1, 2), repeat=3))-{(0, 0, 0)}
    load = paged(lambda p: store(pitch*(p@RAMP)), missing)
    grad, ao = detail(exposed, load, pitch, 1, 2)
    old, old_ao = detail(exposed, load, pitch, 1, 2, legacy=True)
    check(np.max(np.abs(grad-RAMP))<4e-5, "one-sided derivative")
    check(np.all(packing(grad,ao)[1]==1), "absent neighbors cast shadows")
    check(np.max(np.abs(old-RAMP))>.1, "missing probe control")
    # Both immediate sides cannot be absent inside a 4^3 owner, but guard the arithmetic.
    load = lambda p,d: np.full(len(p), .5 if np.all(d==0) else np.nan)
    empty, clear = detail(exposed, load, pitch, 1, 2)
    check(np.all(empty==0) and np.all(clear==1), "missing both sides")
    # Test repair closure. Four samples cannot leave the 3x3x3 neighborhood.
    closure = []
    for quality in (0, 1, 2):
        support = {(0,0,0)}
        for d in DIRECTIONS[:9 if quality==2 else 3]:
            for step in ((1,2,4) if quality else (1,)):
                for sign in (-1, 1):
                    support.update(map(tuple, (exposed+sign*step*d)//4))
        scheduled = {o for o in product(range(-1,2), repeat=3)
                     if np.count_nonzero(o)<=(2 if quality==2 else 1)}
        check(support==scheduled, "unrepaired halo")
        closure.append(len(scheduled))
    return dict(oldMaxGradientError=float(np.max(np.abs(old-RAMP))),
                maxGradientError=float(np.max(np.abs(grad-RAMP))),
                oldMinVisibility=float(old_ao.min()), minVisibility=float(ao.min()),
                ownerClosure=closure)


def quantization():
    rng = np.random.default_rng(411)
    n = unit(rng.normal(size=(32768, 3)))
    g = rng.uniform(-4, 4, size=n.shape)
    visibility = rng.random(len(n))
    decoded, ao = packing(g, visibility)
    err = np.abs(g-decoded)
    check(err.max() <= 2/127, "signed UNORM error")
    check(np.abs(ao-visibility).max() <= .5/255, "visibility UNORM error")
    # Independent orientation check. The cross product of displaced tangent vectors
    # gives the same outward unit normal on walls, ceilings and overhangs.
    first = unit(np.cross(n, np.where(np.abs(n[:, 1:2])>.9, AXES[2], AXES[1])))
    second = np.cross(n, first)
    a = first+n*(first*g).sum(axis=1, keepdims=True)
    b = second+n*(second*g).sum(axis=1, keepdims=True)
    ref = unit(np.cross(a, b))
    check(np.allclose(ref, normal(n, g)), "tangent projection orientation")
    angles = angle(ref, normal(n, decoded))
    check(angles.max()<1.6, "normal error after packing")
    return dict(pairs=len(n), worstDegrees=float(angles.max()),
                p95Degrees=float(np.percentile(angles,95)), maxGradientError=float(err.max()),
                maxVisibilityError=float(np.max(np.abs(ao-visibility))))


def contract(root):
    # Guard the CPU model against accidental drift of essential shader conventions.
    files = ("shaders/geoDetail.hlsl", "shaders/lighting.hlsl", "material/materialPass.h")
    detail_src, light, host = [(root/"src"/name).read_text() for name in files]
    vectors = re.findall(r"int3\((-?\d+),(-?\d+),(-?\d+)\)", detail_src)
    check(np.array_equal(np.array(vectors, dtype=int), DIRECTIONS), "direction set changed")
    for fragment in ("32./(pitch*geoBump.w)", "stepSize<=4", "min(a,b)<0", "horizon.x+horizon.y",
                     "grad*.25", "8./count", "a>=0 ? a-h", "b>=0 ? h-b"):
        check(fragment in detail_src, "check CPU model against "+fragment)
    for fragment in ("normalize(geometric-tangent)", "4./127.", "gradient-geometric*dot(geometric,gradient)"):
        check(fragment in light, "check detail projection against "+fragment)
    for fragment in ("s.aoQuality==2 ? 2 : 1", "atlas.removed", "radius!=s.aoRadius"):
        check(fragment in host, "check dirty halo against "+fragment)
    return {f: hashlib.sha256((root/"src"/f).read_bytes()).hexdigest() for f in files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(dict(model="CPU analytic fixtures", source=contract(args.root),
                          affine=affine(), bowl=bowl(), seams=seams(), gaps=gaps(),
                          quantization=quantization()), indent=2))
