"""CPU reference for the resident grain words, level overlap and tile alternative.

Run with python tools/w152_grain.py. No GPU, captures or project files required.
"""
import numpy as np


def noise(p):
    """Quantized spatial hash for signed, refinement-independent sample keys."""
    prime = np.array([0x9e3779b9, 0x85ebca77, 0xc2b2ae3d], dtype=np.uint32)
    salt = np.array([0x4275aad3, 0xc147a175, 0x153fa881], dtype=np.uint32)
    site = np.asarray(p, dtype=np.uint32)
    signs = (site.view(np.int32) >> 31).view(np.uint32)
    x, y, z = ((site*prime) ^ (signs & salt)).T
    h = 0x361e421d ^ x ^ y ^ z
    h ^= h >> 16
    h *= 0x7feb352d
    h ^= h >> 15
    h *= 0x846ca68b
    return (h ^ (h >> 16)) >> 28


def bake(brick, level, sample=noise):
    # The shader uses logical LOD + 9 - refinement. Here level zero
    # corresponds to logical -4 at the maximum refinement (five).
    words = np.zeros((len(brick), 4), dtype=np.uint32)
    for z in range(3):
        for i in range(9):
            key = 2*brick + [i % 3, i // 3, z]
            code = sample(key << level).astype(np.uint32)
            if i < 8:
                words[:, z] |= code << (4*i)
            else:
                words[:, 3] |= code << (4*z)
    return words


def reduced_words(brick, level):
    packed = np.zeros(len(brick), dtype=np.uint32)
    for i in range(8):
        corner = [i & 1, (i >> 1) & 1, i >> 2]
        packed |= noise((brick+corner) << (level+1)) << (4*i)
    return packed


def reduced(packed, phase):
    # Expand the eight nibbles into the wide corner addresses of the
    # reference interpolator. The real shader uses them directly.
    expanded = np.zeros((len(packed), 4), dtype=np.uint32)
    for i in range(8):
        value = (packed >> (4*i)) & 15
        xy = i & 3
        z = 2*(i >> 2)
        if xy == 3:
            expanded[:, 3] |= value << (4*z)
        else:
            expanded[:, z] |= value << (0, 8, 24)[xy]
    return band(expanded, phase, 2)


def plane(bits, overflow, first, step):
    indices = first[:, None] + np.array([0, 1, 3, 4])*step
    values = (bits[:, None] >> ((indices & 7)*4)) & 15
    last = indices[:, 3] == 8
    values[last, 3] = overflow[last] & 15
    return values*(2/15) - 1


def band(words, phase, step):
    """Decode a 2 or 4 texel band. phase runs from zero to one per brick."""
    p = phase*(2/step)
    cell = np.minimum(p.astype(int), 2//step-1)
    f = p-cell
    ix = np.arange(len(words))
    z = cell[:, 2]
    first = cell[:, 0] + 3*cell[:, 1]
    planes = [plane(words[ix, k], words[:, 3] >> (4*k), first, step)
              for k in (z, z+step)]
    # Independent tensor-product interpolation and analytic derivatives.
    w = f*f*(3-2*f)
    dw = 6*f*(1-f)/(2*step)
    out = np.zeros((len(words), 4))
    for i in range(8):
        corner = np.array([i & 1, (i >> 1) & 1, i >> 2])
        weight = np.where(corner, w, 1-w)
        derivative = np.where(corner, dw, -dw)
        v = planes[i >> 2][:, i & 3]
        out[:, 0] += np.prod(weight, axis=1)*v
        for axis in range(3):
            out[:, axis+1] += derivative[:, axis]*weight[:, (axis+1) % 3]*weight[:, (axis+2) % 3]*v
    return out


def grain(words, phase, size=3):
    t = (size-2)/2
    b = .125 + .75*t*t*(3-2*t)
    return (1-b)*band(words, phase, 1) + b*band(words, phase, 2)


def main():
    rng = np.random.default_rng(152)
    keys = rng.integers(-16000, 16000, size=(65536, 3))
    phase = rng.random(keys.shape)
    words = bake(keys, 0)
    # Negative and positive signed world coordinates across the entire
    # hierarchy, with exact face matches and matched analytic gradients.
    face_error = overlap_error = 0.
    for level in range(13):
        brick, t = keys[:512], phase[:512]
        packed = bake(brick, level)
        simple = reduced_words(brick, level)
        assert np.array_equal(reduced(simple, t), band(packed, t, 2))
        for axis in range(3):
            shift = np.eye(3, dtype=int)[axis]
            left = t.copy()
            left[:, axis] = 1
            right = left-shift
            difference = grain(packed, left) - grain(bake(brick+shift, level), right)
            adjacent = reduced_words(brick+shift, level)
            assert np.array_equal(reduced(simple, left), reduced(adjacent, right))
            face_error = max(face_error, np.max(np.abs(difference)))
        if level < 12:
            parent = bake(brick >> 1, level+1)
            # The coarse derivative is per parent texel (twice as wide).
            a = band(packed, t, 2)
            b = band(parent, ((brick & 1)+t)/2, 1)
            overlap_error = max(overlap_error, np.abs(a-b/[1, 2, 2, 2]).max())
    print(f'Maximum face discrepancy {face_error:.3g}, shared octave discrepancy {overlap_error:.3g}')
    assert max(face_error, overlap_error) < 1e-12
    for size in (2, 3, 4):
        result = grain(words, phase, size)
        value = result[:, 0]
        rms = np.sqrt(np.mean(result[:, 1:]**2))
        print(f'{size} texels   mean {value.mean():+.6f}   SD {value.std():.6f}   gradient RMS/axis {rms:.6f}')
        assert abs(value.mean()) < .006 and .22 < value.std() < .43
        assert abs(value).max() <= 1
    simple = reduced(reduced_words(keys, 0), phase)
    value = simple[:, 0]
    rms = np.sqrt(np.mean(simple[:, 1:]**2))
    print(f'Reduced    mean {value.mean():+.6f}   SD {value.std():.6f}   gradient RMS/axis {rms:.6f}')
    assert abs(value.mean()) < .006 and .35 < value.std() < .43
    # Compare an offline 64^3 tile, sampled on exactly the same lattice and
    # packed into the same sidecar. Translate in X by one tile (128 texels).
    tile = rng.integers(0, 16, (64, 64, 64), dtype=np.uint8)

    def tiled(p):
        return tile[tuple((p & 63).T)]

    for sample in (noise, tiled):
        a = grain(bake(keys, 0, sample), phase)[:, 0]
        b = grain(bake(keys+[32, 0, 0], 0, sample), phase)[:, 0]
        corr = np.corrcoef(a, b)[0, 1]
        print(f'{sample.__name__}   mean {a.mean():+.6f}   SD {a.std():.6f}   correlation at +128 texels {corr:+.6f}')
        if sample is noise:
            assert abs(corr) < .025
        else:
            assert np.array_equal(a, b)


if __name__ == '__main__':
    main()
