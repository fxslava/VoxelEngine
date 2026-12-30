"""Held-out validation for the Vista angular acquisition. Requires only NumPy."""
from itertools import product
import json
from math import factorial
import numpy as np


def harmonics(dirs, degree):
    """Orthonormal real SH, +Y pole, Condon-Shortley phase."""
    x, mu, z = dirs.T
    phi = np.arctan2(z, x)
    out, p = [], {}
    for l in range(degree+1):
        for m in range(l+1):
            if l == m:
                leg = (1 if not l else -(2*l-1)*np.sqrt(1-mu*mu)*p[l-1, l-1])
            elif l == m+1:
                leg = (2*l-1)*mu*p[l-1, m]
            else:
                leg = ((2*l-1)*mu*p[l-1, m]-(l+m-1)*p[l-2, m])/(l-m)
            p[l, m] = leg
            norm = np.sqrt((2*l+1)/(4*np.pi)*factorial(l-m)/factorial(l+m))
            if m:
                out.extend([np.sqrt(2)*norm*leg*np.sin(m*phi), np.sqrt(2)*norm*leg*np.cos(m*phi)])
            else:
                out.append(norm*leg*np.ones_like(mu))
    return np.column_stack(out)


def projection(dirs, degree):
    """Ridge on the observed upper hemisphere, no mirrored lower lobe."""
    basis = harmonics(dirs, degree)
    return np.linalg.solve(basis.T @ basis + .004*np.eye(basis.shape[1]), basis.T)


def features(dataset, mode):
    v, l = dataset['views'], dataset['lights']
    dot = np.clip(v @ l.T, -1, 1)
    mu, nu = l[:, 1], v[:, 1, None]
    result = [mu, 1., np.maximum(-dot, 0)**4]
    if mode == 'h4':
        result.append((.5+.5*dot)**2)
    elif mode == 'grazing':
        result.append((1-nu)*mu)
    return np.stack(np.broadcast_arrays(*result), axis=-1)


def nnls(basis, response):
    # Exhaust the active sets for 3 or 4 columns. No SciPy dependency.
    n = basis.shape[-1]
    X = basis.reshape(-1, n)
    y = response.ravel()
    best = np.inf
    result = np.zeros(n)
    for mask in product((True, False), repeat=n):
        c = np.zeros(n)
        c[list(mask)] = np.linalg.lstsq(X[:, mask], y, rcond=None)[0]
        error = np.mean((X @ c-y)**2)
        if error < best and c.min() >= 0:
            best, result = error, c
    return result


def isotropic(matrix):
    """Average all rotations into [outgoing mu, incoming mu, relative azimuth]."""
    n, k = 6, 10
    aligned = matrix.reshape(n, k, n, k)
    return np.mean([np.roll(aligned[:, i], -i, axis=-1) for i in range(k)], axis=0)


def sample_lut(lut, data):
    v, l = data['views'], data['lights']
    n, _, k = lut.shape
    a = np.arctan2(l[:, 2], l[:, 0])-np.arctan2(v[:, 2], v[:, 0])[:, None]
    grid = [np.clip(n*v[:, 1, None]-.5, 0, n-1), np.clip(n*l[:, 1]-.5, 0, n-1),
            a*k/(2*np.pi)-.5]
    out = np.zeros_like(a)
    for corner in product((0, 1), repeat=3):
        index, weight = [], 1.
        for u, bit, size in zip(grid, corner, lut.shape):
            base = np.floor(u).astype(int)
            index.append((base+bit) % size)
            weight = weight*(u-base if bit else 1-(u-base))
        out += weight*lut[tuple(index)]
    return out


def skies(dirs):
    x, y, z = dirs.T
    fields = np.column_stack([np.ones_like(y), .5+y, 1+.7*x, 1-.6*z, .2+(1-y)**2])
    return fields/fields.sum(axis=0)


def score(prediction, target, sky):
    err = np.maximum(prediction, 0)-target
    return dict(rmse=float(np.mean(err**2)**.5), mae=float(np.mean(abs(err))),
                max_abs=float(abs(err).max()), sky_rmse=float(np.mean((err @ sky)**2)**.5))


def low_rank(matrix, rank):
    u, s, v = np.linalg.svd(matrix, full_matrices=False)
    return (u[:, :rank]*s[:rank]) @ v[:rank]


def y(data):
    return data['diffuse']+data['transmission']


def compare(train, test, shared):
    ref = y(train)
    target = y(test)
    v, l = test['views'], test['lights']
    sky = skies(l)
    predictions = {'flat_cosine': l[:, 1][None, :], 'shared_lut_r2': sample_lut(shared, test)}
    for mode in ('analytic', 'grazing', 'h4'):
        c = nnls(features(train, mode), ref)
        feat = features(test, mode)
        predictions[mode] = feat @ c
    predictions['h4_half'] = feat @ c.astype(np.float16)
    lut = isotropic(ref)
    predictions['lut_half'] = sample_lut(lut.astype(np.float16), test)
    for deg in range(1, 5):
        s = str((deg+1)**2)
        p = projection(train['lights'], deg)
        q = projection(train['views'], deg)
        a = harmonics(l, deg)
        b = harmonics(v, deg)
        transfer = ref @ p.T
        predictions['sky_sh'+s] = transfer.mean(axis=0) @ a.T
        # Each view has its own incident transfer. Interpolate among the
        # nearest four training views using angular-chord distances.
        d = np.maximum(1.e-9, 1-v @ train['views'].T)
        index = d.argsort(axis=1)[:, :4]
        w = 1./np.take_along_axis(d, index, axis=1)
        predictions['view_sh'+s] = np.einsum('ij,ijk->ik', w/w.sum(axis=1, keepdims=True),
                                              transfer[index]) @ a.T
        matrix = q @ transfer
        predictions['matrix_sh'+s] = b @ matrix @ a.T
        predictions['half_sh'+s] = b @ matrix.astype(np.float16) @ a.T
        predictions['rank3_sh'+s] = b @ low_rank(matrix, 3) @ a.T
    metrics = {k:score(val, target, sky) for k, val in predictions.items()}
    # Unit source plus equal aggregate incident flux in a soft sky. Keep the
    # direct band independent from low-bandwidth transfer.
    def mixed(pred, indirect):
        err = np.maximum(pred, 0)-target
        sky_err = (np.maximum(indirect, 0)-target) @ sky
        return float(np.mean((err[..., None]+sky_err[:, None])**2)**.5)
    combined = {k:mixed(predictions[k], predictions[k]) for k in ('h4', 'matrix_sh9', 'lut_half')}
    combined['h4_sky_sh9'] = mixed(predictions['h4'], predictions['matrix_sh9'])
    # Incident cosine, constant wrap, forward transmission, front-lit gain.
    return dict(response=c.tolist(), key=str(train['key']), metrics=metrics, mixed_rmse=combined,
                held=dict(mean=float(target.mean()), diffuse=float(test['diffuse'].mean()),
                          transmission=float(test['transmission'].mean()),
                          self_shadow=float(test['self_shadow'].mean()),
                          inter_shadow=float(test['inter_shadow'].mean()),
                          backlit=float(target[(v @ l.T) < -.8].mean()),
                          frontlit=float(target[(v @ l.T) > .8].mean()),
                          grazing=float(target[v[:, 1] < .25].mean()),
                          elevation_cosines=v[::9, 1].tolist(),
                          projected_area=test['area'].reshape(5, 9).mean(axis=1).tolist(),
                          coverage=(1-test['substrate'].reshape(5, 9).mean(axis=1)).tolist()))


def evaluate(folder):
    datasets = []
    for path in sorted(folder.glob('*-train.npz')):
        with np.load(path) as train, np.load(path.with_name(path.name[:-9]+'test.npz')) as test:
            if (train['key'] != test['key'] or train['size'] != test['size'] or
                    train['seed'] == test['seed'] or train['uri'] != test['uri']):
                raise ValueError(f'Unmatched capture for {path}')
            datasets.append((dict(train), dict(test)))
    if not datasets:
        raise ValueError('No captures')
    luts = np.stack([isotropic(y(t)) for t, _ in datasets])
    shared = low_rank(luts.reshape(len(luts), -1), 2).reshape(luts.shape)
    report = dict(model='vista-h4-half-angle-v1', assets={})
    for (train, test), lut in zip(datasets, shared):
        uri = str(train['uri'])
        row = compare(train, test, lut)
        row['size'] = int(train['size'])
        report['assets'][uri] = row
        print(uri, np.round(row['response'], 4), 'RMSE', round(row['metrics']['h4']['rmse'], 5))
    rows = list(report['assets'].values())
    for group in ('metrics', 'mixed_rmse'):
        report[group] = {}
        for model in rows[0][group]:
            samples = [row[group][model] for row in rows]
            if group == 'metrics':
                report[group][model] = {k:float(np.mean([s[k] for s in samples])) for k in samples[0]}
            else:
                report[group][model] = float(np.mean(samples))
    with (folder/'report.json').open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
