"""Small geometric control for Wave 15.1. No runtime or GPU dependencies."""

from math import dist, sqrt
from random import Random


def area(a, b, c):
    x, y, z = (dist(a, b), dist(b, c), dist(c, a))
    s = (x+y+z)/2
    return sqrt(max(0, s*(s-x)*(s-y)*(s-z)))


def sample(triangles, count):
    """World-space area weighting with uniform barycentric samples."""
    rng = Random(151)
    areas = [area(*t) for t in triangles]
    result = []
    for a, b, c in rng.choices(triangles, weights=areas, k=count):
        t, u = sqrt(rng.random()), rng.random()
        result.append(tuple((1-t)*i + t*((1-u)*j + u*k) for i, j, k in zip(a, b, c)))
    return result


def main():
    a, b, c, d = (0,0,0), (1,0,0), (1,0,1), (0,0,1)
    control = [(a,b,c), (a,c,d)]
    samples = sample(control, 4096)
    assert samples == sample(control, 4096)
    # An off-centre fan with unequal triangle areas spans the same plane.
    m = (.1,0,.7)
    alternatives = {
        "reordered draws": list(reversed(control)),
        "flipped diagonal": [(a,b,d),(d,b,c)],
        "retessellated": [(a,b,m),(b,c,m),(c,d,m),(d,a,m)],
    }
    for label, triangles in alternatives.items():
        current = sample(triangles, len(samples))
        mean_x, _, mean_z = (sum(axis)/len(samples) for axis in zip(*current))
        assert abs(mean_x-.5)<.02 and abs(mean_z-.5)<.02
        drift = sorted(dist(p,q) for p,q in zip(samples,current))
        print(f"{label:18} mean XZ ({mean_x:.4f}, {mean_z:.4f}), "
              f"median drift {drift[len(drift)//2]:.4f} m, "
              f"unchanged {sum(v < 1e-6 for v in drift)}/{len(drift)}")
        assert drift[len(drift)//2] > .01


if __name__ == "__main__":
    main()
