import itertools, math, struct
assert struct.calcsize("<4i4I12I5f3I")==112
for l,d in itertools.product((5,6,7),range(-4,4)):
 for brick in range(-130,131):
  q=brick*4*(2**d)
  for s in range(4):
   p=q+s*(2**d)
   assert p//(1<<l)==q//(1<<l)
   assert p/(1<<l)==q//(1<<l)+(p%(1<<l))/(1<<l)
for dim in (2,3):
 for p in itertools.product((-.25,0,.75,1,1.5),repeat=dim):
  vs=[math.floor(x) for x in p]
  f=[x-y for x,y in zip(p,vs)]
  t=sum(sum((vs[i]+b[i])*(i+1) for i in range(dim))*math.prod(x if bit else 1-x for x,bit in zip(f,b)) for b in itertools.product((0,1),repeat=dim))
  assert t==sum(x*(i+1) for i,x in enumerate(p))
print("Wave6 lattice and job fixtures passed")

# Compare deferred W6_FOOTPRINT's owner selection against independently
# addressing every tap, including negative brick seams and corner crossings.
for base in itertools.product(range(-8, 8), repeat=3):
    low = tuple(v >> 2 for v in base)
    high = tuple((v + 1) >> 2 for v in base)
    crossing = sum((b - a) << i for i, (a, b) in enumerate(zip(low, high)))
    first = crossing & -crossing
    delta = tuple(int(first == (1 << i)) for i in range(3))
    owners = {0: low, crossing: high}
    if first != crossing:
        owners[first] = tuple(a + d for a, d in zip(low, delta))
        owners[crossing ^ first] = tuple(b - d for b, d in zip(high, delta))
        if crossing == 7:
            for i, shift in enumerate(((0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1)), 2):
                owners[i] = tuple(a + d for a, d in zip(low, shift))
    for tap in range(8):
        expected = tuple((v + ((tap >> axis) & 1)) // 4 for axis, v in enumerate(base))
        assert owners[tap & crossing] == expected
    assert len(set(owners.values())) == 1 << crossing.bit_count()
print("Wave6 footprint fixtures passed (32768 taps)")
