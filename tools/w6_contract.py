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
