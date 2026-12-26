# Volumetric mineral model

The scalar kernel in src/shaders/w6Geology.hlsli consumes the interpolated contract in wave6.md. World coordinates, layer and seed determine the cell field. The model folds a sheared, vertically compressed lattice with deterministic integer displacement. Pillowy calcite and silica bands form near small F2 − F1 gaps. The same fissures darken in the oxidized beds. A separate low-frequency folded bedding plane and its harmonics modulate mineral tones and relief. A first pass looked too regular in section. The revised model warps the domain, breaks up vein deposition with the bedding signal, and adds fine grain. All material names are artistic interpretations.

Feature positions are integer multiples of 1/4096 cell. This keeps cell comparisons independent of GPU fused floating-point evaluation. Stable ID comes from hashing the lattice coordinates with a layer-specific seed. As with other 32-bit appearance seeds it can collide. Ties use the first cell in increasing Z, Y, X order. Only the two smallest distances require square roots.

## Exact support

Every component of each feature lies in [1 − q, q] with q = 23/32. A point outside the central 3 × 3 × 3 stencil has at least one axis at distance 2 − q or more. The central feature lies within squared distance 3q². Let d in [0, 1/2] be the query's distance to the closest face. The cell across this face has a feature at squared distance at most (q + d)² + 2(q − d)². This convex quadratic is bounded by the larger of its two endpoint values. Both endpoint values, including 3q² at zero, are below (2 − q)². Thus the stencil contains the two nearest features. This bound applies after the domain warp. The CPU fixture checks both distances and the winning ID against a 7 × 7 × 7 search ordered by double precision distances and integer coordinates. The fixture shares the identity hash only.

## Coverage and limitations

Only the surface branch uses reconstructed albedo, inferred grass and snow likelihoods, averaged up alignment, and source height. Separation is absolute elevation error multiplied by 0.45 + 0.55 times the clamped source up component. The skin is full to 1.5 m of weighted separation and fades smoothly to zero at 9 m. The range accommodates low-resolution height error. Shallow excavations may retain a rind and highly curved slopes may expose rock due to interpolation error. Deeper rock samples never inherit grass or snow. An open surface within this rind cannot be distinguished from an upward-facing shallow tunnel without additional geometry input.

Fine bands lose contrast at coarse pitch. Seam widths grow with sample pitch while amplitude falls by the width ratio. This approximates a filtered profile. It does not integrate a pixel footprint exactly. The packed microgradient combines approximate seam derivatives and bedding relief. It omits warp derivatives. Deferred shading projects it onto the geometric tangent plane. Scalar responses are inferred. Emission and transmission remain zero.

## Reproduce

From a Visual Studio developer shell at repository root, put outputs in the leased temp directory.

~~~powershell
cl /std:c++20 /EHsc /O2 /Fe:$env:TEMP/w6geo.exe /Fo:$env:TEMP/w6geo.obj tests/w6_geology.cpp
& "$env:TEMP/w6geo.exe"
~~~

Defining W6_VISUAL and adding the stb source include path enables an optional first argument for a PNG fixture. The two halves of CPU-reference.png show independent constant-latent vertical sections of blue crystalline and warm weathered rock sampled at 8 cm for inspection with a 0.488 m filter pitch. This is a scalar diagnostic and provides no evidence of editor or GPU performance.
