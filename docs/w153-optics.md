# Vista directional acquisition

## Reproduce in a private slot

Use Python 3.11+ with NumPy and cbor2. Point the input at immutable distribution files. The capture reads the original embedded LOD 0, RGBA, planting transform and cutout threshold. It accepts v1, v2 or v3 assets. The fitted runtime library must start from a v3 bake.

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
python -B tools/vista_optics_test.py
python -B tools/vista_optics.py capture ../Wave15Vegetation/library ../reports/optics
python -B tools/vista_optics.py fit ../reports/optics
python -B tools/vista_optics.py install ../reports/optics/report.json ../baked-v3 ../profiled-v3
~~~

Use a fresh report folder for new measurements. The CPU rasterizer skips completed matching sweeps on restart. Each NPZ records source digest, seed, size, directions and per-component arrays. The fit reads the paired train and test files. The installer checks every URI and embedded-source digest before creating the new directory. It changes only the four response values inside each .isodist and verifies the CBOR round trip. To update a single asset use a folder containing just that asset. A material-only palette or AO edit retains the same optical inputs. Remeasure after changing geometry, pivot, transformation, cutout threshold or texture.

## Experiment

A 1 m square black support at Y=0 holds 12 instances with the default stratified cluster recipe. Each orthographic camera fits the entire cluster at 128². Depth and bilinearly sampled alpha select the upper visible triangle per pixel. The source cutoff approximates leaf cutouts. Normals face the camera. Projected area equals the occupied pixel count times the square of the physical pitch. A second query counts unblocked rays from a uniform 128² grid on the substrate, independently of canopy area. This finite patch has free edges, so a grazing ray can miss nearby plants. Keep the calibrated terrain coverage function for extended stands.

The incident beam has unit white irradiance normal to its direction. Both directions point outward. For each visible leaf sample integrate positive N·L and 0.38 times negative N·L magnitude separately with visibility from the source depth map. Rock has zero transmission. The caster identity separates self-shadowing from neighboring plants. A 0.8 source-texel depth bias and same-triangle rejection reduce acne. The unshadowed response is retained for comparison. Reported transfer is π times outgoing radiance luminance divided by the visible mean linear albedo luminance. The local cosine is already included. There is no additional horizontal cosine. The reference excludes atmospheric, terrain, exposure, specular and multiple-scattering terms. It measures the geometry under an assumed two-sided diffuse law. It does not establish real leaf optical constants.

Training uses seed 749 and six equal-solid-angle elevation bands with ten azimuths each. Light azimuth is shifted half a bin from the camera. Testing uses seed 13007 and five different elevation bands with nine azimuths and phases .23 and .84 bins. No observations are shared. Each asset contributes 3,600 training and 2,025 test pairs. Reported errors are arithmetic means of per-asset RMS errors across eight botanical assets and the rock control. Five smooth unit-integral test skies probe the low frequencies. Directions are uniformly weighted in solid angle.

## S08 measurements

| Reconstruction | Directional RMS | Soft sky RMS |
|---|---:|---:|
| Flat cosine limit of a smooth surface | .30680 | .20262 |
| Fitted diffuse, wrap and forward lobe | .09459 | .02789 |
| Four nonnegative coefficients | .03912 | .01328 |
| Four FP16 coefficients | .03911 | .01328 |
| One incident SH vector, 4 / 9 / 16 / 25 | .09632 / .09580 / .09562 / .09553 | .02796 / .02796 / .02796 / .02796 |
| View-interpolated SH, 4 / 9 / 16 / 25 | .04621 / .03691 / .03630 / .03604 | .01404 / .01393 / .01391 / .01392 |
| Bidirectional SH, 4² / 9² / 16² / 25² | .04912 / .03902 / .03748 / .03711 | .01557 / .01394 / .01383 / .01386 |
| Rank-three 9² SH | .07339 | .03173 |
| Shared rank-two LUT basis | .02767 | .01061 |
| Periodic FP16 LUT | .02354 | .00975 |

Real SH uses a +Y polar axis and ridge .004 on the observed hemisphere. View interpolation uses four neighboring training views. Bidirectional models project the full response on both axes. Compression into two shared LUTs uses only training pairs. The periodic LUT folds absolute azimuth into 6 × 6 × 10 samples of view cosine, incident cosine and relative azimuth. It costs 720 bytes per asset in FP16 and requires trilinear lookup. The flat cosine isolates a Lambertian limit. For the actual Wave 15.2 terrain comparison use the matched editor route.

With d=L·V, the compact fit uses c₀ μᵢ + c₁ + c₂ max(−d,0)⁴ + c₃ ((1+d)/2)². The front-lit term captures exposed leaf faces and correlated visibility. Substituting (1−μₒ) μᵢ instead drove its fitted coefficient to zero. The four-term fit can be mixed linearly by optical weight before shading and occupies 16 bytes per float32 profile. The 9² SH transfer costs 162 bytes in FP16 for similar directional error. Combining the four-term direct fit with 9² SH sky transfer changed the RMS under equal incident beam and sky flux from .04495 to .04358. The LUT has the strongest directional result in this sweep. The four-term choice prioritizes compact evaluation and avoids a second angular interpolator.

For TallGrass the held-out mean response was .24085, including .04338 transmission. Same-plant shadowing affected 10.84% of samples and another plant blocked 25.05%. Backlit pairs below d = −.8 averaged .09945 versus .36852 above d = .8. Thin stems, silhouette aliasing, angular hotspots, density changes and restricted seed diversity limit accuracy. Do not multiply this direct term by a second canopy shadow estimate. Ground and leaf ambient attenuation belong to separate indirect components.

## Lighting review

Run `python -B tools/vista_optics_review.py ../Wave15Vegetation/library ../reports/optics ../reports/lighting.html` to generate a standalone interactive comparison. Use TallGrass, FloweringGrass and Fern at the standard 128² capture resolution. All light sweeps use the unseen cluster seed. The five view stops use one fixed azimuth. The reference interpolates the angular samples in elevation cosine and periodic azimuth. The plot uses the original floating-point reductions. The pictures quantize albedo and transfer to eight bits before applying the same display curve. The right image area-filters the same unlit projection and applies the four-term profile. Set Vista filter to 1 × 1 to isolate transfer alone. The terrain, mixed-species grain and actual editor appearance are evaluated separately.
