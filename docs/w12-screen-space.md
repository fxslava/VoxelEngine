# Wave 12 · Sparse material addressing at 8×

The pre-indirection checkpoint is `e36b6bb`. It includes [measured controls](w12-pre-indirection.md). See the [chunk layout](w12-chunks.md) and [geology field conventions](w12-geology-fields.md). All GPU results below were captured on Intel UHD 630 in native DX12 Release with 20 octaves and 8× tiling. The 1× preset stays available.

## Launch and reproduce

From the integration tree with the slot variables and verified assets in the checkpoint instructions, regenerate the private launchers with `python -B tools/w12_launchers.py`. OpenMountain and OpenMountainCaves start with a 256 MiB physical pool, 4³ indirection, limit −3 and 0.5 texel per pixel. Inspect uses 512 MiB, 4³, −5 and one texel per pixel. Distance uses 8× and the old distance rule, Reference uses 1×. The launchers depend on the private asset map and seed. Always use a new output directory. With the pre-indirection review present, reproduce the hierarchy gallery as follows.

```powershell
$r="$s/reports/indirection-replay"
$fields="$s/reports/fields/granite/Mountain.vvf"
./tools/isolith_slot.ps1 benchmark @lease -Run {
    python -B tools/w12_hierarchy.py $r --fields $fields --cases edge8 edge4 edge16 edge0 target r2 r4 r5 pool64 pool128 pool512 extreme steep cave flight
    if($LASTEXITCODE){throw "Replay failed"}
}
python -B tools/w12_hierarchy_report.py $r
```

The four edge controls share the first hierarchy build. The remaining captures include a follow-up that preserved grass distances, expanded the edit halo at negative LODs and permitted a larger feedback queue. Each receipt records the measured executable hash and options. The comparison holds the generator and look constant. No unfiltered texel data enters from external images.

## Addressing

The 2,000 m scene spans 4,096 base geometry voxels on X. At signed material LOD 0 it spans 65,536 material samples. Refinement adds levels at the fine end. Codes run from zero to 7 plus refinement, inclusive. The signed level is the code minus refinement. The geometry grid is independent. A physical page remains 4³ samples, including for negative world addresses. Each LOD can be addressed directly and the +7 level remains available at every setting.

| Finest signed LOD | Samples per base voxel | Logical samples per axis | Finest pitch |
| --- | ---: | ---: | ---: |
| −2 | 64 | 262,144 | 7.6294 mm |
| −3 | 128 | 524,288 | 3.8147 mm |
| −4 | 256 | 1,048,576 | 1.9073 mm |
| −5 | 512 | 2,097,152 | 0.9537 mm |

The gather and shading passes use the same gradient function. It rejects invalid surface tags and jumps exceeding eight projected pixels. It uses central differences where continuous, one-sided slopes at edges and a projection-based floor when samples are unavailable. The major singular value of the 3×2 Jacobian measures the longest 3D footprint. The requested code is the clamped log₂ of metres per pixel divided by the product of finest pitch and requested texels per pixel, plus bias. A positive bias selects coarser levels. The projection uses the live viewport height, view orientation and vertical lens term. Varying viewport size was exercised on hardware. No separate lens sweep was measured.

| Runtime variable | Meaning |
| --- | --- |
| ISOLITH_GEO_TILING | 1 to 8, generator coordinates only |
| ISOLITH_GEO_REFINEMENT | 0 to 5 finer levels |
| ISOLITH_GEO_AUTOMATIC | 1 selects derivatives, 0 retains the distance control |
| ISOLITH_GEO_TEXELS | 0.125 to 4 target texels per screen pixel |
| ISOLITH_GEO_LOD_BIAS | −4 to +4 |
| ISOLITH_MATERIAL_POOL_MIB | Physical payload budget, 8 to 2,048 MiB |
| ISOLITH_MATERIAL_CHUNK | 0 for flat, 4, 8 or 16 for chunks |
| ISOLITH_INDIRECTION_MIB | 1 to 512 MiB for chunk cells, directory and spill reserved separately |
| ISOLITH_MATERIAL_FEEDBACK_SHIFT | 0 to 3, 65,536 keys times 2 to this power |
| ISOLITH_MATERIAL_WIDE | 1 for extended signed addressing, 0 for legacy unrefined tests |

Wide feedback uses a bounded tile cache and two atomic hash planes. The winner of the second compare/exchange appends one signed XYZ and level pair. No lane spins on a half-published key. The global search probes up to 32 buckets. The list is bounded separately. Allocation and readback scale with the configured visible key budget, independently of physical slot count. Choose shift 2 at half density and shift 3 at full density for the tested views. More extreme targets can exceed the queue. The report separates dropped list keys from other rejected attempts.

Diagnostic IDs 24 and 25 show requested and resolved signed LOD. In each PNG the red channel normalized to [0,1] decodes as 12R − 5. View 26 encodes resolved and requested texels per pixel in red and green respectively, using 2 to the power 16C − 8. Blue indicates residency. IDs 27 and 28 show directory coverage and fallback. Red means missing chunk or uncovered, amber means missing page or incomplete requested blend and green means complete. Near silhouettes, use view 26 channels from a single frame to compare request with resolution.

## Decision

**GO for interactive review.** Edge 4, 8 and 16 and the flat control yielded identical lit RGB. Live chunk occupancy was 29.14%, 13.80% and 5.91% respectively. The 4³ case had 6,581 live chunks and a 64,618,496 B allocated index, including its 53,673,984 B reserved dense range. The matched flat control had 9,240,576 B index storage. Full-footprint coverage medians were 3.76 ms and 3.61 ms. This pass includes derivative work and reductions. Neither value isolates a single lookup.

All 15 queue configurations recorded zero overflow. At one texel per pixel, 176,466 distinct keys at peak fit in the 524,288-key configuration. Visible terrain reached full coverage on frame 156 and the 18 shaded tail frames had a 36.82 ms GPU median with diagnostic costs included. The extreme approach reached −5. The 0.5 target at the original pose did not distinguish −4 from −5. The hierarchy approximates a band-limited footprint and cannot guarantee anti-aliasing for the smallest grains.

**NO-GO for production.** At 64 MiB the nominal 52,224 slots fell below peak demand. The 18-frame window generated 36,678 pages and averaged 96.86% exact. The 128–512 MiB controls held 100% exact with zero warm generation in this test. Cold starts, viewpoint changes and motion can still outrun coverage. Flight left 65,691 out of 13,865,973 pixel samples uncovered. The subtraction phase recorded zero uncovered samples and 17.45% fallback. The spill chains passed CPU collision and reuse tests. The 15 captures did not exhaust the dedicated 64 MiB chunk budget, so pathological GPU spill latency remains unmeasured.
