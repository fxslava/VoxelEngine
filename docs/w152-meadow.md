# Meadow surface and material generation

The editor keeps the original geology switch and the calibrated Wave 15.2 footprint control. The optional **Meadow surface** selector is under Distant vegetation. The Mountain and high-altitude review scenes opt in to Automatic. Older scene documents default to Footprints only. Artist values live in the material recipe, including the optional influence on the soil.

## How the material is built

The [untinted capture](w152-footprints.md) supplies the mean linear RGB, per-channel variance, coverage and dimensions of each asset. The importer can derive these values from existing v2 mip zero. The filtered [mixed meadow tiles](w152-tiles.md) are scene-independent samples of the chosen distribution stack. They describe fluctuations around the mean. They do not decide what may grow. A periodic patch alone would repeat, would be too sparse for the procedural grass, and would leak into protected surfaces.

Both P14b and P7a integrate the same [signed per-layer optical depth](w152-coverage.md). Each material brick holds a support epoch, 32 moments and 16 bytes for optional variation. There are still 419,328 slots. The extra variation costs 6,709,248 bytes over the integral implementation, even in the control when vegetation pages are allocated. The combined side buffer is 62,060,544 bytes. Tile data uses another 10.67 or 42.67 MiB, plus temporary staging until the launch ring retires. Pure statistical runs skip the tile upload. An invalid or missing tile logs a warning and preserves the analytic coverage. Automatic uses grain without the tile in this case.

The detailed page benchmark projects the top-down tile at nine XZ nodes per 4³ page. It chooses a mip from twice the physical texel pitch, filters linear premultiplied RGB and alpha in both adjacent levels, subtracts the per-level means and packs signed alpha and luminance differences into three words. The reduced benchmark uses a 1024² input and one additional level of prefiltering with a single mip. Both store the same layout. Neighbors evaluate identical endpoint coordinates. The decoder interpolates the residual and computes smooth derivatives for the canopy normal. This approximation preserves the source palette through the individual asset means. It does not store a full RGBA and normal field per virtual texel. The separate direct tile comparison keeps the original RGB and normals and evaluates the complete filtered tile at the visible receiver. The baked top-down fluctuation fades out on walls and downward-facing receivers. Actual vegetation suitability and grain work in signed 3D throughout.

Automatic selects by physical pitch. Read the sliders on the refinement-five scale, adding five minus current refinement to the resolved integer LOD. At refinement three, for example, page level three corresponds to slider five. Every neighbor and fallback page selects its own data. Existing continuous material weights blend adjacent representations. Changing the two storage thresholds or layout from the editor refreshes the page source. Moving the camera does not.

1. The regular placement and renderer own near geometry and the thinning transition. The coverage controls determine when the terrain begins to contribute. At intermediate pitch the cached patch supplies alpha and luma variation. Its fourth word holds a nonperiodic, world-aligned grain band.
2. **Procedural from LOD** switches to the full nested sediment lattice. The shader uses the same integer axis products, avalanche and cubic interpolation as the geological generator. No site search, stone construction or octave loop is added. Eight corners and nineteen intermediate samples occupy four words. A single interpolation provides both density variation and its derivative.
3. At **Mean variation from LOD** only the eight outer corners are generated. The decoder approaches that band before switching. It reduces amplitude but retains spatial color variation even in the last material level. The tradeoff is a coarser, softer pattern.

The baked lighting variant excludes the direct texture and single-instance decal code. Projection inspection selects the full variant so the actual billboard alpha remains observable. Both reconstruct eligibility, paint and the optical integral on the visible surface. This leaves a measurable screen-resolution-dependent cost. No vegetation is baked into the original geological pigment. Explicit planting edits therefore remain independently reversible.

## Artist controls

| Control | Effect |
|---|---|
| Granule size and intensity | Blend between correlated two- and four-texel bands and scale the variation. The one-band extreme path always uses four. |
| Cluster variation | Scale the filtered patch contribution. |
| Albedo and hue variation | Scale zero-centred pigment residuals. Channel variation uses the measured asset deviation or the analytic procedural blade distribution. |
| Vegetation normal strength | Bend the canopy with the surface-tangent part of the grain and cluster gradients. |
| Leaf normals and geological detail suppression | Attenuate fine relief beneath the projected canopy. In the complete model the latter also relaxes micro-occlusion and reduces the fine-level albedo difference during material interpolation. The macro slope and shadows remain. |
| Coverage strength, coarse coverage multiplier and ramp | Change the optical depth before the nonlinear transmittance conversion. These are independent of the selected detail mechanism. |
| Grazing angle gain | Account for blade sides in shading only. |
| Vegetation influence on exposed soil | Optional artistic diffuse shift toward the local canopy pigment at the soil luminance. The final contribution scales with coverage times the exposed fraction. It is zero on bare terrain and under opaque leaves. It does not enter the captured asset, unlit channel or probe transport. Default zero. |

Variation is bounded by the available headroom around the unperturbed coverage. The pigment residual is applied to covered color mass. Quantization, finite sample windows, clamping, view-dependent blade area and nearby paint can change the measured mean. Local variance and mean error must be read together. The residual does not spawn or remove individual plants.

## Reproduce the studies

Use the S07 registry-aware wrapper from integration. The conversion and GPU passes run under the adapter lock. The source v1 library and older converted folders are retained. For a fresh slot, after the seed scene exists, use these case names.

```powershell
./tools/w152.ps1 -Cases @('individual-stats','clusters-stats')
$env:PYTHONPATH=(Resolve-Path ../py).Path
python -B tools/w152_tiles.py ../individual-stats ../reports/seed/Meadow.scene ../tiles --sizes 1024 2048 --presets sparse meadow dense --variants 2
./tools/w152.ps1 -Check -Prepare
$cases=foreach($group in 'texture','speed'){
    foreach($mode in 'A','B','C','D','E','F'){
        "$group-$mode-visual"
        "$group-$mode-timed"
    }
}
./tools/w152.ps1 -Cases ($cases+@('texture-reference-visual','texture-reference-expanded-visual','soil-E-visual','speed-G-visual'))
./tools/w152.ps1 -Cases @('speed-A-load-timed','speed-B-load-timed','speed-C-load-timed','speed-D-load-timed','speed-E-load-timed','speed-F-load-timed')
./tools/w152.ps1 -Cases @('mips-auto-visual','mips-auto-p7a-visual','vista-auto-visual','hills-auto-visual','return-auto-visual','film-auto-visual','vertical-auto-visual','raking-auto-visual')
python -B tools/w152_film.py film-auto-visual
./tools/w152.ps1 -Review
```

The granularity study uses the direct calibrated control, full tile, added grain, filtered normals, complete 1024 and complete 2048, plus an extended rendering reference. The horizon camera aims at a point 250 m away. Outside the extended range or where admission is incomplete, the reference cannot establish ground truth. Check the measured visible geometry fraction. Motion pairs return to identical poses. They bound repeatability after motion and settling, including terrain streaming and temporal effects. They cannot certify every moving pixel.

An extra visual case G disables cluster variation to isolate the projected tile signal at matched exact receivers. The separate crossover study labels A through F as geology, detailed baked projection, reduced baked projection, full procedural, coarse variation and automatic. Its first 24 frames warm the scene. Each independent LOD request lasts 78 frames. The long profiler history is enabled only for these reviews. Read active generation time per page alongside generated count, total throughput, deferred composition and exact residency. Coarse batches of only a few pages include dispatch overhead. Comparing an idle timestamp to a generation burst would misstate the cost. No screenshot run supplies timing data.
