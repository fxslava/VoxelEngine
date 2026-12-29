# Wave 12 native geology measurements

The editor and this harness compile the same `geoGenerate` in `src/shaders/geoGenerator.hlsli`. The standalone path supplies synthetic fields and the canonical palette. It exposes the cost of generating 512 full 4×4×4 pages at 0.5 m pitch, with 32,768 useful samples per dispatch. Editor field lookup, halos, gradient generation, material encoding, publication and lighting have separate costs. Use editor traces for those. The 32-byte diagnostic readback preserves linear RGB, normalized height, the cell and palette IDs and two test weights. It does not change the editor atlas stride.

## Reproduction

Use an integrated DX12 checkout and the allocated slot. The Windows SDK, x64 Microsoft C++ tools, Python 3.12, NumPy and Pillow are required. Set TMP and TEMP inside the lease and point PYTHONPATH to its private packages. The following PowerShell commands assume the current session's virtual workspace, a verified reference pack at `$archive` and an unused absolute output path `$out` inside the slot. Compilation and adapter work must run at different times.

```powershell
./tools/w12/build.ps1 -Output $out -Archive $archive
py -3.12 -B tools/w12/jobs.py $out
foreach ($test in 'bands','axes','confirm') {
    py -3.12 -B "tools/w12/$test.py" $out make
}
./tools/isolith_slot.ps1 benchmark -Slot $slot -Session $session -Run {
    Push-Location $out
    try {
        foreach ($job in 'study','bands','profile','images','axes','confirm') {
            ./geoBench.exe "$job.txt" > "$job.csv"
            if ($LASTEXITCODE) { throw "DX12 geology test failed in $job" }
        }
    } finally { Pop-Location }
}
py -3.12 -B tools/w12/views.py $out $archive
py -3.12 -B tools/w12/report.py $out
foreach ($test in 'bands','axes','confirm') {
    py -3.12 -B "tools/w12/$test.py" $out describe
}
py -3.12 -B tools/w12/bands.py $out render
py -3.12 -B tools/w12/gallery.py $out $archive
py -3.12 -B tools/w12/horizon.py $out $archive
py -3.12 -B tools/w12/ablation.py $out $archive
```

The executable chooses the hardware Intel UHD 630 explicitly. Every dispatch has its own pair of GPU timestamps on the direct queue. Readback follows the second timestamp. The harness waits for the fence before accessing the mapped result. Shader compilation, pipeline creation, disk writes and offline rendering are outside the measured interval. The tests use no wave intrinsics or fixed subgroup widths. Driver register spills, occupancy and lane divergence were unavailable through this timestamp harness.

## Measurement protocol

- `study` translates the supplied GLSL Bed-Cracks and Math algorithms to HLSL in the output directory after verifying their hashes against the pack manifest. It measures the two 2D study generators alone in ABBA order. These timings do not estimate the volume throughput.
- `bands` retains the earlier granite speckle treatment only in a diagnostic shader. It compares bare, adapted sandstone, doubled, quadrupled and combined folded foliation with the same signed site identities. Four views use identical cameras, zoom, exposure and lighting across variants.
- `profile` covers the octave and palette ablations, pressure on parameters, shifted coordinates, a neighboring volume and a 2× LOD. `images` produces paired 768×512 images and 320×192 octave tests. Each image evaluates a slice of the 3D function. The `report.py` normal metric uses central differences of the raw height at physical spacing. It includes a grazing-light linear RGB error.
- `axes` evaluates all seven weight fixtures on both sides of each world axis at three separations. A site gets its sign salt from the integer cell, independent of the query. A CPU check counts mirrored aliases before the final bijective uint mix.
- `confirm` randomizes path order with a fixed seed. It records two warmup cycles and 24 timed cycles. `full` uses looped, unpruned evaluation. `check` uses the optimized loop policy without pruning. `fast` unrolls waves and nearest rows, skips zero overlap and unsupported bands, and tests conservative deposit and band ceilings. `height` disables the palette while retaining other generator work. `divide` uses normalized residuals. The two latter deltas include any changes in compiler scheduling.
- `gallery.json` records world transforms, seed, octaves, physical scale, view, parameter controls and discrete counts. Each observed key contributes once. Source previews have display shading. The gallery applies the paired GLSL horizon and sun model offline to native height and albedo, with fixed exposure and a 1/2.2 display power. Only the original source images enter the comparison panel. They never enter terrain generation.

## Signed implementation results on Intel UHD 630

A study unit spans 128 m. Relief = 32 × (normalized height − 0.5) metres for derivative scaling. Only shading uses this value. The editor has no geological displacement. The generator uses independent dense and slab power lattices in two seed streams and approximates the upper tail of the Rock 07 size distribution by the maximum of 2.5³ variates per slab. The volume uses two leading competitors and a 3×3×3 neighboring polyhedron for individual contracted stones. This adaptation changes the topology relative to the 2D sine-hash study. The 3D support bound uses a saturated cap, the exact upper envelope across bands and at most 0.85 grain of extra height. It does not reuse the original 0.75 chip bound outside its 2D derivation.

| 512 pages at 20 octaves | Median ms | P95 ms | Useful samples/s | Pages/s |
|---|---:|---:|---:|---:|
| Rock, looped unpruned | 2.905 | 3.612 | 11,281,364 | 176,271 |
| Rock, optimized | 2.089 | 2.499 | 15,683,534 | 245,055 |
| Granite, looped unpruned | 3.517 | 3.909 | 9,317,621 | 145,588 |
| Granite, optimized | 2.660 | 3.105 | 12,319,425 | 192,491 |
| Mixed, looped unpruned | 5.961 | 6.781 | 5,497,394 | 85,897 |
| Mixed, unrolled unpruned | 6.072 | 6.992 | 5,396,782 | 84,325 |
| Mixed, optimized | 5.262 | 6.112 | 6,227,019 | 97,297 |

For the mixed field, disabling RGB selection yielded 4.936 ms. Division took 5.305 ms compared with 5.262 ms for the scaled CDF. The measured difference between palette implementations is small relative to variation. The primary remaining cost is the geometry of the procedural material, particularly the seven candidate and bisector searches for loose stones. The earlier ten-sample fixed-order series showed a regression from 5.953 to 6.511 ms with periodic stalls, including a 7.755 ms six-octave median. These rows remain in `profile.csv`. The longer randomized confirmation in `confirm.csv` reduces sensitivity to such periodicity.

The global recommendation is **20 octaves**. The first six settings, 3, 4, 5, 6, 8 and 12, produced Rock 07 P95 normal errors of 49.38°, 43.48°, 35.73°, 30.77°, 22.93° and 12.10° against 20. Twelve octaves also produced 12.01° in sandstone and 12.12° in granite. Fully covered loose deposits did not benefit from more bedrock octaves. The 12-octave saving in the mixed series was only 0.147 ms. Preserve the combined broad, folded and fine granite bands independently of this control.

### Gates and limits

- All 3,145,728 paired samples under the matched loop policy chose identical cells and palette IDs with and without pruning. Maximum absolute normalized height error was 1.252×10⁻⁶. Exact bitwise floating-point parity is not claimed. A separate looped versus unrolled comparison changed one winner in the extreme blended fixture with a three-ULP height difference.
- The 8,192 shifted overlap and 4,096 LOD-coincident comparisons were bit-identical. The signed 64³ lattice had 262,124 unique 32-bit keys, up from 159,286. The 256 mirrored odd-coordinate pairs went from 256 collisions to zero. A 32-bit key remains lossy.
- Across 21 axis tests, P95 relief differences were under 0.5 mm at 0.244 mm separation. Isolated steep contacts remain, up to 75.8 mm across that separation and 11.87 m across 15.625 mm in the sandstone fixture. Motion aliasing at under-resolved contacts requires separate in-editor review.
- The native sand image yielded 111,666 visible grain keys, with frequencies of 38.012%, 21.733%, 10.998%, 6.033%, 9.971% and 13.254%. Maximum deviation from the six Sand18 probabilities was 0.267 percentage point. No individual observed key used multiple palette IDs in any of the seven image fixtures.
- The original GLSL pair produced identical raw readbacks after DX12 translation at the two tested views. The 480×320 ABBA medians were 27.616 and 21.758 ms. Source-to-volume morphology is a visual comparison. End-to-end residency stability, latency, anti-aliasing and artistic signoff cannot be inferred from these microbenchmarks.

## Foreground softness and requested pitch

Use lossless, unresized scene frames from the same headless pose and camera parameters. Each run needs the coverage diagnostic (21) and pitch diagnostic (23), its actions.json and run.json. The script also compares lit, albedo, bump, ambient and AO frames when present.

```powershell
py -3.12 -B tools/w12/pitch.py --out $comparison $caseA $caseB $caseC
```

The tool accepts multiple tiling settings in one replay. Each view 23 / 21 pair attaches to its own scripted tiling value. Use `--scale 1` to compare only the 1× sample across folders. The physical grain spacing is approximately 43.1 mm divided by tiling. Changing tiling alone does not increase sample density.

The RGB diagnostic stores fractional level divided by seven, log₂ projected pixels per voxel mapped from [−4, 8], and log₂ camera distance mapped from [−4, 12]. Postprocessing must preserve those bytes. The approximate quantization half-widths are 0.014 level, 1.65% in projected pitch and 2.2% in distance. The script intersects the exact coverage masks before comparing runs. The foreground is the nearest distance quartile of those common samples, including ties at the quantized boundary. A separate lower-third statistic helps when camera pitch puts a steep ridge near the top of the frame.

The measured level maps to a nominal physical pitch of 2000/(4096×16×2^refinement) metres times 2^level for Mountain. The screen-space footprint is a projected reference length, not an anisotropic surface derivative. The LOD blend uses smoothstep and two trilinear footprints. The physical central gradient also smooths high-frequency features. A camera can therefore have 100% exact cache coverage while the requested footprint still spans several pixels. The CSV gives median and tail pitch, the fraction at the level floor, and display-luma gradient RMS. Higher RMS can indicate aliasing as well as added detail. The JSON reports all measured cases separately from threshold/refinement predictions at the same camera. Predictions assume full availability and do not estimate cache pressure.
