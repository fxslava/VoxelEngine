# Mountain geological generator experiments

The local Wave 12.1 reference is `53b00328c1ea5d88be350e3ba46aefcb3cd1f807`. The [standalone DX12 replay](../tools/evolution/README.md) runs its production compute shaders and alternative revisions. The selected approximation is `d3dffc8` (P7a). An independently measured exact-output alternative is `e0ebadb` (X6). Keep the original as the numerical oracle.

## Decision

P7a retains the 27-site neighborhoods, sediment clipping planes, full 20-octave recipe, signed site hashes, conditionally evaluated mineral CDF, 8× tiling and AO support. Its value-noise hash skips the final low-bit XOR and scales the product directly. This small perturbation can change the winning cell. The full site and palette hashes retain the avalanche. The shader factors the signed integer axis terms, skips fracture and bank work outside their support, and uses conservative bounds for losing stone bands. Detail resolves six axial owners or eighteen axial and diagonal owners and computes the three axial gradients with explicit strides.

The 4,096-page farther-site validation set had one changed cell ID among 262,144 samples. All palette codes and packed field weights matched. Mean projected normal error was 0.00683°, mean albedo ΔE76 was 0.000216, mean absolute AO error was 0.0000504 and mean height error was 0.00892% of local page range. The six orthographic sections had no visible page grid. X6 matched the frozen bytes across the sampled cases and retains the original noise conversion.

The two finalists represent different quality contracts. The faster restricted searches were unsuitable for the default. P11 and P16 changed one coarse sample's height by 0.278 across a page boundary even though the color and palette code matched. P14b reached about 1.77× but reshaped loose deposits, with a mean projected normal error of 7.68° on the 2,048-page screen. The 2× and 4× objectives remain unmet.

## UHD 630 measurements

All figures here use a single Intel UHD Graphics 630. The paired 8,192-page comparison in generation five gave 56.28 ms for the reference and 50.36 ms for P7a including Detail, about 162,684 pages/s. The shader probe reported 16 lanes. DXIL inspection showed 12,051 static Bake instructions for the reference and 10,950 for P7a under the report's counting rule. The axial specialization increased the static Detail count from 613 to 1,209 while reducing the measured stage time. Source-level scalarization alone was an unreliable predictor.

The 2,048-page counter pass found 7,478,804 of 8,121,303 plane lattice taps in the preceding nearest-site stencil. This is potential reuse. The cache and wave-sharing variants incurred overhead or rounding changes. Hardware GRF allocation, spills, native instruction counts, occupancy and physical memory traffic were unavailable. The measurements do not support claims about those quantities.

The table reports two editor launches per configuration and variant with reverse execution order. Each time is the mean to the first frame that sustained exact coverage for the remainder of the stationary window. The two-number frame entries show distinct outcomes. P95 columns average the two 24-frame movement-window GPU percentiles. Values include the editor profiler and coverage inspection.

| Scene | MiB / density | Reference frames | P7a frames | Reference ms | P7a ms | Reference flight P95 ms | P7a flight P95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mountain | 256 / 0.5 | 64 | 64 | 4556 | 4243 | 49.39 | 47.65 |
| Mountain | 512 / 1.0 | 90 | 90 | 8519 | 8282 | 73.20 | 69.75 |
| MountainCaves | 256 / 0.5 | 72 | 72–73 | 4676 | 4437 | 50.18 | 48.44 |
| MountainCaves | 512 / 1.0 | 99 | 99 | 8781 | 8713 | 74.14 | 70.46 |

The scheduler, feedback behavior and grants were unchanged. Across all stationary windows Bake fell from 8.83 to 8.15 µs per published page. Small changes in elapsed residency have limited statistical support. Rapid travel still exposes incomplete footprints. This work does not change residency prediction.

## Evidence

In the held S01 slot open `reports/evo/index.html`. The neighboring registry, raw timing tables, shader snapshots, DXIL, compressed readbacks, quality summaries, images and paired editor traces form one evidence set. The seven measured generations contain 48 variants including a correction to P14. Each of the final four generations allocated one exact and four approximate proposals, plus that correction. Earlier numerically different variants were reassessed after the policy change. The Pareto score and individual error components are available independently in the report.

The standalone tests omit compiler initialization and readbacks. Fixed batches use compact slots and a flat resident directory. Only integrated routes include the production chunk table, neighboring repair queue, publication, rendering, movement and terrain edits. A screenshot pilot encountered disk exhaustion and was excluded. All 24 timed editor runs completed with screenshot capture disabled. The rig for matched visual comparisons shades actual GPU-generated material samples on fixed planes.
