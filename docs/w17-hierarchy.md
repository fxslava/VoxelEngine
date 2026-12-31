# Mountain material execution on the RTX 5070

The Native DX12 Release run used S10, the integrated quality preset, 960 × 540, P14b, 419,328 physical slots and a 600 µs material budget. The adapter was an NVIDIA GeForce RTX 5070. Intel UHD 630 remains unmeasured. The local control launcher opens the preserved Hybrid Mountain executable at `063b39adce2301b1c17bdb4ff3be14e41c2b96ff`. Case B uses the current instrumented executable with both optimizations disabled so its job counters and time boundaries match C and D.

## Controls and composition

- **A** runs procedural geology alone.
- **B** adds the two-finish Mountain graph and Vista with 3D storage and all geological work enabled.
- **C** skips geological generation and detail where the complete filter and AO halo is opaque.
- **D** additionally uses 16 XZ samples per eligible page for the surface and XZ Vista grain. Other sites retain the volumetric path.
- **E** uses D with the [spatial scan graph](#spatial-scan-graph) and dense grass and mixed geometry enabled. B through D use the same two-source graph and the same Vista settings without near vegetation geometry.

The unlit substrate starts with any required geology. Both scan branches contribute through normalized height priority. Layer coverage controls the amount of visible geology. Authored terrain color applies to the mixture. Blade and mesh roots sample this filtered substrate before Vista. Vista generates placement and grain records independently and evaluates pigment, coverage, normals, ground and canopy AO and roughness at the receiver. Dynamic lighting follows. The calibrated fixture leaves the original color replacement off to avoid covering the calibrated pigment. The separate Hybrid Vegetation fixture exercises authored color. Its earlier smoke trace reached 31,609 coated root samples. The mesh rule checksum returned to its original value after erasure and the anchor checksum followed excavation, undo and redo.

The [coverage rules](w17-surface.md) describe the separate opacity and sheet proofs. The default mode is 1. Mode 7 is opt-in for surface-anchored evaluation. The sheet test checks the frozen field and its overrides. It has no independent knowledge of every triangle or CSG change. A cut inside the remaining band can still inherit a stretched projection. Use 3D evaluation for materials requiring through-depth variation and author a new oriented band for a changed wall. Below the band, a cut reveals geology.

## Matched page generation

Frames 1001–1200 contain 179 productive frames per case. A page has 4 × 4 × 4 signed world-space sites. Counts include uncovered areas and boundaries. C and D exercise fully covered interiors within this mixed workload. A through D match exactly. E has 176 fewer generated pages (0.12%) over the same flight.

| Case | Generated | Geology | Skipped | Surface | XZ surface | Vista | XZ Vista | Surface calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 149,972 | 149,972 | 0 | 0 | 0 | 0 | 0 | 0 |
| B | 149,972 | 149,972 | 0 | 108,422 | 0 | 149,972 | 0 | 6,855,376 |
| C | 149,972 | 51,363 | 98,609 | 108,422 | 0 | 149,972 | 0 | 6,855,376 |
| D | 149,972 | 51,363 | 98,609 | 108,422 | 103,271 | 149,972 | 103,271 | 1,898,368 |
| E | 149,796 | 51,244 | 98,552 | 108,317 | 103,205 | 149,796 | 103,205 | 1,895,200 |

The following GPU intervals are **total milliseconds** over productive frames. Bake measures the production dispatch. The diagnostic dispatches replay the same job IDs. Geology includes classification and stores. The surface estimate subtracts the geology replay from the substrate replay. Vista measures record generation. Receiver shading belongs to deferred composition. Replays perturb cache state, overlap different work and do not add up to the production dispatch. Detail runs separately.

| Case | Bake | Geology replay | Surface estimate | Vista replay | Shared detail |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 12.474 | 11.756 | 0 | 0 | 4.075 |
| B | 22.338 | 12.046 | 4.726 | 1.651 | 4.996 |
| C | 17.323 | 9.917 | 2.912 | 1.936 | 4.918 |
| D | 17.838 | 9.467 | 3.570 | 1.678 | 4.386 |
| E | 18.307 | 10.095 | 3.719 | 1.914 | 4.382 |

C reduced production bake time 22.5% relative to B. D removed 72.3% of C's surface calls but cost 3.0% more in Bake. Including Detail brings C and D within 0.1% in this trace. Counting calls alone overstates the benefit of XZ execution. This single replay does not establish a frame speedup. See the [historical batch analysis](w17-bake-timing.md) for the 2.67 µs camera measurement.

## Flight and edit with stage replays disabled

Stage replays and their atomics end at frame 1200. The repeated flight uses frames 1300–1479. Values are medians in milliseconds. Deferred uses the latest retired lighting timestamp pair 6–7 observed at each script frame. Lighting includes other work. GPU span measures the outer graphics timestamps. CPU frame measures the frame interval. Profiler timestamps remain enabled.

| Case | Deferred | Lighting | Material residency | GPU span | CPU frame | Invalidated by stroke |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.921 | 1.121 | 0.595 | 2.444 | 2.538 | — |
| B | 1.403 | 1.602 | 0.621 | 2.864 | 2.969 | 17,229 |
| C | 1.404 | 1.613 | 0.620 | 2.947 | 3.087 | 17,229 |
| D | 1.384 | 1.586 | 0.626 | 2.909 | 3.076 | 17,229 |
| E | 1.427 | 1.625 | 0.620 | 4.063 | 4.213 | 17,335 |

The 1.25 m stroke at frame 1550 in B–E produced the first visible refresh at 1551 and finished the remaining pages at 1552. Maximum reported visible dirty latency was one frame. This measures retirement in the page planner. Display scanout and human input latency are outside the measurement.

All cases reserve 429,391,872 bytes of decoded geology and 107,347,968 bytes of heights. B–E also reserve 216,373,248 bytes of coating data and 62,060,544 bytes of Vista data. The index costs 16,777,232 bytes in every case. Totals exclude masks, source textures, scratch and uploads. The current shared physical slot layout saves computation and writes while retaining geological capacity for exposure and fallback.

## Spatial scan graph

Run `python -B tools/w17_spatial.py` after [preparing the private calibration](w17-mountain-substrates.md). The slot resolver also installs missing presets and creates the launcher. Existing files survive redeployment. Open **SpatialMountain.isograph** to inspect the network. The three nodes in [Families.hlsl](../src/graph/nodes/Families.hlsl) carry descriptor indices and a linear multiplier and width per preset. Four unfiltered ID records distribute bilinear mass across the eight families. The two strongest scores select resources, with lower IDs winning exact ties. Only two PBR sets are sampled at a site. Their six triplanar calls use 0.29, 1 and 3.41 times each width, followed by two scale blends and one height blend. A change in the second candidate can introduce a boundary where three families compete.

In this graph the existing **Triplanar soil** and **Triplanar rock** rows bias the leading and second local candidates respectively. They start equal. The graph defaults to 30% painted preference and 70% map preference. An erased input cannot win the height blend. The saturated coverage sum controls overall opacity. The map spans 2 km. The 0.122 m example masks cover a 36 m radius around XZ (−105.47, 19.53), fading across the outer 4 m, with a band extending 1.3 m above and below the captured surface. The rest of Mountain retains the underlying geology.

## Reproduction and evidence

Run `python -B tools/w17_hierarchy.py ABCDEOV` under the slot benchmark lock. Use individual case letters to repeat only a failed case. A cold shader must finish before the measured window. The runner rejects late activation. Use `--publish` followed by the seven successful case directories to combine separate runs. The slot reports directory contains **Hierarchy.json** and **MaterialComparisons.html**. Each case retains the script, scene, actual command, material trace and editor log. O and V capture a fixed 1440 × 810 view with identical sky and mixed vegetation. O uses original Mountain color replacement. V records the calibrated graph, a two-channel brush edit, then a 2.8 m subtraction.

Run `python -B tools/w17_layer_check.py` separately to exercise [actual ImGui tool interactions](w17-layer-paint.md). The final Release replay confirmed Lit throughout both drags, matching paint and undo hashes, matching erase and redo hashes, target changes with retained brush settings, and visible BrushFirst refreshes while dragging. Explicit inspection and automatic Voxel Mask Brush visualization both activated correctly.

The [post-launch acceptance test](w17-graph-editor.md#live-acceptance-run) passed on executable SHA-256 `9ac594d73d97232e9219ddeac5f99993513b15e809c81bc9a13cd21efd4d9c1e`, run `ae6cd79b1b63`. After the live editor responded, the driver added a new HLSL node, connected it and saved and reopened the graph. The mean RGB values were 117.54 at baseline, 62.58 connected, 62.58 reopened with identical pixels and 99.94 after hot reload. A deliberately invalid edit retained the previous valid image. Scalar, tile size and compatible texture edits reused the PSO and published in 3.82, 3.56 and 3.43 ms respectively. The executable digest stayed unchanged.
