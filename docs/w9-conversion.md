# Wave 9 mask conversion

From a sparse checkout with a verified asset map, use Python 3.11+, NumPy and
torchvision with RGB16 PNG decoding (also used by the Wave 6 material encoder).
The conversion used NumPy 2.4.4 and torchvision 0.28.0.dev20260515. CPU only.
Pass a **new** output directory. Reserve the adapter and pause builds when
recording timings.

~~~powershell
python -B tools/voxel_masks.py --inputs out/dev/src/editor/inputs.json --output ../reports/migration --reference
~~~

Both resolutions are emitted. The scene uses L2 unless given --default-lod 3.
The optional --reference keeps uncompressed oracle files. Output paths mirror
the repository. Place generated scene descriptors and VVM siblings together in
a private runtime, retaining verified input mapping for every original sidecar.
A standalone evaluation must include those dependencies. No journal, geometry,
material field or source image is rewritten. The converter refuses already
migrated input and checks semantic equality of every original JSON field.
migration.json contains original Git or LFS IDs, scene hashes before and after,
sidecar inventories, local frozen layers, dataset checksums, storage, timings
and sampling diagnostics. Dataset timings include rasterization, diagnostics,
BC7 encoding, writing and hashing. Source processing is shared across LODs.

## Mountain registration and signal

The [Mountain source audit](w6-source.md) identifies 8193² mountain.r32 and
Mountain_Albedo.png as the registered pair. The historical 4097² mountain_raw.r32
is a different grid. Columns increase along world +X, rows along +Z from
(-1000, -1000) m. Source pitch is 2000/8192 m. The [import shader](../src/shaders/importMountain.hlsl)
and [editable importer](../tools/migrate_mountain.py) sample clamped pairs
{2i−1, 2i} on both axes at each L0 lattice point. The converter uses that same
four-tap mean with source-extrema normalization to [−50, 250] metres. The last
footprint also uses the rightmost source endpoint. L0 pitch is 0.48828125 m.

The albedo has 16 bits per RGB channel, sRGB primaries and gamma 0.45455. Raise
each encoded component to 2.2 as in the original shader. Compute linear green
excess (G − max(R, B)) / (R + G + B + 0.01). Apply smoothstep from 0.006 to
0.056, then box-average over each mask footprint (8² or 16² source pixels).
This is a continuous color heuristic, with neutral rock suppressed and the high
tail saturated. It does not estimate plant species or use the authored surface
normal. The red lane holds suitability. G, B and A remain zero.

Mountain, MountainVirtual, MountainCaves, LongRun, Gallery, Section and
SplineGallery share the same stationary original field. Their current terrain
snapshots and procedural cuts do not enter the conversion. Every other scene,
including the Wave 4 test fixtures, gets a 40-byte zero-page dataset. Canyon
has an elevation source without a registered vegetation color input.
voxelized and voxelized_rebake lack tracked frozen .voxel files in the
[Wave 1 baseline](dx12-compute-wave1.md). The converter resolves the two original
files from the primary checkout or --local-root, checking pinned SHA-256, UUID,
format and grid. The conversion fails if these local inputs are unavailable or
changed. The separate local-assets.tsv contains just these two verified mappings.
Append it to the private asset map when launching a mapped runtime. Include both
payloads at their logical paths for standalone evaluation. The ignored Untitled
layer is unrelated to the committed descriptor and is never loaded.

## Conservative shell and comparison

At each nonzero XZ cell, take min and max over its **closed** footprint on
the registered L0 height lattice. By continuity every Y cell in that interval
intersects the height surface somewhere in that footprint. Including shared
edge taps avoids cracks between pages. Quantize center height relative to
the page origin at pitch/1024 in every allocated page. This allows runtime
surface rejection within one cell. Unoccupied neighbors in an allocated page
also carry a height for interpolation. No all-zero page is written.

| Metric | L2 | L3 |
|---|---:|---:|
| Pitch in metres | 1.953125 | 3.90625 |
| Occupied XZ cells | 834,927 | 223,371 |
| Supported XYZ cells | 995,721 | 267,316 |
| Maximum occupied Y span in cells | 8 | 5 |
| Allocated 4³ pages | 70,471 | 18,228 |
| BC7 bytes including index and attachment | 8,738,444 | 2,260,312 |
| RGBA8 bytes including index and attachment | 22,268,876 | 5,760,088 |
| Mean absolute weight error vs L0 | 0.07247 | 0.08908 |
| Mean absolute height error in metres | 0.03139 | 0.07087 |
| Active L0 points outside the support interval | 0 | 0 |
| Active L0 points within 1 m | 99.998% | 99.964% |
| Steep subset within 1 m | 97.81% | 85.39% |

The diagnostics reconstruct the complete center lattice bilinearly before BC7
and residency. Weight error covers all 4096² points against the linear-light
L0 suitability. Height metrics select L0 points in nonzero columns. The steep
subset spans at least three Y cells in the chosen mask lattice, so its
membership changes with resolution. The comparison measures discretization
only. Rendered coverage also depends on residency, the local filter and mesh
LOD. Prefer L2 for its lower weight and attachment errors. L3 uses approximately
one quarter of the stored bytes.

## File production

write_vvm accepts sparse XYZ and RGBA group keys in group, Z, Y, X order.
Each record has a 20-byte index with CRC32 of the entire payload, 8 support
bytes, 16 signed height offsets and four 4×4 XZ planes in Y order.
encode_bc7 uses mode 6 with shared interpolation indices. Empty samples
constrain the endpoint line through zero and endpoint p-bits are zero to
protect absent channels. A nonzero scalar can reach 254/255. Multi-channel
blocks use a principal direction and cannot preserve all independent signals
exactly. Compare against RGBA8 before relying on thresholds for a new group.

## Virtual Voxel Colormap

Mountain scenes also receive a separate `voxelColormap` binding. The registered RGB16 source is decoded to linear light before filtering. The converter averages complete 8×8 source footprints for L2, then groups 2×2 floating-point L2 values for L3 before either is quantized. Each source footprint is half-open and the last edge at pixel 8192 closes the grid. The same conservative height procedure runs across **every** XZ column, including bare rock, black albedo and snow. The vegetation weights do not participate. Both original Mountain VVM files retained their prior SHA-256 digests.

The scene stores `version` 1, a sibling `file` such as `Mountain.Color.L2.vvc`, and `fallback`, a linear RGB triple. By default this is the measured spatial mean (0.10719439, 0.10456146, 0.07450734). Conversion accepts `--color-fallback R G B` in the range [0,1]. The scene's W6 field remains independent.

The VVC1 file uses the VVM1 layout with its own four-byte magic, one group and height attachment enabled. Each occupied cell holds straight linear RGB and coverage alpha. In RGBA8 the alpha is 255 when supported and 0 otherwise. A supported black texel is valid. The 64-bit support field remains authoritative for sparse addressing. Decoder interpolation weights each valid color by coverage then divides by the accumulated coverage.

~~~powershell
python -B tools/voxel_masks.py --output $migration --reference
python -B tools/w101_color_check.py $migration
python -B tools/w9_fidelity.py --colormaps "$migration/assets/scenes" --output "$reports/color-fidelity.json"
python -B tools/w9_map.py $migration --color-lod 3
~~~

The default conversion writes BC7 mode 6 at both levels. Add `--reference` for the RGBA8 oracles used by both checks above. Use `--no-color-bc7` to bind a reference in the mapping tool or to produce RGBA8 alone in the converter. The mapper follows the manifest by default, including for older migrations. Its `--color-lod` is separate from the distribution mask's `--lod`. The source check uses the resolved runtime's inputs.json, with `--runtime` available for a subset migration. It compares all covered samples against direct FP64 integration of the original RGB16 map and verifies the mask mapping stays fixed. The fidelity check uses Pillow's independent BC7 decoder and checks page CRCs, keys, support and heights before comparing texels.

| Measured field | L2 | L3 |
| --- | ---: | ---: |
| XZ columns | 1,048,576 | 262,144 |
| Supported cells | 1,385,020 | 341,365 |
| Pages | 83,838 | 20,543 |
| RGBA8 bytes with directory and attachment | 26,492,848 | 6,491,628 |
| BC7 bytes with directory and attachment | 10,395,952 | 2,547,372 |
| Mean absolute RGBA8 RGB error vs linear source average | 0.000976 | 0.000978 |
| Mean absolute BC7 RGB error vs RGBA8 | 0.00495 | 0.00438 |
| Maximum absolute BC7 R/G/B error in byte levels | 25 / 16 / 9 | 22 / 13 / 8 |

The RGBA8 reference stayed within 0.001961 per linear channel. On both grids BC7 reduced stored bytes by about 61%, with zero nonzero texels outside support. Its supported alpha is 254, and its 99th-percentile absolute RGB errors reached 8 / 5 / 4 byte levels. BC7 is the runtime default to reduce disk and resident memory. RGBA8 remains the source comparison reference. These measurements describe the offline field, before runtime surface rejection or page residency.
