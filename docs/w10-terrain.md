# Mountain virtual materials on DX12

## Why Mountain appeared white

The original frozen `Mountain.scene` had a VXLR layer and the registered `Mountain.w6f` field, but no embedded `virtualMaterial` or sibling `Mountain.w6.json`. The editor reads a recipe on scene open. The field alone does not enable the material pass. The separate `src/dxcompute/main.cpp` demo binds the legacy PNG pair. The editor's shell GBuffer writes a neutral 0.5 in the absence of that pair. With no recipe, deferred lighting shaded that neutral surface. The vegetation mask controls distribution independently.

The dedicated recipe selects the original Mountain field, seed 7349, latent L5, 32 components and gain 1. Both the frozen scene and private mask conversion keep the same logical name. The sparse resolver checks out no scene collection. If a new recipe is absent from the primary tree, it reads the committed, size-limited Git blob into the private runtime's `recipes` directory and verifies its bytes. Rerun the resolver and mask conversion after this change. A migration predating the recipe has different input IDs. A local file under the runtime's `assets` directory takes precedence over the map.

## Offline bake and DX12 verification

From the checkout, use a slot-local Python environment with NumPy, Pillow, Numba and CPU torchvision. Use a fresh private destination. The source directory must hold the original SHA-256 verified RGB16 albedo and normal PNGs and the 8193² elevation grid. The input directory stays read-only.

~~~powershell
python -B tools/w6_palette.py "$assets/Mountain_Albedo.png" "$reports/palette"
python -B tools/w6_encode.py $assets "$reports/palette/palette.json" "$reports/latent"
Get-FileHash "$reports/latent/Mountain.w6f"
python -B tools/w6_contract.py
~~~

The workstation rebake produced the exact committed 1,405,220-byte field, SHA-256 `d4b34a5bb4819b303f0114196581ee83847102d1c4e507a9601b45657dacf755`. The verified original can therefore remain mapped. [Encoding](w6-encoding.md) documents the area filters and the palette reconstruction.

The runtime demand pass uses world-position coverage above 1.5 for terrain, independently of mesh cascade. It requests trilinear support at both adjacent material spacings. The material atlas loads surface and volumetric features and dispatches 64 decoded texels per brick. Deferred lighting decodes RGB to linear light before interpolation. A complete coarser footprint can cover a finer miss. Diagnostic view 13 shows incomplete requested support and view 1 exposes unresolved slots. A geometry edit changes which world positions need coverage. The intrinsic volume remains stationary. Source or recipe edits invalidate cached materials.

In a serialized benchmark use `ISOLITH_MATERIAL_DUMP=1` with `tools/w9_run.py --trace` to capture the first decode batch and `materials.csv`. For a direct editor launch the variable must instead contain an absolute output filename. Run the independent source and decoder checks on the same dumps, then inspect the trace's pending requests and overflow separately.

~~~powershell
$dumps = (Get-ChildItem $reports -Filter material.bin -Recurse).FullName
python -B tools/w10_material_check.py $dumps
& "$env:TEMP/w6_compare.exe" $dumps
& "$env:TEMP/w6_eviction.exe" "$assets/scenes/Mountain.w6f"
~~~

Build the two CPU tools from `tests/w6_compare.cpp` and `tests/w6_eviction.cpp` with the [device oracle instructions](w6-oracle.md) before device work. The Python check independently compares every captured surface corner to its original node, including palette reconstruction. The CPU oracle verifies GPU output from the captured inputs. The eviction fixture tests generation tickets, pinning, re-admission, source changes and the full lattice.

| First decode batch | Latent LOD | Decoded LOD | Surface jobs | Decoded samples |
| --- | ---: | --- | ---: | ---: |
| Close ground inspection | 6 | −4 | 243 | 15,552 |
| Eye-height view | 5 | −3 through +1 | 2,048 | 131,072 |
| Elevated inspection | 7 | +2 and +3 | 2,048 | 131,072 |

On the Intel UHD 630 all 17,356 surface corner references matched the verified albedo at FP16 precision. The independent decoder oracle found no failures across 277,696 samples. The maximum difference was one byte level per channel. The CPU fixture passed forced latent and decoded eviction, source reload and stale ticket rejection. These captures cover every material spacing in aggregate. The three traces ended with all requests served and recorded zero feedback overflow. Coverage changes during startup and motion. The first-batch snapshots alone cannot certify later streaming or complete pixel coverage.
