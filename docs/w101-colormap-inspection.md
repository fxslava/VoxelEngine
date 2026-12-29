# Virtual voxel colormap inspection

Open **Terrain → Masks → Display** in the DX12 editor. Color views require a
scene with a VVC1 binding. They work with grass disabled and without a VVM1
vegetation mask. To isolate the terrain in a scripted run, set
`ISOLITH_GRASS_MODE=0` and select the display with `ISOLITH_MASK_MODE`.

| Mode | Display | Interpretation |
|---|---|---|
| 7 | Colormap RGB | Unlit linear RGB encoded with a 1/2.2 display exponent. Pending, absent and detached samples use the scene fallback. |
| 8 | Colormap coverage | Black to white shows zero to full filtered coverage. Blue marks height rejection and orange marks pending pages. |
| 9 | Colormap residency | Teal shows resident support anywhere in the filter footprint, dark marks empty support and orange marks pending pages. |

Pause the pointer over a sculpt hit to see CPU linear RGB and coverage at that
point. The inspector reads the disk-backed CPU cache asynchronously. It can
resolve a sample while its GPU pages are still pending. **Residency** shows
the selected dataset's counters. **Tolerance** limits the vertical distance
from the baked surface for both masks and colors, in metres. After sculpting,
coverage mode distinguishes detached support from empty regions within the
vertical search range.

## Shader interface

Define `COLOR_ATLAS` as the bound Texture2D<float4> and include `maskSample.hlsli` followed by `colorSample.hlsli`. Bind
`colorData` as a byte address buffer and supply `colorBuckets`, `colorStride`,
`colorOrigin`, `colorPitch` and `colorTolerance` for the colormap.

```hlsl
float coverage, dy;
bool missing, attached;
float3 rgb = colorSample(worldPosition, coverage, dy, missing, attached);
```

Use RGB only when `attached` is true. Each bilinear tap checks its own
4³ page and searches the projected Y cell, then one cell below and above.
A pending page sets `missing` and invalidates the sample. Empty support
contributes zero. The height estimate uses occupied taps. The signed
difference `dy` is in metres and meaningful only on supported samples.
Coverage is the bilinear sum of supported alpha before height rejection.
The sampler divides the weighted sum of linear RGB times alpha by coverage.
Scalar vegetation weights keep their original zero contribution from absent
cells and receive no such normalization. Both formats support RGBA8 and BC7
mode 6 payloads.

## BC7 texture residency

The default converter writes BC7 mode 6. Use `--reference` for the
additional RGBA8 copy. The [mapping options](w9-conversion.md) select
mask and color codecs separately. The DX12 color pass checks support
for a BC7_UNORM 2D texture with shader loads. On supporting devices,
the metadata buffer contains the directory and 40 bytes per slot
(8 bytes of support and 32 bytes of height). Each slot has a 16×4
tile in a separate linear BC7_UNORM texture. The four consecutive
4×4 blocks represent XZ slices in increasing Y order. The texture
has 1024 tiles per row. The last row may be partially occupied.

The disk reader, bounded LRU, asynchronous queue, frame upload buffers
and physical texture retain the same 64 encoded bytes per page.
CopyTextureRegion splits runs at source and destination row boundaries.
Texture2D.Load performs format decoding at the requested texel.
The four height-aware taps still cross virtual pages independently.
There is no full-size decompressed texture. A one-page CPU scratch
record can hold either codec. The CPU inspector decodes individual
channels on demand. Scalar masks keep their independent raw-buffer
sampler. On devices without BC7 texture loads, color also uses
the mode-6 shader decoder over compressed pages at a 104-byte stride.
RGBA8 uses an independent 296-byte stride.

For a hardware comparison, capture mode 7 twice using the same fixed
pose and frame with `tools/w9_run.py --trace --shots` in the adapter
lock. Set `ISOLITH_COLORMAP_SOFTWARE=1` for the second run only.
Check `hardware_bc7`, `page_stride`, `atlas_bytes` and `errors` in
colormap.csv. Compare decoded RGB values after all pages arrive.
For memory measurements use `tools/w101_color_residency.py` with
the BC7 and RGBA8 traces and the migration manifest. Device allocation
requirements come from GetResourceAllocationInfo. Upload resources
are listed separately to avoid double counting on unified memory.
