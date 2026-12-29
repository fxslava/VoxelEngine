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

Include `maskSample.hlsli` followed by `colorSample.hlsli`. Bind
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
