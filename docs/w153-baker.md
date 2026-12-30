# Vista vegetation asset baker

Open a Distribution Asset from the Asset Browser. **Geometry and billboards** controls the embedded LODs, pivot, planting transform, texture, cutout and camera atlas. In **Vista baker**, turn on Procedural cluster for a repeatable patch or leave it off for a single plant. The [15.2 projection conventions](w152-footprints.md) still apply. Set the patch dimensions, density, seed, yaw and size ranges before choosing the projection resolution and edge padding.

1. Set **AO reach** in metres, intrinsic leaf roughness and the palette capacity. **Rebake** refreshes a private draft. A fresh projection resets the directional profile to defaults. For an externally fitted profile, import the fit after the last geometry or projection change.
2. Use **Top preview** to orbit LOD 0 or its generated patch, inspect individual mip channels, or preview the weighted statistical palette and reflectance. In both AO views dark means blocked. In Ground AO, inspect soil between leaves even where Alpha coverage is black. A swatch tooltip shows covered area and linear RGB.
3. In Reflectance, adjust the light and observation angles independently. The preview evaluates the shader response on a fixed top projection with a white key and 22% ambient. It shows angular response without changing the silhouette. Statistical palette uses smooth local interpolation of weighted colors. Preview soil, light and eye values never enter an asset. The terrain inspector controls scene-level material appearance.
4. **Apply** builds any changed products and publishes under the same URI to all linked distributions. **Revert** restores the last applied document or initial draft. **Undo Apply** and **Redo Apply** exchange one prior published version while this inspector is open. Scene edit history stays separate. Duplicate publishes a fresh identity. Export writes a separate file.

Apply and Rebake can be cancelled during CPU acquisition. The D3D11 readback, supersample reduction and final file replacement are synchronous. Closing the inspector abandons pending work. Export, Duplicate and batch conversion are synchronous. Changing AO reach rebuilds visibility. Roughness edits reuse variance. Palette capacity only refits colors. Profile edits preserve all images. An ordinary read of a version 1 or 2 document remains supported. Its first conversion captures once to obtain supersample variance.

## What is stored

Distribution CBOR v3 keeps the original embedded geometry, camera atlas and footprint. A top projection carries revision 1 of its Vista products. Each mip adds four UNORM8 bytes per texel under `vista`. Red is soil visibility, green is foliage visibility, blue is effective roughness and alpha is normal variance. Color alpha remains the coverage channel. This adds 87,380 bytes at 128² including all smaller levels, plus recipe, profile, palette and CBOR overhead. The independent four-coefficient `response` and weighted linear RGB `palette` arrays live on the footprint.

The capture stores the winning surface in a four-by-four subpixel grid. Normal variance is one minus the length of the coverage-weighted mean unit vector before normalization at **each** mip. Effective roughness is the clamped square root of intrinsic roughness squared plus half this variance. The source mesh lacks roughness, so the intrinsic value is an artist parameter.

The CPU visibility estimator reconstructs height from the orthographic depth range and evaluates a horizontal, cosine-weighted sky integral about local Y. At each receiver it gathers 16 azimuths in each of 14 annuli out to AO reach. A horizontal disk of radius R at height h blocks R²/(R²+h²) of ambient irradiance. Each ring uses the difference of two disks times its filtered projected opacity. Ground receivers use the root plane, including transparent texels. Foliage receivers count only higher neighbors. Coarse ground visibility averages every texel. Leaf visibility averages only covered area. This single-depth approximation misses hidden lower strata, exactly edge-on stems and occluders beyond the patch. Use edge padding when contact would be clipped.

## Palette choice and verification

A five-bit-per-channel histogram keeps unrounded weighted sums. Farthest-point initialization uses the fourth root of bin mass to preserve uncommon colors. Ten area-weighted Lloyd iterations then recover weighted linear centroids. A single-color asset can use fewer entries than its capacity. On the nine saved Wave 15.2 assets, the independent double-precision study gave the following mean of per-asset alpha-weighted nearest-color RMS errors in linear RGB vector length.

| Capture | 4 colors | 8 colors | 16 colors |
|---|---:|---:|---:|
| Individual | .03714 | .02417 | .01681 |
| Twelve-plant cluster | .03418 | .02230 | .01563 |

Eight is the default. Choose sixteen for a diverse plant or flower mixture. These values isolate palette quantization and exclude material filtering, lighting and overlap.

Use the [existing offline batch](w152-footprints.md#offline-batch-and-verification) with a new private output library. Run `python -B tests/w153_baker.py <source-library> <output-library> --study` for JSON measurements, payload checks, mip integrals and palette errors. The study switch also accepts archived v2 output for color comparisons. The standalone C++17 test `tests/w153_vista.cpp` covers the disk integral, exposed ground, recessed leaves, opposing normals, sparse colors and cooperative cancellation. Compile with assertions enabled.

## Outdoor rows and caves

Under **Terrain Layers → Placement and tint**, select **Original exterior only** on each outdoor voxel distribution. The optional scene field is `exterior`. Older scenes and new rows default to unrestricted voxel placement. Leave this clear on deliberate wall, roof and cave plantings. Direct masks already define their own three-dimensional support.

When enabled, the original VVM1 channel-zero density supplies the procedural base within one metre above or below the bilinearly interpolated original height. Only supported columns contribute height. Unsupported taps contribute zero density. Unavailable or invalid reference data leaves the base empty. A painted override still contributes its explicit density at independent underground anchors. The signed slope and elevation limits always apply.

The immutable attachment is sampled once for each newly generated root and retained in the unused fourth component of its voxel normal. Blades, LOD meshes and cards share the result. Changing the reference store invalidates those roots. Local brush edits continue to update admissions independently. This inexpensive gate cannot distinguish two surfaces inside the same two-metre band. It performs no vertical sky or cave exposure query.
