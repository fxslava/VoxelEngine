# Vegetation in the Full lighting path

## Editor review

Open **Grass material** in graphics settings, or select a procedural Grass distribution and expand **Grass tint** in Details. Choose **Full** lighting. **Leaf transmission** controls diffuse backlighting on blades, meshes and cards. **Vegetation probe lighting** toggles the per-fragment reflected-light gather. The sun, moon, sky, point lights and camera lamp remain available. These two shared preview controls are session settings. The Distribution layer owns its terrain influence and voxel tint field. Edit those with **Terrain tint** and **Vegetation Color Brush**, then save the scene.

Use **Lighting** to inspect unlit albedo, normals, direct illumination, shadow visibility and indirect probe flux. For example, select Moonlit night and turn the camera lamp off. Then turn it on near a cave plant. For a backlighting comparison keep the sun behind the plant and move transmission from zero to one. For material transitions compare the same view in normal shaded mode and representation mode 4. Green, amber, blue and pink identify mesh LODs 0, 1, 2 and the billboard.

| Startup option | Meaning |
| --- | --- |
| ISOLITH_GRASS_HDR | 1 uses the new Full path. 0 retains the display-space path. |
| ISOLITH_GRASS_TRANSMISSION | 0–100 percent. Omit for the live slider, initially 38 percent. |
| ISOLITH_GRASS_LIGHT_QUALITY | 0 skips probe gathering, 1 enables it when GI is available. Omit for live editing. |
| ISOLITH_GRASS_MIPS | 1 builds filtered cutout levels. 0 limits HDR sampling to bilinear level zero. |
| ISOLITH_GRASS_MODE | 0 hides geometry, 1–2 inspect roots and signed normals, 3 shades, 4 shows representation and 5 shows blade pool state. |

## Frame order and resource ownership

At the corrected 15.1 checkpoint, the terrain G-buffer, material feedback, shadow and probe work, deferred composition, exposure, bloom, TAA and tone mapping all finished before vegetation. The display pass applied a square root to blades and used a fixed direction for meshes. It could test opaque terrain, but could neither receive its actual illumination nor contribute to exposure or temporal filtering.

Full shaded vegetation now contributes to linear RGBA16F SceneColor during deferred lighting, before exposure metering and bloom, editor overlays, transparency, temporal filtering and final tone mapping. Simplified, the explicit legacy comparison, active volume mask overlays and representation diagnostics retain their lightweight display-space path. The two paths share one set of roots, meshes, fields, blade allocations, feedback and streaming pools. Each frame schedules one vegetation path. The grass compute shaders remain FXC 5.1 and use the existing admission and refresh policies. Only the HDR draw shaders use DXC 6.2.

The depth-tested raster writes linear albedo and positive clip W into RGBA16F, plus octahedrally encoded leaf and support normals into RGBA8. These transient targets cost 12 bytes per render pixel (23.7 MiB at 1920×1080 before resource alignment). Zero W selects the underlying terrain or sky. The fullscreen lighting pass reconstructs the winning leaf position from its pixel, projection jitter, camera basis and W. The frame's probe integration, shadow map, sky and fog resolve once per visible pixel even through many overlapping cutouts. The previous camera matrix and terrain jitter drive the existing RG16F velocity target. The opaque world-position buffer stays intact for terrain feedback, picking and depth diagnostics.

Every layer tests its explicitly interpolated clip W against opaque HiZ level zero with the previous 15 mm tolerance. A private D32 target also resolves vegetation against vegetation independent of append order. In Full mode it matches render resolution. The old path still resolves at display resolution. The projection jitter only offsets raster positions, preserving the placement grid. Material-integrated coverage remains part of the opaque terrain path.

## Shading and filtering

Procedural blade triangles derive their normal from world-position derivatives and bias it toward their supporting surface to approximate curvature. Mesh shading uses authored normals. Crossed and facing cards transform the baked view normal through the local planting frame, including on walls and ceilings. Camera-facing normal orientation makes the leaf two-sided. The signed supporting normal is independent of the facing side and drives visibility offsets.

The [shared environment](w152-environment.md) supplies directional illumination, cascaded terrain shadows, local probe visibility, sky exposure and atmospheric perspective. Scene point lights use the same radius and inverse-distance falloff as terrain with a diffuse two-sided response. The editor lamp is applied after fog and excluded from metering. Distribution paint and terrain influence remain linear before shading. Material texture sampling remains upstream of distant vegetation composition.

On a new asset snapshot the uploader computes a cutout pyramid separate from the [top-down material footprint](w152-footprints.md). Each mip averages the area above the source alpha cutoff, including odd-sized source boundaries. Colors, normals and tint average over occupied area. Bilinear taps clamp to a single view column. Two adjacent levels blend with premultiplied coverage. An interleaved screen threshold resolves fractional area, cycling through eight phases with temporal filtering and remaining stationary without it. Existing deterministic instance thinning and LOD transitions remain unchanged.

The 64 MiB base model allowance is independent of a maximum 24 MiB of optional cutout mips. When the remaining mip allowance runs out, the shader clamps to the last available level. Fenced frames can temporarily hold older asset snapshots. The grass CSV meshBytes column includes the extra allocations and shared mesh scratch. Grass_Render includes placement and raster work. Measure Grass indirect raster, Vegetation mesh and Vegetation billboard separately for shader comparisons. Include Lighting_Pass and frame totals when evaluating receiver cost. Keep screenshot runs separate.

## Checks and limits

Run python -B tools/test_w152_foliage.py for depth, phase and frame-order checks. The distribution executable in tools/w151_check.ps1 also checks an odd-sized alpha matte, two differently colored atlas columns, filtered normal/tint bytes, missing-LOD aliases and a tiny mip budget. For a device-level ceiling check, restrict plants to upward surfaces in a stacked chamber. Compare a lower chamber looking up against the same camera with geometry disabled. Inspect the exterior to confirm the upper floor is actually populated. Repeat with procedural-only and mesh-only assignments. Synthetic checks alone cannot establish device occlusion.

Plants receive terrain shadows and GI. They do not inject additional casters, probe occluders or contact AO. Point lamps have the same unshadowed limitation as the terrain path. The shared transmission value also affects opaque Distribution Assets. Set it to zero for solid specimens. The reconstructed receiver has half-float depth precision and eight bits per octahedral coordinate. Visibility tests retain full depth precision. Velocity tracks the current world point and approximates rotation of facing cards. History rejection still uses the opaque background distance, including the sky case. Fast motion, changing impostor columns and very thin subpixel foliage can retain noise or short trails. Alpha coverage at minification assumes opaque vertex alpha with texture cutout, and mip quantization is eight bits. The first model upload performs CPU filtering and can cost extra time after an asset edit.
