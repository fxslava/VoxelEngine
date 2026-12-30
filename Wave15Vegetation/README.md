# Wave 15 alpine field collection

Run `git lfs pull --include="Wave15Vegetation/**"` from the repository root to fetch this collection. The [library](library/) contains the nine ready-to-import Distribution Assets and their GPU-baked atlas previews. Open the [comparison with baked atlases](../docs/w15-botany/index.html?bakes=../../Wave15Vegetation/library) locally after downloading.

[Compare the source geometry and mesh LODs](../docs/w15-botany/index.html). Each of the nine specimens has three independently importable OBJ meshes. Keep the same-stem PNG and JSON files alongside the OBJ. The PNG is sRGB with straight alpha and transparent-edge color padding. Use an alpha cutoff of 0.45, double-sided shading and bottom-left OBJ UVs. JSON carries a linear tint weight per position. Higher weights blend toward terrain and painted vegetation colors. Daisy heads and reed plumes have reduced influence. Rock has a constant weight of 0.18.

Coordinates are Y up and distances are metres. The pivot is at ground level. Import scale is 1. In Blender 5.3, append the collection in [Wave15Vegetation.blend](Wave15Vegetation.blend). This library contains 27 meshes with packed textures, UVs and point attributes named Tint. Objects share the origin so any two LODs can be compared in place. Isolate the specimen of interest and toggle its viewport and render visibility. LOD1 and LOD2 start hidden.

| Folder | Source | Height (m) | Source triangles | Mesh LOD0 / 1 / 2 |
| --- | --- | ---: | ---: | ---: |
| ShortGrass | Red fescue | 0.179 | 1,920 | 72 / 16 / 4 |
| TallGrass | Tufted hairgrass | 0.647 | 5,540 | 72 / 16 / 4 |
| Broadleaf | Plantain | 0.202 | 892 | 72 / 16 / 4 |
| FloweringGrass | Reed with seed panicles | 0.690 | 6,741 | 72 / 16 / 4 |
| Wildflower | Oxeye daisies | 0.478 | 4,268 | 72 / 16 / 4 |
| Fern | Male fern | 0.379 | 6,528 | 72 / 16 / 4 |
| Shrub | Young hazel | 0.830 | 30,634 | 72 / 16 / 4 |
| DryGrass | Wood small-reed | 0.504 | 5,668 | 72 / 16 / 4 |
| Rock | Weathered limestone | 0.210 | 5,386 | 136 / 56 / 20 |

## Provenance

The input library under C:/testTripo was read without editing it. The original materials, procedural geometry, botanical references, source atlas, high-resolution PBR textures and wind authoring remain in the source files.

- Six V02 models come from vegetation_library_v1/blender/Forest_Vegetation_Library.blend. They use T_Botanical_BaseColor.png and each model's opaque and masked slots.
- The hazel comes from benchmark_shrub/blender/ForestShrub_Benchmark.blend and Shrub_BaseColorAlpha.png. The source was scaled down for a young shrub.
- Flowering grass and limestone are existing Tripo Smart Mesh Nexus v2 assets from river_mouth/assets/Library.blend. The source model IDs in models.json are 01a2a870-6dea-776c-8489-b2b72d0d1c83 and 01a2a872-316c-7d5c-a269-d8f349068d27 respectively. Both use their original packed color maps. The reed represents a grass with flowering panicles. No newly requested Tripo output is included.

## Preparation and review

The near card layout uses two perpendicular sets of three depth slices. Each folded card has a central rib and three vertical segments. The middle layout has four bent cards. The final mesh is two crossed quads with static orientations. UV insets protect the two-pixel gutters. CPU projections retain a soft directional shading cue and boost alpha coverage to keep thin stems visible after reduction. Camera-facing GPU billboards and their view atlases are separate editor outputs. The rock uses Blender decimation and a fresh six-view UV projection to avoid stretching across source seams. The runtime samples base color and coverage. Additional source material channels and wind rigs stay in the original library.

Use [tools/w15_botany](../tools/w15_botany) to regenerate in a private checkout. Set TEMP and TMP to a private lease directory and create its flora subdirectory. Set W15_ROOT to the checkout path for the Blender process. W15_BOTANY can override the read-only source path. The Python image tools require NumPy, Pillow and SciPy. They ran under Python 3.14 on this workstation.

1. Execute source.py through Blender MCP in a fresh Blender session. It loads selected data blocks, reads packed maps and creates the three limestone reductions.
2. Run cards.py with the checkout as the working directory. It projects the original source geometry and builds the cutout atlases.
3. Execute prepare.py through Blender MCP. It constructs the hand-shaped card topology, terrain tint weights, UVs and clipped materials. Copy the packed Wave15Vegetation.blend library from the temporary flora folder into this directory.
4. Run audit.py from the checkout. It reads all exported OBJ and sidecar files and checks areas, index ranges, UVs, finite positions, ground contact, normal lengths, tint cardinality, cutout coverage and decreasing triangle counts. It regenerates the comparison thumbnails and metadata and writes audit.jpg in the temporary flora folder.

The gallery uses CPU renders from identical orthographic cameras for each source and its LODs. A thin blade can disappear at some angles. Crossed cards can also add apparent density or duplicate a flower head. The comparison exposes these silhouette changes. Add the query parameter bakes pointing to a local editor atlas directory and field pointing to the Mountain gallery to see the separate GPU artifacts. Atlas filenames use the folder name followed by -atlas.png.
