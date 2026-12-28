# Inspecting virtual voxel masks in the DX12 editor

Open a migrated Mountain scene and select **Sculpt** in the viewport toolbar. In the **Masks** tab select **1.R Vegetation**, then **Green overlay**. The first line shows the mask LOD, voxel pitch, encoding and total number of stored chunks. Hover over it for the file and world origin. Channel labels combine a one-based group number with the RGBA component. Each component is an independent scalar. The chooser also exposes unnamed components for debugging.

The selected brush stays active on this tab. Hover without clicking to inspect a point. Drag to edit terrain. The display selection remains active when switching to **Brushes** or leaving Sculpt. Choose **Off** to return to the normal view. These controls affect the current editor session and do not write into the baked mask.

| Display | What to look for |
| --- | --- |
| Off | The renderer skips the overlay. The open inspector can still query the CPU dataset. |
| Grayscale | Black is zero, white is one. An unavailable sample is black until its required pages arrive. |
| Green overlay | Green opacity increases with the selected weight. Zero leaves the terrain color unchanged. |
| Chunk boundaries | Yellow lines mark 4 × 4 × 4 mask chunks. The tint shows residency. |
| Residency | Teal means resident, orange means indexed but unavailable, and dark means absent from the sparse index. |
| Surface intersection | Within sampled support, green means attached, red above tolerance and blue below tolerance. Orange indicates unavailable pages and dark indicates no support. Free volumes show supported positions in green. |
| Coverage | The red to green gradient measures the fraction of interpolation support. Blue adds the selected weight after attachment. Orange means unavailable and dark means no support. |

## Inspect an edit

1. Find a high-weight area using **Grayscale**. Pause the pointer on the surface until **Sculpt hit** reports the signed XYZ chunk and CPU weight. This asynchronous probe reads the persistent dataset independently of GPU residency. It affects CPU cache statistics.
2. Select **Surface intersection**. For a height-attached dataset, **Tolerance** limits the vertical separation in metres from the interpolated baked height. Increasing tolerance cannot extend the sparse search beyond the supported cells and their immediate vertical neighbours.
3. Raise or excavate the terrain. A displaced hit beyond tolerance loses its weight. A sufficiently deep excavation leaves support entirely. Switch to **Grayscale** to distinguish weight from geometric attachment. Use the existing **Undo** and **Redo** actions to compare the same area.
4. Check **Residency** before interpreting a zero. The bar counts resident slots and pool capacity for the active group. GPU bytes include the physical pool and directory. RAM counts the CPU index and bounded page cache. Hover over RAM for the split. Misses count requested pages, independent of pixel count. Switching groups or disabling the overlay retires the active group pool.
