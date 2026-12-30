# Painting vegetation in Wave 15

Choose **Lighting → Full** in Mountain or MountainCaves. Open **Terrain Layers**, **Voxel Fields**, **Details** and **Paint Brushes** from the Window menu if hidden.

## Set up the layer

1. In **Terrain Layers**, add a **Distribution layer** and select it. A selected scalar field or weight field can become the initial density mask. Clear the selection first for an unbound layer.
2. In **Details**, choose **Grass (built-in)** or a Distribution Asset. You can also drag a Distribution Asset from Asset Manager onto the row. Convert imported meshes into Distribution Assets in Asset Manager first.
3. Set the density multiplier. The placement controls combine the layer's scale range and yaw offsets with the asset variations. Slope is measured in degrees from horizontal and elevation in world metres. Terrain tint controls the layer's share of the asset's color inheritance.
4. Choose an existing mask and channel, or click **Create density mask** to create an empty, linearly sampled scalar volume with 25 cm voxels. An assigned mask replaces Mountain suitability. An empty mask therefore clears the layer until you paint. **None** returns to suitability.
5. For independent color, choose an existing RGBA color field or use **Create vegetation color field**. The generated field starts with zero coverage.

The built-in layers share one blade lattice and the Grass material controls. Multiple layers can reference the same field. Such edits affect all consumers of that field and channel. Use a separate scalar field for independent vegetation. The Density brush never normalizes other geological weights. Editing an intentionally shared geological channel directly still changes its stored value.

## Brush controls

Use **Paint density** or the sprout with dots in the toolbar. Paint controls local occupancy from zero to one. **Erase vegetation** suppresses instances even if the mask is inverted or has a nonzero default. **Paint mask** instead opens the raw Voxel Mask Brush, including the diagnostic overlay and erase-to-default behavior.

Use **Paint vegetation color** or the sprout with colored dots. Choose linear RGB and coverage. Erasing removes coverage and reveals the asset and terrain tint. A single distribution row links both its scalar and tint targets. Selecting a field in Voxel Fields finds the matching layer. For shared fields, choose the intended row in Terrain Layers or Paint Brushes.

Both tools keep the viewport in Lit mode and use the shared alpha, spacing, falloff, strength and hardness settings. F, Shift+F and Ctrl+F adjust radius, strength and hardness. Alt temporarily inverts the operation. Keys 1 and 2 select Replace and Erase. P toggles the most recent paint tool.

Undo and redo committed drags using Ctrl+Z and Ctrl+Y over the viewport, or the buttons in Paint Brushes. The field creation buttons have separate history. Undoing creation preserves any authored pages. A scene save records the assignments, placement controls and field edits. Keep the referenced Distribution Assets available when reopening.

## Reproducible editor check

Use a fresh private profile, the mixed sample scene with the paintable wildflower layer, and a ground-level camera. Under the slot benchmark lock, set ISOLITH_SECTION_INPUT_TRACE to a private absolute CSV filename and ISOLITH_VEGETATION_INPUT to 1. Launch the interactive editor with --initial-camera -105.47 32.24 17 .22 3 --exit-after-frame 200. Add --capture-dir with a private output directory on a separate visual pass. The replay uses the previous frame's actual widget bounds, mouse drags and shortcut events. A terrain script takes over interactive input, so leave it unset.

Run py -3.12 -B tools/w15_paint.py input.csv to check field selection, independent revisions, active drag updates, history and response time. Timestamps cover input injection through UI sampling and renderer return on the first frame with an observed field revision. They do not measure display scanout. Compare the following captures with their trace and inspect the same terrain area in each.

| Frames | Expected result |
| --- | --- |
| 39, 52, 66 | Unpainted, ongoing density drag, committed drag |
| 87, 98 | Mid-erase and release |
| 112, 122, 136 | Undo, redo and undo the erase |
| 155, 169 | Ongoing and committed vegetation tint |
| 181, 195 | Undo and redo tint while density is unchanged |
