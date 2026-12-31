# Paint terrain materials in Lit

1. In **Terrain Layers** select **Surface / rock** on the [Hybrid Mountain fixture](w17-surface.md#mountain-fixture), or choose another surface layer with an assigned graph and mask. Enable the layer, give it positive weight and unlock both the layer and its visible field.
2. In **Details** click **Paint layer**. Alternatively, activate **Terrain Layer Brush** in the viewport toolbar and choose the target in **Paint Brushes → Surface materials**. The target resolves to the row's field and assigned channel. The viewport stays in **Lit**.
3. Choose **Paint / Replace** and drag over the coated area. Adjust **Weight**, **Radius** and **Strength**. The graph combines the edited coverage with the other active inputs, so the visible result also depends on their height blend and the row's weight.
4. Choose **Erase coating** to remove that layer's coverage, even on an inverted assignment. Erasing one layer leaves independent layers intact. Removing all coatings reveals the geology. Use **Undo** and **Redo** in Paint Brushes for whole strokes.
5. Release the pointer and select another material in Terrain Layers or the target picker. The same brush stays active. Its radius is limited to 1–24 cells at the new target's pitch. Shared field channels affect every assignment that reads them. Assign separate fields or channels for independent painting.

**Inspect mask** in Paint Brushes temporarily shows the underlying channel. Clear it to see the material again. Selecting another layer also clears inspection. The **Voxel Mask Brush** automatically shows the raw field and erases to its storage default. On inverted layers, that default can represent full coverage.

Surface painting on a [hybrid field](w17-fields.md) respects its frozen band. Enable **Volume paint** to coat a cave or excavated wall outside it. Surface channels are edited independently of geological weight normalization. Save the scene under a private name to retain the edited field and layer links.

## What updates during a stroke

Each changed stamp publishes a field edit. The existing surface upload path picks up these changes during rendering and invalidates affected regions, including the sampling border. BrushFirst schedules visible dirty pages against the material budget. The display can lag the input while those pages regenerate. Undo and redo publish edits through the same path.

## Focused input replay

Use a private Mountain fixture with distinct soil and rock fields, a fresh workspace and the camera centered on the coating. Run the editor under the slot benchmark lock. Set `ISOLITH_COATING=1`, `ISOLITH_FIXED_REPLAY=1`, `ISOLITH_SURFACE_PAINT_INPUT=1`, `ISOLITH_SECTION_INPUT_TRACE=<input.csv>`, `ISOLITH_MATERIAL_TRACE=<materials.csv>` and `ISOLITH_REPLAY_LAYOUT=<private.ini>`. Leave other input replays disabled. Optionally set `ISOLITH_SURFACE_PAINT_START` to a warmup frame count. Use `--exit-after-frame` with that count plus 240.

The replay sends pointer and keyboard events through the editor. It uses the toolbar, target combo, viewport, shortcuts and inspection checkbox. Read the input CSV by **step**, which excludes the warmup.

| Step | Expected observation |
| --- | --- |
| 50 | Terrain tool 1 has the second field selected. Target, assignment and channel mask agree. View and visualization are both 0. |
| 55–70, 92–107 | The Rock replace and erase drags each begin a stroke. The second field changes during each stroke. |
| 80, 115, 130, 144 | The second field's override hash changes after erase. Undo restores the paint hash and redo restores the erase hash. |
| 164, 190 | Soil becomes the target. Erase remains selected with the same brush settings. The first field changes, the second stays fixed. |
| 201, 218, 233 | Explicit inspection shows visualization 1. Clearing it restores 0. Voxel Mask Brush switches to tool 0 with visualization 1. |

Check that the material trace shows the graph active and brush edits reaching `edit_regions`, `edit_jobs` and `visible_refreshed`. Allow for buffered GPU measurements. Compare the Lit viewport during paint and erase. Field hashes check edited data independently of the rendered result. The replay reads changed CPU override pages to produce these hashes, so use a separate run for timing.
