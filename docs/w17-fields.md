# Hybrid Voxel Fields

A hybrid field stores a **frozen height band** and **sparse 3D edits**. The band records a world-space height and channel values at each captured XZ sample. Subsequent edits can add or remove coverage at individual 3D locations, including a cave beneath the original surface. Sculpting the terrain leaves both sets of data in place. A field can be created, inspected and painted before it has a material or vegetation assignment.

## Capture a local band

1. Aim the **center of the viewport** at an upward-facing part of the terrain. Open **Window → Voxel Fields**, choose **+ Hybrid**, then open **Details**. Use **+ New** for an ordinary empty volume.
2. Give the field a unique name. Choose **Meaning**, **GPU format** and **Sampling**. Set **Inside** to the value you want within the band. Choose an appropriate **Default** for empty space. For an exterior coating, use a scalar field with Inside 1 and Default 0. Choose **Color** or **Colormap** for RGB and alpha coverage.
3. Set **Radius (L0)** to 1–16 terrain voxels. Details shows the corresponding radius in metres and the sample spacing. The field uses one quarter of the finest terrain voxel pitch along each axis, equivalent to two finer LOD steps. A 1 m terrain voxel gives a field pitch of 0.25 m.
4. Set **Thickness** in metres. With **Two-sided** off the band extends downward from the sampled heights. With it on, the same depth extends upward as well. **Feather** controls the transition to the default value at the boundaries. These distances are measured along world Y.
5. Select **Capture and create**. Keep the scene unchanged until the field appears. The editor samples the composed terrain, including live procedural geometry, on a worker. A stale scene or unavailable sample cancels publication. A successful capture creates a new field and selects it.

The capture samples a circular patch. At each fine XZ cell center it traces downward from one terrain voxel above the chosen radius relative to the central hit, to the same distance below it. It keeps the first hit when that hit faces upward. Missing samples and ceiling exits leave holes. This bounded operation records a single sheet per column. For a vertical wall, ceiling or another surface sharing the same XZ coordinates, use **Volume paint** or the [3D surface band tool](w17-surface.md) in Terrain Layers.

## Edit and inspect

Right-click the field in **Voxel Fields** and choose **Paint**. Choose a brush operation in **Paint Brushes**. Scalar and multichannel fields support replacement, erasing to default, addition, subtraction, smoothing and fill. A color brush edits straight RGB and coverage. **Erase coverage** reduces alpha. Use **Undo** and **Redo** in Paint Brushes for strokes.

- **Volume paint off** limits ordinary surface stamps to the frozen band. A stroke cannot extend an exterior coating down through newly excavated rock.
- **Volume paint on** lets the same viewport hit place a 3D stamp outside the band. Use a small radius in thin walls. The brush can reach material on the other side. Erase a cave stamp with Volume paint still on.
- **Inspection → Cross Section** exposes a cut through the terrain. Use **Through field** to center the section on the occupied range. **Field only** targets the section plane directly and permits edits in empty space.

Select a field and open **Details → Hybrid storage** to compare frozen XZ tiles with 3D overrides and check depth and feather in metres. The field grid is fixed after capture. Change **Sampling** between nearest and trilinear in Details and press **Apply**. Trilinear filtering can soften the boundary by part of a fine cell. A painted page stores its own values, including explicit erasures that hide the frozen source. Undoing a stroke restores the preceding values. To capture different terrain or change depth, create another hybrid field and reassign its consumers.

## Use a field

| Purpose | Assignment and brush |
| --- | --- |
| Surface coating | In Terrain Layers select a Surface Material, choose the field under **Mask** and choose its channel. Use [**Paint layer**](w17-layer-paint.md). Keep **GBA stores normal** off for ordinary scalar or multichannel fields. |
| Terrain color | Paint a standalone hybrid color field, then choose **Use selected color field** to create a color layer. |
| Vegetation density | On a distribution row select **Density mask**, choose the channel and use **Paint density**. Erasing with the density tool removes vegetation even for an inverted mask. |
| Vegetation tint | On a distribution row choose a color field under **Vegetation color** and use **Paint vegetation color**. Alpha controls how strongly the tint affects the roots. |

A field with **Vegetation** meaning defaults to 0.5 to preserve source density. A **Colormap** defaults to zero alpha. A nonzero default or an inverted mask can deliberately enable a material outside the captured band. Use a zero-default scalar mask without inversion when excavation should expose uncoated geology.

## Save and check

Save the scene under a private name and retain its companion files and referenced assets. Reopen that saved scene, select the field, and check the tile count, 3D edits and layer assignments. A document containing hybrid fields writes a VVF2 field archive. Existing VVF1 volume archives remain readable. Terrain shape edits and field strokes use their own undo histories.

For an excavation check, apply a zero-default scalar band, cut deeper than its lower boundary, and inspect the newly exposed floor. It should show the underlying geology. Paint a small patch on that floor with **Volume paint**, then undo and redo the stroke. Inspect the original band above it in cross section. Reopen the scene after saving to verify both locations independently.
