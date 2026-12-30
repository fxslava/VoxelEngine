# Wave 13.1 editor guide

For current shortcuts, selection, brush behavior and inspection controls see [Wave 14.1 editor interaction](w141-interaction.md).

## Editor modes

The persistent viewport toolbar and configurable keyboard commands use one mode controller. **S** selects objects, **W**, **E** and **R** choose Move, Rotate and Scale. **B** restores the last brush and compatible target. A fresh profile starts with Sculpt as the remembered family. Clicking any brush activates it. Use **Escape** to cancel a captured interaction. With no capture, Escape returns to Selection. **Ctrl+Shift+A** clears object selection. A configurable temporary selection command has no default binding.

While the right mouse button controls navigation, WASD and QE belong to the camera. Text entry, numeric edits, dialogs and captured gestures suppress competing shortcuts. Arrow keys and Page Up or Page Down move the surface picker. Spline snapping uses Shift+S. The controller keeps section and isolation handles independent of object transforms. Changing tools preserves the inspection state, visualization and target selections. During brush editing the object gizmo stays hidden.

**Shift+P** selects Placer. Double-click a mesh or a primitive in **Asset Manager** to choose a placement asset. Stamp once or repeat at brush spacing. **Place and Rotate** pins the frame on the first click and commits on the second. Move horizontally between clicks. Escape cancels. See [Placer and local transforms](w131-placer.md).

Choose **Lit**, **Selected Voxel Field** or **Composite Voxel Fields** from the viewport view menu. Clicking the selected field again clears its selection. Cross Section and Isolation Box use geological shading on retained solid faces. For mask-only slices through empty space, use **Field only** in Inspection with a field display enabled. See [field views and cuts](w131-cuts.md).

## Terrain brushes

Choose **Sculpt** from the toolbar. Choose a visible, unlocked row in Sculpt Layers. For a frozen terrain, select Voxel and draw to create the first editable layer. **Tab** changes representation. A deleted or locked target shows a reason in the palette. Choose another layer or create a new one. The selected heightfield, voxel layer and painted field are independent.

Select an editable field in **Voxel Fields**, then a paint tool in the toolbar. **Surface** follows terrain hits, **Free volume** places the brush at a ray depth, and **Cross-section** uses the inspection plane. The isolation box and section controls remain independent. Choose the active channels before painting. For a geological mask, choose **Terrain Layers**, select its row and choose **Paint mask** in Details. The exact field and channel become active. Select **Lit** in the viewport to paint without a field overlay.

| Input in the viewport | Result |
| --- | --- |
| F, Shift+F, Ctrl+F | Adjust radius, strength or hardness. Move horizontally. Hold Shift to fine tune. |
| Enter or left click | Keep a modal adjustment |
| Escape or right click during adjustment | Restore the starting value |
| [ and ], Ctrl+wheel | Decrease or increase radius |
| Shift+[ and Shift+], Shift+wheel | Decrease or increase strength |
| Left drag | Draw with the active brush |
| Shift+drag | Temporarily smooth |
| Ctrl+drag or Alt+drag | Temporarily invert |
| Escape during a stroke | Cancel the stroke |
| Ctrl+Z, Ctrl+Y or Ctrl+Shift+Z | Undo, redo or redo |
| 1 through 6 in paint | Replace, erase, add, subtract, smooth, fill |
| 1 through 8 in sculpt, 9 | Current representation's brush slots, voxel Clay Build |

The existing Sculpt shortcut IDs remain configurable and also drive field gestures. The modal control doubles positive values per 96 horizontal pixels and adds one hardness unit per 200 pixels. Steps use 12 pixels. Paint radius is bounded by the selected field's cell pitch. Strength uses the brush's own units. Hardness sets the full-strength core. Falloff adjusts the edge curve. Spacing is in radii. Import grayscale PNGs from **Sculpt Brushes** and select them in either family's alpha list. Inversion of the alpha and inversion of the brush are separate.

Save settings to the active preset. Old paint settings retain their stored soft-edge width. Missing new settings use a linear falloff exponent, no inversion and a solid mask. Custom masks are restored by profile identifier. Live strokes retain their original masks if a profile changes.

For sculpt and painting masks choose **Brush Local Space** to fit an image across the brush, or **World Space** to repeat the image at a fixed metric scale. [Alpha mapping](w131-alpha.md) explains projection axes, offsets and preset migration.

## Procedural Materials

1. Open **Window → Asset Manager** and choose Geological materials. Open Reddish Granite and duplicate it. Adjust the editable draft in **Procedural Materials**. Each of the four component palettes has its own swatches and relative occurrence weights.
2. Select sphere, cube or plane. Drag to rotate, use the wheel to zoom and right-drag to move the light. Radius changes the sample coordinates. The preview has its own textures and needs no terrain feedback. The first dispatch shades a complete interactive sample. Four more frames refine a stationary draft.
3. Choose **Save Asset** to export the current draft as a portable .isomat, **Revert** to abandon this draft or **Apply to Terrain** to update the embedded asset and all referencing layers. Save the scene to retain applied revisions. A draft can be edited without ever assigning it to the terrain.
4. Open **Terrain Layers** alongside the Outliner and Voxel Fields. Choose the independent default. Add a geological row explicitly. Assign a material to the row with the picker or drag it onto the row. Select a field, channel, inversion and weight in Details. Two or more rows may reference the same material. Use row visibility, ordering and the paint action to inspect the result.
5. The distribution list records separate mask bindings and placement sources. **Virtual Materials** controls terrain shading and streaming, including the P14b and P7a generator choice.

See [material authoring](w131-layers.md) and [asset format and migration](w131-assets.md) for precise file, history and compatibility behavior.

## Architecture

The terrain panel owns one BrushController. Toolbar, palette, inspector shortcuts and viewport resolve one family and a captured target. Activation has an epoch, so reselecting a tool can recover from a hidden import tab. Pending picks, a lost target and a navigation gap have distinct handling. The backends keep their own surface samplers and transactions. They share adjustment, preview, history routing and cancellation. The reserved material and distribution families have no separate activation flags.

The geological stack is per terrain document. The current editor exposes one terrain per document. The render thread tracks the document identity and a monotonically increasing material revision, including undo and redo. Stock assignments retain the original shader path. Authored assignments combine parameter contributions before one geological evaluation. Discrete mineral selection uses the same site's random sample to choose an assignment and a mineral. The four stock masks use the existing packed lanes. Additional fields use sparse per-field tables shared across assignments.

Edits to a shared asset invalidate the union of its mask regions. The CPU bounds populated octants conservatively. A fallback or inverted coverage change can require refreshing the whole visible surface. This keeps edits out of the geometry pipeline. Switching generator invalidates incompatible cached pages. The preview has its own sample texture, lighting pass and controls. The 600 µs production setting is a scheduling target and does not guarantee a hardware execution time.

See [Clay Buildup](architecture/15-clay-and-masks.md), [page publication](w13-page-invalidation.md) and [terrain contact](w13-physics.md) for algorithm and validation details.
