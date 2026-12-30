# Wave 13 editor guide

## Editor modes

The persistent viewport toolbar and configurable keyboard commands use one mode controller. **S** selects objects, **W**, **E** and **R** choose Move, Rotate and Scale. **B** restores the last brush and compatible target. A fresh profile starts with Sculpt as the remembered family. Clicking any brush activates it. Use **Escape** to cancel a captured interaction. With no capture, Escape returns to Selection. **Ctrl+Shift+A** clears object selection. A configurable temporary selection command has no default binding.

While the right mouse button controls navigation, WASD and QE belong to the camera. Text entry, numeric edits, dialogs and captured gestures suppress competing shortcuts. Arrow keys and Page Up or Page Down move the surface picker. Spline snapping uses Shift+S. The controller keeps section and isolation handles independent of object transforms. Changing tools preserves the inspection state, visualization and target selections. During brush editing the object gizmo stays hidden.

## Terrain brushes

Choose **Sculpt** from the toolbar. Choose a visible, unlocked row in Sculpt Layers. For a frozen terrain, select Voxel and draw to create the first editable layer. **Tab** changes representation. A deleted or locked target shows a reason in the palette. Choose another layer or create a new one. The selected heightfield, voxel layer and painted field are independent.

Select an editable field in **Voxel Fields**, then a paint tool in the toolbar. **Surface** follows terrain hits, **Free volume** places the brush at a ray depth, and **Cross-section** uses the inspection plane. The isolation box and section controls remain independent. Choose the active channels before painting. For a material mask, use the layer's paint action to select its exact field and channel and turn off the diagnostic overlay.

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

## Procedural Materials

1. Open **Window → Procedural Materials**. Select Reddish Granite and choose Duplicate. Give the asset a new name. Save and Load use portable versioned `.isomat` files. Loading an asset whose ID is already in the scene creates a copy.
2. Drag the sample to rotate it. Right-drag to move the light. Adjust the sample radius to inspect different scales. Preview regeneration takes twelve visible render frames and then reuses the sample for lighting and rotation.
3. Set fractures to 1.85, stratification to 1.50 and sediment to 0.35. Values are multipliers relative to the accepted preset. Reset one property or restore the preset. The palette tab selects a shared geological palette for each component and adjusts the relative likelihood of its first mineral. Octaves remain global.
4. In Layers, select a default and add the same asset to the ridge and talus masks. Name, order, enable, invert or reweight each row. Overlapping weights are normalized above unit coverage. Unclaimed coverage uses the default even when the terrain has no fields. Reordering affects discrete mineral selection. Disable or remove all rows to see the default alone.
5. Use the row's paint control and draw in the viewport. Return to the material tab to inspect the result. Live preview publishes a complete slider gesture on release. Turn it off to compare a draft in the sample before applying it to the terrain. Apply pending changes before saving a scene. Undo and redo operate on the material stack when the material panel or its Details inspector has focus.
6. Switch the generator between P14b and P7a. Save the scene to a private path and reopen it. The generator is a runtime choice. The saved scene embeds a single copy of each asset, stable references and assignments. A scene can also import relative asset references. Older scenes migrate on opening without rewriting the original files.

## Architecture

The terrain panel owns one BrushController. Toolbar, palette, inspector shortcuts and viewport resolve one family and a captured target. Activation has an epoch, so reselecting a tool can recover from a hidden import tab. Pending picks, a lost target and a navigation gap have distinct handling. The backends keep their own surface samplers and transactions. They share adjustment, preview, history routing and cancellation. The reserved material and distribution families have no separate activation flags.

The geological stack is per terrain document. The current editor exposes one terrain per document. The render thread tracks the document identity and a monotonically increasing material revision, including undo and redo. Stock assignments retain the original shader path. Authored assignments combine parameter contributions before one geological evaluation. Discrete mineral selection uses the same site's random sample to choose an assignment and a mineral. The four stock masks use the existing packed lanes. Additional fields use sparse per-field tables shared across assignments.

Edits to a shared asset invalidate the union of its mask regions. The CPU bounds populated octants conservatively. A fallback or inverted coverage change can require refreshing the whole visible surface. This keeps edits out of the geometry pipeline. Switching generator invalidates incompatible cached pages. The preview has its own sample texture, lighting pass and controls. The 600 µs production setting is a scheduling target and does not guarantee a hardware execution time.

See [Clay Buildup](architecture/15-clay-and-masks.md), [page publication](w13-page-invalidation.md) and [terrain contact](w13-physics.md) for algorithm and validation details.
