# Wave 11.2 editor workspace

## First session

Open Mountain for the painted formations or MountainCaves for the cave approach. The formation study is authored with brush paths on load and starts with a cut at Z 19.53 m. Use **File → Save Scene As** for an independent scene. Keep the saved scene, layers and sidecars together. The portable builds include their own editor and relative launcher. Development launches use the adapter lease.

The row above the entire dock space contains file actions, Move, Rotate, Scale, Inspect and two brush groups. Orange identifies sculpt brushes. Teal identifies field operations and inspection toggles. Hover for names and current key bindings. Narrow windows drop group labels and support horizontal scrolling. The local/world switch and snapping remain with the viewport.

1. Choose a layer in **Sculpt Layers**, or create a new voxel layer. Choose a sculpt tile to edit it. The left **Sculpt Brushes** tab holds representation, presets, falloff, spacing, projection and tool-specific options. See [sculpt layer transactions](w112-sculpt-layers.md).
2. Select a row in **Voxel Fields**. If the scene has none, use **+ New**, configure **Details**, then choose **Create**. Select a teal paint button. In **Paint Brushes**, pick Surface, Free volume at a ray depth or Cross-section at the cut. For a section use **Enable Cross Section** if needed. The spherical kernel can extend through a visible boundary. Use **Show 3D brush extent** to see its reach.
3. Choose Detail, Standard or Broad to recall a paint preset. **Save preset** replaces that slot. Current settings also survive restart. Check the channel mask and the active target in the status bar before painting.
4. Use **Cross Section** or **Isolation Box** during either operation. The **Inspection** tab can stay closed while clipping remains active. A cyan arrow moves the plane. Face handles resize the box. Both cuts can be enabled together. See [handle controls, picking and world bounds](w112-isolation-controls.md) and [rendering and residency](w112-isolation-rendering.md).
5. Use **Window** to show hidden tabs, toggle toolbar labels or **Reset Layout**. Drag a tab out to float it, or drag its title onto a docking target. Selecting a brush reopens its settings at the remembered position. A layout reset rebuilds the split tree and default panel set while keeping brush values.

**Field only** in Inspection samples the raw plane through air and occluders and turns off terrain section clipping. The box predicate still applies.

**Field Solo** in Voxel Fields composites the selected field alone. With it off, visible fields are composited with the selected field last. Its effect is independent of geometry, terrain residency and inspection bounds.

## Default input bindings

| Context | Input | Result |
|---|---|---|
| Viewport | B | Activate sculpt |
| Sculpt | Tab, 1–8, 9 | Change representation, select a brush, or choose voxel Clay Build |
| Sculpt | F, Shift+F, Ctrl+F | Adjust radius, strength or hardness |
| Paint | 1–6 | Replace, erase, add, subtract, smooth or fill |
| Brush | Left drag, Shift+left drag, Ctrl or Alt+left drag | Stroke, temporary smooth or inverse operation |
| Brush | [ and ], Shift with brackets | Radius and strength |
| Brush | Ctrl+wheel, Shift+wheel | Radius and strength |
| Editing | Esc | Cancel the current interaction |
| Editing | Ctrl+Z, Ctrl+Y or Ctrl+Shift+Z | Undo or redo in the active history |

A captured stroke owns its target. Finish it or cancel before changing tools. Disabled controls protect in-flight file and journal operations. A locked, hidden or removed target blocks the stroke. Show and unlock it or explicitly choose a compatible replacement. Deleting a field requires confirmation and is outside field stroke history.

## State ownership

* ViewportPanel owns the active mode. Toolbar, keyboard and palette actions converge there. Workspace manages tab requests, focus and the Details subject. Selecting a tab uses the tab bar's selection request so it need not take keyboard focus.
* SculptPalette maintains a bank per representation and tool. FieldPanel keeps a separate current brush and three paint presets. SculptTargets resolves journal IDs. Field editing uses the active document's selected field ID. Switching families leaves the other target in place. New documents resolve initial compatible choices. Explicitly invalidated selections stay blocked.
* Details dispatches one inspector for the current object, sculpt layer or field. A field draft stages changes until Apply. Meaning constrains storage format and channels. Populated grids retain origin, resolution and LOD. Runtime precision changes require explicit confirmation. Residency reports distinguish GPU, RAM and disk budgets and usage.
* The inspection state holds the section and box independently of painting. Clip changes never write density or fields. Camera, picking and delayed page feedback consume the retained region. WorldBounds can be copied without render resources. A future consumer would supply its own LOD.
* The existing editorLayoutDx12.ini stores dock nodes and window positions. The Isolith workspace section stores panel flags, toolbar labels and both brush banks. The older layout retains its split tree. Missing tabs prefer existing dock nodes. A separate sculpt preset profile continues to store named settings and alphas. Scene serialization is unchanged.

See [qualification](w112-qualification.md) for the measured limits and test procedure.
