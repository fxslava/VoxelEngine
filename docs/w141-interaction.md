# Wave 14.1 editor interaction

## Choose a target

Click a World Outliner, Sculpt Layers, Terrain Layers or Voxel Fields row to inspect it. Click that row again or click blank outliner space to clear the selection. Ctrl-click still adds or removes world objects. The primary selection follows the last outliner. Selection and inspection leave the authored scene unchanged.

A terrain layer and its mask share one selection. Switch tabs to see the linked row and its Details. If several layers reference a field, select a specific row in Terrain Layers before painting. This identifies the assignment and its channel without changing the stack. A locked assignment or field blocks edits.

Associated fields use the existing Lit view. A standalone field selected in Lit temporarily opens **Selected Voxel Field**. Deselect to return to Lit. The viewport menu and **Selected Voxel Field** checkbox set a manual override. Use **Auto** in Voxel Fields to restore automatic inspection. **Composite Voxel Fields** overlays unrelated fields together and is intended for diagnostics.

## Control the viewport

| Input | Action |
| --- | --- |
| S, W, E, R | Select, move, rotate, scale |
| B | Toggle sculpt |
| P | Toggle paint |
| K | Start or finish spline point editing |
| Shift+P | Activate Placer |
| Right drag with WASD and Q/E | Look and fly |
| Middle drag | Pan |
| F, Shift+F, Ctrl+F | Adjust radius, strength, hardness |
| Left click or Enter | Keep an adjustment |
| Right click or Escape | Cancel an adjustment |
| [ and ], Ctrl+wheel | Step radius |
| Shift+[ and Shift+], Shift+wheel | Step strength |
| Left drag | Draw with the active brush or drag a handle |
| Ctrl+drag or Alt+drag | Temporarily invert a brush |
| Shift+drag | Temporarily smooth |
| Escape during a drag | Cancel the gesture |
| Ctrl+Z, Ctrl+Y | Undo and redo |
| Tab while sculpting | Change between heightfield and voxel brushes |

Select, move, rotate and scale preserve both brush toggles. When both are on, the last activated family receives the next stroke. To switch writers while keeping both enabled, click a tool icon for the desired family. The status bar identifies the writer. Sculpt uses an orange outline and paint uses cyan. Dragging a manipulator takes precedence over starting a stroke. Crossing another handle during a drag keeps the original owner.

With no target, activating a brush looks for an editable layer. Selecting a different world object leaves the brush targets intact. Explicitly deselecting a brush target turns that brush off. Spline editing and Placer are separate contexts. Finish a spline with Enter, Escape or K. Shift+S toggles surface snapping, Ctrl-click toggles points and Shift-click splits a span or moves selected points. Drag the translation gizmo or the individual width, height, tangent and roll handles. Losing focus cancels the active spline drag.

## Paint the visible terrain

Use **Paint mask** in a layer’s Details or select its field and press P. **Standard** stores the paint settings. Keys 1 through 6 select Replace, Erase, Add, Subtract, Smooth and Fill. Color fields expose linear RGB and coverage. Erasing removes the authored contribution. The brush follows the visible surface, including solid cut faces exposed by Cross Section. **Field only** in Inspection allows painting an isolated raw slice through air. In both cases each stamp retains a spherical volume.

During a modal adjustment the resolved hit stays fixed in world coordinates. Move horizontally and hold Shift for fine adjustment. Over sky or before a surface resolves, a schematic ring provides feedback without starting a stroke. The interactive radius spans one to 24 cell pitches. Even at a lattice corner a one-pitch sphere reaches the nearest samples. Spacing is measured in radii. Import grayscale PNGs in Sculpt Brushes to share alphas between families. See [alpha mapping](w131-alpha.md).

On first use the **Isolation Box** opens around the camera focus. A background query looks for terrain at the center and then in the lower half of the viewport. If a valid surface is found, the box centers just below it. A miss leaves a camera-relative box. Dragging a face, editing coordinates or toggling the box prevents a late result from replacing manual bounds. Use **Recenter** to keep dimensions or **Reset box** to initialize again.

## Implementation and verification

The workspace owns a transient primary selection. The scene owns the existing world selection set. The Brush Manager retains independent sculpt and field targets, settings and activation flags. Its state machine routes one captured family and target through press, draw, release and asynchronous completion. Sculpt transactions belong to the terrain journal. Field transactions belong to the field painter. No gesture opens both transactions. The two paths share camera rays, clipped surface sampling, projected subdivision, parameter adjustments, alpha mapping, modifiers and handle rendering.

The spline failure occurred because the viewport skipped manipulation while its capture flag was set. The captured spline now receives every frame through mouse-up, Escape or focus loss. A transform hover alone does not capture the camera.

Run **EditorShortcutTests** for the device-free selection, arbitration, target, adjustment and subdivision checks. The interactive **tools/w13_brush.py** brush case uses the existing editor replay under the slot adapter lock. Its CSV distinguishes the enabled families, the current writer, the field target and the frozen world anchor. **tools/w131_field_input.py** checks linked versus standalone visualization. The spline replay uses the same K shortcut as the editor.
