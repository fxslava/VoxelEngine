# Editing procedural shape parameters

Select an unlocked shape in the viewport or expand its layer in World Outliner and select the child. Click the four-corner rectangle with a gold centre beside Scale. The status bar reads **Parameters**. Hover a grip to see its parameter, then drag. Details shows the live component. Ctrl-click an inspector number for precise input. The grips stay the same size in screen pixels.

| Shape | Handles | Other controls |
|---|---|---|
| Box | Six face squares, twelve cyan edges, eight gold corners, pink rounding diamond, white centre | Shift resizes from the centre. Ctrl preserves proportions. Combine them to scale symmetrically. |
| Sphere and legacy Cave | Six radius grips and centre offset | Radius lives on the shape. Existing legacy blend and order are in Details. |
| Rock | Radius, upper ridge amplitude, lower warp strength | Noise frequency, seed and octave count stay numeric. |
| Cylinder | Radial grips, top and bottom extents, rim rounding, centre | Shift changes both ends. |
| Capsule | Radial grips and both tips, centre | Tips move on local Y. Height is the line segment between cap centres. Rotate the object to orient that line. |
| Cone and Truncated Cone | Two independent radius gauges, top and bottom extents, centre | The short extra length on a gauge keeps a zero-radius end editable. Either radius may reach zero when the opposite end is open. |
| Torus | Ring radius along X, tube radius along Y, centre | The tube stays smaller than the ring. |
| Mesh Solid | Face, edge and corner grips on the local bounds | Shift and Ctrl work as on Box. The mesh asset and source pivot are immutable. Only this instance's scale and position change. |
| Spline | The button opens the existing point editor. Use its axis and plane grips, pink tangent T, radius R or width W and height H, and gold roll grip. | K also enters this tool. Enter finishes it. Use Details for knot coordinates, custom sections, placement and profile options. |

Red, green and blue indicate local X, Y and Z. White centres and corners track the pointer in the view plane. Move a face to adjust a single dimension, or an edge for two. When viewed edge-on, a nearly invisible constraint can lose a degree of freedom. Orbit for another view. Cutters remain editable through their wire cages.

**V** toggles snapping and **X** switches local or world measurement under the default bindings. Dimensions always follow intrinsic shape axes. In World, snap along each transformed axis in world metres. Centre movement snaps along world XYZ. In Local, use object metres. Profile and roll grips use the editor distance and angle steps. A normal drag leaves the opposite face or cap fixed. Ctrl uses the largest relative change for proportional bounds. The centre can move up to the inspector's offset limit.

Release for one undo step. Escape during a drag restores its starting component. Ctrl+Z and Ctrl+Y undo and redo. Click empty space or use Selection to exit, or choose Move, Rotate, Scale, Placer or a brush. Navigation between drags leaves the current selection in place.

## Implementation

The descriptor in `src/editor/panels/parameterHandle.h` identifies the owner UUID, kind, field and local index. The projection freezes the press frame. Axis and plane solves use screen derivatives with perspective correction. Near-parallel plane projections reduce to the better-conditioned axis. The inverse of the full composed affine retains parent rotation, scale and shear. Box size and offset change together. For an off-centre mesh, the local pivot correction is rotated into parent space. No matrix decomposition is required.

`primitiveHandles.h` contains the component mappings and pure edit functions. `ParameterGizmo` owns hit testing, pointer capture and undo. It resolves the current entity on each frame, with no retained ECS pointers. Changes are derived from the press component once per UI frame. Equal estimates are skipped. Release publishes a non-merging component command only for a changed result. The spline adapter shares point, tangent, profile and angular drag arithmetic while retaining knot selection and its existing viewport gizmo.

The production frame tick observes the updated registry. `VirtualGeometryManager::refresh` marks intersecting residents using the changed CSG regions. Later edits replace the dirty entry's required state before dispatch. `Dx12EditorWorld::tick` forwards the bounded regions to material and MeshEdit consumers. Existing residency, collision, brush and geometry grants are unchanged. The gizmo has no regeneration fence, GPU sampling, save or synchronous rebuild call. A preview can therefore precede visible remeshing.

## Reproduction

Use a private development runtime, a fresh private save location and the shared benchmark lock for all device tests. Keep the editor UI visible and disable unrelated input replays. Set `ISOLITH_PARAMETER_PLAYGROUND=1` to add editable example components at frame 25 using the initial camera as a reference. The scene includes a subtractive cylinder, a validated embedded pyramid mesh, and nonuniform rotated transforms. The setup needs room for eleven primitives. Save normally, then clear the variable before opening that save again.

For input qualification set `ISOLITH_PARAMETER_PLAYGROUND=2` and run with `--initial-camera -105.47 45 17 .22 3 --exit-after-frame 390`. Add `--save-scene <private.scene> --save-after 381` to exercise saving. In a **separate visual run**, add `--capture-dir <private-folder>`. Inspect the `.png.ui.png` images at frames 62, 98, 134, 170, 206, 242, 278, 314 and 350. The order is Box, Sphere, Rock, Cylinder, Capsule, Cone, Truncated Cone, Torus and Mesh Solid. Each test selects a fixture, projects an actual grip, injects editor-local mouse input, compares the live component and history depth, then runs undo and redo. Look for nine `[ParameterReplay] PASS` records. The latency log spans input injection to render return. It includes presentation waits and does not measure physical scanout or residency convergence.

For spline coverage clear the playground variable and use the existing `--exercise-spline-gizmos` route separately. Run `NativeVoxelTests.exe --gtest_filter=ParameterHandle.*` for CPU contracts. The automated grips exercise one representative drag per non-spline kind. Manually inspect overlapping handles, modifier combinations, dock transitions, cancellation and continuous camera movement as well.
