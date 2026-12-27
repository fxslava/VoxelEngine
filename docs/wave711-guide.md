# Modeling with splines in ISOLITH 7.1.1

Extract the evaluation build into a writable folder. Keep each scene beside its matching layers folder and material field. Use **LaunchSplineGallery.cmd** to inspect the examples and **LaunchMountain.cmd** for an unmodified starting point. Use **Save As** before editing a reference scene.

## Explore the gallery

**LaunchSplineGallery.cmd** opens the completed Mountain site. From left to right, the openings are the baked and sculpted **West adit**, **Vault** arch, **Switchback** tunnel, hollow **Aqueduct** and **Karst** cave. The **Causeway** carries an additive deck and subtractive drainage ribbon. Follow **Spillway** down the right slope. Select a child named **/ Path** in World Outliner and press **P**. For the hollow section, edit **Outer casing** or **Clear opening** under **Section / Hollow portal**.

**LaunchMountainCaves.cmd** opens the previous Mountain chamber with its editable formations. **LaunchLongRun.cmd** loads a winding cutter with 161 points spanning 1,600 m along X. In **Compare.html**, drag the divider to compare backends, or choose a before and after view from the menu. **ReplaySplineGallery.cmd** samples density and visits each tunnel. **ReplayLongRun.cmd** moves the middle knot 20 times. Each replay writes local captures.

The capsule icon shows **On** for ready coverage, **Wait** while travel is guarded, **Off** for free flight and **N/A** for unavailable coverage. Right-click it for details. Fresh interactive profiles enable collision. The setting persists across launches. A move or deletion can enclose the camera in solid rock. In that case switch collision off, move to clear space, then enable it again.

## Draw a road

1. Aim down at the hillside. Exit Sculpt and deselect any spline. Click the curved two-dot icon next to **Move** or focus the viewport and press **P**.
2. Keep **Surface** checked. Click the first bend and wait for the ground hit. Click the second point to create a live spline and layer. A click on empty space extends the path. On a miss, the editor uses the **No-hit distance** under **World Outliner → + Add**.
3. In **Details → Spline sweep**, choose **Ribbon** and raise **Thickness** to 2 m. Use **Profile offset** Y to lift it clear of the slope. For a solid embankment try **Trapezoid**, with **Top ratio** set to 0.6. Use **Smooth cubic** for winding roads or clear it for straight runs.
4. Select a dot. Drag a red, green or blue arrow for X, Y or Z. Drag a colored square to stay in its plane or the white center to move across the view. **X** switches between World and Local axes. **V** toggles 0.25 m snapping. For a precise move, enter **Local position**. Shift-click away from the centerline to place the selected points at the cursor. **Surface** controls snapping for placement. Clear it to work in open space and set a distance on the toolbar.
5. Press **Enter** to return to whole-object transforms. In the Outliner select the parent procedural layer and choose **Blend → Smooth Union**. Adjust smoothing to soften the road edges. Layer order increases from earlier to later operations.

## Carve a tunnel

Select the spline itself and press **P**. Choose **Arch** and enter **Width** and **Height** on each point. Switch off **Surface** to lay out underground points. Choose **Subtract** or **Smooth Subtract** on the parent layer. Extend the first and last points through the hillside to expose the openings. The path has flat end caps. A closed path joins the last point to the first.

A circle uses **Radius**. An ellipse uses **Width** and **Height**. Rectangles can have a corner radius. For ribbons, the actual thickness equals the nominal thickness times the point height divided by 6 m, before profile scaling. Thin features may be lost at the current voxel pitch. Increase thickness before baking.

## Edit a cross-section

A selected point is gold. Click the pink **T** to put the same translation gizmo on the cubic tangent endpoint. Click a knot to return to point translation. **Auto tangent** restores automatic interpolation. The cyan **W** and green **H** handles change dimensions. On a circle both are marked **R** and adjust radius. Drag **Roll** horizontally to bank a turn. **Profile angle**, **Profile scale** and **Profile offset** affect the entire path. Point roll and dimensions vary along it.

For a custom section, create a box and a cylinder and combine them with a CSG operator or group. Select the common root, expand **CSG Node**, then enable **Profile only**. Keep the node enabled so its shape is still available as a reference. Select a spline and choose **Custom → Slice source**. Select the root you just made.

The slice starts in the source's local XY plane. Use **Slice origin** and **Slice angles** to cut through the desired part of the assembly. The editor fits the source bounds into the section before applying point dimensions and profile scale. In point mode the active point displays a gold contour, including holes. Check that the plane actually intersects the geometry. A missing, disabled or circular reference gives an empty section. Source trees containing terrain or splines cannot be chosen. More than one spline can reference the same source. Editing it updates all of them.

## Default controls

Change bindings under **Ctrl+, → Splines**. Click the image to focus the viewport. The point commands apply while editing a spline. An active handle drag keeps control of the pointer until release or Escape.

| Gesture | Result |
| --- | --- |
| P or curved toolbar icon | Draw a path or edit the selected spline |
| Left click or drag | Append a point, select a span or drag a handle |
| Ctrl + click a point | Add or remove it from the selection |
| Shift + click a span | Insert a point on the span |
| Shift + click elsewhere | Move the selection to the placement target |
| S | Toggle surface and free placement |
| Delete | Remove selected points, keeping two on open paths and three on loops |
| C | Close or open the path |
| Shift + R | Reverse direction |
| X / V | Toggle Local or World axes / toggle translation snapping |
| Escape during a drag | Restore the starting state and keep editing |
| Enter or Escape while idle | Finish editing and discard an uncommitted first point |
| W, E, R | Switch to whole-object move, rotate or scale |
| F | Frame the selected object |
| Ctrl + D | Duplicate the selected hierarchy |
| Ctrl + Z, Ctrl + Y | Undo or redo |
| Ctrl + S, Ctrl + Shift + S | Save or Save As |
| F6 | Toggle terrain camera collision |

A span click selects both endpoints. Drag the shared gizmo at the selection center to move them together. Local axes follow the rotations in the hierarchy. Distances use world units, including under non-uniform parent scale. Use **Ctrl + click** to remove a point from a multi-selection or use the **Point** slider for a single point. A drag makes one history entry. Numeric edits apply to the active point. A locked spline must be unlocked in the Outliner before editing.

## Bake, sculpt and revisit

Right-click the procedural layer and choose **Bake to Voxel Layer**. Review the estimate and include any required preceding overlapping operations. Leave global intersection masks live. After baking, use **Voxel Layers → Use for sculpting**, enter Sculpt, then reshape the result. Add another live cutter above the bake to continue modeling. Undo strokes in Sculpt before undoing the bake in object mode. To keep a live reference, save a separate scene before baking.

Press **F6** or use the collision icon and check **Terrain Capsule** before entering a tunnel. Wait for coverage after moving a cutter. A pending indicator does not confirm that the new wall can stop the camera.

## Replay the editing check

**ReplaySplineGizmos.cmd** uses the normal viewport input path for placement followed by 21 trials under a rotated, non-uniformly scaled group. It covers axis and plane motion, the free center, snapping, cancellation, scalar grips, a tangent, a shared pivot and a sustained drag. Look for **[SplineGizmo] PASS** after 582 frames. **ReplaySplineEdits.cmd** applies 140 edits to the gallery. These checks use nested collision and leave the source scenes unsaved. Use default bindings and a fresh layout. Each run replaces any captures with the same names. See **CrashReport.md** for native DX12 diagnostics.

Run the editor for either backend with a fixed view and an empty section of air 20 m ahead. The example uses Mountain. Point the scene argument at the extracted scene file. Keep the output directory separate for each backend.

```text
--no-splash --scene assets/scenes/MountainVirtual.scene --headless-camera 92 185 -344 --headless-pitch 0 --headless-size 1280 720 --exercise-splines --capture-dir captures
```

This opt-in run uses the default bindings and sends events to the editor's ImGui queue. It places three points, drags the middle point, checks undo and redo, closes the loop, reverses direction, reopens it, deletes a point and restores it. It finishes after 135 frames without saving the scene. Check the log for **[SplineReplay] PASS** and inspect the scene and UI captures at frames 45, 60, 85, 96, 125 and 135. The logged times measure input injection to renderer return. Display latency requires separate measurement.
