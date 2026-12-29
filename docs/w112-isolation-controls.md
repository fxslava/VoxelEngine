# Wave 11.2 isolation controls and picking

## Inspect a region

Click **Isolation Box** on the editor toolbar. On first use the box starts at the camera focus, clamped to 2–24 m from the eye. Each initial side is 41% of that distance. Fly around the volume or through its faces. Its coordinates stay fixed in world space.

* Hover a face dot to see its axis, sign and coordinate. White edges outline that face. Drag along the indicated axis. Amber marks the captured face. The opposite face stays put. Press **Esc** during a drag to restore the starting bounds.
* Looking along a normal, drag vertically to change depth. When two handles overlap, a leader connects the displaced control to the face center. A face behind the eye can still be adjusted numerically.
* In **Inspection**, drag **Min**, **Max** or **Size**. Ctrl-click a number for exact entry in metres. Changing size holds the corresponding minimum fixed. Each dimension is bounded below by 2 cm or one representable interval at the edited coordinate.
* **Keep outside** cuts out the interior. **Recenter** moves the same size box to the current camera focus. **Reset box** restores the initial dimensions, center and interior retention. Disable and re-enable to reuse the current box in the same scene.
* **Cross Section** can also be active. A drag belongs to one control or brush for the gesture. Closing a field outliner does not disable either spatial control.

## Pick the visible surface

A queued edit or object query copies the inspection settings on the editor thread. The private sampler intersects the normalized world ray with the retained half-space and box slabs. Inverted bounds can leave two ordered intervals. Missing near-side data returns a pending result before the second interval can be considered. A complete miss outside the bounds does not read terrain.

Each interval starts and ends at the original ray's metric distances. Only a clipping boundary can generate an additional cap hit. Solid cells produce the face normal and air cells stay open. Mixed cells use the Marching Cubes triangle table, interpolated vertices and an oriented segment to the corner most distant from the threshold. This matches the classification used to render the interior. Picking samples the editable finest grid. Distant coarse display geometry may differ slightly.

Sculpt interpolation retraces intermediate rays with the same clip snapshot. A gap through an inverted box interrupts interpolation. Field surface picks can hit an exposed cap. Free-volume and plane targets check the brush center against the retained region. As in Wave 11.1 the spherical kernel can extend past a clipping plane. Clipping alone never writes samples.

## Bounds for future consumers

The six coordinates live in `core::fields::WorldBounds` as lower and upper XYZ points in metres. Copy `core::fields::overlay().box.bounds` after a valid box has been placed. The box's `enabled` and `inverted` display states are independent of these coordinates. The bounds have no camera, mesh handle, residency dependency or LOD. Future geometry consumers must supply their own requested LOD alongside the copied bounds. No extraction or export operation is implemented.

## Reproduce the checks

After a Release build and verified Mountain bindings, run `NativeVoxelTests.exe` with `--gtest_filter=VirtualVoxelStroke.Inspection*:VirtualVoxelStroke.SectionAndBox*`. Under the registered adapter benchmark lock run `py -3.12 -B tools/w112_box_input.py <fresh-report-directory>` from the integration checkout. The replay uses the editor input queue. It clicks the toolbar, captures and expands each of the six handles, inverts the box, moves the camera and disables clipping. The checker verifies the other five coordinates, camera and field revisions at every captured frame. Recheck existing CSVs by appending `--check-only`. This does not measure physical pointer latency.
