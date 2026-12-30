# Voxel field views and geological inspection

Open the view menu in the top left of the viewport.

* **Lit** clears the field overlay. Select an editable field and use a paint tool to see its effect on the terrain directly. The paint target survives changes of view.
* **Selected Voxel Field** shows the selected visible field. Use the channel picker and opacity slider in Voxel Fields. Automatic chooses grayscale for a scalar field and RGB for multiple channels.
* **Composite Voxel Fields** draws visible fields in library order. Transparent or default cells reveal the image beneath. Scalar opacity follows the deviation from the field fallback. RGB fields use their stored coverage. Changing the paint target keeps this order intact.

Click the selected row again or right-click and choose **Deselect** to clear the target. Choosing a field, selecting a layer's painting action, switching tools or changing a brush leaves the current view intact. The Voxel Fields panel also offers **Return to Lit**. Section and isolation handles remain independent. Under **Inspection**, **Field only** shows an unclipped diagnostic slice through air and solids when field visualization is active. Clear that checkbox for a solid cross-section.

## Exposure and sampling

Vista includes crossing solid pages even if they have no ordinary surface triangles. The selected cover supplies existing density bytes for section orientations X, Y and Z and the six isolation boundaries. Inverting the box reverses each retained side and its corresponding normal. The section pixel shader tests the other boundaries and classifies occupancy against the marching cubes triangles before emitting a cap. A cavity contributes nothing at that point. A surface visible through a cavity can still receive lighting.

The depth-tested solid marker (1.25) enters the current PageID feedback set and the procedural material path. A closed inverted-box face survives the PageID test because the section shader already handled the other cuts. Neither grass nor the ordinary mesh-owner diagnostic treats the cap as a shell. The same eligibility test drives screen footprint derivatives, compact and direct material feedback, optional coverage diagnostics and lighting.

The geological resolver samples at the point on the plane. It uses the same discrete minerals, mask weights, fallback asset, coarser published ancestors and AO as the rest of the terrain. The relief gradient is projected into the plane's tangent space. Cold footprints may appear coarse or use the standard transient fallback until a complete level becomes resident. Disabling procedural materials retains the diagnostic cap. No inspection command writes to the density store.

## Focused regression

Run the following separately in the leased integration checkout. The first is CPU only. Both editor commands need the adapter lock and fresh private output directories. Append `--verify-only` to recheck captured data without launching the editor.

```powershell
py -3.12 -B tools/test_w111_cap.py
py -3.12 -B tools/w131_cuts.py ../reports/cuts
py -3.12 -B tools/w131_field_input.py ../reports/fieldinput
```

The cuts route uses fixed headless camera poses and diagnostic views around Mountain. It records lit sections, AO, geological weights and normal samples toward each face of a solid box and inside its inverse. The audit checks PageID validity, active material requests, per-face normal colors, visible variation and residency. The field replay sends ImGui clicks to the actual field row, view combo, inspection controls and paint tool. It records the target, visualization, editor mode and stroke revisions in `input.csv`.
