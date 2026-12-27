# Mountain modeling in ISOLITH 7.1

Extract either ZIP to a writable directory. Keep the scene, its matching layers directory and the material field together. LaunchMountain.cmd starts the imported Mountain at the cave site. LaunchGallery.cmd starts inside the finished chamber in Section.scene. Portable forces CUDA and DX12 forces Direct3D compute. Use Save As to keep a clean reference.

## Five-minute check

1. Open Mountain and aim the centre of the viewport at the cliff. In World Outliner, use **+ Add → Sphere**. The centre snaps to the nearest surface. The **No-hit distance** in the menu sets the fallback in metres.
2. Select the new procedural layer above the sphere and set **Blend → Subtract** in Details. Set the child radius to 13 m. Use **W**, **E**, **R** for translation, rotation and scale. **X** switches local and world axes. Move the cut and confirm the old wall returns.
3. Right-click the shape or its layer and choose **Bake to Voxel Layer**. Confirm the estimate. The cut stays, its live source disappears and an editable layer appears on the **Voxel Layers** tab. Undo and redo once. Hide and show that layer to check the original cliff.
4. Subtract another sphere and a cylinder. The reference cylinder is centred at (92, 162, −241), has radius 5.5 m and height 126 m, and rotates 90° around X. Move it sideways and delete it. The first opening stays. For an enclosed test, move a 10 m sphere to (92, 162, −262) and fly into the cavity.
5. Turn off sculpt mode to select a live surface with a click. Shift-click cycles overlapping shapes, including cutters. Ctrl-click toggles members. Edit these bindings under **Keyboard shortcuts → Modeling** (Ctrl+,). Select multiple shapes and use **Group**. Drag layers or groups onto another group. Use **Unparent to Root** to detach.
6. In Gallery, find **Excavation and formations** in Voxel Layers. **Use for sculpting** targets that baked layer. Add a small mound on the floor, then smooth it. Exit sculpt mode. Move **Side alcove** or rotate **Young formations** in World Outliner. Add a cone and use **Swap ends** to hang it from the ceiling. Truncated cones expose both radii.
7. Save As, close the editor and reopen the saved scene. Move a live cutter and check that the sculpted floor remains. To use the other edition, copy the saved scene, snapshot and referenced material field with the same relative paths.

## Automated checks

ReplayGate.cmd, ReplayGallery.cmd and ReplayMixed.cmd run deterministic editing sequences, write frames under captures and log samples in logs/engine.log. Each replay opens a fresh scene. Copy captures aside between runs. The gallery replay rebuilds the construction from the imported heightfield. The separate comparison page includes original frozen Mountain captures. Drag its divider or focus it and use the arrow keys.

Larger layer orders apply later within each section. A bake may require earlier overlapping operations. Select those together or keep the dependent operation live. Global intersection masks must remain live. A large bake can pause the editor during commit. Undo later sculpt strokes in sculpt mode before undoing a bake. Undo history is session-local.
