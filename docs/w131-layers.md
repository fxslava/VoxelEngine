# Authoring geological materials

Open **Window > Asset Manager**. Filter by type, search by name, double-click a thumbnail to open it. Embedded geological thumbnails show four rows of mineral colors weighted by occurrence. The browser combines editable local files, verified read-only development inputs, the current scene library and **Technical Assets**, including all nine CSG primitives. Meshes and primitives open Placer. Use Open to include an external file in the current session. Project files under assets return on rescan. Existing surface materials use .mat, geological assets use .isomat.

## Draft and publication

Open **Procedural Materials** by double-clicking a geological asset. New, Load or Duplicate adds an independent scene asset. Each has a draft that survives switching selections until the document changes. Tune parameters and colors on the standalone GPU sample. Open Palette, expand a component, click a swatch for the color picker, and drag the adjacent weight. The percentage shows its share among minerals in that component. A zero weight excludes a mineral. Each component requires one to sixteen entries and a positive total. Picker values are sRGB, stored colors are linear.

* **Apply to Terrain** publishes the selected draft to the scene and all referencing layers in one history step.
* **Revert** restores the last published version of this asset.
* **Save Asset** writes the draft to a portable file. Saving a scene uses published versions only. Apply or export drafts before changing scenes.
* **Virtual Materials** contains generator selection, octave limit, tiling and global shading. Material settings are independent of these technical choices.

## Terrain Layers

Open **Window > Terrain Layers** beside Voxel Fields. Choose the independent default at the top. Add up to eight geological layers explicitly. Select a row to edit its name, material, mask, channel, inversion and weight in Details. Drag an asset onto an existing row, default, or material combo to replace that reference. An unbound mask contributes nothing. **Paint mask** activates the matching field channel. The row checkbox toggles visibility. Use Up, Down and Remove in Details. Layer edits commit at the end of a gesture without applying any material draft. With the panel or its inspector focused, Ctrl+Z and Ctrl+Y traverse published changes.

Distribution layers retain a mask and optional mesh or primitive URI for vegetation or later distribution systems. Their authoring records stay separate from geological coverage. They do not spawn objects automatically. Existing grass rendering keeps its own bindings.

## Focused replay

Under the adapter lock, run the existing Wave 13 material demo script with fresh preferences. It exercises New, Duplicate, two masks, painting, edits, shape changes, history and reload. For a separate repeatability run, set ISOLITH_MATERIAL_STRESS to the desired cycle count, up to 2000, without the demo flag. Allow at least 45 + 8 times the count in editor frames after loading. Each cycle adjusts sliders and mineral color through the draft model for eight frames, publishes once, and checks that no earlier revision was emitted. Every fifth cycle also undoes and redoes the edit. Review each MaterialStress log line and verify the last cycle number. These scripted edits drive panel commands, not physical mouse events.
