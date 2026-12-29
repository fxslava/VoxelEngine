# Sculpt Layers

Open **Window → Sculpt Layers**. Select a row to inspect the layer and target it for the corresponding sculpt representation. Right-click **Use for sculpting** to activate the brush as well. Choosing a sculpt target during field painting keeps the paint tool and its field active. The orange row identifies the current sculpt target. A frozen source is inspectable and cannot own a stroke. Its scene-level visibility, order and name remain editable.

**+ New** reserves a top voxel layer. Its first committed stroke creates the pages. **Duplicate** copies every stored level to a new top layer without switching the current editing target. **Delete** requires confirmation. Use Undo and Redo in Sculpt mode for these terrain transactions. Visibility, lock state, naming and order live in the scene's existing layer settings. Press Enter to apply name or order changes in **Details**. Storage statistics are snapshots. Refresh them from Details after loading or evicting cached pages.

## Target resolution

The terrain panel keeps separate heightfield and voxel targets for the current editing journal. On a new document each representation initially chooses its highest visible unlocked compatible layer. An empty voxel stack can start on a pending layer. A heightfield needs an import or projection. With no compatible heightfield, use Tab to switch to Voxel. The brush preset carries no layer identity or composition order.

The panel revalidates the selected ID after a journal generation or settings revision changes. A hidden, locked, removed or incompatible target blocks input until the user resolves that condition or chooses another target. Undoing the last page of a new layer leaves its ID selected and blocked. Redo restores that target. Changing brush families keeps both choices. A document replacement clears both. No selection data is serialized with the scene.

The duplication worker pins the source journal through a transaction, copies one decoded page at a time and publishes all levels together. Unavailable stack depth, interruption or storage failure leaves the source intact. A duplicate of a baked layer is independent of the original bake command. Scene undo still controls the original bake. Visibility and lock changes are disabled during a stroke or file operation.
