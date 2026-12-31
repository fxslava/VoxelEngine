# Material Graph authoring

Open **Window → Material Graph** in the native DX12 editor. The default document is `assets/materials/Mountain.isograph`. Asset Manager lists local material graphs and instances under separate filters. Double-click a tile to inspect it. **New… → Material graph** starts a blank document.

## Edit a coating

1. Use **Save As** to make a working copy of Mountain. The copied graph gets a new asset ID. Node and port IDs are preserved so the internal links remain valid.
2. Select one of the triplanar nodes on the left. The inspector shows the node's HLSL type ID, reflected parameters and context defaults. Hover over the ID for the source and node ID. In the example, `Soil0` supplies micro detail, `Soil1` supplies the middle scale and `Soil2` supplies macro variation. Rock uses the corresponding `Rock0`, `Rock1` and `Rock2` nodes.
3. Choose Plane and Albedo in the GPU preview. Adjust **metres** on one triplanar node. Hover over the ready status to see the generated program key and the binding revision. A change to this scalar keeps the key and increments the revision. A square pin denotes a compile-time property. Its value changes the generated source.
4. Inspect the normal, height, roughness, AO, projection weights and blend weights on the sphere, cube or terrain patch. The preview uses its own synthetic masks. Terrain assignments use the authored volume.
5. Use **Revert** to restore the last saved state. **Save** and **Apply** both write the local file and refresh any layers using that file. Apply requires a successful preview. Save also supports a draft with an incomplete graph. Saving that draft can leave an invalid source asset on disk even if a previous shader remains resident. Use a copy when experimenting.

The **HLSL** checkbox opens the generated source window. **Copy source** sends the source to the clipboard. Compiler failures appear beside the preview and the matching graph nodes are outlined in red.

## Canvas controls

| Action | Control |
| --- | --- |
| Add | Right-click the canvas or use **+ Node**, then search by name, category or type ID |
| Select multiple nodes | Ctrl-click or Shift-click |
| Duplicate | Ctrl+D, including inbound connections and links between selected nodes |
| Remove | Delete |
| Move | Drag a selected node |
| Connect | Drag between same-type input and output pins, in either direction |
| Disconnect | Alt-click a pin or use **Disconnect** on its input in the inspector |
| Pan and zoom | Middle drag and wheel |
| Show all pins | Double-click a node or select it and press **All pins** |
| Fit | F returns to the compact overview |
| Undo and redo | Ctrl+Z and Ctrl+Y or Ctrl+Shift+Z |
| Save | Ctrl+S |

The overview hides unconnected inputs on long nodes. All properties remain available in the inspector. Dragging a new link onto an occupied input replaces the previous wire. Type mismatches, static inputs and cycles reject the connection and preserve the original wire. Right-click a property editor to restore its default.

A material graph returns one `SurfaceMaterial`. The first node with a compatible output becomes the root of a blank graph. Use the **Graph output** choice on a different node to change it. Only nodes reachable from that output contribute to the generated program.

## Assets and instances

Local saves go under `assets/materials` in the private content root. Graphs and instances loaded from other directories require **Save As** before local editing. A graph stores topology, editor positions, defaults and logical texture paths. A material instance stores a base graph reference and per-node overrides. Start from a saved graph and use **Instance** to create a variant. Change its scalar, vector, color or texture properties, then save. The instance locks topology and static specializations. Use **Save As** to turn the resolved variant into an independent graph.

Drop a PBR set onto the triplanar inspector to bind all three planes. The scan width initializes an unauthored tile size. Existing tiling is preserved. Individual texture inputs accept a texture dragged from Asset Manager or a logical path. The PBR set uses separate packed planes, for example `assets/materials/Soil.isopbr#pigment`, `#relief` and `#arm` on the same set path. Include the set and each referenced source texture when moving a graph. A compatible texture replacement leaves the program key unchanged.

## Live acceptance run

Under the adapter lock, launch the native editor from a private runtime with `ISOLITH_GRAPH_TEST=1`. Keep the default Mountain graph and the initial sphere view. From the checkout, while the editor is running, execute

```powershell
python -B tools/graph_acceptance.py --runtime out/dev/src/editor
```

The driver waits for a live response, selects plane albedo and checks a matching GPU readback before adding a uniquely named HLSL file in `assets/nodes`. It connects the new output to the existing gain input, saves a separate graph, reopens the original and the copy, edits the HLSL, changes a parameter, deliberately introduces one invalid function call and restores a valid implementation. It also checks tile size undo and redo, replaces a texture in an instance and compares both the base and instance on reopen. The test uses the panel's document operations and the normal preview path. It does not synthesize pointer events. The executable digest is checked at both ends.

The driver writes `graph-tests/<run>/result.json`, correlated requests, state snapshots, HLSL revisions and 384×384 RGBA8 readbacks under the runtime. It requires the UI and retired GPU frame to agree on the generated source key and revision, plus the requested shape and channel. Passing requires changed pixels in the expected brightness direction, identical original and reopened images for each matching graph, the same key across the parameter edit and the retained last good image during the diagnostic. The local test graph and node remain available for inspection. The opt-in mailbox and readback path should be disabled for normal work and timing runs.
