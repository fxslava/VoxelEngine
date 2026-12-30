# ISOLITH authoring calls

Use the [local stdio server and client](../tools/isolith_mcp/README.md) with one
explicit editor instance. In the examples, `call` is a connected `Client.call`.
Use `call("inspect", op="author")` for the authoring surface or add
`target="stroke"` for one section. Coordinates are XYZ in metres, Y up. Supply
pitch, yaw and roll in degrees as XYZ. Keep IDs as strings, including decimal
64-bit UUIDs. Read IDs from each run. They persist through save and reopen of
that document, and fresh creations receive new IDs.

## Geometry and selection

```python
parts = call("history", op="batch", name="Service opening", commands=[
    dict(tool="create", args=dict(op="box", name="Passage", size=[3, 3.2, 8],
        position=[-100, 24, 17], cornerRadius=.2, csg="subtract")),
    dict(tool="create", args=dict(op="light", name="Service light",
        position=[-100, 25.2, 17], color=[.8, .9, 1], intensity=12, radius=5)),
])["results"]
cut, lamp = (part["id"] for part in parts)
call("select", ids=[cut, lamp], saveAs="service")
call("transform", selection="service", relative=True, position=[0, .1, 0])
call("set", id=lamp, intensity=14)
print(call("get", id=cut, fields=["size", "position", "csg"]))
```

* `get(op="list", name=..., type=..., offset=0, limit=32)` filters by substring
  and exact type. Page sizes are 1–128. `select` accepts `id`, `ids` or
  `selection`. Use `op="current"` to read and `op="clear"` to deselect.
  Named selections live in the editor process and are cleared on MCP scene replacement.
* `create` accepts sphere, rock, box, cylinder, capsule, cone, truncatedCone,
  torus and spline. Use full box dimensions, cylinder height, capsule central
  segment length, cone lowerRadius and upperRadius, torus majorRadius and
  minorRadius. Supply spline points in local space, with optional profile,
  width, height, radius, closed and smooth. The DX12 limit is 32 primitives
  and 128 nodes. A new primitive adds two nodes, a leaf and a procedural layer.
* Set `csg` to add, subtract, smoothAdd, smoothSubtract or intersect.
  Intersect masks the preceding stack globally. Smooth operations accept
  `blendRadius` in metres. New layers compose after existing ones. Use
  `set(id=..., ...)` to change shape parameters, name, enabled state or blend.
  `delete(id=...)` removes the addressed entity and its own wrapper. Deleting
  a populated hierarchy requires `subtree=True`. Frozen voxel sources are protected.
* Point lights use linear RGB in [0,1], radius in metres and renderer intensity
  units with inverse-square attenuation and a smooth cutoff. They cast no shadows.
  Edit the same component in World Outliner → Point light and Details.
* `transform` accepts the same targets as select, absolute by default. World
  space is the default for writes. Local reads are the default for `get`.
  Specify `space="local"` or `"world"` explicitly to round-trip nested objects.
  Relative scale multiplies, relative local motion follows the object axes.
  `pivot` is a local point placed at the given absolute position. `normal`
  orients local Y to the supplied surface normal. Matrices requiring shear fail.
  A multi-transform applies to every target individually in one history step.

## Mesh assets

```python
mesh = call("asset", op="import", path="props/cabinet.obj", **{"async": True})
while mesh["state"] != "ready":
    mesh = call("asset", op="info", id=mesh["id"])
placed = call("asset", op="instantiate", id=mesh["id"], name="Cabinet",
              albedo="props/cabinet.png", position=[-100, 22.5, 17], rotation=[0, 90, 0])
call("asset", op="assign", id=placed["id"], roughness=.65, metallic=.2)
```

Search by `asset(op="search", name=..., type=...)`. Paths are local files
relative to the editor runtime or absolute. Keep external textures beside the
project for reopening. OBJ import preserves geometry and UVs in the scene.
Use explicit albedo or a .mat material. The native OBJ route does not translate
MTL graphs. Static meshes may be open. `solid=True` enables the closed-solid
validator and 100,000 triangle limit, with optional weld and orient. These
assets use CSG and terrain materials. ISOMESH files carry their own kind.
The glTF/GLB loader uses the first mesh primitive and resolves external
texture URIs. Convert multi-part models or embedded textures before placement.

For OBJ and ISOMESH, `async=True` queues one import per scene. Poll its
job ID until the result contains the final geometry URI. Resume placement
with the returned URI. The default import waits for completion. glTF
uses the Asset Manager queue. For surface placement, pass `fitRadius`
to use Placer's bottom contact, offset, normal and normalized pivot
(-1 minimum, 0 center, +1 maximum). Without fitRadius, scale and pivot
use the source geometry directly. `asset(op="duplicate", id=...)` duplicates
a placed entity, sharing its underlying asset.

## Fields, terrain and strokes

Use `get` with `op` set to fields, layers, colors, distributions, materials or
sculptLayers. Pass a row ID to narrow the response. `create` and `set` use the
singular operations field, terrainLayer, colorLayer, distribution and material.
Use `asset` for the numeric geological material ID on a terrainLayer, `field`
for a paint field ID, and `uri` for a distribution from the Asset Manager.
`set(op="distribution", id=..., exterior=True)` restricts the procedural
base to exterior surfaces. Authored overrides remain volumetric.
`voxelPlacement` is a document-wide setting shared by all distributions.

```python
call("stroke", op="subtract", path=[[-100, 24, 15], [-100, 24, 18]],
     radius=1.2, hardness=.8, spacing=.25, strength=1)
while (state := call("get", op="brush"))["busy"]:
    pass
print(state["message"])
```

A path has 1–512 world positions. Spacing is a fraction of radius. Sculpting
uses explicit per-dab strength, optional alpha index 0–9, hardness and falloff.
For clayBuild, `surface=True` follows the existing interface. Select an
existing sculpt layer with `layer`. Omit it for the current compatible target.
The async terrain writer reports completion through `get(op="brush")`.
Check its message and the edited geometry. A queued request may produce no
change. Sculpting edits the underlying layers before live CSG composition.

Field brushes run synchronously. Supply `id` of the field for mask, or of
the assignment for terrain, colorize, distribution, vegetationColor and
eraseVegetation. Supply a linear scalar or RGB(A) `value`, and optional
`operation` of replace, erase, add, subtract, smooth or fill. Radius is
limited to 24 field pitches. Density edits prepare a private mask when
necessary and honor occupancy inversion. Use short paths for responsiveness.

## History and verification

Entity creation, placement, changes and deletion can share one reversible
`history(op="batch", commands=...)`. Ordinary undo and redo use entity
history. Specify `family="material"` for the procedural document,
`"field"` for painted values, or `"terrain"` for the asynchronous sculpt
journal. These histories are separate. Import, field creation and field
metadata changes are outside entity undo groups.

Under the adapter lock, against a fresh disposable Mountain editor, run
`py -3.12 -B tools/test_mcp_author.py --instance NAME`. Add
`--obj PATH` for static import. It exercises rollback, named selection,
transform, targeted reads, deletion and undo/redo. It leaves the original
entity count and a dirty document with test history. It never saves,
changes scenes or exits the editor.
