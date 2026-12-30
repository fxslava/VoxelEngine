# Understory · Wave 15.1 scene and authoring guide

Open the saved **Understory.scene** in the development editor with the Wave 15 distribution library selected. The scene embeds the validated limestone Mesh Solid, the two chambers and their procedural layers. Its sibling Understory.layers directory contains the saved terrain and editable fields. Keep that directory, the scene, and its material recipe together. Distribution Assets remain editable library references. No meadow startup fixture or placement flag is needed on reopen.

## Authoring in the editor

1. In **Terrain Layers**, select **Distribution** and a layer. In **Details** enable **Voxel surfaces (all layers)**. This is a scene setting. Old Mountain scenes retain their original height sampling until switched. The first layer added to an empty distribution stack enables voxel placement.
2. Choose **Grass (built-in)**, drag an existing Distribution Asset from Asset Manager, or convert a Static Mesh from its asset menu. Open a distribution to inspect its LODs, tint, pivot and billboard atlas. Use **Bake from LOD 0** after changing its transform or alpha. Save to publish the edited model.
3. Expand **Placement and tint**. The slope is the angle between world up and the outward surface normal. Try 0–52 degrees for floor grass, 60–120 for ferns on walls, or 126–180 for hanging rock. Enable **Override surface alignment** and set 1 for attached growth. Set 0 for world-up growth. When unchecked, meshes inherit their asset alignment and blades use the surface normal. Elevation is an inclusive world Y interval in metres. The lower passage supports flowering grass and the upper one supports wildflowers.
4. In voxel mode, no mask applies density to all eligible surfaces. Choose **Create density mask** for an empty scalar volume and use **Paint density** or **Erase vegetation**. For color select **Create vegetation color field** or an existing field, then **Paint vegetation color**. The original **Paint wildflowers** row and shared tint field from the Wave 15 brush exercise remain available. Reusing a field shares its edits. Use separate fields for independent painting.
5. Use the viewport brush history for strokes and the layer history for placement controls. Try moving **Dripstone** in the hierarchy. To reproduce the imported outcrop, choose **Mesh Solid** in the geometry importer, select the Wave 15 Rock/lod0.obj, set scale 18, enable winding repair and place the union at (-95, 32, 18). Save As to preserve the original.

## Reproduction

From a prepared native integration checkout with a verified Wave 15 control, run this command under the slot benchmark lock. The input is the ordinary snapshot from the painted control run, ../reports/control/paint-timed/Meadow.scene. The nine assets must be present in ../Wave15Vegetation/library and the integration collection must contain the resolved Rock OBJ.

~~~powershell
python -B tools/w151_demo_run.py build audit tour flight excavate move
~~~

The [scene generator](../tools/w151_understory.py) writes terrain scripts and camera poses to ../demos. The build case publishes edited settings by unique layer name, imports the solid through the OBJ validator and Placer, applies an additive voxel brush, then uses editable CSG to cut a daylight shaft and passages and add formations. It saves under ../demos/Understory.scene using the editor's normal save transaction. The camera audit reopens that scene. It tests nine independent still poses and a separate 177-sample flight sweep at 22 cm radius using the live composed L0 field. The audit rejects any swept footprint touching mixed or occupied cells. Only use a qualified route for performance comparisons.

The [runner](../tools/w151_demo_run.py) stores per-case receipts, traces, profiles and logs under ../reports/demos. The tour, excavation and transform captures are separate from the timed flight and include a captures.json label map. A pose in ../demos/poses.json supplies the five values for --initial-camera. The roof, upper and lower views share XZ (-105, 47). To repeat a capture case, use --reports with a fresh evidence path. To rebuild the scene, also choose a fresh --demos path. The scripts stop on an existing saved scene or report directory.
