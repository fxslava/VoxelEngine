# Brush alpha coordinates

Choose a mask in Sculpt Brushes or Paint Brushes. Solid bypasses mapping. Both brush families offer the same two coordinate spaces.

* **Brush Local Space** centers the image at each dab. Scale 1 maps one image across the brush diameter. Rotation turns it relative to the tangent frame. The image is clipped outside its rectangle. A transported tangent prevents sudden changes of reference axis while crossing a vertical slope in a stroke. Height brushes use XZ. Surface painting follows the hit, section painting uses the selected section plane, and free volume uses XY.
* **World Space** repeats a tile at a fixed metric scale, independent of the brush radius and center. Scale 1 gives a two-metre tile. Set Offset U and V in metres and Rotation in degrees. The dominant normal chooses XZ on horizontal terrain, ZY on X-facing walls and XY on Z-facing walls. A change of dominant plane can introduce a seam. The source mask should have matching opposite edges for seamless repeats.

Sculpt presets, live tool settings and paint presets store the mapping, offsets, scale and rotation. Wave 13 scalar, DX12 and paint code previously sampled centered, radius-normalized coordinates. Existing presets without mapping keys keep centered projection. Paint now uses the same tangent orientation and rotation convention as sculpt. Asymmetric paint masks may need reorientation.

Terrain script dabs and field strokes accept worldAlpha (boolean), alphaOffset (two metres), rotation (degrees), scale and invertAlpha. For the existing Clay input replay, ISOLITH_ALPHA_WORLD=1 selects World Space. Leave it unset for local behavior.

## Validation

EditorShortcutTests covers preset persistence, a translated ramp, rotation, negative tile coordinates and continuous frames through a vertical orientation. The field checks in tools/test_w11_fields.ps1 cover overlapping dabs and undo and redo. Set ISOLITH_VALIDATE_BRUSHES=1 in the existing editor Clay validation run under the adapter lock. Four new BrushValidation rows compare native held and moving masked cuts against analytic expected values over 24 samples per stroke, including fractional carry.
