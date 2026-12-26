# Mountain source audit

Run from the checkout with Python 3.11+, NumPy and Pillow. Use the full assets tree for the optional historical comparisons.

~~~powershell
python -B tools/w6_source.py D:/Projects/DX12Project/assets E:/ISOLITH/Slots/S01/reports/source
~~~

The audit checks the three LFS SHA-256 values against the objects in b53b2cb. It writes audit.json and two 1024-pixel source previews. The previews and registration statistics use the upper eight bits exposed by Pillow. Both PNG originals have 16 bits per RGB channel, no alpha, gamma 0.45455 and sRGB primaries. The previews show the source maps before lighting.

## Coordinate registration

The scene covers XZ from −1000 to +1000 m. Pixel column follows +X and row follows +Z. The endpoints of the 8193² elevation and material lattices map to these bounds. Source coordinates equal (worldXZ + 1000) × 8192 / 2000. The legacy shader uses these normalized UVs with hardware texture centre conventions. The L0 geometry importer instead takes four integer taps from the clamped product of {2x−1, 2x} and {2z−1, 2z}. See src/shaders/importMountain.hlsl and tools/migrate_mountain.py. Source heights span −0.000002333981 to 0.140670106 and map linearly to −50 through 250 m. A fine voxel spans 0.48828125 m, giving latent intervals of 15.625, 31.25 and 62.5 m at L5 through L7.

At 69,696 interior samples, the raw normal red channel correlates −0.954 with the central X difference of elevation, green +0.951 with Z, and blue −0.971 with gradient magnitude. The mean signed alignment score reaches 0.959, versus at most 0.199 across the other seven square orientations. The average correlation of the three encoded albedo channels with elevation and gradient magnitude is 0.578, versus at most 0.434 for the alternatives. These tests resolve orientation. Exact tap phase follows the importer.

## Material semantics

- Mountain_Albedo is the base color input. A gamma 2.2 decode matches ShadeVoxelSurface in src/shaders/voxel_shell.hlsl. An sRGB transfer is a close approximation given the chromaticities and gamma. The file does not establish a calibrated reflectance measurement.
- Mountain_Norm stores directional data. Decode RGB numerically to [−1,1], normalize and permute to (R,B,−G) in world XYZ. Average absolute unit length error is 0.033 for raw data and 0.231 after sRGB decoding. The legacy shader adds deviation from up to the geometry normal. Most of the map follows terrain slope. Adding the full slope again would exaggerate relief. Filter detail or encode residual statistics for the outer surface only.
- No separate Mountain masks or scalar PBR maps were found. DamagedHelmet.gltf owns all five Default JPEG files. Roughness 0.8, metallic 0, AO 1 and zero emission are legacy shader defaults. New scalar responses, vegetation classes, mineral identity and subsurface content require inference.
- mountain_raw.r32 is a historical 4097² grid referenced by src/scene/scene.h. The sampled correlation with alternate pixels of mountain.r32 is 0.99662. Their extrema differ. The Wave 4 importer uses the full 8193² mountain.r32.
- The ignored Mountain legacy voxel file has a matching scene UUID, grid and directory bounds. Its 1,771 sectors include 48,561 occupied fine pages. The audit hashes this file and checks its directory without decoding individual payloads. Keep it separate from the editable heightfield snapshot.
