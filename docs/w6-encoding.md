# Mountain latent encoding

Run Python 3.11 with NumPy, Pillow, Numba and torchvision. Inputs come from w6_source.py and w6_palette.py. PNG decoding uses the CPU and keeps RGB16. No training or inference is involved.

~~~powershell
python -B tools/w6_encode.py D:/Projects/DX12Project/assets $Reports/palette/palette.json $Reports/latent
~~~

Each surface node stores an eight-bin histogram of the assigned palette colors in its nearest-node area. Classify using the same upper-byte OKLab metric and reserved blue summit rule as the fit. Use the complete 16-bit albedo to retain 88% of the linear-light mean residual from the mixture. A bounded four-neighbor unsharp mask offsets the contrast lost during bilinear reconstruction. Each LOD is independently area-filtered. The height channel uses registered importer taps at the nodes to support subsurface masking. Normals are normalized in world XYZ before averaging and normalized again afterward.

The measured channels come from the albedo, normal and elevation assets. Roughness, dielectric behavior, veins, relief, vegetation and snow are inferred. Vegetation favors green regions and gentle slopes, snow favors high blue regions and exposed upward faces. No explicit snow mask was found. Angular dispersion of the area-averaged normals drives roughness and relief. Sparse providers read the W6F1 fields defined in wave6.md.

Quality is measured after rereading the FP16 file. Interpolate the encoded color bilinearly at all 67,125,249 source sites and compare against gamma-encoded 16-bit source RGB before the procedural perturbation or shading. The rare mask uses upper-byte B > R in the source and B > R in the reconstruction. These are offline encoding scores. Device and shaded results need their own checks.

| Latent LOD | Node bytes | RGB MAE, 8-bit levels | PSNR dB | Summit recall | Summit precision |
|---|---:|---:|---:|---:|---:|
| 5 | 1,065,024 | 4.256 | 32.82 | 81.2% | 86.0% |
| 6 | 270,400 | 4.512 | 32.44 | 77.6% | 87.1% |
| 7 | 69,696 | 4.797 | 32.03 | 62.9% | 84.8% |

Select LOD5 for the showcase. LOD7 saves 93.5% of node bytes but loses more of the rare summit. quality.json contains all metrics and hashes. The weights preview uses false colors from green through warm sediment to blue. Parameters maps roughness, veins and relief to RGB. Biomes maps veins, vegetation and snow to RGB. Normal maps XYZ to RGB. Reconstruction is bilinear linear-light base color.

The provider applies the palette once more when it fills FP16 pages. It mixes 32% of the weighted linear palette with 68% of RGB channels 8–10. The encoder's provider metrics and reconstruction images include this final FP16 conversion. Across LOD5, 6 and 7 respectively this gives 32.77, 32.40 and 31.99 dB PSNR. Summit recall drops to 76.0%, 69.4% and 53.8%. Keep this limitation visible when comparing the unmodified node data in the table with the actual decoder inputs.
