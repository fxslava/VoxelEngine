# Mountain substrate calibration

The eight presets are **appearance families**. Mountain supplies a measured
color field and a vegetation suitability estimate. Neither uniquely identifies
the rock type beneath a plant. The presets are editable choices for the
surface layer. The geological generator still supplies the underlying volume.

## Inputs and reproduction

Use a private sparse checkout with a fresh verified asset map, Python 3.11+,
NumPy, SciPy and Pillow with BC7 support. Keep all generated data in the
lease. For a trusted local Unreal editor source library, set `$surfaces` to
its `Content/Megascans/Surfaces` directory and `$sdk` to the installed
UE5.3 SDK's `oo2core_9_win64.dll`. This workstation had 37 surface sets.
The reader handles the two compressed 2048² RGBA16F editor source layouts
found here. The conversion never modifies the source packages or launches
Unreal. Avoid staging private images or source packages for publication.

```powershell
python -B tools/w17_substrates.py --inputs out/dev/src/editor/inputs.json --output ../calibration --surfaces $surfaces --sdk $sdk
```

Omit both optional arguments to prepare a separate fallback run with the
mapped Poly Haven rock and soil assets. The tool verifies source hashes for
the mapped inputs and the VVC/VVM page checksums. A failed private import
stops the run. It never silently swaps the texture set.

## Spatial classification

The working lattice consists of 1,048,576 XZ columns at 1.953125 m spacing,
starting at (-1000, -1000) m. Each column receives equal weight regardless
of how many vertical cells the conservative 3D shell covers. BC7 RGB in the
Mountain VVC already represents linear-light averages. Applying another sRGB
decode here would substantially darken the target. The VVM supplies a separate
vegetation suitability channel. Cell heights come from the source attachment
metadata in each page.

Color evidence for exposed material uses columns below 8% suitability.
Between 14% and 44%, the substrate estimate transitions to a local average
of nearby exposed colors with a gentle-slope soil prior. Dense vegetation
is excluded from the moss reference and downweighted for moss assignment. The moss reference uses greenish
transitions between 16% and 36% suitability. These estimates preserve the
distinction between surface pigments and the independent vegetation pass.

Local luminance, red-green and red-blue differences, terrain slope and local
relief define the material groups. The script computes prototype centers
from measured representative patches and smooths their spatial scores before
choosing two candidates. The reference patches can overlap. The primary
assignments below partition the entire lattice.

| ID | Appearance | Source scan | Primary columns | Linear RGB target |
|---:|---|---|---:|---|
| 0 | Light exposed rock | Layered Rock Cliff tj0leczn | 7,718 | .1805 .1632 .1400 |
| 1 | Dark exposed rock | Layered Rock Cliff ul0iccwew | 171,380 | .1273 .1155 .0789 |
| 2 | Warm sandstone | Rock Surface rmsieep0 | 68,073 | .1547 .1282 .0828 |
| 3 | Weathered gray | Icelandic Jagged Slate shfsaida | 6,356 | .1726 .1780 .1899 |
| 4 | Reddish rock | Thai Rocky Beach td0macdn | 50,654 | .1734 .1384 .0878 |
| 5 | Dry soil | Dried Grass On Soil vbnldgvn | 598,824 | .1129 .1135 .0844 |
| 6 | Gravel and scree | Gravel Road vicpbao | 42,644 | .1446 .1245 .0832 |
| 7 | Mossy soil | Mossy Grass vcjmaixs | 102,927 | .0933 .0999 .0740 |

`families.png` and `families.rgba` store identical raw RGBA8 values in
row-major XZ order. Red and green are the first and second IDs. Blue is
the second candidate's fraction of the top two scores. Alpha carries
vegetation suitability. Read IDs at mip zero without interpolating them.
The map describes the original exterior only. Application remains subject
to the authored 3D eligibility band, including its erasures and overrides.

## Presets and quality checks

The converter reduces each scan to 1024² in linear light, encodes diffuse
as sRGB and renormalizes normals. It reads ORDp as occlusion, roughness and
displacement. Height stays separate and metallic defaults to zero. Normal
descriptors request a green-channel flip for the projection adapter. The
measured raw Y components correlate positively with increasing image-row
height, unlike X components against column height. Flipping Y makes both
tangent perturbations oppose the corresponding gradients.

The tool remeasures the quantized texture and divides the target channel
means by those measured means. The resulting linear multipliers preserve
relative pixel variation. Each preset uses three non-harmonic scale factors
of 0.293, 1 and 3.487, with independent rotation, offsets and normal strength.
Editable physical tile widths were chosen for the apparent feature sizes.
The existing HLSL projection, height priority, noise and scale nodes implement
the evaluation.

`groups.json` records the reference populations and sample coordinates.
`palette.json` indexes the eight texture sets. The `materials` directory
contains editable graph presets and a private `Scans` directory with source
hashes, images and PBR descriptors. `calibration.json` records source, target
and achieved linear means, relative contrast and clipped fractions. Source
texel means measure calibration before height selection, atmospheric shading
or lighting. The strongest observed clipping affected approximately 0.0031%
of texels on the sandstone preset. No scan payload belongs in the Git tree.
