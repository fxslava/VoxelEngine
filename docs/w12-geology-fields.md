# Mountain geology fields

The two Mountain launchers can share one immutable seed. Editing uses the normal [volumetric fields](w11-volumetric-fields.md) working pages, undo history and snapshot code. The generator only reads the registered RGB16 and height inputs. It leaves the grass distribution and colormap stores alone.

## Reproduce the seed

Use the verified development worktree, PowerShell 7.3 or later and its private temporary directory. Set `$slotDir` to the lease directory. Run the resolver again if the commit changed. These commands create a fresh seed and a native test in the current worktree. Pause measurements while compiling the test.

```powershell
$env:TMP=$env:TEMP="$slotDir/tmp"
$env:PYTHONPATH="$slotDir/field-python"
py -3.12 -B -m pip install --no-cache-dir --target $env:PYTHONPATH numpy==2.6.0 pillow==13.0.0 pyspng==0.2.0
py -3.12 -B tools/isolith_dev.py
$study="$slotDir/reports/field-reproduction"
py -3.12 -B tools/w12_mountain.py $study
py -3.12 -B tools/test_w12_support.py "$study/Mountain.vvf"
./tools/test_w12_fields.ps1 -Output "out/field-test" -Archive "$study/Mountain.vvf"
./tools/test_w12_source.ps1 -Output "out/source-test" -Archive "$study/Mountain.vvf"
```

Set `ISOLITH_GEO_FIELDS` to the absolute path of `Mountain.vvf` before starting the editor. The seed loads only for mapped Mountain and MountainCaves inputs with no existing volumetric fields. Invalid archives fail scene loading. A local save takes precedence, including after deleting all four fields. Use Save As for an independent snapshot.

## How to read the overlay

The map spans 2 km in each direction with X increasing right and Z down. The calibration image shows weights at column centers before runtime filtering. Each mean includes zero columns. The assigned hues are a legend.

| Bound field | Mean weight | Nonzero cells | Pages |
| --- | ---: | ---: | ---: |
| Reddish Granite / ridge | 9.49% | 234,267 | 14,595 |
| Talus | 10.35% | 156,397 | 9,924 |
| Sand | 14.27% | 236,201 | 14,627 |
| Rounded gravel | 8.24% | 192,363 | 11,391 |
| Residual rock | 57.65% | 0 stored | 0 |

The original ridge mask retains its `[geology:sandstone]` identifier for compatibility. Switching that weight between Reddish Granite and sandstone leaves its support unchanged. Each preset uses the first visible matching scalar field by ID. The Geology selector in field details reserves the matching grid, trilinear sampling and zero fallback. Hide the existing field to audition a duplicate. Create or duplicate a scalar, bind the preset and use Volume or Cross-section to paint a new internal formation. Only the red channel participates. Cells beyond the authored shell and filter footprint receive the residual rock unless painted.

The source spans 8,193 samples along each axis. Elevation uses the importer's four clamped taps at L0 with 300 m of relief above Y = −50 m. The data origin is (−1000, −50, −1000) m. Each 3.90625 m column averages 16 × 16 RGB16 samples after raising normalized values to 2.2, matching the Mountain colormap conversion. Signed Y support spans both interpolation taps at the extrema of each closed 9 × 9 L0 height footprint. On steep slopes the resulting shell is thicker. A shallow cut can still intersect that layer. The paintable grid stays fixed when terrain changes.

## Adjust calibration

Use a fresh output directory for each run. The JSON file records the thresholds, source hashes and percentiles. Color differences use linear RGB divided by the sum of the three channels plus 0.01.

| Option | Default | Effect |
| --- | ---: | --- |
| `--yellow` | 0.095 | Raises the required excess of the lesser of red and green over blue for sand |
| `--warmth` | 0.035 | Raises the required red excess over green on exposed ridges |
| `--green` | 0.006 | Sets where green excess begins suppressing geological support |
| `--scree` | 27 | Places the peak slope band in degrees over a 15.625 m baseline |
| `--lowland` | −18 | Sets the half-strength rounding elevation in world metres |

The RGB16 inspection found median yellow excess 0.08463 and a 90th percentile of 0.12244. Cliffs also score high, so sand fades on inclines from 10° through 23°. Talus tapers on steep cliffs. Rounded gravel is a tentative interpretation of exposed, mottled, gently tilted lower slopes. The classification makes no claim about water flow or river locations.

## Independent checks

The Python support test decodes the archive, verifies its checksum and inspects both Y owners at all 16,777,216 L0 positions per field. For the default seed it found zero mismatches against the occupied column weights. The test checks vertical coverage and registration, without evaluating the artistic choices or GPU residency. The native test samples each populated page, paints interior XYZ page boundaries, verifies the filter halo in the change log, exercises undo and redo, and reopens the edited VVF1 with a vegetation field present.

The source test reads the CPU buffer through the hash and lane order specified in `geoBake.hlsl`. It checked 3,234,368 channel values in the default seed with a maximum UNORM8 error of 0.00196081. It also checks warm reuse, grass tint exclusion, regional edits on signed keys, channel preservation and layer removal. A passing result verifies the generated source bytes. The device replay below separately exercises the editor.

After building the integrated editor and resolving assets, run the following command inside the slot benchmark lock.

```powershell
$env:ISOLITH_MATERIAL_COVERAGE='1'
py -3.12 -B tools/w12_authoring.py "$slotDir/reports/authoring" --fields "$study/Mountain.vvf"
```

MountainCaves saves and reopens in a new process. Mountain tests excavation. Both scenes run scalar probes during painting, undo, redo, plane cuts and isolation. Use `--save-both` to also save Mountain when space permits. The checker records whole-image RGB differences separately from the exact authoring probes. Changing residency can alter those images, so review the captures alongside the recorded material traces. Add `--audit-only` to recheck existing results without launching an editor.
