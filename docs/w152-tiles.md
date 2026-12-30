# Seamless meadow tiles

The CPU compiler in `tools/w152_tiles.py` reads the **individual** version 2 footprints described in [Top-down material footprints](w152-footprints.md). Finish that offline capture first. The compiler reads a saved production scene and an immutable Distribution Asset folder. It emits a reusable mixed-species patch for each preset and seed, independent of the terrain, camera, runtime residence and lighting.

## Reproduce the S07 review textures

From the integration checkout, using the slot's Python 3.11 environment with NumPy and cbor2, choose a fresh output directory.

```powershell
$env:PYTHONPATH=(Resolve-Path ../py).Path
python -B tools/w152_tiles.py ../individual ../reports/seed/Meadow.scene ../tiles --sizes 1024 2048 --presets meadow --variants 1
```

For additional tiles, supply `--presets sparse meadow dense --variants 2` and another output directory. The default seed is 152007. Variant N adds N to the seed. Change the physical square side with `--width` in metres, the candidate pitch with `--spacing` and overall plant count with `--density`. A manifest records inputs, SHA-256 digests, physical size, species counts and per-mip measurements.

The compiler selects enabled, positive-weight, unmasked Distribution Assets from the Meadow stack. That leaves the eight plants in the Wave 15 collection. It excludes Rock, the separately painted wildflower distribution and procedural blades. Those need their own runtime decisions. Each species uses the rounded product of its distribution weight, the number of candidate sites by area, and the selected density factor. Sparse, meadow and dense use 0.35, 1 and 4 times the base density. The default 16 m side and 0.24 m candidate pitch produce 497, 1,429 and 5,706 plants respectively.

A seeded PCG64 stream scatters continuous root positions uniformly on a torus. Asset and layer scale and yaw intervals control variation. Random draw order prevents any one species from always covering the others. The capture pivot and physical dimensions survive inverse texture mapping. Footprints can wrap both axes at once. The compiler rotates local normals, filters premultiplied linear colors, normals and tint weights, and composites overlapping samples with source-over alpha. There is no terrain tint or lighting. The result approximates a flat mixed patch. It does not reproduce the exact visible plant positions, sort overlaps by height or encode the masks and slope thresholds of individual species.

## Binary layout

The filename pattern is `<preset>-<variant>-<size>.isotile`. Each starts with a 32-byte little-endian header.

| Offset | Field | Value |
|---:|---|---|
| 0 | Four bytes | ASCII ISTL |
| 4 | uint32 | Format version 1 |
| 8 | uint32 | Square side in pixels |
| 12 | uint32 | Mip count including 1 × 1 |
| 16 | uint32 | Square side in millimetres |
| 20 | uint32 | Number of instances |
| 24 | uint32 | Seed |
| 28 | uint32 | Reserved, zero |

Each mip in descending resolution contains two tightly packed RGBA8 arrays. First comes straight linear RGB and fractional coverage alpha. Second comes unsigned local XYZ normal and tint weight. X varies fastest, row zero is minimum Z, +Y is the planting axis. Decode normals as 2 × RGB − 1 and renormalize. Samplers should wrap both axes. Use the physical side and world-space material texel footprint to choose a mip. The density used in the bake is already present in alpha.

The compiler averages premultiplied floating-point channels at each reduction of the 2048² master. It renormalizes normals and converts to straight RGBA8 only at export. A one-texel periodic gutter retains colors in transparent neighbors for bilinear sampling. Quantization and gutters never feed subsequent levels. Both resolutions share the exact same smaller mips. Each tile includes all levels down to 1 × 1. The two file sizes are 11,184,840 and 44,739,272 bytes.

## Verification

Before writing, each species is stamped across all four corners and compared to circularly shifted interior stamps. The compiler reopens the emitted binaries and checks layout, normal lengths, mean alpha and integrated linear color at every mip. The manifest includes edge and interior mean alpha jumps. Adjacent samples across a wrapping edge are neighbors, so identical opposite edge pixels are not required.

The S07 Meadow input and individual library gave the following CPU compiler measurements. Every 1024² payload equaled the 2048² file from mip 1 onward byte for byte. A separate run of meadow variant 0 produced identical hashes. Each of the six distinct recipes produced a different texture. These are texture coverage fractions before material shading.

| Preset | Variant | 1024² mean | 2048² mean | 1 × 1 |
|---|---:|---:|---:|---:|
| Sparse | 0 | 0.029662 | 0.029665 | 0.031373 |
| Sparse | 1 | 0.028877 | 0.028879 | 0.027451 |
| Meadow | 0 | 0.081689 | 0.081694 | 0.082353 |
| Meadow | 1 | 0.083518 | 0.083522 | 0.082353 |
| Dense | 0 | 0.289812 | 0.289815 | 0.290196 |
| Dense | 1 | 0.290336 | 0.290338 | 0.290196 |
