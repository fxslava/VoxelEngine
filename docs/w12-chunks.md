# Wave 12 sparse translation

At process start, use `ISOLITH_MATERIAL_CHUNK=0` for the flat control or 4, 8, 16 for a chunk edge measured in material bricks. `ISOLITH_INDIRECTION_MIB` limits the dense translation pool independently of the payload cache. All modes keep the existing atlas, scheduling and fallback policy. The directory key is a signed chunk coordinate and one four-bit LOD code. A chunk can exist with no parent at any coarser LOD.

For a signed brick key, arithmetic right shifts select the chunk. Low bits encode the local cell with X fastest, then Y and Z. The CPU and GPU agree at negative axes. A directory row stores a signed XYZ triplet and a tag. Its low four bits are the physical LOD code. The remaining bits encode a dense block's byte address or a spill-chain head. Zero marks an empty row. A dense cell contains its physical slot plus one, or zero when absent. A lookup never falls back to another LOD internally. The existing filter selects a complete trilinear footprint at a valid level.

## Memory and pressure

For S payload slots, E bricks per edge and B bytes of dense budget, the chunk layout reserves these logical byte ranges in one buffer.

| Section | Bytes |
| --- | ---: |
| Header | 16 |
| Coarse directory | 16 × next power of two ≥ 2S |
| Spill links | 8 × S |
| Alignment before dense blocks | 0–15 |
| Dense blocks | 4 × E³ × min(S, floor(B / (4 × E³))) |
| Preview | 4 × S |

The coarse directory is sized for the sparse worst case of one chunk per slot at 50% occupancy. The flat control retains the header, directory and previews and has no spill links or dense blocks. The density of physical requests determines how much a dense block saves in probes. At one payload per chunk the hierarchical mode has additional overhead. Buffer allocation is distinct from live occupancy. Dense blocks are assigned and cleared only on demand. An empty chunk returns its block to a free list. Unchanged surviving slots are stable through removals, backward-shift directory repairs and local refreshes.

If no dense block is available a new chunk receives a linked list. Each slot has a unique two-word link containing its cell index and the next slot plus one. Live spill chunks stay in this representation until empty. No atlas slot is dropped or evicted just because the dense budget ran out. In a fully occupied spilled chunk this can require E³ probes, so track both spill pages and spill chunks in pressure measurements. The `chunk_live` trace counts assigned dense chunks only. Add `spill_chunks` for total live directory entries. `chunk_bytes` and `spill_bytes` are reserved byte counts. `index_bytes` includes the other sections. Physical allocation alignment comes from the device log.

## Publication

A new source or full reset clears directory reachability. Retired addresses cannot be read through the new directory. Removal of a local key withdraws its owner, retires empty chunks and updates spill links. New assignments and refreshes follow withdrawals. One upload record per newly assigned dense block clears that block before scatter. A UAV barrier separates each dispatch. Last-writer reduction yields a unique patch per fine destination, including links changed twice in the same submission. A final resource transition precedes dependent reads. Directory reset leaves the preview, dense and spill payloads inaccessible until republished. A normal unchanged frame has no directory clear or patch upload. `index_patches` counts 24-byte scatter records. `chunk_clears` counts four-byte start offsets and one group each.

## Regression

From a VS x64 developer PowerShell in the worker checkout with TEMP inside the lease, run the standalone test outside the device measurement interval.

```powershell
$root=(Get-Location).Path
Push-Location $env:TEMP
cl.exe /nologo /EHsc /std:c++20 /O2 /I "$root/src" "$root/tests/w12_chunks.cpp" /Fe:chunks.exe
if ($LASTEXITCODE) {throw 'Compilation failed'}
./chunks.exe
if ($LASTEXITCODE) {throw 'Chunk oracle failed'}
Pop-Location
```

The test applies the scatter and clear ABI to a CPU buffer initialized with poison. It checks every known key against an independent ordered map after each submission, validates preview and ownership publication, rejects duplicate GPU writes, exercises mixed spill and dense rows, and leaves old payloads in place over a directory reset. The zero-MiB fixture directly exercises the spill path at every capacity. The runtime exposes at least one MiB. Six randomized 320-frame cases passed for edge 4, 8 and 16. A separate 4,096-owner negative-coordinate spill chain passed at physical LOD code 12. The flat wrapped-collision regression remains in `tests/w12_residency.cpp`.
