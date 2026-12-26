# Device oracle and memory fixtures

Use a Visual Studio developer shell and a temporary directory within the lease. The standalone reader has no adapter dependency.

~~~powershell
cl /std:c++20 /EHsc /O2 /I src /Fe:$env:TEMP/w6_compare.exe /Fo:$env:TEMP/w6_compare.obj tests/w6_compare.cpp
& "$env:TEMP/w6_compare.exe" --self-test
& "$env:TEMP/w6_compare.exe" --pair $CudaDump $DxDump
& "$env:TEMP/w6_compare.exe" --repeat $CudaDump $SecondCudaDump
python -B tools/w6_memory.py --tiles 1
python -B tools/w6_memory.py --tiles 15
~~~

Set ISOLITH_MATERIAL_DUMP to a fresh absolute filename before launching the editor with materials enabled. Wait for normal shutdown so the frame's readback has retired. File contents in little-endian order are two uint32 values for job count and FP16 element count, the array of 112-byte Jobs, the full host latent mirror and 64 packed 16-byte PBR samples per job in job order. Within each brick X is fastest, then Y, then Z.

The reader checks slot uniqueness and the local address of every referenced latent vector. It detects conflicting forward and reverse mappings. It computes sample positions and negative-coordinate fractions independently, decodes FP16 arithmetically and evaluates all bilinear and trilinear contributions with double precision sums. It feeds these into the shared scalar geology implementation, which has a separate expanded-stencil test. It checks every packed output byte against the fixed tolerance of 2. Passing this test establishes agreement at the output boundary. Direct device pre-decoder floats and intermediate winning cell IDs are absent from this dump. The self-test checks 18,432 constant and affine CPU cases including negative keys, LOD5 through LOD7, decoded LOD−4 through LOD3, both component layouts and discontiguous support.

Pass one or more files without options for individual comparisons. Pair and repeat modes additionally join on logical key, layer, seed, latent level, flags and transform. Job order, physical slots and padding can vary. Referenced inputs must match exactly for shared keys. At least one shared job is required. Pair permits a maximum two-byte-level deviation per channel and repeat requires identical bytes. Comparison covers the intersection only. It does not assert identical feedback or coverage.

## Memory model

The independent model enumerates all lattice corners of a 32³ periodic XZ fixture. It identifies all sign-changing cells of a flat plane, rough sinuous heightfield or tunnel carved from terrain. It includes all eight trilinear support points per cell. Periodic neighbors at the tile boundaries share samples with adjoining tiles. There is one decoded LOD and all surfaces are included. This is a conservative analytic fixture independent of camera culling. Actual exposure, GPU reservation and timings must be read from device evidence.

| Fixture | Sign-changing cells | Distinct samples | 4³ bricks | Generated samples saved vs dense |
| --- | ---: | ---: | ---: | ---: |
| Flat | 1,024 | 2,048 | 64 | 87.50% |
| Rough | 3,432 | 6,572 | 216 | 57.81% |
| Cave | 2,818 | 5,621 | 248 | 51.56% |

The dense denominator is 512 bricks per 32³ region. A symmetric one-sample halo increases the payload of each brick from 1,024 to 3,456 bytes before allocation alignment. Both rough and cave would exceed the dense payload with that halo. Shared reads are preferred.

The sparse estimate charges the full 65,536-slot pool and two in-flight editor frames even on a single tile. It includes the 36-byte-per-slot lookup and preview table, ring copies, feedback hash, list and readbacks, job and output scratch, CUDA batch buffers at the 2,048-job high-water mark, and the latent atlas. DX12 sizes the atlas by stride and retires the previous layout after its last frame fence. DX12 upload staging grows dynamically. Its ceiling is listed separately for a fixed stride. A session that previously used a larger stride can retain larger staging buffers. The dense comparator grants exact capacity and a compact chunk table without sparse feedback, with the same latent and decode policy. Both use a 64 KiB alignment assumption per D3D12 resource, and requested bytes for CUDA allocations. Driver heap overhead, allocator metadata, extra graph lifetimes, diagnostic capture buffers and CPU mirrors are excluded. The CSV floor columns exclude dynamic staging.

The 225-tile case needs 14,400, 48,600 and 55,800 active bricks respectively. All fit. The fixed pool's total reservation is identical across those cases. A single tile instead pays substantially more reserved bytes than a right-sized dense allocation. Run smaller and larger tile counts to separate generation savings from residency savings. Overflow is marked explicitly. This model does not certify allocator or release gates.
