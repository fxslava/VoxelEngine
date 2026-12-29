# Temporal feedback sampling and GPU compaction

[Shader](../../../src/shaders/w6Feedback.hlsl) · [CPU checks](check_sampling.py)

Omitting W6_REDUCTION preserves the original one-pass Gather. Defining it as 1, 2, 4 or 8 selects side length R. A sample covers one selected full-resolution pixel per R × R tile each frame. R=1 is the split-pipeline control. Bind the full original dimensions in extraData and the one-based material frame as a numeric float in cine[3].x. The selected pixel reads its original four immediate neighbors through w6ScreenLevel. Inspect still visits every screen pixel, regardless of R.

## Spatial and temporal coverage

Use the low log₂(R²) bits of a frame rank, scrambled by tile and cycle. Each pair of bits chooses a Bayer quadrant, from broadest to finest. XOR permutes the quadrants. Every aligned four-sample group touches all four quadrants of a full tile. Every aligned R²-frame cycle visits every pixel in that tile exactly once. Right and bottom partial tiles rescale the selected coordinate into the valid rectangle, so each contributes one sample per frame. Some edge pixels repeat within a cycle. These guarantees concern screen positions. Occlusion, jitter, changing geometry and derivative thresholds can all change the actual keys.

The salt combines the tile hash with an odd stride per cycle. For R=2, an extra step every 16 frames avoids synchronizing the four-cycle sequence with Halton. For R=4, lag 16 advances one cycle. For R=8, lag 16 changes the rank inside a cycle or advances the odd stride when crossing a cycle boundary. Thus no full tile at R>1 selects the same position at lag 16. At any fixed Halton phase every position is reachable. These are deterministic coverage properties. Statistical independence is not assumed.

## Split timing

Both entry points use 8 × 8 threads and ceil(width / (8R)) × ceil(height / (8R)) groups. With S = ceil(width / R) × ceil(height / R), allocate 4S extra uints on the material list UAV after its key words, five counters and optional distance bands. Disable ownership diagnostics in this mode. This scratch needs no CPU transfer and can be reused after compaction.

1. GatherSamples selects positions and evaluates footprint derivatives. Its four planes hold the nonzero floor level plus one and ceil level in a packed word, then signed X, Y, Z of the fine sample lattice. A zero first word denotes sky or non-terrain. At 1280 × 720, scratch is 14,745,600 bytes at R=1 and 230,400 at R=8.
2. Order the list UAV writes before CompactSamples. This stage reconstructs both complete filter footprints, including crossing taps. A signed arithmetic shift obtains floor(q/2) for the adjacent coarser level. Optional W6_COALESCE tests shared workgroup tags. The original global hash table admits unique keys. Successful lanes in each active wave reserve one contiguous append range with a single atomic add and prefix offsets. Capacity checks and overflow counts apply per key.

Feedback cost includes the intermediate write. Compaction includes intermediate reads, tap expansion, deduplication and compact append. The original one-pass control avoids that intermediate traffic. Compare R=1 against original before attributing a speedup to subsampling. Check dropped keys and compare unordered key sets when validating equivalence, since insertion order is unconstrained.

Run python -B check_sampling.py from this directory. The CPU model checks aligned cycles, clipped edges, Halton phase coverage, signed two-level footprints and divergent lane reservations. It does not validate the compiled shader or GPU counters.
