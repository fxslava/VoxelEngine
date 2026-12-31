#pragma once
#include <cstdint>
#include <DirectXMath.h>

namespace renderer {
// Lighting publishes a read-only snapshot for subsequent direct-queue passes.
// Views contain no ownership or slot pointers. The material pass owns the
// buffers for its entire lifetime and publishes before this frame's reads.
struct TerrainMaterialView {
    uint64_t pool=0, table=0;
    DirectX::XMFLOAT4 grid{};
    uint32_t revision=0, publication=0;
    uint32_t refinement=0; // Extra finer levels ahead of the legacy grid.
    uint64_t coatings=0;
    uint32_t coatingOffset=0;
};
}
