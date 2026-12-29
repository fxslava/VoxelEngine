#pragma once
#include "material/contract.h"
#include <cstdint>
#include <DirectXMath.h>

namespace renderer {
// Lighting publishes a read-only snapshot for subsequent direct-queue passes.
// Views contain no ownership or slot pointers. The material pass owns both
// buffers for its entire lifetime and publishes before this frame's reads.
struct TerrainMaterialView {
    uint64_t pool=0, table=0;
    DirectX::XMFLOAT4 grid{};
    uint32_t revision=0, publication=0;
    // Render-thread mailbox owned by MaterialPass. Feedback is harvested
    // only after its frame fence and consumed by the next atlas plan.
    std::vector<wave6::Key>* requests=nullptr;
};
}
