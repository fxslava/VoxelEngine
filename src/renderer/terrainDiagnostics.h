#pragma once
#include "core/graphicsOptions.h"
#include "rhi/dxHelper.h"

namespace renderer {
    inline bool traceTerrainOwners() {
#ifdef VOXEL_DX12_ONLY
        static const bool enabled=core::graphicsOption("ISOLITH_GEO_OWNERS",0,0,1)!=0;
        return enabled;
#else
        return false;
#endif
    }
    inline bool traceTerrainDepth() {
        static const bool enabled=traceTerrainOwners() && core::graphicsOption("ISOLITH_GEO_DEPTH",0,0,1);
        return enabled;
    }
    inline DirectX::XMFLOAT2 terrainJitter(uint64_t frame,uint32_t width,uint32_t height) {
#ifdef VOXEL_DX12_ONLY
        static const bool freeze=core::graphicsOption("ISOLITH_GEO_FREEZE_JITTER",0,0,1)!=0;
        if(freeze) frame=0; // Keep TAA enabled at one real Halton phase.
#endif
        return core::getJitter(frame,width,height);
    }
}
