#pragma once
#include "compute/svo/virtualGeometryFrame.h"
#include "compute/svo/wave41Trace.h"
#include <cstring>

namespace compute::svo {
// Replay-only omission of real delayed observations. No synthetic hits.
inline void replayVistaLoss(std::vector<PageKey>& hits, uint64_t tick) {
    if (!traceDecisions()) return;
    static const auto first=[] {
        const auto* arg=std::getenv("ISOLITH_VISTA_LOSS_AT");
        return arg ? std::strtoull(arg,nullptr,10) : 0ull;
    }();
    if (first && tick>=first && tick-first<5) {
        tracePage("feedbackLoss",{},unsigned(hits.size()),tick);
        hits.clear();
    }
}

// Decision rows share the page stream's clock. Rank is zero-based in
// each queue. The upper word is the closed epoch, the lower bytes encode
// priority, requested level, effective level, then grant and ordering flags.
inline void traceVistaPlan(const VirtualGeometryFrame& plan, unsigned anchorMask=UINT32_MAX) {
    if (!traceDecisions()) return;
    unsigned admissions=0;
    for (const auto& op : plan.batch()) admissions+=!op.refresh;
    tracePage("vistaPlan",{},unsigned(plan.stats().bound),plan.epoch());
    const auto unit = [&](PageKey k) {
        const auto l=pageKeyLod(k);
        const auto shift=anchorMask!=UINT32_MAX && (anchorMask & (1u<<l)) ? l : 0u;
        return VoxelChunkKey{l,pageKeyX(k)>>shift,pageKeyY(k)>>shift,pageKeyZ(k)>>shift};
    };
    const auto record = [&](const auto& queue, size_t count, const char* name) {
        unsigned rank=0;
        for (const auto& c : queue) {
            const auto& d=c.demand;
            const auto k=unit(c.key);
            const auto bits=(c.batch<<32) | (uint64_t(d.priority)<<24) |
                (d.target<<16) | (d.effective<<8) | (plan.progressException()==c.key ? 2u : 0u) |
                (c.drawn ? 4u : 0u) | (c.handoff ? 8u : 0u) | (c.guaranteed ? 16u : 0u) | (c.fallback ? 32u : 0u) |
                (c.focusFamily ? 64u : 0u) | (c.siblings ? 128u : 0u) | unsigned(rank<count);
            tracePage(name,k,rank++,bits);
            uint32_t distance;
            std::memcpy(&distance,&c.distSq,sizeof(distance));
            tracePage("vistaTie",k,distance,d.revision);
            if (d.priority<255) tracePage("vistaOwner",k,d.effective,d.owner);
        }
    };
    record(plan.additions(),admissions,"vistaAdd");
    record(plan.refreshes(),plan.refreshGranted(),"vistaRefresh");
    for (const auto& op : plan.batch()) if (op.evicts())
        tracePage("vistaReplace",unit(op.evictKey),op.slot,op.addKey);
}
}

