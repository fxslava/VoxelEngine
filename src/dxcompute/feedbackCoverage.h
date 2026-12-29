#pragma once
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/virtualGeometryFrame.h"
#include "core/pageIdFeedback.h"
#include <algorithm>
#include <unordered_set>

namespace dxcompute {
// Inverse of pageid_feedback.hlsl for the all-coarse DX12 packet.
// Never interpret an unknown LOD or invalid flattened offset as a key.
inline compute::svo::PageKey feedbackKey(uint32_t id, unsigned gridX, unsigned gridY, unsigned gridZ) {
    using namespace compute::svo;
    const auto l = core::pageIdLod(id), i = core::pageIdChunk(id);
    if (l >= SVO_MAX_LODS) return kInvalidPageKey;
    const auto g = coarseGridFor(gridX,gridY,gridZ,l);
    if (i >= g.cells()) return kInvalidPageKey;
    return makePageKey(i % g.x, i / g.x / g.z, (i / g.x) % g.z, l);
}

// PageIDs name cascade units. Split only a Vista root actually touched by a
// finer observation. Never draw the root and a requested descendant together.
// The normal ancestor expansion keeps a complete parent until every occupied
// sibling is drawable. An unavailable or oversized split leaves the root intact.
template<class Occupied>
unsigned refineVista(const std::vector<compute::svo::NeededChunk>& roots,
                     const std::vector<uint32_t>& observations,
                     unsigned gridX, unsigned gridY, unsigned gridZ, unsigned capacity,
                     Occupied occupied, std::vector<compute::svo::NeededChunk>& out) {
    using namespace compute::svo;
    out = roots;
    if (observations.empty() || roots.empty()) return 0;
    std::unordered_set<PageKey> split;
    for (auto id : observations) {
        auto k = feedbackKey(id,gridX,gridY,gridZ);
        if (k == kInvalidPageKey) continue;
        while (pageKeyLod(k)+1 < SVO_MAX_LODS) {
            k = parentKeyOf(k);
            if (!split.insert(k).second) break;
        }
    }
    if (split.empty()) return 0;
    auto expanded = roots;
    expandNeededAncestors(expanded, SVO_MAX_LODS);
    size_t units = expanded.size();
    unsigned splits = 0;
    // Nearer roots get the first opportunity to refine. Siblings and
    // further levels are still ranked by the existing admission queue.
    std::stable_sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        return a.distSq < b.distSq;
    });
    for (size_t j=0; j<out.size() && units < capacity; ) {
        const auto c = out[j];
        const auto l = pageKeyLod(c.key);
        if (!l || !split.count(c.key)) { ++j; continue; }
        const auto g = coarseGridFor(gridX,gridY,gridZ,l-1);
        PageKey children[8]{};
        unsigned n = 0;
        for (int h=0; h<8; ++h) {
            const int x = pageKeyX(c.key)*2 + (h&1);
            const int y = pageKeyY(c.key)*2 + ((h>>2)&1);
            const int z = pageKeyZ(c.key)*2 + ((h>>1)&1);
            if (unsigned(x)>=g.x || unsigned(y)>=g.y || unsigned(z)>=g.z) continue;
            const auto child = makePageKey(x,y,z,l-1);
            if (occupied(child)) children[n++] = child;
        }
        if (!n || units+n > capacity) { ++j; continue; }
        units += n;
        ++splits;
        out[j] = {children[0],c.distSq,c.guaranteed};
        for (unsigned i=1;i<n;++i) out.push_back({children[i],c.distSq,c.guaranteed});
    }
    return splits;
}
}
