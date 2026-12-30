#pragma once
#include "material/contract.h"
#include "material/proceduralAssets.h"
#include <algorithm>
#include <cmath>

namespace wave6 {
// geoBlend normalizes nonnegative contributions, so independent maxima
// also bound a mixture whose largest factors come from different layers.
struct GeologySupport {
    float clusters=1, jitter=1, rock=1, gravel=1, ao=1;
    static GeologySupport measure(const isolith::materials::Stack& stack) {
        GeologySupport limits;
        auto include=[&](uint64_t id) {
            if(auto asset=isolith::materials::find(stack,id)) {
                const auto& p=asset->params;
                limits.clusters=std::max(limits.clusters,p.clusters);
                limits.jitter=std::max(limits.jitter,p.jitter);
                limits.rock=std::max(limits.rock,p.rockScale);
                limits.gravel=std::max(limits.gravel,p.gravelScale);
                limits.ao=std::max(limits.ao,p.aoRadius);
            }
        };
        include(stack.fallback);
        for(const auto& layer:stack.layers)
            if(layer.enabled && layer.weight>0 && layer.field) include(layer.asset);
        return limits;
    }
    float anchorReach(const Settings& s) const {
        // Both geoBlocks searches include the containing fine cell. Its
        // score bounds the winner even after the maximum slab score bonus.
        const float warp=std::clamp(s.params[1],0.f,1.5f);
        const float delta=.5f+.5f*.24f*jitter;
        const float site=std::sqrt(3.f*delta*delta+6.f*clusters);
        const float block=(site+.5f*.39f*warp)*(128.f/10.f)*rock;
        // geoNearest includes the containing gravel cell. The oblique
        // rotations preserve length. Use the coarsest deposit band.
        const float nearest=std::sqrt(3.f)*(.5f+.5f*.43f);
        const float bend=.5f*.16f*warp*std::sqrt(2.f+1.26f*1.26f);
        const float stone=(nearest+bend)*128.f*1.94f*1.94f*gravel/(.86f*6.f*18.f);
        return std::max(block,stone)/s.tiling;
    }
};
}
