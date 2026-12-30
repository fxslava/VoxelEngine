#pragma once
#include "material/proceduralAssets.h"
#include <map>

namespace isolith::materials {
// The upload owns this table. It contains only the fallback and active
// terrain assignments, never unassigned assets in the browser.
class CompiledMinerals {
    using Color=std::array<float,3>;
    using Spans=std::array<uint32_t,4>;
    std::map<Color,uint32_t> indices;
    std::map<Id,Spans> compiled;
public:
    struct Entry {uint32_t color; float cumulative;};
    std::vector<Color> colors;
    std::vector<Entry> cdf;

    const Spans& add(const Asset& asset) {
        auto [it,inserted]=compiled.try_emplace(asset.id);
        auto& spans=it->second;
        if(!inserted) return spans;
        for(unsigned component=0;component<4;++component) {
            const auto start=uint32_t(cdf.size());
            forMinerals(asset.palette[component],[&](const Color& color,float p) {
                auto [index,fresh]=indices.try_emplace(color,uint32_t(colors.size()));
                if(fresh) colors.push_back(color);
                cdf.push_back({index->second,p});
            });
            // High 24 bits are an entry offset, low byte counts positive
            // intervals. A repeated assignment reuses all four spans.
            spans[component]=(start<<8)|uint32_t(cdf.size()-start);
        }
        return spans;
    }
};
}
