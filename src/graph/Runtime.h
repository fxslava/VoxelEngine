#pragma once
#include "graph/Graph.h"
struct ID3D12PipelineState;
namespace sg {
std::vector<std::string> assets();
void assign(const std::string& path);
std::string assigned();
void variant(bool authored,bool p7a);
ID3D12PipelineState* bakePSO(bool authored,bool p7a);
uint64_t revision();
unsigned parameters();

Graph loadAsset(const Path&);
Path baseGraph(const Path&);
void saveInstance(const Graph& overrides,const Path& base,const Path& target);
const Registry& registry();
struct Preview {
    uint64_t image=0; // ImTextureID, square
    bool pending=false;
    std::string status, source, error;
};
// geometry 0 plane 1 sphere 2 cube 3 terrain
// channel 0 lit 1 albedo 2 normal 3 height 4 roughness 5 AO 6 projections 7 blend
const Preview& preview(const Graph& draft,int geometry,int channel);
void apply(const std::string& path); // refresh assigned if it or its base was saved
}

