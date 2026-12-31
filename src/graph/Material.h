#pragma once
#include "graph/Graph.h"

namespace sg {
inline Product generateMaterial(const Graph& graph,const Registry& library,int variant) {
    Domain d{"Material","SurfaceMaterial","SurfaceMaterial EvaluateMaterial(MaterialContext ctx)",
        {{"WorldPosition","ctx.position"},{"SurfaceNormal","ctx.normal"},{"UV","ctx.position.xz"},
         {"Footprint","ctx.footprint"},{"VoxelMask","ctx.mask"},{"Elevation","ctx.position.y"},
         {"Slope","(1-abs(ctx.normal.y))"},{"LOD","ctx.lod"},{"Seed","ctx.seed"},{"Context","ctx"}},{}};
    d.binding=[](const Slot& s,size_t index)->std::string {
        std::string load="sgParam("+std::to_string(index)+")";
        if(s.type=="TextureIndex") return "uint("+load+".x)";
        if(s.type=="Texture2D") return "Textures[uint("+load+".x)]";
        if(s.type=="SamplerState") return "texSampler";
        if(s.type=="bool") return "("+load+".x!=0)";
        if(s.type=="int" || s.type=="uint") return s.type+"("+load+".x)";
        if(s.type=="float") return load+".x";
        if(s.type=="float2") return load+".xy";
        if(s.type=="float3") return load+".xyz";
        if(s.type=="float4") return load;
        return {};
    };
    auto p=generate(graph,library,d);
    std::string prefix="#include \"graphDomain.hlsli\"\n";
    if(variant>=0) {
        prefix+="#define ISOLITH_GRAPH 1\n";
        if(variant&1) prefix+="#define GEO_AUTHORED 1\n";
    }
    const char* file=variant<0?"graphPreview.hlsl":variant&2?"geoBakeP7a.hlsl":"geoBake.hlsl";
    p.source=prefix+p.source+"\n#include \""+file+"\"\n";
    return p;
}
}
