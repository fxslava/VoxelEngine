#include "core/fields.h"
#include <algorithm>

namespace core::fields {
// A hand-authored set of brush paths relative to a surface pick, in metres.
// All four paths are also replayable using the regular Volume brush.
bool mountainDemo(Point surface) {
    auto& db=library();
    auto& tool=painter();
    if(tool.active()) return false;
    Desc color;
    color.name="Mountain / formations";
    color.description="Linear diagnostic albedo and coverage";
    color.role=Role::Color;
    color.format=Format::BC7;
    color.resolution=.20f;
    const Id rgb=db.create(color);
    if(!rgb) return false;
    Desc weight;
    weight.name="Mountain / mineral weight";
    weight.description="Mineral fraction across the hand-painted contact";
    weight.resolution=color.resolution;
    weight.format=Format::R16;
    const Id scalar=db.create(weight);
    if(!scalar) { db.remove(rgb); return false; }
    struct Path { Value value; float radius, fraction; Point picks[6]; };
    const Path paths[]={
        {{.065f,.15f,.23f,1},1.95f,.16f,{{-7,-6,0},{-4,-6.2f,.2f},{-2,-6.1f,0},{1,-5.7f,0},{4,-5.1f,-.2f},{7,-5,0}}},
        {{.67f,.23f,.075f,1},1.65f,.43f,{{-7,-4,0},{-4,-4.3f,0},{-1,-3.9f,-.1f},{1,-3.5f,0},{3,-3.3f,0},{7,-3,0}}},
        {{.77f,.59f,.31f,1},1.25f,.07f,{{-7,-2.4f,0},{-4,-2.3f,0},{-2,-2.55f,0},{1,-1.7f,.1f},{4,-1.3f,0},{7,-1.2f,0}}},
        {{.03f,.74f,.57f,1},.49f,.95f,{{-3,-5.6f,.2f},{-2,-5,0},{-.6f,-4.65f,0},{.4f,-3.9f,.1f},{1,-2.65f,0},{2,-2.2f,0}}}
    };
    for(auto& path:paths) for(Id id:{scalar,rgb}) {
        Brush brush;
        brush.mode=Mode::Volume;
        brush.radius=path.radius;
        brush.falloff=.28f;
        brush.value=id==rgb ? path.value : Value{path.fraction};
        if(!tool.begin(id,brush)) return false;
        for(auto point:path.picks) {
            for(int i=0;i<3;++i) point[i]+=surface[i];
            if(!tool.move(point)) { tool.end(true); return false; }
        }
        if(!tool.end()) return false;
    }
    overlay()={rgb,Display::RGB,1,false,true,2,surface[2]};
    return true;
}
}
