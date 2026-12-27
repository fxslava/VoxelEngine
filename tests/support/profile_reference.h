#pragma once
#include "scene/sceneComponents.h"
#include "scene/transform.h"
#include <entt/entt.hpp>
#include <cstdio>
#include <stdexcept>

namespace profile_reference {
enum Profile { Cone, Inverted, Frustum, Ring };
constexpr Profile profiles[] = {Cone, Inverted, Frustum, Ring};

// Two neighbouring pages. Place the same profile in air on the left,
// subtract it from a solid box on the right, with one metre per sample.
inline void configure(entt::registry& scene, Profile profile) {
    scene.clear();
    auto primitive = [&](uint64_t id, float x, core::VoxelPrimitiveKind kind, bool cut) {
        const auto e = scene.create();
        scene.emplace<core::UUIDComponent>(e,core::UUIDComponent{id});
        scene.emplace<core::VoxelNodeComponent>(e);
        auto& transform = scene.emplace<core::transform>(e);
        transform.position = {x,16,16};
        transform.updateHistory();
        scene.emplace<core::VoxelPrimitiveComponent>(e).kind = kind;
        const auto root = scene.create();
        scene.emplace<core::UUIDComponent>(root,core::UUIDComponent{id+1});
        scene.emplace<core::VoxelNodeComponent>(root);
        scene.emplace<core::transform>(root);
        auto& layer = scene.emplace<core::ProceduralLayerComponent>(root);
        layer.content = id;
        layer.layerOrder = int(id);
        layer.blendMode = cut ? core::VoxelBlendMode::Subtract : core::VoxelBlendMode::Union;
        return e;
    };
    using Kind = core::VoxelPrimitiveKind;
    const auto box = primitive(10,48,Kind::Box,false);
    scene.emplace<core::VoxelBoxComponent>(box).extents = {30,30,30};
    for (int i=0; i<2; ++i) {
        const auto kind = profile == Ring ? Kind::Torus :
                          profile == Frustum ? Kind::TruncatedCone : Kind::Cone;
        const auto e = primitive(12+2*i,16.f+32.f*i,kind,i!=0);
        if (profile == Ring)
            scene.emplace<core::VoxelTorusComponent>(e,core::VoxelTorusComponent{6,2});
        else
            scene.emplace<core::VoxelConeComponent>(e,core::VoxelConeComponent{
                profile == Inverted ? 0.f : 8.f,
                profile == Inverted ? 8.f : profile == Frustum ? 4.f : 0.f, 16});
    }
}

// Exact probes from cap planes and the known slopes 1/2 and 1/4.
// Signed distance one radial unit from the wall is 2/sqrt(5) or
// 4/sqrt(17). These round to density 70/184 and 65/189 respectively.
template<class Sample>
void verify(const char* backend, Profile profile, Sample sample) {
    auto probe = [&](int radial, int y, unsigned add, unsigned cut) {
        for (int page = 0; page < 2; ++page) {
            unsigned actual = sample(page,16+radial,16+y,16);
            const auto expected = page ? cut : add;
            if (actual != expected) {
                std::fprintf(stderr,"%s profile %d page %d radius %d y %d got %u expected %u\n",
                             backend,int(profile),page,radial,y,actual,expected);
                throw std::runtime_error("Procedural profile mismatch");
            }
        }
    };
    probe(12,0,0,255);
    if (profile == Ring) {
        probe(0,0,0,255);
        probe(4,0,127,127);
        probe(6,0,254,0);
        probe(6,2,127,127);
        probe(8,0,127,127);
        return;
    }
    probe(0,8,127,127);
    probe(0,-8,127,127);
    probe(0,0,255,0);
    if (profile == Frustum) {
        probe(6,0,127,127);
        probe(5,0,189,65);
        probe(7,0,65,189);
        probe(5,4,127,127);
        probe(7,-4,127,127);
    } else {
        const int tip = profile == Inverted ? -1 : 1;
        probe(4,0,127,127);
        probe(3,0,184,70);
        probe(5,0,70,184);
        probe(2,4*tip,127,127);
        probe(6,-4*tip,127,127);
        probe(0,9*tip,64,191);
    }
}
}
