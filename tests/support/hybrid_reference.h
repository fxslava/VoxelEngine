#pragma once

#include "compute/svo/terrainStore.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"
#include <entt/entt.hpp>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

// This oracle uses only fixture dimensions and the documented byte encoding.
// It does not use CsgTree, compiler opcodes, shader math or host SDF helpers.
namespace hybrid_reference {
using namespace compute::svo;
constexpr int rows[] = {2,3,5,6};
enum Stage { Before, Sphere, Overlap, Moved, TunnelOnly, Restored };
constexpr Stage stages[] = {Before, Sphere, Overlap, Moved, TunnelOnly, Restored};
constexpr const char* names[] = {"base","sphere","overlap","moved","tunnel","restored"};
constexpr int pageBytes = 32*32*32;

inline int underlying(int row, int x, int y, int z) {
    switch (row) {
    case 2: return std::clamp(int(127.5 + 63.5 * (23.25 - y)), 0, 255);
    case 3: return 255;
    case 5: return 160 + ((x + 3*z + 7*y) % 80);
    default: return 25 + ((3*x + 5*z + 7*y) % 211);
    }
}

inline unsigned expected(Stage stage, int row, int x, int y, int z) {
    int value = underlying(row,x,y,z);
    auto cut = [&](double signedDistance) {
        const int limit = std::clamp(int(127.5 + 63.5 * signedDistance), 0, 255);
        value = (std::min)(value, limit);
    };
    if (stage == Sphere || stage == Overlap || stage == Moved) {
        const int dx = x - (stage == Moved ? 12 : 32);
        cut(std::sqrt(double(dx*dx + (y-16)*(y-16) + (z-16)*(z-16))) - 8.125);
    }
    // Both caps lie at least 16 voxels outside the tested slab.
    if (stage == Overlap || stage == Moved || stage == TunnelOnly)
        cut(std::hypot(double(x-34),double(z-16)) - 4.375);
    return unsigned(value);
}

inline void seed(VoxelDataProvider& data, const std::filesystem::path& path) {
    const VoxelEditGrid grid{8,4,8,-128,-32,-128,1};
    if (!data.open(path) || !data.bindGrid(grid)) throw std::runtime_error("Hybrid fixture open");
    auto tx = data.terrain().begin();
    if (!tx) throw std::runtime_error("Hybrid transaction");
    // Surround the solid pair with matching positive X/Z/Y owners. It must
    // be rejected by the height-only surface test before any live edits.
    for (int row : {2,3,4}) for (int cx : {4,5,6}) {
        const float h = row == 2 ? 23.25f : 40.25f;
        TerrainPage tile;
        tile.desc = {1,{0,cx,0,row},row==2 ? 1 : 2,0,TerrainKind::Height,TerrainOp::Union,-16,h,h};
        std::array<float,1024> heights;
        heights.fill(h);
        tile.bytes.resize(sizeof(heights));
        std::memcpy(tile.bytes.data(),heights.data(),sizeof(heights));
        if (!tx->put(tile)) throw std::runtime_error("Hybrid height write");
    }
    for (int cx : {4,5}) {
        TerrainPage tile;
        tile.desc = {2,{0,cx,1,5},1,1,TerrainKind::Voxel,TerrainOp::Masked};
        tile.bytes.resize(2*pageBytes,255);
        for (int i=0;i<pageBytes;++i)
            tile.bytes[i] = uint8_t(underlying(5,32*(cx-4)+i%32,i/1024,(i/32)%32));
        if (!tx->put(tile)) throw std::runtime_error("Hybrid voxel write");
    }
    if (!tx->commit()) throw std::runtime_error("Hybrid commit");
    tx.reset();
    for (int cx : {4,5}) {
        std::array<uint8_t,pageBytes> bytes;
        for (int i=0;i<pageBytes;++i)
            bytes[i] = uint8_t(underlying(6,32*(cx-4)+i%32,i/1024,(i/32)%32));
        if (!data.commitBlocking({0,cx,1,6},bytes.data())) throw std::runtime_error("Hybrid sculpt write");
    }
    if (!data.close() || !data.open(path) || !data.bindGrid(grid))
        throw std::runtime_error("Hybrid cold reopen");
    for (int cx : {4,5}) {
        const VoxelChunkKey k{0,cx,1,3};
        if (!data.terrain().occupied(k) || data.terrain().mayCross(k))
            throw std::runtime_error("Expected a fully solid interior page");
    }
}

inline void configure(entt::registry& scene, Stage stage) {
    scene.clear();
    auto node = [&](uint64_t id, float x, float y, float z) {
        const auto e = scene.create();
        scene.emplace<core::UUIDComponent>(e,core::UUIDComponent{id});
        scene.emplace<core::VoxelNodeComponent>(e);
        auto& transform = scene.emplace<core::transform>(e);
        transform.position = {x,y,z};
        transform.currentMatrix = transform.getMatrix();
        return e;
    };
    for (int row : rows) {
        auto cutter = [&](bool cylinder) {
            const uint64_t id = 100 + 4*row + (cylinder ? 2 : 0);
            const auto leaf = node(id,cylinder ? 34.f : (stage == Moved ? 12.f : 32.f),
                                    16.f, float(32*row-128+16));
            auto& shape = scene.emplace<core::VoxelPrimitiveComponent>(leaf);
            if (cylinder) {
                shape.kind = core::VoxelPrimitiveKind::Cylinder;
                auto& c = scene.emplace<core::VoxelCylinderComponent>(leaf);
                c.radius = 4.375f;
                c.height = 64.f;
            } else {
                shape.kind = core::VoxelPrimitiveKind::Sphere;
                scene.emplace<core::VoxelSphereComponent>(leaf).radius = 8.125f;
            }
            const auto wrapper = node(id+1,0,0,0);
            auto& layer = scene.emplace<core::ProceduralLayerComponent>(wrapper);
            layer.blendMode = core::VoxelBlendMode::Subtract;
            layer.content = id;
            layer.layerOrder = int(id);
        };
        if (stage == Sphere || stage == Overlap || stage == Moved) cutter(false);
        if (stage == Overlap || stage == Moved || stage == TunnelOnly) cutter(true);
    }
}

template<class Sample>
void verify(const char* backend, Stage stage, int row, int cx, int width, Sample sample) {
    for (int y=0;y<32;++y) for (int z=0;z<32;++z) for (int x=0;x<width;++x) {
        const int wx=32*(cx-4)+x;
        const unsigned want=expected(stage,row,wx,y,z);
        const unsigned got=sample(x,y,z);
        if (got != want) {
            std::fprintf(stderr,"%s %s (%d,%d,%d) got %u expected %u, base %d\n",
                         backend,names[stage],wx,y,32*row-128+z,got,want,underlying(row,wx,y,z));
            throw std::runtime_error("Hybrid density mismatch");
        }
    }
}
}
