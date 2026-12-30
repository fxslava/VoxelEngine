#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// Runtime snapshot. Engine metres, Y up. Vertex streams are expanded triangle
// lists after pivot subtraction and pre-transform. UV origin is top left.
// RGBA8 is linear with R in the low byte. Tint is terrain/paint influence.
namespace isolith::vegetation {
struct Vertex {
    float x,y,z,tint;
    float nx,ny,nz,pad;
    float u,v;
    uint32_t rgba,reserved;
};
static_assert(sizeof(Vertex)==48);
struct Model {
    std::vector<Vertex> vertices;
    uint32_t width=1,height=1;
    std::vector<uint32_t> albedo{0xffffffffu};
    // XYZ in unsigned RGB, independent tint in A.
    std::vector<uint32_t> normalTint;
    std::vector<float> depth;
    // Top projections only. RGBA8 ground visibility, leaf visibility,
    // perceptual roughness, normal variance. R is independent of alpha.
    std::vector<uint32_t> vista;
};
// Alpha-weighted linear RGB moments of the full-resolution top projection.
struct FootprintStats {
    std::array<float,3> meanAlbedo{}, variance{};
    float coverage=0, clusterSize=0; // mean alpha, unpadded geometric mean side (m)
};
// A separate Y-axis projection, in metres relative to the planted pivot.
// Row zero is min Z, column zero min X. Alpha is fractional coverage,
// independent of the camera billboard cutoff. Empty mips mean unavailable.
struct Footprint {
    float width=0,depth=0,centerX=0,centerZ=0;
    std::vector<Model> mips; // straight linear RGBA8, normal/tint, relative depth
    FootprintStats stats{};
    // Linear RGB and probability. Directional response in vistaOptics.hlsli.
    std::vector<std::array<float,4>> palette;
    std::array<float,4> response{.1714f,.0681f,.0465f,.2894f};
    float frequency=0; // RMS spatial frequency estimate of alpha, cycles per metre
};
struct Asset {
    std::string uri,name;
    std::array<Model,3> lod;
    Model billboard; // quad XY at Z=0, facing +Z. Atlas columns in yaw order.
    uint32_t mode=0,views=1,seed=1; // 0 mesh, 1 facing, 2 crossed, 3 multi-view
    float scaleMin=1,scaleMax=1,yawMin=0,yawMax=360,align=1,inheritance=.5f;
    Footprint footprint;
    float radius=1,cutoff=.45f; // maximum pivot distance before scale
};
// Published on editor thread. Null for unknown references. Hold until upload.
// URI is dist://<id>. Missing mesh LODs are empty, use preceding nonempty LOD.
std::shared_ptr<const Asset> resolve(const std::string& uri);
uint64_t revision();
// IDs installed by the optional Mountain sample loader before scene startup.
inline std::vector<std::string> sampleUris;
}
