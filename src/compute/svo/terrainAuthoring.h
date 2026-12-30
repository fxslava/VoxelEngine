#pragma once
#include "terrainStore.h"
#include "core/alphaMapping.h"
#include <atomic>
#include <functional>
#include <string>

namespace compute::svo {
struct TerrainPoint { float x=0, y=0, z=0; };
struct TerrainProgress {
    std::atomic<float> fraction{0};
    std::atomic<bool> cancel{false};
    std::string message; // read after completion only
    float minimum=0, maximum=0;
    uint64_t scratchPeak=0, finePages=0, ancestors=0;
    // Private worker accumulator. Union only changed samples within a batch.
    TerrainBounds changed{};
    bool hasBounds=false;
    void include(double x,double y,double z) {
        const std::array<double,3> point{x,y,z};
        if(!hasBounds) { changed={point,point}; hasBounds=true; return; }
        for(int i=0;i<3;++i) {
            changed.low[i]=std::min(changed.low[i],point[i]);
            changed.high[i]=std::max(changed.high[i],point[i]);
        }
    }
};
struct TerrainImport {
    std::filesystem::path path;
    uint32_t width=8192, height=8192;
    bool bigEndian=false, flipX=false, flipZ=false, transpose=false, nearest=false, centers=false;
    bool unsigned16=false;
    float x=-2500, z=-2500, extentX=5000, extentZ=5000, bottom=0, offset=0, scale=2600;
    uint64_t layer=1;
    int32_t order=0;
    TerrainOp op=TerrainOp::Union;
};
using TerrainProjection = std::function<bool(float x,float z,float& worldHeight)>;
bool importTerrain(TerrainStore&, const TerrainImport&, TerrainProgress&, TerrainProjection projection={});
// Build height metadata and ancestors from this transaction's latest consistent children.
bool putHeightTile(TerrainStore::Transaction&, const VoxelEditGrid&, TerrainPage&);
bool filterHeightAncestors(TerrainStore::Transaction&, const VoxelEditGrid&, uint64_t layer,
                           const std::vector<VoxelChunkKey>& dirty, TerrainProgress&);
enum class TerrainTool { Raise, Lower, Smooth, Flatten, Level, Noise, Terrace, Stamp,
                         Add, Subtract, Inflate, Deflate, ClayBuild };

// Immutable, linear UNORM samples. The worker may retain an alpha while the
// palette switches or removes it. No device handle crosses the editor ABI.
struct AlphaMask {
    std::string name;
    uint32_t width=0, height=0;
    std::vector<uint16_t> pixels;
};
enum class BrushAlignment { Hit, Averaged, Live };
struct BrushProjection {
    std::shared_ptr<const AlphaMask> alpha; // null = solid
    TerrainPoint normal{0,1,0}, tangent{1,0,0}, bitangent{0,0,1};
    float rotation=0, scale=1, intensity=1, depth=1;
    bool inverted=false, ellipsoid=false;
    BrushAlignment alignment=BrushAlignment::Averaged;
    core::AlphaMapping mapping;
    // A repeating world texture has a metric scale independent of brush
    // radius. Project on the dominant plane so a wall still uses both axes.
    void axes(TerrainPoint& u,TerrainPoint& v) const {
        if(!mapping.world) { u=tangent; v=bitangent; return; }
        const float x=std::abs(normal.x),y=std::abs(normal.y),z=std::abs(normal.z);
        if(y>=x && y>=z) { u={1,0,0}; v={0,0,1}; }
        else if(x>=z) { u={0,0,1}; v={0,1,0}; }
        else { u={1,0,0}; v={0,1,0}; }
    }
    bool oriented() const { return alpha || ellipsoid; }
};
struct TerrainDab {
    TerrainPoint center;
    float radius=5, strength=1, hardness=0.25f, falloff=1, reference=0, frequency=1;
    TerrainTool tool=TerrainTool::Raise;
    bool invert=false, square=false;
    BrushProjection projection;
    // Surface-picked Clay advances the current interface. Explicit density
    // dabs remain available for old scripts which can grow solid from air.
    bool surfaceClay=false;
};
// Interactive tools use metres/s or a response rate in inverse seconds.
// Scripted dabs and discrete stamps retain their explicit per-dab strength.
inline float frameStrength(const TerrainDab& d, bool voxel, float seconds) {
    if(d.tool==TerrainTool::Stamp) return d.strength;
    const auto amount=d.strength*seconds;
    const bool linear=voxel ? d.tool==TerrainTool::ClayBuild || d.tool==TerrainTool::Inflate || d.tool==TerrainTool::Deflate ||
                              d.tool==TerrainTool::Noise
                            : d.tool==TerrainTool::Raise || d.tool==TerrainTool::Lower ||
                              d.tool==TerrainTool::Noise;
    return linear ? amount : -std::expm1(-amount);
}
struct TerrainKernelInput {
    TerrainDab dab;
    TerrainPoint origin;
    float pitch;
    const uint8_t* input;
    uint8_t* output;
    uint32_t neighbors;
    bool height=false;
    float bottom=0;
    float* residual=nullptr; // transient Clay Build and Smooth error, in density byte units
};
using TerrainDispatch = std::function<bool(const TerrainKernelInput&)>;
// An optional target of TerrainDispatch. The single-command interface still
// serves validation probes and backends without a private batch.
struct TerrainDabBatch {
    static constexpr unsigned maxBricks=8;
    unsigned limit;
    std::function<bool(const TerrainKernelInput*,unsigned)> submit;
    unsigned heightLimit=1;
    bool operator()(const TerrainKernelInput& cmd) const { return submit(&cmd,1); }
};
TerrainDispatch makeTerrainDispatch(void* device, bool integratedProfile=false);
enum class ChunkRepresentation { Missing, Height, Voxel, Convertible, Protected, Converted };
struct ChunkDiagnostic {
    int x=0,z=0;
    ChunkRepresentation kind=ChunkRepresentation::Missing;
    std::array<float,4> heights{};
};
struct HeightGuard {
    std::function<bool(int,int)> external;
    std::function<void(const ChunkDiagnostic&)> report;
    bool mixed=false;
};
struct TerrainStroke {
    uint64_t layer=1;
    int32_t order=0;
    std::vector<TerrainDab> dabs;
    TerrainDispatch dispatch;
    // Interactive height edits guard the composed surface. Layer-only
    // authoring tools may still edit an explicit underlay non-destructively.
    HeightGuard heightGuard;
};
using TerrainSampler = std::function<bool(VoxelChunkKey, uint8_t*)>; // worker, 32^3 final XZY from private GPU
// Explicitly lossy top-surface projection, never selected implicitly.
bool projectTerrain(TerrainStore&, const TerrainImport&, TerrainProgress&, const TerrainSampler&);
struct TerrainHit { TerrainPoint point, normal; float distance=0; };
enum class TerrainRay { Hit, Miss, Pending };
// Visible interval in metres along a normalized ray. Nonzero normals denote
// clipping boundaries that can expose solid material at either endpoint.
struct TerrainSegment {
    double first=0, last=0;
    TerrainPoint entry{}, exit{};
};
TerrainRay raycastTerrainSegment(const VoxelEditGrid&, const TerrainSampler&, TerrainPoint origin,
                                 TerrainPoint direction, TerrainSegment, TerrainHit&, bool computeNormal=true);
TerrainRay raycastTerrain(const VoxelEditGrid&, const TerrainSampler&, TerrainPoint origin,
                          TerrainPoint direction, float farDistance, TerrainHit&, bool computeNormal=true);
// Append one input batch to the worker's open stroke. Rebuild the touched
// ancestors before exposing any changed samples. A no-op (finePages == 0)
// is valid during dragging. The caller must abort on the first failure.
bool stageHeight(TerrainStore&, TerrainStore::Transaction&, const TerrainStroke&, TerrainProgress&);
bool stageVoxel(TerrainStore&, TerrainStore::Transaction&, const TerrainStroke&, const TerrainSampler&, TerrainProgress&);
bool sculptHeight(TerrainStore&, const TerrainStroke&, TerrainProgress&);
bool sculptVoxel(TerrainStore&, const TerrainStroke&, const TerrainSampler&, TerrainProgress&);
} // namespace compute::svo
