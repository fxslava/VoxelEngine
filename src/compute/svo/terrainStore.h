#pragma once
#include "voxelDataProvider.h"
#include "spatialInterest.h"
#include <vector>
#include <mutex>
#include <array>
#include <atomic>
#include <optional>
#include <string>
#include <map>
#include <cfloat>
#include <cmath>
#include <algorithm>
namespace compute::svo {
enum class TerrainKind : uint32_t { Height, Voxel };
enum class TerrainOp : uint32_t { Union, Subtract, Intersect, Masked };
constexpr float TerrainHole = -FLT_MAX;
constexpr unsigned TerrainMaxLayers = 16;
struct TerrainDesc {
    uint64_t layer = 0;
    VoxelChunkKey key{}; // Height identity uses x,z,lod and layer. y is first covered cell.
    int32_t lastY = 0; // inclusive, equal to key.y for voxel
    int32_t order = 0;
    TerrainKind kind = TerrainKind::Height;
    TerrainOp op = TerrainOp::Union;
    float bottom = 0, minimum = 0, maximum = 0; // world Y. bottom is support, never an internal clip
    bool partial = false; // a child has holes even if this filtered page has no missing samples
};
// 1024 float32 world heights in XZ order, TerrainHole is outside support.
// Voxel = 32768 density bytes XZY, then 32768 mask bytes (0 absent, 255 present).
struct TerrainPage { TerrainDesc desc; std::vector<uint8_t> bytes; };
using TerrainStack = std::vector<std::shared_ptr<const TerrainPage>>;
struct TerrainStats {
    uint64_t previewBytes=0, peakPreviewBytes=0; // latest private stroke view, separate from read cache
    uint64_t ramBytes=0, peakBytes=0, metadataBytes=0, diskBytes=0, reads=0, writes=0,
             evictions=0, queueDepth=0, peakQueue=0, errors=0, pages=0;
};
struct TerrainLayerSettings {
    std::string name;
    std::optional<int32_t> order;
    bool visible=true, locked=false, baked=false;
};
struct TerrainLayerInfo {
    uint64_t id=0, pages=0, payloadBytes=0, residentBytes=0;
    TerrainKind kind=TerrainKind::Height;
    TerrainLayerSettings settings;
    int32_t order=0;
    TerrainBounds bounds{};
};
struct BrushCarry;
class TerrainStore {
public:
    TerrainStore();
    ~TerrainStore();
    bool open(const std::filesystem::path& directory, size_t cacheBytes=16<<20, size_t queue=64,
              const std::filesystem::path& immutableBase={});
    void close();
    bool bindGrid(VoxelEditGrid);
    VoxelEditGrid grid() const;
    bool saveTo(const std::filesystem::path& directory, uint64_t expected=UINT64_MAX);
    // Orders a backend's final revision check + packet install against
    // index swaps. No journal I/O, estimate waits or fence waits under this lock.
    std::unique_lock<std::mutex> holdPublication() const;
    uint64_t generation() const;
    uint64_t viewGeneration() const; // includes previews and withdrawals, never a save token
    bool previewFocus(VoxelChunkKey&) const; // advisory ordering of dirty work only
    SpatialInterest previewInterest() const;
    // Exact L0 changed samples for one voxel publication only. A missed
    // revision, history operation or other mutation must use page stamps.
    std::optional<TerrainBounds> voxelChange(uint64_t view) const;
    // Handles are scene scoped and never recycled on reopen. Zero means
    // invalid input. Updating a handle cannot transfer it to another owner.
    VistaHandle registerVista(const VistaRequest&);
    bool updateVista(VistaHandle, const VistaRequest&);
    bool releaseVista(VistaHandle);
    std::vector<SpatialInterest> vistaInterests() const;
    // Called only for a completed feasible cover, with the observed watermark.
    void acknowledgeVista(uint64_t revision) const;
    bool invalidateWorld(const TerrainBounds&); // logical changes only, no reads or grants
    // A renderer can retain one immutable preview while a packet executes.
    // The frame expires on commit, withdrawal or replacement of the stroke.
    struct PreviewFrame;
    std::shared_ptr<const PreviewFrame> capturePreview() const;
    uint64_t revision(VoxelChunkKey, const PreviewFrame* frame=nullptr) const; // local, includes removal
    bool occupied(VoxelChunkKey) const;
    // Visible contributors in one XZ column, without reading payloads.
    std::vector<TerrainDesc> columnLayers(int32_t x,int32_t z) const;
    // Includes positive sample owners, excludes only proven uniform interiors.
    bool mayCross(VoxelChunkKey) const;
    VoxelRead read(VoxelChunkKey, TerrainStack& out, bool wait=false) const;
    // Blocking, only on authoring worker. Height ignores y in lookup.
    VoxelRead lookup(uint64_t layer, TerrainKind, VoxelChunkKey, TerrainPage& out) const;
    TerrainStats stats() const;
    // Layer properties belong to the scene, separate from immutable page bytes.
    std::vector<TerrainLayerInfo> layerList() const;
    std::map<uint64_t,TerrainLayerSettings> layerOverrides() const;
    TerrainLayerSettings layerSettings(uint64_t id) const;
    bool configureLayer(uint64_t id,const TerrainLayerSettings& settings);
    uint64_t layerRevision() const;
    class Transaction {
    public:
        ~Transaction(); // abort if not committed
        bool put(const TerrainPage&);
        bool erase(const TerrainDesc&);
        bool eraseLayer(uint64_t layer);
        // Copy every authored level to an unused top layer, in this transaction.
        bool duplicateLayer(uint64_t source, uint64_t target, const std::atomic<bool>& cancel);
        // Merge selected masked layers into their lowest member. The input
        // order does not determine precedence. Reject conflicting skips.
        bool mergeVoxelLayers(const std::vector<uint64_t>& ids, const std::atomic<bool>& cancel);
        VoxelRead lookup(uint64_t layer, TerrainKind, VoxelChunkKey, TerrainPage& out) const; // read own writes
        // Publish the current uncommitted tail. Destruction withdraws every preview.
        bool preview(uint64_t* outRevision=nullptr, const TerrainBounds* samples=nullptr,
                     const VoxelChunkKey* focus=nullptr, uint64_t owner=0, bool voxel=false);
        // Find an unused order above all authored layers, without reading any payload.
        bool nextLayerOrder(uint64_t newLayer, int32_t& order) const;
        // A nonzero session owner couples a bake to its scene undo command.
        bool commit(uint64_t historyOwner=0,const TerrainBounds* voxelSamples=nullptr);
    private:
        friend class TerrainStore;
        friend struct BrushCarry;
        std::shared_ptr<BrushCarry> carry; // private rounding error, never journaled or published
        struct State;
        std::unique_ptr<State> s;
        Transaction();
    };
    std::unique_ptr<Transaction> begin(uint64_t expected=UINT64_MAX);
    // Put-only editor transaction. Hold one immutable page per touched identity
    // and append only the final version to the journal. Abort on exhaustion.
    static constexpr size_t strokeCapacity=32u<<20;
    std::unique_ptr<Transaction> beginInteractive();
    bool undo(uint64_t historyOwner=0);
    bool redo(uint64_t historyOwner=0);
private:
    struct Impl;
    std::unique_ptr<Impl> m;
};
inline uint8_t terrainBlend(uint8_t a, uint8_t b, TerrainOp op) {
    switch(op) {
    case TerrainOp::Union: return (std::max)(a,b);
    case TerrainOp::Subtract: return (std::min)(a,uint8_t(b>=254 ? 0 : 254-b));
    case TerrainOp::Intersect: return (std::min)(a,b);
    default: return b;
    }
}
inline uint8_t terrainHeight(float h, float y, float step) {
    return uint8_t(std::clamp(127.5f - (y-h)/(2.f*step)*127.f,0.f,255.f));
}
} // namespace compute::svo
