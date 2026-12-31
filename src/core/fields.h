#pragma once
#include "core/alphaMapping.h"
#include <array>
#include <map>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace compute::svo { struct AlphaMask; }
namespace core::fields {
using Id = uint64_t;
using Point = std::array<float,3>;
using Value = std::array<float,4>; // linear [0,1], including colors
enum class Format : uint32_t { R8, R16, RGBA8, BC1, BC4, BC5, BC7 };
enum class Role : uint32_t { Scalar, Pair, Color, Weights, Vegetation, Colormap };
enum class Filter : uint32_t { Nearest, Linear };
struct Desc {
    Id id=0;
    std::string name, description;
    Format format=Format::R16;
    Role role=Role::Scalar;
    Filter filter=Filter::Linear;
    Point origin{};
    float resolution=.25f;
    uint32_t lod=0;
    Value fallback{};
    uint32_t ramPages=4096, gpuPages=8192, diskPages=65536;
    bool visible=true, locked=false, srgb=false;
    float pitch() const { return resolution*float(1u<<lod); }
};
inline int channels(Role role) {
    return role==Role::Scalar || role==Role::Vegetation ? 1 : role==Role::Pair ? 2 : 4;
}
struct Key {
    int32_t x=0,y=0,z=0;
    bool operator==(const Key& k) const {return x==k.x && y==k.y && z==k.z;}
    bool operator<(const Key& k) const {
        return z!=k.z ? z<k.z : y!=k.y ? y<k.y : x<k.x;
    }
};
using Page = std::array<Value,64>; // x + 4*z + 16*y. Centers at i+.5
struct Write { Key key; Page data; };
using Batch=std::map<Id,std::vector<Write>>;
enum class Storage { Empty, Constant, Heightfield2D, SparseVolume3D };
// Each XZ tile covers 16x16 fine cells. Heights are world Y at cell
// centers, sampled once before sculpting. Values are linear UNORM8 per channel.
struct HeightTile {
    static constexpr float hole=-3.402823466e+38F;
    std::array<float,256> heights;
    std::vector<uint8_t> values; // interleaved channels(role), X fastest
    explicit HeightTile(unsigned channels=1) : values(256*channels) { heights.fill(hole); }
};
// Shared vertex coefficients for a large, fully sampled exterior. A 32x32
// block encodes Y16 + secondary weight8. The two editable fields share
// this snapshot but own independent sparse volume overrides.
struct BandGrid {
    static constexpr unsigned edge=32;
    using Tile=std::array<uint32_t,edge*edge>;
    unsigned cells=0;
    float y0=0,range=0;
    std::vector<Tile> blocks;
    unsigned stride() const { return cells/edge+1; }
    uint32_t& at(unsigned x,unsigned z) {
        return blocks[(z/edge)*stride()+x/edge][(z%edge)*edge+x%edge];
    }
    uint32_t at(unsigned x,unsigned z) const {
        return blocks[(z/edge)*stride()+x/edge][(z%edge)*edge+x%edge];
    }
};
struct HeightField {
    std::shared_ptr<const BandGrid> grid;
    bool secondary=false;
    size_t tileCount() const { return grid ? grid->blocks.size() : tiles.size(); }
    float column(const Desc&,int x,int z,Value* stored=nullptr) const;
    float below=1, above=1, feather=.25f;
    std::map<Key,HeightTile> tiles; // (cellX>>4,0,cellZ>>4)
    // Coverage at a world-space center is saturate(min(y-h+below,h+above-y)/feather).
    // Blend each channel from fallback to stored value using coverage.
    Value cell(const Desc&,int x,int y,int z) const;
};
struct Entry { Key key; uint64_t revision; bool constant; Value value; };
struct Stats {
    uint64_t revision=0, ramBytes=0, diskBytes=0, evictions=0;
    uint32_t pages=0, constants=0;
};
struct Change { Id id; Role role; uint64_t revision; Point lo,hi; }; // world bounds
class Library {
    struct Impl;
    std::shared_ptr<Impl> impl;
public:
    Library();
    std::vector<Desc> list() const;
    Desc get(Id) const; // id 0 if absent
    Id create(Desc);
    Id duplicate(Id,const std::string& name);
    bool remove(Id);
    // Material history may detach a generated, empty field and later restore
    // the same ID. Tokens are local to one library and one loaded document.
    class EmptyField {
        friend class Library;
        Desc desc;
        uint64_t generation=0;
    public:
        explicit operator bool() const { return desc.id!=0; }
    };
    bool detachEmpty(Id,EmptyField&);
    bool restoreEmpty(EmptyField&);
    bool update(const Desc&,bool acceptLoss=false);
    Id createHeightfield(Desc, HeightField);
    std::shared_ptr<const HeightField> heightfield(Id) const;
    Storage storage(Id,Key) const;
    std::vector<Entry> overrides(Id) const; // explicit rows only, includes constant erase overrides
    std::vector<Entry> directory(Id) const; // includes virtual pages in finite height support
    // Stream implicit large-grid pages only around the requested inspection point.
    std::vector<Entry> nearby(Id,Point world,int radius) const;
    Stats stats(Id) const;
    bool read(Id,Key,Page&) const; // missing -> fallback, true
    bool readRevision(Id,const Entry&,Page&) const; // stale or erased -> false
    Value sample(Id,Point world) const;
    bool apply(Id,const std::vector<Write>&); // atomic, revisioned
    bool applyBatch(const Batch&);
    std::vector<Change> changes(uint64_t& cursor) const;
    bool save(const std::filesystem::path&) const;
    bool load(const std::filesystem::path&);
    std::string error() const;
};
// Shared editor/render thread state. Scene replacement resets the active library.
Library& library();
enum class Display { Off, Gray, RGB, Red, Green, Blue, Alpha, Automatic };
enum class Visualization { Lit, Selected, Composite };
struct WorldBounds {
    Point lo{}, hi{};
    bool contains(Point p) const {
        for(int i=0;i<3;++i) if(p[i]<lo[i] || p[i]>hi[i]) return false;
        return true;
    }
};
struct IsolationBox {
    WorldBounds bounds;
    bool enabled=false, inverted=false;
    bool retains(Point p) const { return !enabled || bounds.contains(p)!=inverted; }
};
struct Overlay {
    Id selected=0;
    Display display=Display::Off;
    float opacity=.8f;
    bool isolate=true, section=false;
    int axis=2;
    float plane=0; // world coordinate
    bool keepPositive=true; // keep (world[axis] - plane) * clipSign() >= 0
    bool fieldOnly=false;   // explicitly inspect field data even in air
    IsolationBox box;
    Visualization visualization() const {
        return display==Display::Off ? Visualization::Lit :
               isolate ? Visualization::Selected : Visualization::Composite;
    }
    void visualize(Visualization mode) {
        if(mode==Visualization::Lit) display=Display::Off;
        else {
            if(display==Display::Off) display=Display::Automatic;
            isolate=mode==Visualization::Selected;
        }
    }
    Display channel(const Desc& d) const {
        if(display==Display::Off) return display;
        if(isolate && d.id==selected && display!=Display::Automatic) return display;
        return channels(d.role)==1 ? Display::Gray : Display::RGB;
    }
    bool clips() const { return section && !fieldOnly; }
    float clipSign() const { return keepPositive ? 1.f : -1.f; }
};
Overlay& overlay();
struct Residency {
    uint64_t gpuBytes=0, uploads=0, evictions=0;
    uint32_t resident=0, pending=0;
};
Residency residency(Id);
enum class Op { Replace, Erase, Add, Subtract, Smooth, Fill };
enum class Mode { Surface, Volume, Section };
// Distribution tools express edits as occupancy, independent of how the
// assigned mask stores the lane. A raw voxel-mask brush keeps storage semantics.
enum class DensityMask { None, Direct, Inverted, Override };
struct DensityTarget {
    Id field;
    unsigned channel;
    DensityMask mode;
};
struct Brush {
    Op op=Op::Replace;
    Mode mode=Mode::Surface;
    float radius=1, strength=1, falloff=.5f, spacing=.25f;
    uint32_t mask=15;
    Value value{1,1,1,1};
    // falloff remains the width of the soft edge for historical brushes.
    float exponent=1, rotation=0, scale=1;
    bool invert=false, invertAlpha=false;
    int alphaIndex=0;
    std::shared_ptr<const compute::svo::AlphaMask> alpha;
    core::AlphaMapping mapping;
    // Direct mask editing still respects locked assignments, but never
    // redistributes weights to other masks. The default retains layer edits.
    bool directMask=false;
    DensityMask density=DensityMask::None;
};
// Begin once per gesture. move interpolates at spacing*radius. gap suspends interpolation.
class Painter {
    struct Impl;
    std::shared_ptr<Impl> impl;
public:
    explicit Painter(Library&);
    bool begin(Id,const Brush&,const std::vector<DensityTarget>& eraseTargets={});
    void tool(Op,float radius);
    bool move(Point center,Point normal={0,1,0});
    void gap();
    bool end(bool cancel=false);
    bool undo();
    bool redo();
    bool active() const;
    void clear();
};
Painter& painter();
bool mountainDemo(Point surface);
}
