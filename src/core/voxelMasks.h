#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>
#include <string>

namespace core::masks {
// VVM1, little endian. Cells are half-open from origin, centers at i+0.5.
// Index sorted by (group,z,y,x), followed by one fixed-size payload per key.
struct Header {
    char magic[4] = {'V','V','M','1'};
    uint32_t lod=2, groups=1, codec=1; // 1 BC7 mode 6, 0 RGBA8
    float origin[3]{}, pitch=1;
    uint32_t count=0, surface=1; // 1 = height-attached, 0 = free volume
};
struct Key {
    int32_t x=0,y=0,z=0;
    uint32_t group=0;
    bool operator==(const Key& k) const {
        return x==k.x && y==k.y && z==k.z && group==k.group;
    }
};
struct Index { Key key; uint32_t crc32; };
struct Page {
    uint64_t support=0; // bit x + 4*z + 16*y
    int16_t height[16]{}; // (worldY - chunkMinY) / pitch * 1024, x+4*z
    uint8_t bytes[256]{}; // 4 XZ planes in Y order. BC7 uses first 64 bytes.
};
static_assert(sizeof(Header)==40 && sizeof(Index)==20 && sizeof(Page)==296);
uint32_t unpackColor(const Page&,bool bc7,unsigned cell);
struct Stats { uint64_t disk=0,index=0,ram=0,reads=0,hits=0,errors=0,evictions=0; };
class Store {
    struct Impl;
    std::shared_ptr<Impl> data;
public:
    // Open before publication. After publication index/header are immutable,
    // and concurrent read, sample, stats and exportTo are safe.
    bool open(const std::filesystem::path&, size_t capacityPages=8192);
    // VVC1 has its own magic, cache and reader. It reuses VVM's sparse
    // storage, with one surface group containing linear RGB and coverage.
    bool openColor(const std::filesystem::path&, size_t capacityPages=8192);
    std::array<float,4> sampleColor(float x,float y,float z,float tolerance) const;
    bool exportTo(const std::filesystem::path&) const;
    Header header() const;
    const std::vector<Index>& index() const;
    bool read(Key, Page&) const;
    Stats stats() const;
    float sample(float x,float y,float z,uint32_t channel,float tolerance) const;
private:
    bool openDataset(const std::filesystem::path&, size_t, bool color);
    std::array<float,4> sampleDataset(float,float,float,uint32_t,float,bool color) const;
};
enum class Mode : uint32_t { Off, Gray, Green, Chunks, Residency, Intersection, Coverage, Color, ColorCoverage, ColorResidency };
struct Options { Mode mode=Mode::Off; uint32_t channel=0; float tolerance=1; };
struct Counters { uint64_t gpuBytes=0,capacity=0,resident=0,uploads=0,evictions=0,misses=0; };
struct View {
    std::shared_ptr<Store> store;
    Options options;
    std::shared_ptr<Store> colormap;
    std::array<float,3> fallback{};
};
View view();
void setOptions(Options);
void activate(std::shared_ptr<Store>,std::shared_ptr<Store> colormap={},std::array<float,3> fallback={});
void report(Counters);
Counters counters();
void reportColor(Counters);
Counters colorCounters();
}
