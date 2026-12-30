#include "core/voxelMasks.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <tuple>

namespace core::masks {
namespace {
constexpr uint32_t none = UINT32_MAX;
constexpr uint32_t maxDirectory = 4u << 20;
constexpr uint32_t maxCache = 128u << 10;
constexpr size_t compressedBytes = offsetof(Page,bytes) + 64;

bool lessKey(const Key& a, const Key& b) {
    return std::tie(a.group,a.z,a.y,a.x) < std::tie(b.group,b.z,b.y,b.x);
}

uint32_t crc32(const Page& page, size_t length) {
    static constexpr auto table = [] {
        std::array<uint32_t,256> entries{};
        for (uint32_t i=0; i<entries.size(); ++i) {
            uint32_t value=i;
            for (int bit=0; bit<8; ++bit)
                value=(value>>1)^((value&1) ? 0xedb88320u : 0u);
            entries[i]=value;
        }
        return entries;
    }();
    const auto* bytes=reinterpret_cast<const uint8_t*>(&page);
    uint32_t crc=0xffffffffu;
    for (size_t i=0; i<length; ++i) crc=(crc>>8)^table[(crc^bytes[i])&255];
    return ~crc;
}

// Mode 6 stores seven bits per endpoint component and a shared eighth
// bit per endpoint. Texel zero is the three-bit anchor of the 4x4 block.
float decode(const Page& page, bool bc7, unsigned cell, unsigned c) {
    if (!bc7) return float(page.bytes[4*cell+c])/255.f;
    uint64_t bits[2];
    std::memcpy(bits,page.bytes+16*(cell/16),sizeof(bits));
    unsigned a=unsigned((bits[0]>>(7+14*c))&127)*2+unsigned(bits[0]>>63);
    unsigned b=unsigned((bits[0]>>(14+14*c))&127)*2+unsigned(bits[1]&1);
    unsigned i=cell%16;
    unsigned selector=unsigned(i ? (bits[1]>>(4*i))&15 : (bits[1]>>1)&7);
    constexpr unsigned factors[16]={0,4,9,13,17,21,26,30,34,38,43,47,51,55,60,64};
    unsigned t=factors[selector];
    return float((a*(64-t)+b*t+32)>>6)/255.f;
}
}

uint32_t unpackColor(const Page& page,bool bc7,unsigned cell) {
    if(cell>=64) return 0;
    uint32_t rgba=0;
    for(unsigned c=0;c<4;c++) rgba|=uint32_t(decode(page,bc7,cell,c)*255.f+.5f)<<(8*c);
    return rgba;
}

struct Store::Impl {
    Header info;
    std::vector<Index> directory;
    std::ifstream input;
    size_t stride=0;
    uint64_t payloadStart=0, cursor=0;
    std::mutex guard;
    Stats totals;

    // Fixed pool with an intrusive MRU list and one cache handle per
    // occupied directory row. Negative lookups never reserve a slot.
    struct Slot {
        uint32_t row=none, prev=none, next=none;
    };
    std::vector<Slot> slots;
    // Keep the verified on-disk representation throughout residency. Only
    // the caller's Page is padded to the maximum supported payload size.
    std::vector<uint8_t> payloads;
    std::vector<uint32_t> handles;
    uint32_t head=none, tail=none, used=0;

    void promote(uint32_t slot) {
        if (head==slot) return;
        auto& item=slots[slot];
        if (item.prev!=none) slots[item.prev].next=item.next;
        if (item.next!=none) slots[item.next].prev=item.prev;
        if (tail==slot) tail=item.prev;
        item.next=head;
        item.prev=none;
        if (head!=none) slots[head].prev=slot;
        else tail=slot;
        head=slot;
    }

    // Only called under guard. Reads are verified before becoming visible
    // to either the renderer or the independent snapshot writer.
    bool load(uint32_t row, Page& page) {
        ++totals.reads;
        uint64_t offset=payloadStart+row*stride;
        if (cursor!=offset) {
            input.clear();
            input.seekg(static_cast<std::streamoff>(offset));
        }
        cursor=UINT64_MAX;
        bool valid=bool(input.read(reinterpret_cast<char*>(&page),std::streamsize(stride))) &&
                   page.support && crc32(page,stride)==directory[row].crc32;
        if (info.codec) {
            for (int i=0; i<4; ++i) valid=valid && (page.bytes[16*i]&127)==64;
        }
        if (!valid) {
            ++totals.errors;
            page={};
            return false;
        }
        cursor=offset+stride;
        return true;
    }
};

bool Store::open(const std::filesystem::path& path, size_t capacityPages) {
    return openDataset(path,capacityPages,false);
}

bool Store::openColor(const std::filesystem::path& path, size_t capacityPages) {
    return openDataset(path,capacityPages,true);
}

bool Store::openDataset(const std::filesystem::path& path,size_t capacityPages,bool color) {
    auto state=std::make_shared<Impl>();
    auto& in=state->input;
    in.open(path,std::ios::binary|std::ios::ate);
    if (!in) return false;
    auto length=in.tellg();
    auto& h=state->info;
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(&h),sizeof(h)) ||
        std::memcmp(h.magic,color ? "VVC1" : "VVM1",4)!=0 ||
        (color && (h.groups!=1 || h.surface!=1)) || (h.lod!=2 && h.lod!=3) ||
        h.groups==0 || h.groups>64 || h.codec>1 || h.surface>1 ||
        !(h.pitch>0) || !std::isfinite(h.pitch) || h.count>maxDirectory) return false;
    for (float a:h.origin) if (!std::isfinite(a)) return false;
    state->stride=h.codec ? compressedBytes : sizeof(Page);
    state->payloadStart=sizeof(Header)+sizeof(Index)*h.count;
    state->totals.disk=state->payloadStart+state->stride*h.count;
    if (length!=std::streampos(static_cast<std::streamoff>(state->totals.disk))) return false;

    auto& directory=state->directory;
    directory.resize(h.count);
    if (h.count && !in.read(reinterpret_cast<char*>(directory.data()),
                            std::streamsize(h.count*sizeof(Index)))) return false;
    for (uint32_t i=0; i<h.count; ++i) {
        const auto& key=directory[i].key;
        if (key.group>=h.groups || (i && !lessKey(directory[i-1].key,key))) return false;
    }
    state->cursor=state->payloadStart;
    state->handles.resize(h.count,none);
    state->slots.resize(std::min<size_t>({capacityPages,h.count,maxCache}));
    state->payloads.resize(state->slots.size()*state->stride);
    state->totals.index=directory.capacity()*sizeof(Index)+state->handles.capacity()*sizeof(uint32_t);
    state->totals.ram=state->slots.capacity()*sizeof(Impl::Slot)+state->payloads.capacity();
    data=std::move(state);
    return true;
}

Header Store::header() const { return data ? data->info : Header{}; }

const std::vector<Index>& Store::index() const {
    static const std::vector<Index> empty;
    return data ? data->directory : empty;
}

Stats Store::stats() const {
    if (!data) return {};
    std::lock_guard lock(data->guard);
    return data->totals;
}

bool Store::read(Key key, Page& out) const {
    out={};
    const auto& d=index();
    const auto it=std::lower_bound(d.begin(),d.end(),key,
        [](const Index& entry, const Key& target){return lessKey(entry.key,target);});
    if (it==d.end() || !(it->key==key)) return false;
    uint32_t row=uint32_t(it-d.begin());
    auto& state=*data;
    std::lock_guard lock(state.guard);
    auto& slot=state.handles[row];
    if (slot!=none) {
        ++state.totals.hits;
        std::memcpy(&out,state.payloads.data()+slot*state.stride,state.stride);
    } else {
        if (!state.load(row,out)) return false;
        if (state.slots.empty()) return true;
        if (state.used<state.slots.size()) slot=state.used++;
        else {
            slot=state.tail;
            state.handles[state.slots[slot].row]=none;
            ++state.totals.evictions;
        }
        state.slots[slot].row=row;
        std::memcpy(state.payloads.data()+slot*state.stride,&out,state.stride);
    }
    state.promote(slot);
    return true;
}

// The scene transaction owns the new generation and removes any partial
// files on failure. Never overwrite an existing target or export stale hits.
bool Store::exportTo(const std::filesystem::path& path) const {
    if (!data) return false;
#ifdef _WIN32
    FILE* file=nullptr;
    if (_wfopen_s(&file,path.c_str(),L"wbx")) return false;
#else
    FILE* file=std::fopen(path.c_str(),"wbx");
    if (!file) return false;
#endif
    std::unique_ptr<FILE,decltype(&std::fclose)> output(file,&std::fclose);
    if (std::fwrite(&data->info,sizeof(Header),1,file)!=1 ||
        (!index().empty() && std::fwrite(index().data(),sizeof(Index),index().size(),file)!=index().size()))
        return false;
    for (uint32_t row=0; row<data->info.count; ++row) {
        Page page;
        {
            std::lock_guard lock(data->guard);
            if (!data->load(row,page)) return false;
        }
        if (std::fwrite(&page,data->stride,1,file)!=1) return false;
    }
    return std::fclose(output.release())==0;
}

float Store::sample(float x,float y,float z,uint32_t channel,float tolerance) const {
    return sampleDataset(x,y,z,channel,tolerance,false)[0];
}

std::array<float,4> Store::sampleColor(float x,float y,float z,float tolerance) const {
    return sampleDataset(x,y,z,0,tolerance,true);
}

std::array<float,4> Store::sampleDataset(float x,float y,float z,uint32_t channel,float tolerance,bool color) const {
    const auto h=header();
    if (!h.count || (h.magic[2]=='C')!=color || channel/4>=h.groups ||
        (h.surface && (!std::isfinite(tolerance) || tolerance<0))) return {};
    const float g[]={(x-h.origin[0])/h.pitch,(y-h.origin[1])/h.pitch,(z-h.origin[2])/h.pitch};
    int first[3];
    float fraction[3];
    for (int i=0; i<3; ++i) {
        // Leave room for both neighbouring centres and the vertical search.
        if (!std::isfinite(g[i]) || std::abs(g[i])>=2147483648.f) return {};
        first[i]=int(std::floor(g[i]-.5f));
        fraction[i]=g[i]-.5f-float(first[i]);
    }
    const auto chunk=[](int cell) { return cell>=0 ? cell/4 : -1-((-1-cell)/4); };
    std::array<float,4> result{};
    float coverage=0, height=0;
    for (int tap=0; tap<(h.surface ? 4 : 8); ++tap) {
        const int dx=tap&1, dy=tap>>2, dz=(tap>>1)&1;
        const float factor=(dx ? fraction[0] : 1-fraction[0])*
                           (dz ? fraction[2] : 1-fraction[2])*
                           (h.surface ? 1.f : (dy ? fraction[1] : 1-fraction[1]));
        if (factor<=0) continue;
        const int cx=first[0]+dx, cz=first[2]+dz;
        const unsigned xz=(unsigned(cx)&3)+4*(unsigned(cz)&3);
        constexpr int offsets[]={0,-1,1};
        for (int i=0; i<(h.surface ? 3 : 1); ++i) {
            const int cy=h.surface ? int(std::floor(g[1]))+offsets[i] : first[1]+dy;
            Key key{chunk(cx),chunk(cy),chunk(cz),channel/4};
            const unsigned cell=xz+16*(unsigned(cy)&3);
            Page page;
            if (!read(key,page) || !(page.support&(uint64_t(1)<<cell))) continue;
            if (color) {
                const float alpha=factor*decode(page,h.codec!=0,cell,3);
                for (unsigned c=0; c<3; ++c) result[c]+=alpha*decode(page,h.codec!=0,cell,c);
                result[3]+=alpha;
            } else result[0]+=factor*decode(page,h.codec!=0,cell,channel%4);
            coverage+=factor;
            height+=factor*(4.f*float(key.y)+float(page.height[xz])/1024.f);
            break;
        }
    }
    // The mask retains zero weight outside support. Colors normalize RGB
    // by covered area to avoid dark seams and preserve coverage separately.
    if (coverage<=0 || (h.surface &&
        std::abs(h.pitch*(g[1]-height/std::max(coverage,1e-8f)))>tolerance)) return {};
    if (color && result[3]>0)
        for (unsigned c=0; c<3; ++c) result[c]/=result[3];
    for (auto& value:result) value=std::clamp(value,0.f,1.f);
    return result;
}
}
