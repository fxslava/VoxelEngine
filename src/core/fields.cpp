#include "core/fields.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <fstream>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <type_traits>

namespace core::fields {
namespace {
namespace fs = std::filesystem;
constexpr uint32_t maxFields=4096, maxPages=1u<<20, maxRam=1u<<17;
constexpr uint32_t noSlot=UINT32_MAX, maxHeightTiles=1u<<16;
int floorDiv(int n,int size) { return n>=0 ? n/size : -1-((-1-n)/size); }
constexpr float farLimit=std::numeric_limits<float>::max();
constexpr Point farLo{-farLimit,-farLimit,-farLimit}, farHi{farLimit,farLimit,farLimit};
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(Key)==12 && sizeof(Page)==1024);

uint64_t nextRevision() {
    // GPU directory entries must not alias earlier incarnations of the same
    // persistent ID when a scene is replaced or reloaded.
    static std::atomic<uint64_t> serial{1};
    return serial.fetch_add(1,std::memory_order_relaxed);
}

bool valid(const Value& v) {
    return std::all_of(v.begin(),v.end(),[](float x){ return x>=0 && x<=1; });
}
bool valid(Key k) {
    // Keep floor(cell) and its immediate neighbours in the signed shader domain.
    auto safe=[](int x){return x>=-536870911 && x<=536870910;};
    return safe(k.x) && safe(k.y) && safe(k.z);
}
const char* validate(const Desc& d) {
    if(d.name.empty() || d.name.size()>255 || d.name.find_first_not_of(" \r\n\t")==std::string::npos ||
       d.description.size()>4096 || d.name.find('\0')!=std::string::npos ||
       d.description.find('\0')!=std::string::npos) return "Invalid field name or description";
    if(d.filter>Filter::Linear || d.lod>16 || !(d.resolution>=.00001f && d.resolution<=100000.f) ||
       !std::all_of(d.origin.begin(),d.origin.end(),[](float x){return std::isfinite(x);}))
        return "Invalid field grid or filter";
    if(!d.ramPages || d.ramPages>maxRam || !d.gpuPages || d.gpuPages>maxPages ||
       !d.diskPages || d.diskPages>maxPages) return "Invalid page budget";
    if(!valid(d.fallback) || (d.role==Role::Vegetation && d.fallback[0]!=.5f) ||
       (d.role==Role::Colormap && d.fallback[3]!=0)) return "Invalid default for field role";
    if(d.srgb && d.role!=Role::Color && d.role!=Role::Colormap) return "Only colors can use sRGB";
    const auto f=d.format;
    switch(d.role) {
    case Role::Scalar:
    case Role::Vegetation:
        if(f==Format::R8 || f==Format::R16 || f==Format::BC4) return nullptr;
        break;
    case Role::Pair:
        if(f==Format::BC5 || f==Format::RGBA8) return nullptr;
        break;
    case Role::Weights:
        if(f==Format::RGBA8 || f==Format::BC7) return nullptr;
        break;
    case Role::Color:
    case Role::Colormap:
        if(f==Format::RGBA8 || f==Format::BC7 || f==Format::BC1) return nullptr;
        break;
    default: break;
    }
    return "Format cannot represent this field role";
}

fs::path uniqueSuffix() {
    static std::atomic<uint64_t> counter{0};
    return ".vvf-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+
           "-"+std::to_string(++counter)+".tmp";
}

// The private working file is never a scene dependency. Cache eviction simply
// drops a clean page. Replacements get fresh slots until all writes succeed.
struct Backing {
    using File=std::unique_ptr<FILE,decltype(&std::fclose)>;
    File file{nullptr,&std::fclose};
    std::vector<uint32_t> free;
    uint32_t slots=0;
    bool open() {
        if(file) return true;
#ifdef _WIN32
        std::error_code ec;
        auto dir=fs::temp_directory_path(ec);
        if(ec) return false;
        FILE* handle=nullptr;
        if(_wfopen_s(&handle,(dir/uniqueSuffix()).c_str(),L"w+bxD")) return false;
        file.reset(handle);
#else
        file.reset(std::tmpfile());
#endif
        return bool(file);
    }
    bool write(const Page& page,uint32_t& slot) {
        if(!open()) return false;
        const uint32_t index=free.empty() ? slots : free.back();
        std::clearerr(file.get());
        if(std::fseek(file.get(),long(index*sizeof(Page)),SEEK_SET)!=0 ||
           std::fwrite(page.data(),sizeof(Page),1,file.get())!=1) return false;
        if(free.empty()) ++slots;
        else free.pop_back();
        slot=index;
        return true;
    }
    bool flush() const { return !file || !std::fflush(file.get()); }
    bool read(uint32_t slot,Page& page) const {
        if(slot>=slots) return false;
        std::clearerr(file.get());
        return !std::fseek(file.get(),long(slot*sizeof(Page)),SEEK_SET) &&
               std::fread(page.data(),sizeof(Page),1,file.get())==1;
    }
};

} // namespace

float HeightField::column(const Desc& d,int x,int z,Value* stored) const {
    if(grid) {
        // Four fine mask samples per source cell. Replicate one guard
        // cell at the boundary for trilinear reconstruction of the edge.
        const int extent=4*int(grid->cells);
        if(x < -1 || z < -1 || x>extent || z>extent) return HeightTile::hole;
        const int a=std::clamp(x,0,extent-1),b=std::clamp(z,0,extent-1);
        const float u=((a&3)+.5f)*.25f,v=((b&3)+.5f)*.25f;
        const unsigned ix=a>>2,iz=b>>2;
        const uint32_t p=grid->at(ix,iz),q=grid->at(ix+1,iz),
                       r=grid->at(ix,iz+1),s=grid->at(ix+1,iz+1);
        auto y=[&](unsigned n){return float(n&65535)*(grid->range/65535.f);};
        const float dx=(y(q)-y(p))*(1-v)+(y(s)-y(r))*v;
        if(stored) {
            const float dz=(y(r)-y(p))*(1-u)+(y(s)-y(q))*u;
            const float h=d.pitch()*4,inv=.5f/std::sqrt(dx*dx+dz*dz+h*h);
            auto pack=[](float t){return float(int(255*std::clamp(t,0.f,1.f)+.5f))/255.f;};
            const unsigned mass=p>>16;
            *stored={float(secondary ? mass : 255-mass)/255.f,pack(.5f-dx*inv),
                     pack(.5f+h*inv),pack(.5f-dz*inv)};
        }
        return grid->y0+y(p)*(1-v)+y(r)*v+u*dx;
    }
    const auto tile=tiles.find({floorDiv(x,16),0,floorDiv(z,16)});
    if(tile==tiles.end()) return HeightTile::hole;
    const auto& data=tile->second;
    const unsigned index=(unsigned(x)&15)+16*(unsigned(z)&15);
    const unsigned count=channels(d.role);
    if(data.values.size()!=count*256) return HeightTile::hole;
    if(stored) for(unsigned c=0;c<count;c++) (*stored)[c]=data.values[index*count+c]/255.f;
    return data.heights[index];
}
Value HeightField::cell(const Desc& d,int x,int y,int z) const {
    Value out=d.fallback,stored{};
    const float height=column(d,x,z,&stored);
    const unsigned count=channels(d.role);
    if(height==HeightTile::hole || !(feather>0) || d.lod>16) return out;
    const double delta=(double(d.origin[1])-height)+(double(y)+.5)*d.pitch();
    const auto weight=float(std::clamp(std::min(delta+below,above-delta)/feather,0.,1.));
    for(unsigned c=0;c<count;++c) {
        const float value=stored[c];
        out[c]=weight>=1 ? value : out[c]+(value-out[c])*weight;
    }
    return out;
}

namespace {
// The authored payload is a 2D snapshot. Keep only sorted virtual addresses
// for the existing residency planner. No implicit brick enters the volume
// cache, backing file, edit log or archive.
struct HeightBase {
    HeightField data;
    std::vector<Key> pages;
    uint64_t bytes=0;
    bool contains(Key key) const { return std::binary_search(pages.begin(),pages.end(),key); }
};

std::shared_ptr<const HeightBase> makeBase(const Desc& desc,HeightField&& data) {
    if((data.tiles.empty() && !data.grid) || data.tiles.size()>maxHeightTiles ||
       !std::isfinite(data.below) || !std::isfinite(data.above) || !std::isfinite(data.feather) ||
       data.below<0 || data.above<0 || !(data.feather>0) || !(data.above>0 || data.below>0))
        return {};
    auto result=std::make_shared<HeightBase>();
    if(data.grid) {
        const auto& g=*data.grid;
        if((std::abs(g.y0-desc.origin[1])+g.range+data.above+data.below)/desc.pitch()>1.e8f ||
           (data.above+data.below)/desc.pitch()>4096 || !data.tiles.empty() || desc.role!=Role::Weights || g.cells<32 || g.cells>8192 ||
           g.cells%32 || !std::isfinite(g.y0) || !(g.range>0) || !std::isfinite(g.y0+g.range) ||
           g.blocks.size()!=size_t(g.stride())*g.stride()) return {};
        for(const auto& block:g.blocks) for(uint32_t word:block) if(word>>24) return {};
        result->bytes=sizeof(HeightBase)+sizeof(BandGrid)+g.blocks.capacity()*sizeof(BandGrid::Tile);
        result->data=std::move(data);
        return result;
    }
    auto& pages=result->pages;
    const double pitch=desc.pitch();
    const size_t channelsPerTile=256*channels(desc.role);
    for(const auto& [k,tile]:data.tiles) {
        // Validate before scaling tile coordinates or converting world Y to int.
        if(k.y || k.x < -134217727 || k.x > 134217726 || k.z < -134217727 || k.z > 134217726 ||
           tile.values.size()!=channelsPerTile) return {};
        result->bytes+=sizeof(decltype(data.tiles)::value_type)+3*sizeof(void*)+tile.values.capacity();
        for(int z=0;z<16;z+=4) for(int x=0;x<16;x+=4) {
            // Union at most sixteen intervals per 4x4 footprint. A cliff with
            // disjoint supports must not allocate the empty gap in between.
            std::array<std::pair<int,int>,16> intervals;
            int count=0;
            for(int dz=0;dz<4;++dz) for(int dx=0;dx<4;++dx) {
                const float h=tile.heights[x+dx+16*(z+dz)];
                if(h==HeightTile::hole) continue;
                if(!std::isfinite(h)) return {};
                const double relative=double(h)-desc.origin[1];
                const double first=std::floor((relative-data.below)/pitch-.5)+1;
                const double last=std::ceil((relative+data.above)/pitch-.5)-1;
                if(first < -2147483644. || last > 2147483643.) return {};
                if(first<=last)
                    intervals[count++]={floorDiv(int(first),4),floorDiv(int(last),4)};
            }
            std::sort(intervals.begin(),intervals.begin()+count);
            int next=INT32_MIN;
            for(int i=0;i<count;++i) {
                const auto [lo,hi]=intervals[i];
                const int start=std::max(next,lo);
                if(start>hi) continue;
                if(size_t(hi-start+1)>maxPages-pages.size()) return {};
                for(int y=start;y<=hi;++y) pages.push_back({4*k.x+x/4,y,4*k.z+z/4});
                next=hi+1;
            }
        }
    }
    std::sort(pages.begin(),pages.end());
    result->bytes+=sizeof(HeightBase)+pages.capacity()*sizeof(Key);
    result->data=std::move(data);
    return result;
}

struct Cached { Key key; Page data; };
struct Row {
    uint64_t revision=0;
    uint32_t slot=noSlot;
    Value value{};
    std::list<Cached>::iterator handle{};
    bool cached=false;
};
struct Field {
    Desc desc;
    uint64_t revision=0,evictions=0;
    std::map<Key,Row> rows;
    std::shared_ptr<const HeightBase> base;
    uint64_t baseRevision=0;
    // Removing a promoted page creates a fresh implicit owner. Other
    // implicit pages keep their revision, including across file repacks.
    std::map<Key,uint64_t> restored;
    size_t overlaps=0;
    bool implicit(Key key) const {
        if(!base) return false;
        const auto& h=base->data;
        if(!h.grid) return base->contains(key);
        const auto n=int(h.grid->cells);
        if(key.x < -1 || key.z < -1 || key.x>n || key.z>n) return false;
        const double lo=desc.origin[1]+(4.*key.y+.5)*desc.pitch()-h.above;
        const double hi=lo+3*desc.pitch()+h.above+h.below;
        for(int z=0;z<4;z++) for(int x=0;x<4;x++) {
            const auto y=h.column(desc,4*key.x+x,4*key.z+z);
            if(y!=HeightTile::hole && y>=lo && y<=hi) return true;
        }
        return false;
    }
    uint64_t stamp(Key key) const {
        const auto it=restored.find(key);
        return it==restored.end() ? baseRevision : it->second;
    }
    void synthesize(Key key,Page& data) const {
        if(!valid(key) || !implicit(key)) { data.fill(desc.fallback); return; }
        for(int y=0;y<4;++y) for(int z=0;z<4;++z) for(int x=0;x<4;++x)
            data[x+4*z+16*y]=base->data.cell(desc,4*key.x+x,4*key.y+y,4*key.z+z);
    }
    bool matchesBase(Key key,const Page& data) const {
        Page original;
        synthesize(key,original);
        return original==data;
    }
    size_t total() const { return rows.size()+((base && !base->data.grid) ? base->pages.size()-overlaps : 0); }
    Backing file;
    std::list<Cached> cache;

    void trim() {
        while(cache.size()>desc.ramPages) {
            rows.at(cache.back().key).cached=false;
            cache.pop_back();
            ++evictions;
        }
    }
    void insert(Key key,Row& row,const Page& data) {
        cache.push_front({key,data});
        row.handle=cache.begin();
        row.cached=true;
        trim();
    }
    bool read(Key key,Page& page) {
        const auto it=rows.find(key);
        if(it==rows.end()) { synthesize(key,page); return true; }
        auto& row=it->second;
        if(row.slot==noSlot) { page.fill(row.value); return true; }
        if(row.cached) {
            cache.splice(cache.begin(),cache,row.handle);
            page=row.handle->data;
        } else {
            if(!file.read(row.slot,page)) return false;
            insert(key,row,page);
        }
        return true;
    }
    Stats stats() const {
        Stats result;
        result.revision=revision;
        result.evictions=evictions;
        result.pages=uint32_t(total());
        result.constants=uint32_t(rows.size())-(file.slots-uint32_t(file.free.size()));
        result.diskBytes=uint64_t(file.slots)*sizeof(Page);
        // Logical bytes including metadata and list links. Excludes allocator
        // headers, C stream buffering and transient transaction scratch.
        result.ramBytes=sizeof(*this)+desc.name.capacity()+desc.description.capacity()+
            rows.size()*(sizeof(decltype(rows)::value_type)+3*sizeof(void*))+
            cache.size()*(sizeof(Cached)+2*sizeof(void*))+file.free.capacity()*sizeof(uint32_t);
        if(base) result.ramBytes+=base->bytes+
            restored.size()*(sizeof(decltype(restored)::value_type)+3*sizeof(void*));
        return result;
    }
};

bool homogeneous(const Page& page) {
    return std::all_of(page.begin()+1,page.end(),[&](const Value& v){return v==page.front();});
}

using Fields=std::map<Id,std::unique_ptr<Field>>;
bool nameTaken(const Fields& fields,const Desc& d) {
    for(const auto& item:fields)
        if(item.first!=d.id && item.second->desc.name==d.name) return true;
    return false;
}

// Compact or duplicate one occupied page at a time, leaving the original live
// until the entire replacement has been flushed. Never resample a runtime codec.
using Edits=std::map<Key,const Page*>;
std::unique_ptr<Field> copyField(const Field& source,const Desc& target,uint64_t rev,const Edits& edits={}) {
    auto out=std::make_unique<Field>();
    out->desc=target;
    out->revision=rev;
    out->base=source.base;
    out->baseRevision=rev;
    if(target.id==source.desc.id) {
        out->evictions=source.evictions+source.cache.size();
        if(target.fallback==source.desc.fallback) {
            out->baseRevision=source.baseRevision;
            out->restored=source.restored;
        }
    }
    for(const auto& [key,old]:source.rows) {
        if(edits.count(key)) continue;
        const bool implicit=out->implicit(key);
        if(!implicit && old.slot==noSlot && old.value==target.fallback) continue;
        Page page;
        if(old.slot!=noSlot && !source.file.read(old.slot,page)) return {};
        if(implicit && target.fallback!=source.desc.fallback) {
            if(old.slot==noSlot) page.fill(old.value);
            if(out->matchesBase(key,page)) continue;
        }
        out->overlaps+=implicit;
        auto& row=out->rows[key];
        row.revision=target.id==source.desc.id ? old.revision : rev;
        row.value=old.value;
        if(old.slot!=noSlot && !out->file.write(page,row.slot)) return {};
    }
    for(const auto& [key,page]:edits) {
        if(out->implicit(key)) {
            if(page) { ++out->overlaps; out->restored.erase(key); }
            else if(source.rows.count(key)) out->restored[key]=rev;
        }
        if(!page) continue;
        auto& row=out->rows[key];
        row.revision=rev;
        if(homogeneous(*page)) row.value=page->front();
        else if(!out->file.write(*page,row.slot)) return {};
    }
    if(!out->file.flush()) return {};
    return out;
}
} // namespace

struct Library::Impl {
    std::mutex guard;
    Fields fields;
    Id next=1;
    uint64_t generation=nextRevision();
    std::string message;
    std::deque<Change> log;
    uint64_t oldest=0, latest=0;
    Field* find(Id id) {
        auto it=fields.find(id);
        return it==fields.end() ? nullptr : it->second.get();
    }
    bool fail(const char* reason) { message=reason; return false; }
    void record(const Desc& desc,uint64_t rev,Point lo=farLo,Point hi=farHi) {
        log.push_back({desc.id,desc.role,rev,lo,hi});
        latest=rev;
        while(log.size()>4096) {
            oldest=log.front().revision;
            log.pop_front();
        }
    }
    bool allowNew(const Desc& d) {
        if(fields.size()>=maxFields || next==UINT64_MAX) return fail("Field limit reached");
        if(auto reason=validate(d)) return fail(reason);
        if(nameTaken(fields,d)) return fail("Field name already exists");
        return true;
    }
};

Library::Library() : impl(std::make_shared<Impl>()) {}
Library& library() { static Library data; return data; }
Overlay& overlay() { static Overlay state; return state; }

std::string Library::error() const {
    std::lock_guard lock(impl->guard);
    return impl->message;
}
std::vector<Desc> Library::list() const {
    std::lock_guard lock(impl->guard);
    std::vector<Desc> result;
    result.reserve(impl->fields.size());
    for(const auto& item:impl->fields) result.push_back(item.second->desc);
    return result;
}
Desc Library::get(Id id) const {
    std::lock_guard lock(impl->guard);
    const auto field=impl->find(id);
    return field ? field->desc : Desc{};
}
Stats Library::stats(Id id) const {
    std::lock_guard lock(impl->guard);
    const auto field=impl->find(id);
    return field ? field->stats() : Stats{};
}
std::shared_ptr<const HeightField> Library::heightfield(Id id) const {
    std::lock_guard lock(impl->guard);
    const auto f=impl->find(id);
    if(!f || !f->base) return {};
    return std::shared_ptr<const HeightField>(f->base,&f->base->data);
}
Storage Library::storage(Id id,Key key) const {
    std::lock_guard lock(impl->guard);
    const auto f=impl->find(id);
    if(!f) return Storage::Empty;
    const auto it=f->rows.find(key);
    if(it!=f->rows.end())
        return it->second.slot==noSlot ? Storage::Constant : Storage::SparseVolume3D;
    return f->implicit(key) ? Storage::Heightfield2D : Storage::Empty;
}
std::vector<Entry> Library::overrides(Id id) const {
    std::lock_guard lock(impl->guard);
    std::vector<Entry> result;
    if(const auto field=impl->find(id)) {
        result.reserve(field->rows.size());
        for(const auto& [key,row]:field->rows)
            result.push_back({key,row.revision,row.slot==noSlot,row.value});
    }
    return result;
}
std::vector<Entry> Library::directory(Id id) const {
    std::lock_guard lock(impl->guard);
    std::vector<Entry> result;
    const auto f=impl->find(id);
    if(!f) return result;
    result.reserve(f->total());
    auto row=f->rows.begin();
    auto explicitEntry=[&] {
        const auto& r=row->second;
        result.push_back({row->first,r.revision,r.slot==noSlot,r.value});
        ++row;
    };
    if(f->base) for(const Key key:f->base->pages) {
        while(row!=f->rows.end() && row->first<key) explicitEntry();
        if(row!=f->rows.end() && row->first==key) explicitEntry();
        else result.push_back({key,f->stamp(key),false,{}});
    }
    while(row!=f->rows.end()) explicitEntry();
    return result;
}
std::vector<Entry> Library::nearby(Id id,Point world,int radius) const {
    auto result=directory(id);
    std::lock_guard lock(impl->guard);
    const auto f=impl->find(id);
    if(!f || !f->base || !f->base->data.grid) return result;
    const auto& h=f->base->data;
    const auto& d=f->desc;
    const float edge=4*d.pitch();
    const int extent=int(h.grid->cells);
    auto center=[&](int i){return int(std::clamp((world[i]-d.origin[i])/edge,0.f,float(extent)));};
    const int cx=center(0),cz=center(2),r=std::clamp(radius,1,64);
    for(int z=std::max(0,cz-r);z<std::min(extent,cz+r);z++)
    for(int x=std::max(0,cx-r);x<std::min(extent,cx+r);x++) {
        const float elevation=h.column(d,x*4+2,z*4+2)-d.origin[1];
        const int start=int(std::floor((elevation-h.below)/edge))-1;
        const int stop=int(std::ceil((elevation+h.above)/edge))+1;
        for(int y=start;y<=stop;y++) {
            const Key k{x,y,z};
            if(!f->rows.count(k) && f->implicit(k)) result.push_back({k,f->stamp(k),false,{}});
        }
    }
    return result;
}
Id Library::createHeightfield(Desc d,HeightField data) {
    // Index the immutable snapshot before taking the publication lock.
    const auto reason=validate(d);
    auto base=reason ? nullptr : makeBase(d,std::move(data));
    std::lock_guard lock(impl->guard);
    impl->message.clear();
    d.id=impl->next;
    if(!impl->allowNew(d)) return 0;
    if(!base) {
        impl->fail("Invalid height tiles, support range or virtual field page count");
        return 0;
    }
    auto f=std::make_unique<Field>();
    f->desc=d;
    f->base=std::move(base);
    f->revision=f->baseRevision=nextRevision();
    Point lo=farHi,hi=farLo;
    for(const auto& k:f->base->pages) {
        const int xyz[]={k.x,k.y,k.z};
        for(int i=0;i<3;++i) {
            const float corner=d.origin[i]+4.f*float(xyz[i])*d.pitch();
            lo[i]=std::min(lo[i],corner-d.pitch());
            hi[i]=std::max(hi[i],corner+5.f*d.pitch());
        }
    }
    if(f->base->data.grid) impl->record(d,f->revision);
    else if(!f->base->pages.empty()) impl->record(d,f->revision,lo,hi);
    impl->fields.emplace(d.id,std::move(f));
    return impl->next++;
}
Id Library::create(Desc d) {
    std::lock_guard lock(impl->guard);
    impl->message.clear();
    d.id=impl->next;
    if(!impl->allowNew(d)) return 0;
    auto field=std::make_unique<Field>();
    field->desc=d;
    field->revision=nextRevision();
    // An empty consumer override is neutral everywhere. Its first write
    // publishes the affected bounds without invalidating the entire world.
    if(d.role!=Role::Vegetation && d.role!=Role::Colormap)
        impl->record(d,field->revision);
    impl->fields.emplace(d.id,std::move(field));
    return impl->next++;
}
Id Library::duplicate(Id id,const std::string& name) {
    std::lock_guard lock(impl->guard);
    impl->message.clear();
    auto source=impl->find(id);
    if(!source) { impl->fail("Unknown field"); return 0; }
    Desc d=source->desc;
    d.name=name;
    d.id=impl->next;
    if(!impl->allowNew(d)) return 0;
    auto field=copyField(*source,d,nextRevision());
    if(!field) { impl->fail("Cannot duplicate working pages"); return 0; }
    impl->record(d,field->revision);
    impl->fields.emplace(d.id,std::move(field));
    return impl->next++;
}
bool Library::remove(Id id) {
    std::lock_guard lock(impl->guard);
    impl->message.clear();
    auto field=impl->find(id);
    if(!field || field->desc.locked) return impl->fail("Unknown or locked field");
    impl->record(field->desc,nextRevision());
    impl->fields.erase(id);
    return true;
}
bool Library::detachEmpty(Id id,EmptyField& token) {
    std::lock_guard lock(impl->guard);
    impl->message.clear();
    auto field=impl->find(id);
    if(token || !field || field->desc.locked || field->base || !field->rows.empty())
        return impl->fail("Only an empty unlocked field can be detached");
    token.desc=field->desc;
    token.generation=impl->generation;
    impl->record(field->desc,nextRevision());
    impl->fields.erase(id);
    return true;
}
bool Library::restoreEmpty(EmptyField& token) {
    std::lock_guard lock(impl->guard);
    impl->message.clear();
    if(!token || token.generation!=impl->generation || impl->find(token.desc.id))
        return impl->fail("Field history does not belong to this document");
    if(!impl->allowNew(token.desc)) return false;
    auto field=std::make_unique<Field>();
    field->desc=token.desc;
    field->revision=nextRevision();
    impl->record(field->desc,field->revision);
    impl->fields.emplace(token.desc.id,std::move(field));
    token={};
    return true;
}
bool Library::update(const Desc& d,bool acceptLoss) {
    std::lock_guard lock(impl->guard);
    impl->message.clear();
    auto f=impl->find(d.id);
    if(!f) return impl->fail("Unknown field");
    if(auto reason=validate(d)) return impl->fail(reason);
    if(nameTaken(impl->fields,d)) return impl->fail("Field name already exists");
    const auto& old=f->desc;
    if(d.role!=old.role) return impl->fail("Channel roles are immutable");
    const bool conversion=d.format!=old.format || d.srgb!=old.srgb;
    const bool grid=d.lod!=old.lod || d.origin!=old.origin || d.resolution!=old.resolution;
    if(old.locked && (conversion || grid || d.fallback!=old.fallback || d.filter!=old.filter))
        return impl->fail("Unlock the field before editing");
    if(grid && (f->base || !f->rows.empty())) return impl->fail("Changing a populated grid requires resampling");
    if(conversion && !acceptLoss && (f->base || !f->rows.empty()))
        return impl->fail("Confirm runtime quantization or compression first");
    if(d.diskPages<f->rows.size()) return impl->fail("Budget below occupied page count");
    auto rev=nextRevision();
    if(d.diskPages<f->file.slots || d.fallback!=old.fallback) {
        auto copy=copyField(*f,d,rev);
        if(!copy) return impl->fail("Cannot compact working pages");
        f=copy.get();
        impl->fields[d.id]=std::move(copy);
    } else {
        f->desc=d;
        f->revision=rev;
        f->trim();
    }
    if(conversion) {
        for(auto& item:f->rows) item.second.revision=rev;
        f->baseRevision=rev;
        f->restored.clear();
    }
    impl->record(d,rev);
    return true;
}
bool Library::read(Id id,Key key,Page& page) const {
    std::lock_guard lock(impl->guard);
    auto field=impl->find(id);
    return field && field->read(key,page);
}
bool Library::readRevision(Id id,const Entry& entry,Page& page) const {
    // Checking and reading under one lock prevents an encoder from stamping
    // a newer (or erased) page with a retired job's revision.
    std::lock_guard lock(impl->guard);
    auto field=impl->find(id);
    if(!field) return false;
    auto it=field->rows.find(entry.key);
    if(it!=field->rows.end()) return it->second.revision==entry.revision && field->read(entry.key,page);
    if(!field->implicit(entry.key) || field->stamp(entry.key)!=entry.revision) return false;
    field->synthesize(entry.key,page);
    return true;
}
Value Library::sample(Id id,Point world) const {
    std::lock_guard lock(impl->guard);
    auto field=impl->find(id);
    if(!field) return {};
    const auto& d=field->desc;
    const bool linear=d.filter==Filter::Linear;
    int base[3];
    float fraction[3];
    for(int i=0;i<3;++i) {
        const float u=(world[i]-d.origin[i])/d.pitch()-(linear ? .5f : 0.f);
        if(!std::isfinite(u) || std::abs(u)>=2147483648.f) return d.fallback;
        base[i]=int(std::floor(u));
        fraction[i]=linear ? u-float(base[i]) : 0;
    }
    Value result{};
    Page page;
    Key previous{};
    bool havePage=false;
    for(int corner=0;corner<(linear ? 8 : 1);++corner) {
        const int dx=corner&1, dy=(corner>>1)&1, dz=corner>>2;
        const float weight=(dx ? fraction[0] : 1-fraction[0])*
                           (dy ? fraction[1] : 1-fraction[1])*
                           (dz ? fraction[2] : 1-fraction[2]);
        if(weight<=0) continue;
        const int x=base[0]+dx,y=base[1]+dy,z=base[2]+dz;
        const Key key{floorDiv(x,4),floorDiv(y,4),floorDiv(z,4)};
        if(field->base && !field->rows.count(key)) {
            const auto value=field->base->data.cell(d,x,y,z);
            for(int c=0;c<4;++c) result[c]+=value[c]*weight;
            continue;
        }
        if(!havePage || !(previous==key)) {
            if(!field->read(key,page)) { impl->fail("Cannot read working page"); return d.fallback; }
            previous=key;
            havePage=true;
        }
        const auto& value=page[(unsigned(x)&3)+4*(unsigned(z)&3)+16*(unsigned(y)&3)];
        for(int c=0;c<4;++c) result[c]+=value[c]*weight;
    }
    return result;
}

bool Library::apply(Id id,const std::vector<Write>& writes) {
    return applyBatch({{id,writes}});
}
bool Library::applyBatch(const Batch& batch) {
    std::lock_guard lock(impl->guard);
    impl->message.clear();
    // Keep old pages reachable until every backing store has flushed.
    struct Plan {
        Edits edits;
        std::unique_ptr<Field> copy;
        std::vector<uint32_t> staged;
        uint64_t revision=0;
        Point lo=farHi,hi=farLo;
    };
    std::map<Id,Plan> plans;
    auto prepare=[&](Id id,const std::vector<Write>& writes,Plan& plan) {
        auto f=impl->find(id);
        if(!f || f->desc.locked) return impl->fail("Unknown or locked field");
        if(writes.empty()) return true;
        const auto budget=f->desc.diskPages;
        if(writes.size()>2ull*budget) return impl->fail("Too many pages in edit");
        auto& edits=plan.edits;
        size_t occupied=f->rows.size(), mixed=0, total=f->total();
        auto& lo=plan.lo; auto& hi=plan.hi;
        for(const auto& w:writes) {
            if(!valid(w.key) || !std::all_of(w.data.begin(),w.data.end(),[](const Value& v){return valid(v);}))
                return impl->fail("Invalid field page");
            const bool constant=homogeneous(w.data);
            const bool implicit=f->implicit(w.key);
            const bool erase=implicit ? f->matchesBase(w.key,w.data) :
                                        constant && w.data.front()==f->desc.fallback;
            if(!implicit) {
                total-=f->rows.count(w.key);
                total+=!erase;
            }
            if(!edits.emplace(w.key,erase ? nullptr : &w.data).second)
                return impl->fail("Duplicate page in edit");
            occupied-=f->rows.count(w.key);
            occupied+=!erase;
            mixed+=!erase && !constant;
            const int xyz[]={w.key.x,w.key.y,w.key.z};
            for(int i=0;i<3;++i) {
                // Include the complete filter footprint on both sides of the page.
                float corner=f->desc.origin[i]+4.f*float(xyz[i])*f->desc.pitch();
                lo[i]=std::min(lo[i],corner-f->desc.pitch());
                hi[i]=std::max(hi[i],corner+5.f*f->desc.pitch());
            }
        }
        if(total>maxPages) return impl->fail("Field exceeds its virtual page limit");
        if(occupied>budget) return impl->fail("Field exceeds its disk page budget");
        const auto rev=plan.revision=nextRevision();
        if(f->file.slots-f->file.free.size()+mixed>budget) {
            // No staging space within the file. Repack live rows into a second,
            // equally bounded generation, then swap only on complete success.
            auto copy=copyField(*f,f->desc,rev,edits);
            if(!copy) return impl->fail("Cannot compact working pages");
            plan.copy=std::move(copy);
            return true;
        }
        plan.staged.reserve(mixed);
        for(const auto& [key,page]:edits) {
            if(!page || homogeneous(*page)) continue;
            uint32_t slot;
            if(!f->file.write(*page,slot)) return impl->fail("Cannot stage field edits");
            plan.staged.push_back(slot);
        }
        return plan.staged.empty() || f->file.flush() || impl->fail("Cannot flush field edits");
    };
    for(const auto& [id,writes]:batch) if(!prepare(id,writes,plans[id])) {
        for(auto& [key,plan]:plans) if(!plan.staged.empty()) {
            auto& free=impl->find(key)->file.free;
            free.insert(free.end(),plan.staged.begin(),plan.staged.end());
        }
        return false;
    }
    for(auto& [id,plan]:plans) {
        if(plan.edits.empty()) continue;
        auto& edits=plan.edits;
        auto& staged=plan.staged;
        auto rev=plan.revision;
        if(plan.copy) impl->fields[id]=std::move(plan.copy);
        else {
            auto f=impl->find(id);
            size_t index=0;
            for(const auto& [key,page]:edits) {
                auto old=f->rows.find(key);
                if(f->implicit(key)) {
                    if(old!=f->rows.end()) {
                        --f->overlaps;
                        if(!page) f->restored[key]=rev;
                    }
                    if(page) {
                        ++f->overlaps;
                        f->restored.erase(key);
                    }
                }
                if(old!=f->rows.end()) {
                    auto& row=old->second;
                    if(row.cached) f->cache.erase(row.handle);
                    if(row.slot!=noSlot) f->file.free.push_back(row.slot);
                    f->rows.erase(old);
                }
                if(!page) continue;
                auto& row=f->rows[key];
                row.revision=rev;
                if(homogeneous(*page)) row.value=page->front();
                else {
                    row.slot=staged[index++];
                    f->insert(key,row,*page);
                }
            }
            if(f->file.free.size()==f->file.slots) f->file=Backing{};
            f->revision=rev;
        }
        impl->record(impl->find(id)->desc,rev,plan.lo,plan.hi);
    }
    return true;
}
std::vector<Change> Library::changes(uint64_t& cursor) const {
    std::lock_guard lock(impl->guard);
    std::vector<Change> result;
    if(cursor==impl->latest) return result;
    if(cursor<impl->oldest || cursor>impl->latest) {
        // Consumers which missed an invalidation must discard stale results,
        // even for roles which no longer have an active field.
        for(uint32_t role=0;role<=uint32_t(Role::Colormap);++role)
            result.push_back({0,Role(role),impl->latest,farLo,farHi});
    } else {
        for(auto it=impl->log.rbegin();it!=impl->log.rend() && it->revision>cursor;++it)
            result.push_back(*it);
        std::reverse(result.begin(),result.end());
    }
    cursor=impl->latest;
    return result;
}
namespace {
// VVF1, little endian: magic, field count, next ID, ascending field records,
// then CRC-32 of all preceding bytes. The archive is the authoring source,
// not an image of a quantized runtime atlas. All counts precede allocation.
// VVF2 extends each descriptor with an XZ tile count and, when nonzero,
// below/above/feather and sorted (key, heights[256], UNORM8 channels).
// Explicit rows follow unchanged. Pure volume documents still write VVF1.
class Archive {
    std::fstream file;
    bool writing;
    uint32_t crc=0xffffffffu;
    bool bytes(void* buffer,size_t size) {
        auto* p=static_cast<char*>(buffer);
        const auto count=std::streamsize(size);
        if(writing) file.write(p,count);
        else file.read(p,count);
        if(!file) return false;
        static constexpr auto table=[] {
            std::array<uint32_t,256> entries{};
            for(uint32_t n=0;n<entries.size();++n) {
                uint32_t v=n;
                for(int bit=0;bit<8;++bit) v=(v>>1)^((v&1) ? 0xedb88320u : 0u);
                entries[n]=v;
            }
            return entries;
        }();
        for(size_t i=0;i<size;++i) crc=(crc>>8)^table[(crc^uint8_t(p[i]))&255u];
        return true;
    }
    bool string(std::string& value,uint32_t maximum) {
        auto length=uint32_t(value.size());
        if(!io(length) || length>maximum) return false;
        if(!writing) value.resize(length);
        return bytes(value.data(),length);
    }
public:
    Archive(const fs::path& path,bool write)
      : file(path,std::ios::binary|(write ? std::ios::out|std::ios::trunc : std::ios::in)),writing(write) {}
    template<class T> bool io(T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        return bytes(&value,sizeof(value));
    }
    // VVF3 uses a reserved tile count for an indexed, shared vertex grid.
    bool grids=false;
    bool header(uint32_t& count,Id& next,bool& hybrid) {
        uint32_t magic=grids ? 0x33465656 : hybrid ? 0x32465656 : 0x31465656;
        if(!io(magic) || (magic!=0x31465656 && magic!=0x32465656 && magic!=0x33465656)) return false;
        grids=magic==0x33465656;
        hybrid=grids || magic==0x32465656;
        return io(count) && count<=maxFields && io(next) && next;
    }
    bool tile(Key& key,HeightTile& tile) {
        return io(key) && io(tile.heights) && bytes(tile.values.data(),tile.values.size());
    }
    bool descriptor(Desc& d,uint32_t& count) {
        uint32_t flags=uint32_t(d.visible)+2*uint32_t(d.locked)+4*uint32_t(d.srgb);
        if(!io(d.id) || !string(d.name,255) || !string(d.description,4096) ||
           !io(d.format) || !io(d.role) || !io(d.filter) || !io(d.origin) || !io(d.resolution) ||
           !io(d.lod) || !io(d.fallback) || !io(d.ramPages) || !io(d.gpuPages) ||
           !io(d.diskPages) || !io(flags) || flags>7 || !io(count) || count>d.diskPages) return false;
        d.visible=(flags&1)!=0;
        d.locked=(flags&2)!=0;
        d.srgb=(flags&4)!=0;
        return !validate(d);
    }
    bool finish() {
        uint32_t expected=~crc,actual=expected;
        if(!io(actual) || actual!=expected) return false;
        if(!writing) return file.peek()==std::char_traits<char>::eof() && !file.bad();
        file.close();
        return bool(file);
    }
};
bool writeArchive(const fs::path& path,const Fields& fields,Id next) {
    Archive out(path,true);
    auto count=uint32_t(fields.size());
    bool hybrid=std::any_of(fields.begin(),fields.end(),[](const auto& f){return bool(f.second->base);});
    std::map<const BandGrid*,uint32_t> grids;
    for(const auto& [id,f]:fields) if(f->base && f->base->data.grid) out.grids=true;
    if(!out.header(count,next,hybrid)) return false;
    for(const auto& item:fields) {
        const auto& f=*item.second;
        auto d=f.desc;
        auto pages=uint32_t(f.rows.size());
        if(!out.descriptor(d,pages)) return false;
        if(hybrid) {
            auto tiles=f.base ? uint32_t(f.base->data.tiles.size()) : 0u;
            if(f.base && f.base->data.grid) tiles=UINT32_MAX;
            if(!out.io(tiles)) return false;
            if(tiles) {
                const auto& data=f.base->data;
                auto below=data.below,above=data.above,feather=data.feather;
                if(!out.io(below) || !out.io(above) || !out.io(feather)) return false;
                if(data.grid) {
                    const auto& g=*data.grid;
                    auto [it,added]=grids.emplace(&g,uint32_t(grids.size()));
                    uint32_t index=it->second,secondary=data.secondary;
                    if(!out.io(index) || !out.io(secondary)) return false;
                    if(added) {
                        auto n=g.cells;
                        float origin=g.y0,range=g.range;
                        if(!out.io(n) || !out.io(origin) || !out.io(range)) return false;
                        for(auto block:g.blocks) if(!out.io(block)) return false;
                    }
                }
                for(const auto& column:data.tiles) {
                    auto key=column.first;
                    auto tile=column.second;
                    if(!out.tile(key,tile)) return false;
                }
            }
        }
        for(const auto& [key,row]:f.rows) {
            auto k=key;
            uint32_t kind=row.slot==noSlot ? 1u : 2u;
            if(!out.io(k) || !out.io(kind)) return false;
            if(kind==1) {
                Value v=row.value;
                if(!out.io(v)) return false;
            } else {
                Page data;
                if(!f.file.read(row.slot,data) || !out.io(data)) return false;
            }
        }
    }
    return out.finish();
}
bool readArchive(const fs::path& path,Fields& fields,Id& next) {
    Archive in(path,false);
    uint32_t count=0;
    bool hybrid=false;
    std::vector<std::shared_ptr<const BandGrid>> grids;
    if(!in.header(count,next,hybrid)) return false;
    for(uint32_t field=0;field<count;++field) {
        auto f=std::make_unique<Field>();
        auto& d=f->desc;
        uint32_t pages=0;
        if(!in.descriptor(d,pages) || !d.id || d.id>=next ||
           (!fields.empty() && fields.rbegin()->first>=d.id) || nameTaken(fields,d)) return false;
        if(hybrid) {
            uint32_t tiles=0;
            if(!in.io(tiles) || (tiles>maxHeightTiles && !(in.grids && tiles==UINT32_MAX))) return false;
            if(tiles) {
                HeightField data;
                if(!in.io(data.below) || !in.io(data.above) || !in.io(data.feather)) return false;
                if(tiles==UINT32_MAX) {
                    uint32_t index=0,secondary=0;
                    if(!in.io(index) || index>grids.size() || !in.io(secondary) || secondary>1) return false;
                    if(index==grids.size()) {
                        auto grid=std::make_shared<BandGrid>();
                        if(!in.io(grid->cells) || grid->cells<32 || grid->cells>8192 || grid->cells%32 ||
                           !in.io(grid->y0) || !in.io(grid->range)) return false;
                        grid->blocks.resize(size_t(grid->stride())*grid->stride());
                        for(auto& block:grid->blocks) if(!in.io(block)) return false;
                        grids.push_back(grid);
                    }
                    data.grid=grids[index];
                    data.secondary=secondary!=0;
                    tiles=0;
                }
                for(uint32_t i=0;i<tiles;++i) {
                    Key key;
                    HeightTile tile(channels(d.role));
                    if(!in.tile(key,tile) || (i && !(data.tiles.rbegin()->first<key))) return false;
                    data.tiles.emplace_hint(data.tiles.end(),key,std::move(tile));
                }
                f->base=makeBase(d,std::move(data));
                if(!f->base) return false;
            }
        }
        for(uint32_t i=0;i<pages;++i) {
            Key k;
            uint32_t kind=0;
            if(!in.io(k) || !valid(k) || (i && !(f->rows.rbegin()->first<k)) || !in.io(kind)) return false;
            auto& row=f->rows[k];
            const bool implicit=f->implicit(k);
            f->overlaps+=implicit;
            if(f->total()>maxPages) return false;
            Page data;
            if(kind==1) {
                if(!in.io(row.value) || !valid(row.value) || (!implicit && row.value==d.fallback)) return false;
                if(implicit) data.fill(row.value);
            } else if(kind==2) {
                if(!in.io(data) || homogeneous(data) ||
                   !std::all_of(data.begin(),data.end(),[](const Value& v){return valid(v);}) ||
                   !f->file.write(data,row.slot)) return false;
            } else return false;
            if(implicit && f->matchesBase(k,data)) return false;
        }
        if(!f->file.flush()) return false;
        fields.emplace(d.id,std::move(f));
    }
    return in.finish();
}
} // namespace

bool Library::save(const fs::path& path) const {
    std::lock_guard lock(impl->guard);
    impl->message.clear();
    if(path.empty()) return impl->fail("Missing field archive path");
    auto stage=path;
    stage+=uniqueSuffix();
    std::error_code ec;
    if(writeArchive(stage,impl->fields,impl->next)) {
        fs::rename(stage,path,ec);
        if(!ec) return true;
    }
    fs::remove(stage,ec);
    return impl->fail("Cannot write field archive");
}
bool Library::load(const fs::path& path) {
    Fields candidate;
    Id next=0;
    const bool success=readArchive(path,candidate,next);
    std::lock_guard lock(impl->guard);
    if(!success) return impl->fail("Invalid field archive or unavailable working storage");
    impl->message.clear();
    const auto rev=nextRevision();
    for(auto& item:candidate) {
        auto& f=*item.second;
        f.revision=f.baseRevision=rev;
        for(auto& row:f.rows) row.second.revision=rev;
    }
    impl->generation=rev;
    impl->fields.swap(candidate);
    impl->next=next;
    impl->log.clear();
    impl->oldest=impl->latest=rev;
    return true;
}
} // namespace core::fields
