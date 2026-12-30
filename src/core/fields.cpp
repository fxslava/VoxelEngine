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
constexpr uint32_t noSlot=UINT32_MAX;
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
        if(it==rows.end()) { page.fill(desc.fallback); return true; }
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
        result.pages=uint32_t(rows.size());
        result.constants=result.pages-(file.slots-uint32_t(file.free.size()));
        result.diskBytes=uint64_t(file.slots)*sizeof(Page);
        // Logical bytes including metadata and list links. Excludes allocator
        // headers, C stream buffering and transient transaction scratch.
        result.ramBytes=sizeof(*this)+desc.name.capacity()+desc.description.capacity()+
            rows.size()*(sizeof(decltype(rows)::value_type)+3*sizeof(void*))+
            cache.size()*(sizeof(Cached)+2*sizeof(void*))+file.free.capacity()*sizeof(uint32_t);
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
    if(target.id==source.desc.id) out->evictions=source.evictions+source.cache.size();
    for(const auto& [key,old]:source.rows) {
        if(edits.count(key)) continue;
        if(old.slot==noSlot && old.value==target.fallback) continue;
        auto& row=out->rows[key];
        row.revision=target.id==source.desc.id ? old.revision : rev;
        row.value=old.value;
        if(old.slot!=noSlot) {
            Page page;
            if(!source.file.read(old.slot,page) || !out->file.write(page,row.slot)) return {};
        }
    }
    for(const auto& [key,page]:edits) {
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
std::vector<Entry> Library::directory(Id id) const {
    std::lock_guard lock(impl->guard);
    std::vector<Entry> result;
    if(const auto field=impl->find(id)) {
        result.reserve(field->rows.size());
        for(const auto& [key,row]:field->rows)
            result.push_back({key,row.revision,row.slot==noSlot,row.value});
    }
    return result;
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
    if(token || !field || field->desc.locked || !field->rows.empty())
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
    if(grid && !f->rows.empty()) return impl->fail("Changing a populated grid requires resampling");
    if(conversion && !acceptLoss && !f->rows.empty())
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
    if(conversion) for(auto& item:f->rows) item.second.revision=rev;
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
    return it!=field->rows.end() && it->second.revision==entry.revision && field->read(entry.key,page);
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
    const auto chunk=[](int cell){return cell>=0 ? cell/4 : -1-((-1-cell)/4);};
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
        const Key key{chunk(x),chunk(y),chunk(z)};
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
        size_t occupied=f->rows.size(), mixed=0;
        auto& lo=plan.lo; auto& hi=plan.hi;
        for(const auto& w:writes) {
            if(!valid(w.key) || !std::all_of(w.data.begin(),w.data.end(),[](const Value& v){return valid(v);}))
                return impl->fail("Invalid field page");
            const bool constant=homogeneous(w.data);
            const bool erase=constant && w.data.front()==f->desc.fallback;
            if(!edits.emplace(w.key,erase ? nullptr : &w.data).second)
                return impl->fail("Duplicate page in edit");
            occupied-=f->rows.count(w.key);
            occupied+=!erase;
            mixed+=!constant;
            const int xyz[]={w.key.x,w.key.y,w.key.z};
            for(int i=0;i<3;++i) {
                // Include the complete filter footprint on both sides of the page.
                float corner=f->desc.origin[i]+4.f*float(xyz[i])*f->desc.pitch();
                lo[i]=std::min(lo[i],corner-f->desc.pitch());
                hi[i]=std::max(hi[i],corner+5.f*f->desc.pitch());
            }
        }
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
    bool header(uint32_t& count,Id& next) {
        uint32_t magic=0x31465656;
        return io(magic) && magic==0x31465656 && io(count) && count<=maxFields && io(next) && next;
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
    if(!out.header(count,next)) return false;
    for(const auto& item:fields) {
        const auto& f=*item.second;
        auto d=f.desc;
        auto pages=uint32_t(f.rows.size());
        if(!out.descriptor(d,pages)) return false;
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
    if(!in.header(count,next)) return false;
    for(uint32_t field=0;field<count;++field) {
        auto f=std::make_unique<Field>();
        auto& d=f->desc;
        uint32_t pages=0;
        if(!in.descriptor(d,pages) || !d.id || d.id>=next ||
           (!fields.empty() && fields.rbegin()->first>=d.id) || nameTaken(fields,d)) return false;
        for(uint32_t i=0;i<pages;++i) {
            Key k;
            uint32_t kind=0;
            if(!in.io(k) || !valid(k) || (i && !(f->rows.rbegin()->first<k)) || !in.io(kind)) return false;
            auto& row=f->rows[k];
            if(kind==1) {
                if(!in.io(row.value) || !valid(row.value) || row.value==d.fallback) return false;
            } else if(kind==2) {
                Page data;
                if(!in.io(data) || homogeneous(data) ||
                   !std::all_of(data.begin(),data.end(),[](const Value& v){return valid(v);}) ||
                   !f->file.write(data,row.slot)) return false;
            } else return false;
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
        f.revision=rev;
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
