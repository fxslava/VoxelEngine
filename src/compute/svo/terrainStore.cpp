#include "core/vgTrace.h"
#include "compute/svo/terrainStore.h"
#include "wave41Trace.h"
#include "terrainTiming.h"
#include <condition_variable>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <set>
#include <mutex>
#include <thread>
#include <tuple>
#include <unordered_map>
#ifdef _WIN32
#include <io.h>
#include <share.h>
#else
#include <unistd.h>
#endif

namespace compute::svo {
namespace {
namespace fs = std::filesystem;
using File = std::unique_ptr<FILE, decltype(&std::fclose)>;
File fileAt(const fs::path& path, bool write = false, bool create = false) {
#ifdef _WIN32
    return File(_wfsopen(path.c_str(), create ? L"wb+" : write ? L"rb+" : L"rb", _SH_DENYNO), std::fclose);
#else
    return File(std::fopen(path.c_str(), create ? "wb+" : write ? "rb+" : "rb"), std::fclose);
#endif
}
bool seek(FILE* f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, off, SEEK_SET) == 0;
#else
    return fseeko(f, off, SEEK_SET) == 0;
#endif
}
bool syncFile(FILE* f) {
    vgtrace::Scope flush("Journal durable flush");
    if (std::fflush(f)) return false;
#ifdef _WIN32
    return _commit(_fileno(f)) == 0;
#else
    return fsync(fileno(f)) == 0;
#endif
}
bool valid(VoxelEditGrid g) {
    return g.x && g.y && g.z && g.pitch > 0 && std::isfinite(g.pitch) &&
        std::isfinite(g.originX) && std::isfinite(g.originY) && std::isfinite(g.originZ);
}
uint32_t bits(float v) { uint32_t u; std::memcpy(&u,&v,4); return u; }
float real(uint32_t v) { float f; std::memcpy(&f,&v,4); return f; }
uint64_t hashBytes(const void* ptr, size_t count, uint64_t h = 14695981039346656037ull) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    while (count--) h = (h ^ *p++) * 1099511628211ull;
    return h;
}
uint64_t pair64(uint32_t low, uint32_t high) { return low | (uint64_t(high) << 32); }

// VTA1 little-endian records, encoded as individual 32-bit fields, never native structs.
// A page carries a payload checksum. The final marker binds the entire operation sequence.
using Header = std::array<uint32_t, 24>;
// Never truncate old, larger scenes to enforce a new append limit. Leave
// room for the durable transaction marker before accepting a new record.
constexpr uint64_t kJournalLimit = 128ull << 30;
bool fitsJournal(uint64_t pos, uint64_t bytes) {
    return pos <= kJournalLimit && bytes <= kJournalLimit-pos;
}
enum Code : uint32_t { Put=1, Remove, Commit, Undo, Redo };
Header header(Code code, uint64_t seq, VoxelEditGrid g, const TerrainDesc& d, uint64_t digest, bool complete=false) {
    Header h{0x31415456, code, uint32_t(seq), uint32_t(seq>>32),
        uint32_t(d.layer), uint32_t(d.layer>>32), d.key.lod, uint32_t(d.key.x), uint32_t(d.key.y),
        uint32_t(d.key.z), uint32_t(d.lastY), uint32_t(d.order), uint32_t(d.kind), uint32_t(d.op),
        bits(d.bottom), bits(d.minimum), bits(d.maximum), uint32_t(digest), uint32_t(digest>>32)};
    if (code >= Commit) {
        h[4]=g.x; h[5]=g.y; h[6]=g.z; h[7]=bits(g.originX); h[8]=bits(g.originY);
        h[9]=bits(g.originZ); h[10]=bits(g.pitch);
    }
    h[19]=uint32_t(complete); // absent in early VTA1 files, conservative by default
    const auto sum = hashBytes(h.data(),22*4);
    h[22]=uint32_t(sum); h[23]=uint32_t(sum>>32);
    return h;
}
TerrainDesc decode(const Header& h) {
    return {pair64(h[4],h[5]), {h[6],int32_t(h[7]),int32_t(h[8]),int32_t(h[9])},
        int32_t(h[10]),int32_t(h[11]),TerrainKind(h[12]),TerrainOp(h[13]),real(h[14]),real(h[15]),real(h[16]),h[19]!=1};
}
bool valid(const TerrainDesc& d) {
    return d.layer && d.key.lod<11 && d.lastY>=d.key.y &&
        (d.kind==TerrainKind::Height || (d.kind==TerrainKind::Voxel && d.lastY==d.key.y)) &&
        d.op<=TerrainOp::Masked && std::isfinite(d.bottom) && std::isfinite(d.minimum) &&
        std::isfinite(d.maximum) && d.minimum<=d.maximum;
}
size_t payload(TerrainKind k) { return k==TerrainKind::Height ? 4096 : 65536; }
struct Location {
    TerrainDesc d;
    uint64_t offset=0, sum=0;
    bool complete=false;
    // In a live stroke offset points to a future payload. The immutable
    // object bypasses offset-keyed caches, even across cancellation or reuse.
    std::shared_ptr<const TerrainPage> staged;
};
bool matches(const TerrainDesc& d, uint64_t layer, TerrainKind k, VoxelChunkKey q) {
    return d.layer==layer && d.kind==k && (k==TerrainKind::Height || q.y==d.key.y);
}
bool covers(const TerrainDesc& d, int32_t y) { return d.key.y<=y && y<=d.lastY; }
bool load(FILE* f, const Location& l, TerrainPage& p, uint64_t origin=0) {
    if(l.staged) { p=*l.staged; return true; }
    if (!f || !seek(f,l.offset-origin)) return false;
    p.desc=l.d;
    p.bytes.resize(payload(l.d.kind));
    return std::fread(p.bytes.data(),1,p.bytes.size(),f)==p.bytes.size() &&
        hashBytes(p.bytes.data(),p.bytes.size())==l.sum;
}

// A writer copies only touched shards. The publication lock swaps one root, never scans the world.
// Empty spans retain change stamps so disappearance is observable without granting residency.
using Column = std::tuple<uint32_t,int32_t,int32_t>;
Column column(VoxelChunkKey q) { return {q.lod,q.x,q.z}; }
struct Stamp { int32_t lo, hi; uint64_t revision; };
struct Entries {
    std::vector<Location> pages;
    std::vector<Stamp> stamps;
};
using Shard = std::map<Column,Entries>;
struct Index {
    std::array<std::shared_ptr<Shard>,1024> shards;
    size_t pages=0, columns=0, stamps=0;
    static size_t slot(VoxelChunkKey q) {
        return (uint32_t(q.x)*73856093u ^ uint32_t(q.z)*19349663u ^ q.lod*83492791u)&1023;
    }
    const Entries* get(VoxelChunkKey q) const {
        const auto& shard=shards[slot(q)];
        if (!shard) return nullptr;
        auto it=shard->find(column(q));
        return it==shard->end() ? nullptr : &it->second;
    }
    const Location* find(uint64_t layer, TerrainKind k, VoxelChunkKey q) const {
        if(auto* e=get(q)) for(auto& l:e->pages) if(matches(l.d,layer,k,q)) return &l;
        return nullptr;
    }
    Entries& edit(VoxelChunkKey key) {
        auto& s=shards[slot(key)];
        if (!s) s=std::make_shared<Shard>();
        else if (s.use_count()!=1) s=std::make_shared<Shard>(*s);
        auto [it,created]=s->try_emplace(column(key));
        columns+=created;
        return it->second;
    }
    void mark(Entries& e,int32_t lo,int32_t hi,uint64_t seq) {
        for(auto& stamp:e.stamps) {
            if(stamp.lo==lo && stamp.hi==hi) { stamp.revision=seq; return; }
        }
        e.stamps.push_back({lo,hi,seq});
        ++stamps;
    }
    // Mark sparse XZ columns with Y intervals. Sampling a page subsequently
    // takes the maximum over its halo owners. Two additional sample widths
    // cover gradient/transition support on either side at each world level.
    bool invalidate(const VoxelEditGrid& grid,const TerrainBounds& bounds,uint64_t seq,bool audit=false) {
        const double origin[]={grid.originX,grid.originY,grid.originZ};
        const uint32_t size[]={grid.x,grid.y,grid.z};
        for(int i=0;i<3;++i)
            if(!std::isfinite(bounds.low[i]) || !std::isfinite(bounds.high[i]) ||
               bounds.low[i]>bounds.high[i]) return false;
        for(uint32_t lod=0;lod<11;++lod) {
            double pitch=std::ldexp(double(grid.pitch),int(lod));
            int64_t lo[3],hi[3];
            for(int i=0;i<3;++i) {
                double n=std::ceil(std::ldexp(double(size[i]),-int(lod)));
                if(n>INT32_MAX) return false;
                lo[i]=int64_t(std::clamp(std::floor(((bounds.low[i]-origin[i])/pitch-2)/32),0.,n));
                hi[i]=int64_t(std::clamp(std::floor(((bounds.high[i]-origin[i])/pitch+2)/32),-1.,n-1));
            }
            if(hi[1]<lo[1] || hi[0]<lo[0] || hi[2]<lo[2]) continue;
            if((hi[0]-lo[0]+1)*(hi[2]-lo[2]+1)>1048576) return false;
            for(auto z=lo[2];z<=hi[2];++z) for(auto x=lo[0];x<=hi[0];++x) {
                auto& e=edit({lod,int32_t(x),int32_t(lo[1]),int32_t(z)});
                mark(e,int32_t(lo[1]),int32_t(hi[1]),seq);
                if (audit) tracePage("vistaStamp",{lod,int32_t(x),int32_t(lo[1]),int32_t(z)},
                                     uint32_t(hi[1]),seq);
                if(columns>1048576 || stamps>2097152) return false;
            }
        }
        return true;
    }
    bool replace(Location item, uint64_t seq) {
        const auto& d=item.d;
        auto& e=edit(d.key);
        auto touch=[&](const TerrainDesc& changed) {
            mark(e,changed.key.y,changed.lastY,seq);
        };
        auto old=std::find_if(e.pages.begin(),e.pages.end(),
            [&](const Location& l){ return matches(l.d,d.layer,d.kind,d.key); });
        if (old!=e.pages.end()) {
            touch(old->d);
            e.pages.erase(old);
            --pages;
        }
        if (item.offset) {
            touch(d);
            e.pages.push_back(item);
            ++pages;
            // Stack depth can increase only at a lower endpoint.
            for(auto& page:e.pages) if(covers(d,page.d.key.y)) {
                size_t n=0;
                for(auto& peer:e.pages) n+=covers(peer.d,page.d.key.y);
                if (n>TerrainMaxLayers) return false;
            }
        }
        return pages<=1048576 && columns<=1048576 && stamps<=2097152;
    }
};
struct Change { Location before,after; };
struct Delta : std::vector<Change> {
    // The corresponding scene command has session lifetime. Journal replay has
    // no live procedural source to restore, so its deltas start unowned.
    uint64_t owner=0;
};
struct History {
    std::deque<Delta> past,future;
    size_t changes=0;
    void publish(Code op, Delta&& edits) {
        if (op==Commit) {
            for(auto& d:future) changes-=d.size();
            future.clear();
            changes+=edits.size();
            past.push_back(std::move(edits));
            while(past.size()>32 || (changes>1048576 && past.size()>1)) {
                changes-=past.front().size();
                past.pop_front();
            }
        } else {
            auto& src=op==Undo ? past : future;
            auto& dst=op==Undo ? future : past;
            dst.push_back(std::move(src.back()));
            src.pop_back();
        }
    }
    bool replay(Code op, Index& index, uint64_t seq) const {
        auto& src=op==Undo ? past : future;
        if(src.empty()) return false;
        const auto& delta=src.back();
        for(size_t i=0;i<delta.size();++i)
            if(!index.replace(op==Undo ? delta[delta.size()-1-i].before : delta[i].after,seq)) return false;
        return true;
    }
};
bool apply(Index& index, Delta& delta, Location l, uint64_t seq) {
    if(delta.size()>=1048576) return false;
    auto* old=index.find(l.d.layer,l.d.kind,l.d.key);
    delta.push_back({old ? *old : Location{l.d},l});
    return index.replace(l,seq);
}
} // namespace

struct TerrainStore::PreviewFrame {
    std::shared_ptr<const Index> index;
    std::shared_ptr<const uint64_t> stroke;
    SpatialInterest interest;
};

namespace {
// One queue for the current transaction and one for committed tails. A
// rollback can discard its own footprints without erasing an earlier stroke.
// Saturation widens the nearest region conservatively, never drops support.
struct PendingVista {
    std::array<SpatialInterest,64> entries{};
    size_t count=0;

    void add(SpatialInterest value) {
        size_t best=0;
        double cost=DBL_MAX;
        value.pending=true;
        for(size_t i=0;i<count;++i) {
            const auto& e=entries[i];
            double growth=0;
            bool intersects=e.owner==value.owner;
            for(int d=0;d<3;++d) {
                intersects &= e.low[d]<=value.high[d] && value.low[d]<=e.high[d];
                growth+=(std::max)(0.,value.high[d]-e.high[d])+(std::max)(0.,e.low[d]-value.low[d]);
            }
            if(intersects) { best=i; cost=0; break; }
            if(growth<cost) { best=i; cost=growth; }
        }
        if(count<entries.size() && (count==0 || cost>0 || entries[best].owner!=value.owner)) {
            entries[count++]=value;
            return;
        }
        auto& e=entries[best];
        for(int d=0;d<3;++d) {
            e.low[d]=(std::min)(e.low[d],value.low[d]);
            e.high[d]=(std::max)(e.high[d],value.high[d]);
        }
        if(value.revision>=e.revision) {
            e.owner=value.owner;
            e.revision=value.revision;
        }
    }

    void retire(uint64_t revision) {
        size_t keep=0;
        for(size_t i=0;i<count;++i)
            if(entries[i].revision>revision) entries[keep++]=entries[i];
        count=keep;
    }
};

bool convertVista(const VistaRequest& request,const VoxelEditGrid& grid,uint64_t view,SpatialInterest& out) {
    if(!valid(grid) || !request.owner || request.priority>=255 || request.target>10 ||
       request.throughRevision>view || (request.resources & ~(VistaRequest::Density | VistaRequest::Geometry)))
        return false;
    const double origin[]={grid.originX,grid.originY,grid.originZ};
    for(int i=0;i<3;++i) {
        out.low[i]=(request.bounds.low[i]-origin[i])/grid.pitch;
        out.high[i]=(request.bounds.high[i]-origin[i])/grid.pitch;
        if(!std::isfinite(out.low[i]) || !std::isfinite(out.high[i]) || out.low[i]>out.high[i]) return false;
    }
    out.owner=request.owner;
    out.priority=request.priority;
    out.target=request.target;
    out.resources=request.resources;
    out.pending=request.throughRevision!=0;
    out.revision=out.pending ? request.throughRevision : (std::max)(view,uint64_t(1));
    return true;
}
}

struct TerrainStore::Impl {
    // Lock order: writer (authoring only), publication, then index mutex.
    // Transfers and readers do not need the publication gate.
    std::mutex writer,publication,mutex;
    std::condition_variable cv;
    std::thread worker;
    // Index, history and cache use offsets into the logical concatenation
    // [immutable VTA, private append log]. Only file I/O translates offsets.
    fs::path path, base;
    uint64_t baseBytes=0;
    uint64_t baseFingerprint=14695981039346656037ull;
    uint64_t privateBytes() const { return end-baseBytes; }
    bool readPage(File& source, FILE* journal, const Location& l, TerrainPage& page) const {
        if(l.offset>=baseBytes) return load(journal,l,page,baseBytes);
        if(!source) source=fileAt(base);
        return load(source.get(),l,page);
    }
    std::shared_ptr<Index> live;
    std::shared_ptr<const PreviewFrame> preview;
    History history;
    std::map<uint64_t,TerrainLayerSettings> settings;
    uint64_t layerRevision=0;
    bool visible(uint64_t id) const {
        auto i=settings.find(id);
        return i==settings.end() || i->second.visible;
    }
    int32_t order(const TerrainDesc& d) const {
        auto i=settings.find(d.layer);
        return i==settings.end() ? d.order : i->second.order.value_or(d.order);
    }
    std::map<VistaHandle,SpatialInterest> interests;
    PendingVista editing, committed;
    uint64_t voxelView=0;
    TerrainBounds voxelSamples{};
    void clearVista() {
        voxelView=0;
        interests.clear();
        editing.count=committed.count=0;
    }
    VoxelEditGrid grid{};
    uint64_t seq=0,end=0,clock=0,view=0,focusView=0;
    VoxelChunkKey focus{};
    size_t tailReaders=0;
    size_t capacity=0,depth=0;
    TerrainStats counts{};
    struct Cached { std::shared_ptr<TerrainPage> page; uint64_t touched; };
    std::unordered_map<uint64_t,Cached> cache;
    std::deque<Location> queue;
    bool stop=false;

    bool scan(FILE* f, uint64_t size, bool verify, uint64_t prefixBytes=0) {
        bool prefixCommitted=prefixBytes==0;
        auto next=live ? std::make_shared<Index>(*live) : std::make_shared<Index>();
        Delta delta;
        uint64_t pos=0, digest=0;
        while(size-pos>=sizeof(Header)) {
            Header h;
            if(!seek(f,pos) || std::fread(&h,sizeof(h),1,f)!=1 || h[0]!=0x31415456 ||
               h[1]<Put || h[1]>Redo || pair64(h[2],h[3])!=seq+1 ||
               pair64(h[22],h[23])!=hashBytes(h.data(),22*4)) return false;
            // Header checksums include each payload checksum. Bind recovery
            // to the same snapshot even if a checkout was changed in place.
            if(pos<prefixBytes) baseFingerprint=hashBytes(&h,sizeof(h),baseFingerprint);
            pos+=sizeof(h);
            auto op=Code(h[1]);
            auto sum=pair64(h[17],h[18]);
            if(op<=Remove) {
                auto d=decode(h);
                if(!valid(d)) return false;
                Location l{d, op==Put ? baseBytes+pos : 0,sum,h[19]==1};
                if(op==Put) {
                    if(size-pos<payload(d.kind)) break;
                    TerrainPage scratch;
                    if(verify && !load(f,l,scratch,baseBytes)) return false;
                    pos+=payload(d.kind);
                }
                if(!apply(*next,delta,l,seq+1)) return false;
                digest=hashBytes(&h,sizeof(h),digest);
                continue;
            }
            VoxelEditGrid g{h[4],h[5],h[6],real(h[7]),real(h[8]),real(h[9]),real(h[10])};
            if(!valid(g) || (seq && std::memcmp(&grid,&g,sizeof(g))) || sum!=digest) return false;
            if(op!=Commit && (!delta.empty() || !history.replay(op,*next,seq+1))) return false;
            grid=g;
            ++seq;
            end=baseBytes+pos;
            if(pos==prefixBytes) prefixCommitted=true;
            digest=0;
            history.publish(op,std::move(delta));
            delta.clear();
            live=next;
            next=std::make_shared<Index>(*live);
        }
        return prefixCommitted && (!verify || size==privateBytes());
    }

    File start() {
        std::error_code ec;
        auto size=fs::file_size(path,ec);
        if(ec || size<privateBytes()) return File(nullptr,std::fclose);
        if(size>privateBytes()) fs::resize_file(path,privateBytes(),ec);
        auto f=fileAt(path,true);
        if(ec || !f || !seek(f.get(),privateBytes())) f.reset();
        return f;
    }
    bool finish(FILE* f, Code op, uint64_t pos, uint64_t digest, std::shared_ptr<Index> next, Delta&& delta,const TerrainBounds* samples=nullptr) {
        if (!fitsJournal(pos,sizeof(Header))) return false;
        Header marker=header(op,seq+1,grid,{},digest);
        if(!seek(f,pos-baseBytes) || std::fwrite(&marker,sizeof(marker),1,f)!=1 || !syncFile(f)) return false;
        vgtrace::Scope publicationSpan("Journal publication");
        history.publish(op,std::move(delta));
        std::lock_guard gate(publication);
        std::lock_guard lock(mutex);
        live.swap(next);
        preview.reset();
        for(size_t i=0;i<editing.count;++i) committed.add(editing.entries[i]);
        editing.count=0;
        ++seq;
        ++view;
        if(samples) {
            voxelSamples=*samples;
            voxelView=view;
        }
        end=pos+sizeof(marker);
        counts.previewBytes=0;
        counts.metadataBytes=sizeof(Index)+live->columns*(sizeof(Entries)+64)+live->pages*sizeof(Location)+
            live->stamps*sizeof(Stamp)+history.changes*sizeof(Change);
        counts.writes+=op==Commit ? history.past.back().size() : 0;
        return true;
    }
    bool moveHistory(Code op,uint64_t owner) {
        std::lock_guard write(writer);
        const auto& src=op==Undo ? history.past : history.future;
        if(!live || src.empty() || src.back().owner!=owner) return false;
        auto next=std::make_shared<Index>(*live);
        if(!history.replay(op,*next,view+1)) return false;
        auto f=start();
        return f && finish(f.get(),op,end,0,std::move(next),{});
    }
    void run() {
        auto f=fileAt(path);
        File source{nullptr,std::fclose};
        std::unique_lock lock(mutex);
        for(;;) {
            cv.wait(lock,[&]{return stop || !queue.empty();});
            if(stop) return;
            auto l=queue.front();
            lock.unlock();
            auto p=std::make_shared<TerrainPage>();
            bool ok=readPage(source,f.get(),l,*p);
            lock.lock();
            queue.pop_front();
            cv.notify_all();
            // The cache identity is an immutable committed offset, never a recycled slot.
            while (!cache.empty() && (cache.size()>=capacity/4096 ||
                   counts.ramBytes+p->bytes.size()>capacity)) {
                auto it=std::min_element(cache.begin(),cache.end(),
                    [](auto& a,auto& b){return a.second.touched<b.second.touched;});
                if(it->second.page) counts.ramBytes-=it->second.page->bytes.size();
                cache.erase(it);
                ++counts.evictions;
            }
            if(ok) {
                counts.ramBytes+=p->bytes.size();
                counts.peakBytes=(std::max)(counts.peakBytes,counts.ramBytes);
                ++counts.reads;
            } else { ++counts.errors; p.reset(); }
            cache[l.offset]={p,++clock};
        }
    }
};

TerrainStore::TerrainStore():m(std::make_unique<Impl>()) {}
TerrainStore::~TerrainStore() { close(); }
bool TerrainStore::open(const fs::path& directory, size_t cacheBytes, size_t queue, const fs::path& immutableBase) {
    if(directory.empty() || m->live || cacheBytes<4096 || !queue) return false;
    auto p=std::make_unique<Impl>();
    p->path=directory/"terrain.vta";
    p->capacity=cacheBytes;
    p->depth=queue;
    p->live=std::make_shared<Index>();
    std::error_code ec;
    fs::create_directories(directory,ec);
    if(ec) return false;
    const auto marker=directory/"terrain.base";
    const auto delta=directory/"terrain.delta";
    const bool recovering=fs::exists(marker,ec);
    if(ec) return false;
    if(recovering || !immutableBase.empty()) {
        if(fs::exists(p->path,ec) || ec) return false;
        p->path=delta;
        uint64_t expected=0;
        if(recovering) {
            std::ifstream in(marker,std::ios::binary);
            std::string name;
            if(!std::getline(in,name) || !(in>>expected) || !fs::is_regular_file(delta,ec)) return false;
            p->base=fs::u8path(name);
            if(!immutableBase.empty() && !fs::equivalent(p->base,immutableBase,ec)) return false;
            if(fs::equivalent(p->base,delta,ec) || ec) return false;
        } else {
            if(fs::exists(delta,ec) || ec) return false;
            p->base=fs::absolute(immutableBase,ec);
        }
        if(ec || !p->base.is_absolute() || !fs::is_regular_file(p->base,ec)) return false;
        const auto bytes=fs::file_size(p->base,ec);
        auto input=fileAt(p->base);
        if(ec || !bytes || !input || !p->scan(input.get(),bytes,false,bytes) || p->end!=bytes)
            return false; // never repair, truncate or append to the base
        p->baseBytes=bytes;
        if(recovering) {
            if(p->baseFingerprint!=expected) return false;
        } else {
            std::ofstream out(marker,std::ios::binary);
            out<<p->base.u8string()<<'\n'<<p->baseFingerprint<<'\n';
            out.close();
            if(!out) return false;
        }
    } else if(fs::exists(delta,ec) || ec) return false;
    if(!fs::exists(p->path,ec) && (ec || !fileAt(p->path,true,true))) return false;
    auto size=fs::file_size(p->path,ec);
    auto f=fileAt(p->path);
    if(ec || !f || !p->scan(f.get(),size,false)) return false;
    f.reset();
    if(size!=p->privateBytes()) fs::resize_file(p->path,p->privateBytes(),ec);
    if(ec) return false;
    p->counts.metadataBytes=sizeof(Index)+p->live->columns*(sizeof(Entries)+64)
        +p->live->pages*sizeof(Location)+p->live->stamps*sizeof(Stamp)+p->history.changes*sizeof(Change);
    p->view=p->seq;
    m=std::move(p);
    m->worker=std::thread([this]{m->run();});
    return true;
}
void TerrainStore::close() {
    std::lock_guard writer(m->writer);
    {
        std::lock_guard lock(m->mutex);
        m->stop=true;
        m->cv.notify_all();
    }
    if(m->worker.joinable()) m->worker.join();
    std::lock_guard lock(m->mutex);
    m->live.reset();
    m->preview.reset();
    m->clearVista();
    m->queue.clear();
    m->cache.clear();
    m->history={};
    m->settings.clear();
    m->layerRevision=0;
    m->grid={};
    m->focusView=m->view=m->seq=m->end=m->baseBytes=0;
    m->counts={};
}
bool TerrainStore::bindGrid(VoxelEditGrid g) {
    if(!valid(g)) return false;
    std::lock_guard lock(m->mutex);
    if(!m->live) return false;
    if(std::memcmp(&m->grid,&g,sizeof(g))==0) return true;
    std::unique_lock write(m->writer,std::try_to_lock);
    if(!write || m->seq) return false;
    m->clearVista();
    m->grid=g;
    return true;
}
VoxelEditGrid TerrainStore::grid() const { std::lock_guard lock(m->mutex); return m->grid; }
std::unique_lock<std::mutex> TerrainStore::holdPublication() const {
    return std::unique_lock<std::mutex>(m->publication);
}
uint64_t TerrainStore::generation() const { std::lock_guard lock(m->mutex); return m->seq; }
uint64_t TerrainStore::viewGeneration() const { std::lock_guard lock(m->mutex); return m->view; }
bool TerrainStore::previewFocus(VoxelChunkKey& out) const {
    std::lock_guard lock(m->mutex);
    if(!m->focusView || m->view!=m->focusView) return false;
    out=m->focus;
    return true;
}
std::optional<TerrainBounds> TerrainStore::voxelChange(uint64_t view) const {
    std::lock_guard lock(m->mutex);
    if(!view || view!=m->view || m->voxelView!=view) return {};
    return m->voxelSamples;
}
SpatialInterest TerrainStore::previewInterest() const {
    std::lock_guard lock(m->mutex);
    return m->preview ? m->preview->interest : SpatialInterest{};
}
VistaHandle TerrainStore::registerVista(const VistaRequest& request) {
    static std::atomic<VistaHandle> next{1};
    std::lock_guard lock(m->mutex);
    SpatialInterest result;
    if(!m->live || !convertVista(request,m->grid,m->view,result)) return 0;
    const auto handle=next.fetch_add(1,std::memory_order_relaxed);
    m->interests.emplace(handle,result);
    if(traceDecisions()) tracePage("vistaRegister",{},unsigned(handle),request.owner);
    return handle;
}
bool TerrainStore::updateVista(VistaHandle handle,const VistaRequest& request) {
    std::lock_guard lock(m->mutex);
    auto it=m->interests.find(handle);
    SpatialInterest result;
    if(it==m->interests.end() || it->second.owner!=request.owner ||
       !convertVista(request,m->grid,m->view,result)) return false;
    it->second=result;
    if(traceDecisions()) tracePage("vistaUpdate",{},unsigned(handle),request.owner);
    return true;
}
bool TerrainStore::releaseVista(VistaHandle handle) {
    std::lock_guard lock(m->mutex);
    const auto it=m->interests.find(handle);
    if(it==m->interests.end()) return false;
    if(traceDecisions()) tracePage("vistaRelease",{},unsigned(handle),it->second.owner);
    m->interests.erase(it);
    return true;
}
std::vector<SpatialInterest> TerrainStore::vistaInterests() const {
    std::lock_guard lock(m->mutex);
    std::vector<SpatialInterest> result;
    result.reserve(m->interests.size()+m->editing.count+m->committed.count);
    for(const auto& item:m->interests) result.push_back(item.second);
    for(const auto* queue:{&m->editing,&m->committed})
        result.insert(result.end(),queue->entries.begin(),queue->entries.begin()+queue->count);
    if(traceDecisions()) tracePage("vistaSnapshot",{},unsigned(m->interests.size()),m->editing.count+m->committed.count);
    return result;
}
void TerrainStore::acknowledgeVista(uint64_t revision) const {
    std::lock_guard lock(m->mutex);
    if(!revision || revision>m->view) return;
    m->editing.retire(revision);
    m->committed.retire(revision);
    for(auto it=m->interests.begin();it!=m->interests.end();) {
        if(it->second.pending && it->second.revision<=revision) it=m->interests.erase(it);
        else ++it;
    }
    if(traceDecisions()) tracePage("vistaAck",{},unsigned(m->editing.count+m->committed.count),revision);
}
bool TerrainStore::invalidateWorld(const TerrainBounds& bounds) {
    std::unique_lock write(m->writer,std::try_to_lock);
    if(!write || !m->live || !valid(m->grid)) return false;
    auto next=std::make_shared<Index>(*m->live);
    if(!next->invalidate(m->grid,bounds,m->view+1)) return false;
    auto gate=holdPublication();
    std::lock_guard lock(m->mutex);
    m->live.swap(next);
    ++m->view;
    return true;
}
std::shared_ptr<const TerrainStore::PreviewFrame> TerrainStore::capturePreview() const {
    std::lock_guard lock(m->mutex);
    return m->preview;
}
uint64_t TerrainStore::revision(VoxelChunkKey q,const PreviewFrame* frame) const {
    std::lock_guard lock(m->mutex);
    uint64_t r=0;
    const auto* index=frame && m->preview && frame->stroke==m->preview->stroke
        ? frame->index.get() : m->live.get();
    if(auto* e=index ? index->get(q) : nullptr)
        for(auto& stamp:e->stamps) if(stamp.lo<=q.y && q.y<=stamp.hi) r=(std::max)(r,stamp.revision);
    return r;
}
std::vector<TerrainDesc> TerrainStore::columnLayers(int32_t x,int32_t z) const {
    std::vector<TerrainDesc> result;
    std::lock_guard lock(m->mutex);
    if(auto* e=m->live ? m->live->get({0,x,0,z}) : nullptr)
        for(auto& loc:e->pages) if(m->visible(loc.d.layer)) {
            result.push_back(loc.d);
            result.back().order=m->order(loc.d);
        }
    return result;
}
bool TerrainStore::occupied(VoxelChunkKey q) const {
    std::lock_guard lock(m->mutex);
    if(auto* e=m->live ? m->live->get(q) : nullptr)
        for(auto& l:e->pages) if(m->visible(l.d.layer) && covers(l.d,q.y)) return true;
    return false;
}
bool TerrainStore::mayCross(VoxelChunkKey q) const {
    std::lock_guard lock(m->mutex);
    if(!m->live || q.lod>=11) return false;
    const auto& g=m->grid;
    const double pitch=std::ldexp(double(g.pitch),int(q.lod));
    const double low=g.originY+q.y*32.*pitch;
    const double high=low+32.*pitch;
    bool any=false, solid=true;
    for(int h=0;h<4;++h) {
        const auto* e=m->live->get({q.lod,q.x+(h&1),q.y,q.z+(h>>1)});
        bool filled=false;
        if(e) for(const auto& l:e->pages) {
            const auto& d=l.d;
            if(!m->visible(d.layer) || (!covers(d,q.y) && !covers(d,q.y+1))) continue;
            any=true;
            // Do not infer air from a missing halo or cull mixed stacks.
            if(!l.complete || d.kind!=TerrainKind::Height || d.op!=TerrainOp::Union ||
               low<=d.bottom || high+2*pitch>=d.minimum || !covers(d,q.y) || !covers(d,q.y+1))
                return true;
            filled=true;
        }
        solid &= filled;
    }
    return any && !solid;
}
uint64_t TerrainStore::layerRevision() const {
    std::lock_guard lock(m->mutex);
    return m->layerRevision;
}
TerrainLayerSettings TerrainStore::layerSettings(uint64_t id) const {
    std::lock_guard lock(m->mutex);
    auto i=m->settings.find(id);
    return i==m->settings.end() ? TerrainLayerSettings{} : i->second;
}
std::map<uint64_t,TerrainLayerSettings> TerrainStore::layerOverrides() const {
    std::lock_guard lock(m->mutex);
    return m->settings;
}
bool TerrainStore::configureLayer(uint64_t id,const TerrainLayerSettings& settings) {
    std::unique_lock write(m->writer,std::try_to_lock);
    if(!write || !id || !m->live || settings.name.size()>512) return false;
    const auto prior=layerSettings(id);
    const bool dirty=prior.visible!=settings.visible || prior.order!=settings.order;
    // Copy only index shards covering the layer. The regional stamps also
    // survive hiding the last contributor of a cell. No page faults or grants.
    std::shared_ptr<Index> next;
    if(dirty) {
        next=std::make_shared<Index>(*m->live);
        for(const auto& shard:m->live->shards) if(shard)
            for(const auto& column:*shard) for(const auto& p:column.second.pages) {
                if(p.d.layer!=id) continue;
                next->mark(next->edit(p.d.key),p.d.key.y,p.d.lastY,m->view+1);
            }
    }
    auto gate=holdPublication();
    std::lock_guard lock(m->mutex);
    m->settings[id]=settings;
    ++m->layerRevision;
    if(next) {
        m->live.swap(next);
        ++m->view;
    }
    return true;
}
std::vector<TerrainLayerInfo> TerrainStore::layerList() const {
    std::shared_ptr<const Index> index;
    std::map<uint64_t,TerrainLayerSettings> settings;
    std::map<uint64_t,uint64_t> resident;
    VoxelEditGrid g;
    {
        std::lock_guard lock(m->mutex);
        index=m->live;
        if(!index) return {};
        g=m->grid;
        settings=m->settings;
        for(const auto& item:m->cache) if(const auto& page=item.second.page)
            resident[page->desc.layer]+=page->bytes.size();
    }
    std::map<uint64_t,TerrainLayerInfo> byId;
    for(const auto& shard:index->shards) if(shard)
        for(const auto& column:*shard) for(const auto& p:column.second.pages) {
            const auto& d=p.d;
            auto& info=byId[d.layer];
            info.payloadBytes+=payload(d.kind);
            const double span=std::ldexp(double(g.pitch)*32,int(d.key.lod));
            const double a[]={g.originX+span*d.key.x,g.originY+span*d.key.y,g.originZ+span*d.key.z};
            const double b[]={a[0]+span,g.originY+span*(d.lastY+1.),a[2]+span};
            if(!info.id) {
                info.id=d.layer;
                info.kind=d.kind;
                info.settings=settings[d.layer];
                info.order=info.settings.order.value_or(d.order);
                info.residentBytes=resident[d.layer];
            }
            if(d.key.lod) continue;
            for(unsigned axis=0;axis<3;++axis) {
                auto& lo=info.bounds.low[axis];
                auto& hi=info.bounds.high[axis];
                lo=info.pages ? std::min(lo,a[axis]) : a[axis];
                hi=info.pages ? std::max(hi,b[axis]) : b[axis];
            }
            ++info.pages;
        }
    std::vector<TerrainLayerInfo> result;
    for(auto& row:byId) result.push_back(std::move(row.second));
    std::sort(result.begin(),result.end(),[](const auto& a,const auto& b) {
        return std::tie(a.order,a.id)>std::tie(b.order,b.id);
    });
    return result;
}
TerrainStats TerrainStore::stats() const {
    std::lock_guard lock(m->mutex);
    auto c=m->counts;
    c.diskBytes=m->privateBytes();
    c.queueDepth=m->queue.size();
    if(m->live) c.pages=m->live->pages;
    return c;
}
bool TerrainStore::saveTo(const fs::path& directory, uint64_t expected) {
    std::lock_guard write(m->writer);
    if(!m->live || directory.empty() || (expected!=UINT64_MAX && expected!=m->seq)) return false;
    std::error_code ec;
    fs::create_directories(directory,ec);
    if(ec) return false;
    auto target=directory/"terrain.vta";
    if(fs::equivalent(target,m->path,ec) || fs::equivalent(directory,m->path.parent_path(),ec)) return false;
    auto tmp=directory/"terrain.vta.saving";
    if(m->baseBytes && (fs::equivalent(target,m->base,ec) || fs::equivalent(tmp,m->base,ec))) return false;
    auto out=fileAt(tmp,true,true);
    if(!out) return false;
    auto append=[&](const fs::path& path,uint64_t left) {
        auto in=fileAt(path);
        if(!in) return false;
        std::array<uint8_t,65536> buffer;
        while(left) {
            auto n=size_t((std::min)(left,uint64_t(buffer.size())));
            if(std::fread(buffer.data(),1,n,in.get())!=n || std::fwrite(buffer.data(),1,n,out.get())!=n)
                return false;
            left-=n;
        }
        return true;
    };
    bool ok=(!m->baseBytes || append(m->base,m->baseBytes)) && append(m->path,m->privateBytes());
    Impl verify;
    // The checkout path can be replaced while editing. Verify the copied
    // prefix against the original snapshot before publishing any edits.
    ok=ok && syncFile(out.get()) && verify.scan(out.get(),m->end,true,m->baseBytes) &&
        verify.baseFingerprint==m->baseFingerprint && verify.seq==m->seq;
    out.reset();
    if(ok) fs::rename(tmp,target,ec);
    if(ok && !ec) return true;
    fs::remove(tmp,ec);
    return false;
}
VoxelRead TerrainStore::read(VoxelChunkKey q,TerrainStack& out,bool wait) const {
    out.clear();
    std::unique_lock lock(m->mutex);
    if(!m->live || m->stop) return VoxelRead::Failed;
    auto* e=m->live->get(q);
    if(!e) return VoxelRead::Missing;
    std::array<Location,TerrainMaxLayers> batch;
    size_t n=0,bytes=0;
    for(auto& l:e->pages) if(m->visible(l.d.layer) && covers(l.d,q.y)) {
        batch[n++]=l;
        bytes+=payload(l.d.kind);
    }
    if(!n) return VoxelRead::Missing;
    if(!wait && bytes>m->capacity) return VoxelRead::Failed;
    std::sort(batch.begin(),batch.begin()+n,[&](auto& a,auto& b){
        return std::make_tuple(m->order(a.d),a.d.layer,a.d.kind)<
               std::make_tuple(m->order(b.d),b.d.layer,b.d.kind);
    });
    TerrainStack ready;
    if(wait) {
        // A cancelled tail may reuse byte offsets. Hold its lifetime across
        // unlocked file reads, including failure and exception paths.
        auto path=m->path;
        bool tail=false;
        for(size_t i=0;i<n;++i) tail |= !batch[i].staged && batch[i].offset>=m->end;
        struct Pin {
            Impl& owner;
            std::unique_lock<std::mutex>& lock;
            bool tail;
            ~Pin() {
                if(!tail) return;
                if(!lock.owns_lock()) lock.lock();
                --owner.tailReaders;
                owner.cv.notify_all();
            }
        } pin{*m,lock,tail};
        if(tail) ++m->tailReaders;
        lock.unlock();
        File f{nullptr,std::fclose},source{nullptr,std::fclose};
        for(size_t i=0;i<n;++i) {
            if(batch[i].staged) { ready.push_back(batch[i].staged); continue; }
            if(!f && batch[i].offset>=m->baseBytes) f=fileAt(path);
            auto p=std::make_shared<TerrainPage>();
            if(!m->readPage(source,f.get(),batch[i],*p)) return VoxelRead::Failed;
            ready.push_back(p);
        }
        lock.lock();
        m->counts.reads+=n;
    } else for(size_t i=0;i<n;++i) {
        const auto& l=batch[i];
        if(l.staged) { ready.push_back(l.staged); continue; }
        auto it=m->cache.find(l.offset);
        if(it!=m->cache.end()) {
            if(!it->second.page) return VoxelRead::Failed;
            it->second.touched=++m->clock;
            ready.push_back(it->second.page);
        } else if(m->queue.size()<m->depth &&
            std::none_of(m->queue.begin(),m->queue.end(),[&](auto& job){return job.offset==l.offset;})) {
            m->queue.push_back(l);
            m->counts.peakQueue=(std::max)(m->counts.peakQueue,uint64_t(m->queue.size()));
            m->cv.notify_one();
        }
    }
    if(ready.size()!=n) return VoxelRead::Pending;
    out.swap(ready);
    return VoxelRead::Ready;
}
VoxelRead TerrainStore::lookup(uint64_t layer,TerrainKind k,VoxelChunkKey q,TerrainPage& out) const {
    std::unique_lock lock(m->mutex);
    if(!m->live) return VoxelRead::Failed;
    auto* hit=m->live->find(layer,k,q);
    if(!hit) return VoxelRead::Missing;
    auto l=*hit;
    if(l.staged) { out=*l.staged; return VoxelRead::Ready; }
    const bool shared=l.offset<m->baseBytes;
    auto path=shared ? m->base : m->path;
    const bool tail=l.offset>=m->end;
    if(!tail) lock.unlock();
    bool ok=load(fileAt(path).get(),l,out,shared ? 0 : m->baseBytes);
    if(!tail) lock.lock();
    if(ok) ++m->counts.reads;
    else ++m->counts.errors;
    return ok ? VoxelRead::Ready : VoxelRead::Failed;
}

struct TerrainStore::Transaction::State {
    Impl& owner;
    std::unique_lock<std::mutex> writer;
    std::shared_ptr<Index> next;
    File file{nullptr,std::fclose},source{nullptr,std::fclose};
    uint64_t pos=0,digest=0;
    Delta delta;
    std::shared_ptr<Index> rollback;
    size_t published=0;
    bool interactive=false;
    std::shared_ptr<const uint64_t> stroke;
    uint64_t previewBytes=0;
    std::unordered_map<uint64_t,size_t> byOffset;
    std::set<size_t> touched;
    bool failed=false;
    explicit State(Impl& p):owner(p),writer(p.writer,std::try_to_lock) {}
    ~State() {
        if(rollback) {
            std::unique_lock gate(owner.publication);
            std::unique_lock lock(owner.mutex);
            owner.live.swap(rollback);
            owner.preview.reset();
            owner.editing.count=0;
            owner.counts.previewBytes=0;
            ++owner.view;
            tracePage(terrainProbeActive ? "probeWithdraw" : "withdraw",{},0,owner.view);
            gate.unlock();
            // No new reader can acquire the tail. Drain old reads before
            // truncation and remove all decoded entries at recycled offsets.
            owner.cv.wait(lock,[&]{
                return !owner.tailReaders && std::none_of(owner.queue.begin(),owner.queue.end(),
                    [&](auto& l){return l.offset>=owner.end;});
            });
            for(auto it=owner.cache.begin();it!=owner.cache.end();) {
                if(it->first<owner.end) { ++it; continue; }
                if(it->second.page) owner.counts.ramBytes-=it->second.page->bytes.size();
                it=owner.cache.erase(it);
            }
        }
        if(file) {
            file.reset();
            std::error_code ec;
            if(fs::file_size(owner.path,ec)>owner.privateBytes() && !ec) fs::resize_file(owner.path,owner.privateBytes(),ec);
        }
    }
    bool append(const TerrainDesc& d,const std::vector<uint8_t>* data) {
        if(failed) return false;
        failed=true;
        if(!valid(d) || (data && data->size()!=payload(d.kind))) return false;
        auto policy=owner.settings.find(d.layer);
        if(policy!=owner.settings.end() && (policy->second.locked || !policy->second.visible)) return false;
        bool complete=data && d.kind==TerrainKind::Height;
        if(complete) {
            for(size_t i=0;i<data->size();i+=4) {
                float value;
                std::memcpy(&value,data->data()+i,4);
                if(!std::isfinite(value)) return false;
                if(value==TerrainHole || value<d.minimum || value>d.maximum) complete=false;
            }
        }
        complete=complete && !d.partial;
        if(interactive) {
            if(!data) return false;
            const auto* old=next->find(d.layer,d.kind,d.key);
            const bool replace=old && old->staged;
            const uint64_t offset=replace ? old->offset : pos+sizeof(Header);
            if(!replace && (previewBytes+data->size()>strokeCapacity ||
                !fitsJournal(pos,2*sizeof(Header)+data->size()))) return false;
            Location l{d,offset,0,complete};
            l.d.partial=!complete;
            l.staged=std::make_shared<TerrainPage>(TerrainPage{l.d,*data});
            if(replace) {
                const auto i=byOffset.at(offset);
                if(!next->replace(l,owner.view+1)) return false;
                delta[i].after=std::move(l);
                touched.insert(i);
            } else {
                byOffset.emplace(offset,delta.size());
                touched.insert(delta.size());
                if(!apply(*next,delta,l,owner.view+1)) return false;
                pos=offset+data->size();
                previewBytes+=data->size();
            }
            failed=false;
            return true;
        }
        if (!fitsJournal(pos,2*sizeof(Header)+(data ? data->size() : 0))) return false;
        auto sum=data ? hashBytes(data->data(),data->size()) : 0;
        Header h=header(data ? Put : Remove,owner.seq+1,owner.grid,d,sum,complete);
        Location l{d,data ? pos+sizeof(h) : 0,sum,complete};
        l.d.partial=!complete;
        if(!apply(*next,delta,l,owner.view+1) || !seek(file.get(),pos-owner.baseBytes) ||
           std::fwrite(&h,sizeof(h),1,file.get())!=1 ||
           (data && std::fwrite(data->data(),1,data->size(),file.get())!=data->size())) return false;
        pos+=sizeof(h)+(data ? data->size() : 0);
        digest=hashBytes(&h,sizeof(h),digest);
        failed=false;
        return true;
    }
};
TerrainStore::Transaction::Transaction()=default;
TerrainStore::Transaction::~Transaction()=default;
std::unique_ptr<TerrainStore::Transaction> TerrainStore::begin(uint64_t expected) {
    std::unique_ptr<Transaction> t(new Transaction());
    t->s=std::make_unique<Transaction::State>(*m);
    if(!t->s->writer || !m->live || !valid(m->grid) || (expected!=UINT64_MAX && expected!=m->seq)) return {};
    t->s->next=std::make_shared<Index>(*m->live);
    t->s->pos=m->end;
    t->s->file=m->start();
    if(!t->s->file) return {};
    return t;
}
std::unique_ptr<TerrainStore::Transaction> TerrainStore::beginInteractive() {
    auto t=begin();
    if(t) t->s->interactive=true;
    return t;
}
bool TerrainStore::Transaction::put(const TerrainPage& page) {
    vgtrace::Scope putSpan("Journal put");
    return s && s->append(page.desc,&page.bytes);
}
bool TerrainStore::Transaction::erase(const TerrainDesc& d) {
    if(!s || s->failed) return false;
    auto* prior=s->next->find(d.layer,d.kind,d.key);
    if(!prior) return true;
    auto copy=prior->d;
    return s->append(copy,nullptr);
}
bool TerrainStore::Transaction::eraseLayer(uint64_t layer) {
    if(!s || s->failed || !layer) return false;
    for(auto shard:s->next->shards) if(shard) for(auto& pair:*shard)
        for(auto& l:pair.second.pages) if(l.d.layer==layer && !erase(l.d)) return false;
    return true;
}
bool TerrainStore::Transaction::duplicateLayer(uint64_t source,uint64_t target,const std::atomic<bool>& cancel) {
    if(!s || s->failed || s->interactive || !source || source==target || !s->delta.empty()) return false;
    auto& owner=s->owner;
    const auto policy=owner.settings.find(source);
    if(owner.settings.count(target) || (policy!=owner.settings.end() &&
        (policy->second.locked || !policy->second.visible))) return false;
    int32_t order=0;
    if(!nextLayerOrder(target,order)) return false;
    // The writer pins live until commit. Walk its immutable shards while put()
    // edits next, keeping only one decoded page outside the journal at a time.
    TerrainPage page;
    for(const auto& shard:owner.live->shards) if(shard)
        for(const auto& column:*shard) for(const auto& loc:column.second.pages) {
            if(loc.d.layer!=source) continue;
            if(cancel || !owner.readPage(s->source,s->file.get(),loc,page)) {
                s->failed=true;
                return false;
            }
            page.desc.layer=target;
            page.desc.order=order;
            if(!put(page)) return false;
        }
    return !s->delta.empty();
}
bool TerrainStore::Transaction::mergeVoxelLayers(const std::vector<uint64_t>& ids,
                                                 const std::atomic<bool>& cancel) {
    if(!s || s->failed || s->interactive || !s->delta.empty()) return false;
    auto fail=[&] { s->failed=true; return false; };
    if(cancel || ids.size()<2) return fail();
    auto& owner=s->owner;
    using Rank=std::pair<int32_t,uint64_t>;
    std::set<uint64_t> selected(ids.begin(),ids.end());
    if(selected.size()!=ids.size() || selected.count(0)) return fail();
    // Validate all levels, including pages owned only by the destination.
    // The writer pins live and settings until commit or withdrawal.
    std::map<uint64_t,int32_t> orders;
    for(const auto& shard:owner.live->shards) if(shard)
        for(const auto& column:*shard) for(const auto& loc:column.second.pages) {
            const auto& d=loc.d;
            if(!selected.count(d.layer)) continue;
            auto props=owner.settings.find(d.layer);
            if(cancel || !owner.visible(d.layer) ||
               (props!=owner.settings.end() && props->second.locked) ||
               d.kind!=TerrainKind::Voxel || d.op!=TerrainOp::Masked) return fail();
            const auto order=owner.order(d);
            if(orders.emplace(d.layer,order).first->second!=order) return fail();
        }
    if(orders.size()!=ids.size()) return fail();
    std::vector<Rank> ranks;
    for(auto [id,order]:orders) ranks.emplace_back(order,id);
    std::sort(ranks.begin(),ranks.end());
    const auto target=ranks.front();
    constexpr auto count=VoxelDataProvider::pageBytes;
    TerrainPage merged, input;
    std::vector<uint8_t> blocked(count);
    for(const auto& shard:owner.live->shards) if(shard) for(const auto& column:*shard) {
        const auto& pages=column.second.pages;
        std::set<int32_t> levels;
        for(const auto& item:pages)
            if(item.d.layer!=target.second && selected.count(item.d.layer)) levels.insert(item.d.key.y);
        for(auto y:levels) {
            if(cancel) return fail();
            const auto [lod,x,z]=column.first;
            const VoxelChunkKey key{lod,x,y,z};
            merged.desc={target.second,key,y,target.first,TerrainKind::Voxel,TerrainOp::Masked};
            merged.bytes.assign(2*count,0);
            std::fill(blocked.begin(),blocked.end(),0);
            std::vector<const Location*> stack;
            auto rank=[&](const Location* l) { return Rank{owner.order(l->d),l->d.layer}; };
            for(const auto& item:pages)
                if(covers(item.d,y) && rank(&item)>=target && rank(&item)<=ranks.back())
                    stack.push_back(&item);
            std::sort(stack.begin(),stack.end(),[&](auto a,auto b){ return rank(a)<rank(b); });
            for(auto* loc:stack) {
                if(!owner.readPage(s->source,s->file.get(),*loc,input)) return fail();
                if(!selected.count(loc->d.layer)) {
                    // Moving a selected sample below an intervening operation
                    // is safe only when that operation has no support here.
                    if(loc->d.kind==TerrainKind::Height) std::fill(blocked.begin(),blocked.end(),1);
                    else for(size_t i=0;i<count;++i) blocked[i]|=input.bytes[count+i];
                    continue;
                }
                for(size_t i=0;i<count;++i) if(input.bytes[count+i]) {
                    if(blocked[i]) return fail();
                    merged.bytes[i]=input.bytes[i];
                    merged.bytes[count+i]=input.bytes[count+i];
                }
                // Erase first so a full 16-contributor stack can accept a
                // newly introduced destination page, including during redo.
                if(loc->d.layer!=target.second && !erase(loc->d)) return fail();
            }
            if(!put(merged)) return fail();
        }
    }
    if(cancel || s->delta.empty()) return fail();
    return true;
}
VoxelRead TerrainStore::Transaction::lookup(uint64_t layer,TerrainKind k,VoxelChunkKey q,TerrainPage& out) const {
    if(!s || s->failed) return VoxelRead::Failed;
    auto* l=s->next->find(layer,k,q);
    if(!l) return VoxelRead::Missing;
    if(!s->owner.readPage(s->source,s->file.get(),*l,out)) return VoxelRead::Failed;
    out.desc.order=s->owner.order(l->d);
    return VoxelRead::Ready;
}
bool TerrainStore::Transaction::preview(uint64_t* outRevision,const TerrainBounds* samples,
                                        const VoxelChunkKey* focus,uint64_t owner,bool voxel) {
    if(!s || s->failed || (s->delta.empty() && !(s->interactive && samples))) return false;
    auto& p=*s;
    auto& o=p.owner;
    if(p.published!=p.delta.size() || (p.interactive && (samples || !p.touched.empty()))) {
        p.failed=true;
        if(!p.interactive && std::fflush(p.file.get())) return false;
        const auto revision=o.view+1;
        auto restore=std::make_shared<Index>(p.rollback ? *p.rollback : *o.live);
        const auto& g=o.grid;
        // The sparse page delta already includes all filtered ancestors.
        // Project the changed fine support into adjacent transition owners too.
        // Build withdrawal stamps before exposure so cancellation cannot fail.
        if(samples && (!p.next->invalidate(g,*samples,revision,traceDecisions() && !terrainProbeActive) ||
                       !restore->invalidate(g,*samples,revision+1))) return false;
        auto markChange=[&](const Change& change) {
            for(const auto* l:{&change.before,&change.after}) if(l->offset) {
                const auto& d=l->d;
                auto& e=restore->edit(d.key);
                restore->mark(e,d.key.y,d.lastY,revision+1);
                if(restore->columns>1048576 || restore->stamps>2097152) return false;
                if(samples || d.key.lod) continue;
                const double width=32.*g.pitch;
                TerrainBounds box{{g.originX+width*d.key.x,g.originY+width*d.key.y,g.originZ+width*d.key.z},
                                  {g.originX+width*(d.key.x+1.),g.originY+width*(d.lastY+1.),g.originZ+width*(d.key.z+1.)}};
                if(!p.next->invalidate(g,box,revision) || !restore->invalidate(g,box,revision+1)) return false;
            }
            return true;
        };
        SpatialInterest interest;
        if(p.interactive) {
            // Quantized no-ops still stamp their support, but cannot
            // create a surface and should not start new refinement.
            if(samples && !p.touched.empty()) {
                const double origin[]={g.originX,g.originY,g.originZ};
                interest.revision=revision;
                interest.owner=owner ? owner : p.stroke ? *p.stroke : revision;
                for(int i=0;i<3;++i) {
                    interest.low[i]=(samples->low[i]-origin[i])/g.pitch;
                    interest.high[i]=(samples->high[i]-origin[i])/g.pitch;
                }
            }
            for(auto i:p.touched) if(!markChange(p.delta[i])) return false;
            p.touched.clear();
        } else for(size_t i=p.published;i<p.delta.size();++i) {
            if(!markChange(p.delta[i])) return false;
        }
        auto snapshot=std::make_shared<Index>(*p.next);
        std::shared_ptr<const PreviewFrame> frame;
        if(p.interactive) {
            if(!p.stroke) p.stroke=std::make_shared<const uint64_t>(revision);
            frame=std::make_shared<PreviewFrame>(PreviewFrame{snapshot,p.stroke,interest});
        }
        p.rollback=std::move(restore);
        p.published=p.delta.size();
        std::lock_guard gate(o.publication);
        std::lock_guard lock(o.mutex);
        o.live.swap(snapshot);
        o.preview=std::move(frame);
        if(interest.revision) o.editing.add(interest);
        o.counts.previewBytes=p.previewBytes;
        o.counts.peakPreviewBytes=(std::max)(o.counts.peakPreviewBytes,p.previewBytes);
        o.view=revision;
        if(voxel && samples && p.interactive) {
            // An empty sample interval certifies a quantized no-op. Geometry
            // keeps its original support stamps and scheduling policy.
            o.voxelSamples=interest.revision ? *samples : TerrainBounds{{1,1,1},{0,0,0}};
            o.voxelView=revision;
        }
        if(focus) {
            o.focus=*focus;
            o.focusView=revision;
        }
        tracePage(terrainProbeActive ? "probePreview" : "preview",{},0,revision);
        p.failed=false;
    }
    if(outRevision) *outRevision=o.view;
    return true;
}
bool TerrainStore::Transaction::nextLayerOrder(uint64_t newLayer,int32_t& order) const {
    if(!s || !newLayer || !s->next) return false;
    order=1;
    for(const auto& shard:s->next->shards) if(shard) {
        for(const auto& column:*shard) for(const auto& page:column.second.pages) {
            const auto prior=s->owner.order(page.d);
            if(page.d.layer==newLayer || prior==INT32_MAX) return false;
            order=std::max(order,prior+1);
        }
    }
    return true;
}
bool TerrainStore::Transaction::commit(uint64_t historyOwner,const TerrainBounds* voxelSamples) {
    vgtrace::Scope commitSpan("Journal commit");
    auto state=std::move(s);
    if(!state || state->failed || state->delta.empty()) return false;
    auto& p=*state;
    if(p.interactive) {
        // The published snapshot stays readable while the worker persists
        // the compact final delta. No writer or reader can observe half a page.
        if(!seek(p.file.get(),p.owner.privateBytes())) return false;
        for(auto& change:p.delta) {
            auto& l=change.after;
            const auto& bytes=l.staged->bytes;
            l.sum=hashBytes(bytes.data(),bytes.size());
            const auto h=header(Put,p.owner.seq+1,p.owner.grid,l.d,l.sum,l.complete);
            if(std::fwrite(&h,sizeof(h),1,p.file.get())!=1 ||
               std::fwrite(bytes.data(),1,bytes.size(),p.file.get())!=bytes.size()) return false;
            p.digest=hashBytes(&h,sizeof(h),p.digest);
            l.staged.reset();
            // Only the backing changes. Keep the regional revision and age.
            auto& entries=p.next->edit(l.d.key);
            auto it=std::find_if(entries.pages.begin(),entries.pages.end(),
                [&](const Location& q){return q.offset==l.offset;});
            if(it==entries.pages.end()) return false;
            *it=l;
        }
    }
    p.delta.owner=historyOwner;
    if(!p.owner.finish(p.file.get(),Commit,p.pos,p.digest,std::move(p.next),std::move(p.delta),voxelSamples)) return false;
    p.rollback.reset();
    return true;
}
bool TerrainStore::undo(uint64_t owner) { return m->moveHistory(Undo,owner); }
bool TerrainStore::redo(uint64_t owner) { return m->moveHistory(Redo,owner); }
} // namespace compute::svo
