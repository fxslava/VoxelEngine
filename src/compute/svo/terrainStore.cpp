#include "compute/svo/terrainStore.h"
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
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
struct Location { TerrainDesc d; uint64_t offset=0, sum=0; bool complete=false; };
bool matches(const TerrainDesc& d, uint64_t layer, TerrainKind k, VoxelChunkKey q) {
    return d.layer==layer && d.kind==k && (k==TerrainKind::Height || q.y==d.key.y);
}
bool covers(const TerrainDesc& d, int32_t y) { return d.key.y<=y && y<=d.lastY; }
bool load(FILE* f, const Location& l, TerrainPage& p) {
    if (!f || !seek(f,l.offset)) return false;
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
    bool replace(Location item, uint64_t seq) {
        const auto& d=item.d;
        auto& s=shards[slot(d.key)];
        if (!s) s=std::make_shared<Shard>();
        else if (s.use_count()!=1) s=std::make_shared<Shard>(*s);
        auto [it,created]=s->try_emplace(column(d.key));
        columns+=created;
        Entries& e=it->second;
        auto touch=[&](const TerrainDesc& changed) {
            for(auto& stamp:e.stamps)
                if (stamp.lo==changed.key.y && stamp.hi==changed.lastY) { stamp.revision=seq; return; }
            e.stamps.push_back({changed.key.y,changed.lastY,seq});
            ++stamps;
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
using Delta=std::vector<Change>;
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

struct TerrainStore::Impl {
    std::mutex writer,mutex;
    std::condition_variable cv;
    std::thread worker;
    fs::path path;
    std::shared_ptr<Index> live;
    History history;
    VoxelEditGrid grid{};
    uint64_t seq=0,end=0,clock=0;
    size_t capacity=0,depth=0;
    TerrainStats counts{};
    struct Cached { std::shared_ptr<TerrainPage> page; uint64_t touched; };
    std::unordered_map<uint64_t,Cached> cache;
    std::deque<Location> queue;
    bool stop=false;

    bool scan(FILE* f, uint64_t size, bool verify) {
        auto next=std::make_shared<Index>();
        Delta delta;
        uint64_t pos=0, digest=0;
        while(size-pos>=sizeof(Header)) {
            Header h;
            if(!seek(f,pos) || std::fread(&h,sizeof(h),1,f)!=1 || h[0]!=0x31415456 ||
               h[1]<Put || h[1]>Redo || pair64(h[2],h[3])!=seq+1 ||
               pair64(h[22],h[23])!=hashBytes(h.data(),22*4)) return false;
            pos+=sizeof(h);
            auto op=Code(h[1]);
            auto sum=pair64(h[17],h[18]);
            if(op<=Remove) {
                auto d=decode(h);
                if(!valid(d)) return false;
                Location l{d, op==Put ? pos : 0,sum,h[19]==1};
                if(op==Put) {
                    if(size-pos<payload(d.kind)) break;
                    TerrainPage scratch;
                    if(verify && !load(f,l,scratch)) return false;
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
            end=pos;
            digest=0;
            history.publish(op,std::move(delta));
            delta.clear();
            live=next;
            next=std::make_shared<Index>(*live);
        }
        return !verify || size==end;
    }

    File start() {
        std::error_code ec;
        auto size=fs::file_size(path,ec);
        if(ec || size<end) return File(nullptr,std::fclose);
        if(size>end) fs::resize_file(path,end,ec);
        auto f=fileAt(path,true);
        if(ec || !f || !seek(f.get(),end)) f.reset();
        return f;
    }
    bool finish(FILE* f, Code op, uint64_t pos, uint64_t digest, std::shared_ptr<Index> next, Delta&& delta) {
        Header marker=header(op,seq+1,grid,{},digest);
        if(!seek(f,pos) || std::fwrite(&marker,sizeof(marker),1,f)!=1 || !syncFile(f)) return false;
        history.publish(op,std::move(delta));
        std::lock_guard lock(mutex);
        live.swap(next);
        ++seq;
        end=pos+sizeof(marker);
        counts.metadataBytes=sizeof(Index)+live->columns*(sizeof(Entries)+64)+live->pages*sizeof(Location)+
            live->stamps*sizeof(Stamp)+history.changes*sizeof(Change);
        counts.writes+=op==Commit ? history.past.back().size() : 0;
        return true;
    }
    bool moveHistory(Code op) {
        std::lock_guard write(writer);
        if(!live) return false;
        auto next=std::make_shared<Index>(*live);
        if(!history.replay(op,*next,seq+1)) return false;
        auto f=start();
        return f && finish(f.get(),op,end,0,std::move(next),{});
    }
    void run() {
        auto f=fileAt(path);
        std::unique_lock lock(mutex);
        for(;;) {
            cv.wait(lock,[&]{return stop || !queue.empty();});
            if(stop) return;
            auto l=queue.front();
            lock.unlock();
            auto p=std::make_shared<TerrainPage>();
            bool ok=load(f.get(),l,*p);
            lock.lock();
            queue.pop_front();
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
bool TerrainStore::open(const fs::path& directory, size_t cacheBytes, size_t queue) {
    if(directory.empty() || m->live || cacheBytes<4096 || !queue) return false;
    auto p=std::make_unique<Impl>();
    p->path=directory/"terrain.vta";
    p->capacity=cacheBytes;
    p->depth=queue;
    p->live=std::make_shared<Index>();
    std::error_code ec;
    fs::create_directories(directory,ec);
    if(ec) return false;
    if(!fs::exists(p->path,ec) && (ec || !fileAt(p->path,true,true))) return false;
    auto size=fs::file_size(p->path,ec);
    auto f=fileAt(p->path);
    if(ec || !f || !p->scan(f.get(),size,false)) return false;
    f.reset();
    if(size!=p->end) fs::resize_file(p->path,p->end,ec);
    if(ec) return false;
    p->counts.metadataBytes=sizeof(Index)+p->live->columns*(sizeof(Entries)+64)
        +p->live->pages*sizeof(Location)+p->live->stamps*sizeof(Stamp)+p->history.changes*sizeof(Change);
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
    m->queue.clear();
    m->cache.clear();
    m->history={};
    m->grid={};
    m->seq=m->end=0;
    m->counts={};
}
bool TerrainStore::bindGrid(VoxelEditGrid g) {
    if(!valid(g)) return false;
    std::lock_guard lock(m->mutex);
    if(!m->live) return false;
    if(std::memcmp(&m->grid,&g,sizeof(g))==0) return true;
    std::unique_lock write(m->writer,std::try_to_lock);
    if(!write || m->seq) return false;
    m->grid=g;
    return true;
}
VoxelEditGrid TerrainStore::grid() const { std::lock_guard lock(m->mutex); return m->grid; }
uint64_t TerrainStore::generation() const { std::lock_guard lock(m->mutex); return m->seq; }
uint64_t TerrainStore::revision(VoxelChunkKey q) const {
    std::lock_guard lock(m->mutex);
    uint64_t r=0;
    if(auto* e=m->live ? m->live->get(q) : nullptr)
        for(auto& stamp:e->stamps) if(stamp.lo<=q.y && q.y<=stamp.hi) r=(std::max)(r,stamp.revision);
    return r;
}
bool TerrainStore::occupied(VoxelChunkKey q) const {
    std::lock_guard lock(m->mutex);
    if(auto* e=m->live ? m->live->get(q) : nullptr)
        for(auto& l:e->pages) if(covers(l.d,q.y)) return true;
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
            if(!covers(d,q.y) && !covers(d,q.y+1)) continue;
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
TerrainStats TerrainStore::stats() const {
    std::lock_guard lock(m->mutex);
    auto c=m->counts;
    c.diskBytes=m->end;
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
    if(fs::equivalent(target,m->path,ec)) return false;
    auto tmp=directory/"terrain.vta.saving";
    auto in=fileAt(m->path), out=fileAt(tmp,true,true);
    if(!in || !out) return false;
    std::array<uint8_t,65536> buffer;
    bool ok=true;
    for(uint64_t left=m->end;left && ok;) {
        auto n=size_t((std::min)(left,uint64_t(buffer.size())));
        ok=std::fread(buffer.data(),1,n,in.get())==n && std::fwrite(buffer.data(),1,n,out.get())==n;
        left-=n;
    }
    Impl verify;
    ok=ok && syncFile(out.get()) && verify.scan(out.get(),m->end,true) && verify.seq==m->seq;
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
    for(auto& l:e->pages) if(covers(l.d,q.y)) {
        batch[n++]=l;
        bytes+=payload(l.d.kind);
    }
    if(!n) return VoxelRead::Missing;
    if(!wait && bytes>m->capacity) return VoxelRead::Failed;
    std::sort(batch.begin(),batch.begin()+n,[](auto& a,auto& b){
        return std::tie(a.d.order,a.d.layer,a.d.kind)<std::tie(b.d.order,b.d.layer,b.d.kind);
    });
    TerrainStack ready;
    if(wait) {
        auto path=m->path;
        lock.unlock();
        auto f=fileAt(path);
        for(size_t i=0;i<n;++i) {
            auto p=std::make_shared<TerrainPage>();
            if(!load(f.get(),batch[i],*p)) return VoxelRead::Failed;
            ready.push_back(p);
        }
        lock.lock();
        m->counts.reads+=n;
    } else for(size_t i=0;i<n;++i) {
        const auto& l=batch[i];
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
    auto path=m->path;
    lock.unlock();
    bool ok=load(fileAt(path).get(),l,out);
    lock.lock();
    if(ok) ++m->counts.reads;
    else ++m->counts.errors;
    return ok ? VoxelRead::Ready : VoxelRead::Failed;
}

struct TerrainStore::Transaction::State {
    Impl& owner;
    std::unique_lock<std::mutex> writer;
    std::shared_ptr<Index> next;
    File file{nullptr,std::fclose};
    uint64_t pos=0,digest=0;
    Delta delta;
    bool failed=false;
    explicit State(Impl& p):owner(p),writer(p.writer,std::try_to_lock) {}
    ~State() {
        if(file) {
            file.reset();
            std::error_code ec;
            if(fs::file_size(owner.path,ec)>owner.end && !ec) fs::resize_file(owner.path,owner.end,ec);
        }
    }
    bool append(const TerrainDesc& d,const std::vector<uint8_t>* data) {
        if(failed) return false;
        failed=true;
        if(!valid(d) || (data && data->size()!=payload(d.kind))) return false;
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
        auto sum=data ? hashBytes(data->data(),data->size()) : 0;
        Header h=header(data ? Put : Remove,owner.seq+1,owner.grid,d,sum,complete);
        Location l{d,data ? pos+sizeof(h) : 0,sum,complete};
        l.d.partial=!complete;
        if(!apply(*next,delta,l,owner.seq+1) || !seek(file.get(),pos) ||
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
bool TerrainStore::Transaction::put(const TerrainPage& page) { return s && s->append(page.desc,&page.bytes); }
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
VoxelRead TerrainStore::Transaction::lookup(uint64_t layer,TerrainKind k,VoxelChunkKey q,TerrainPage& out) const {
    if(!s || s->failed) return VoxelRead::Failed;
    auto* l=s->next->find(layer,k,q);
    if(!l) return VoxelRead::Missing;
    return load(s->file.get(),*l,out) ? VoxelRead::Ready : VoxelRead::Failed;
}
bool TerrainStore::Transaction::commit() {
    auto state=std::move(s);
    if(!state || state->failed || state->delta.empty()) return false;
    auto& p=*state;
    return p.owner.finish(p.file.get(),Commit,p.pos,p.digest,std::move(p.next),std::move(p.delta));
}
bool TerrainStore::undo() { return m->moveHistory(Undo); }
bool TerrainStore::redo() { return m->moveHistory(Redo); }
} // namespace compute::svo
