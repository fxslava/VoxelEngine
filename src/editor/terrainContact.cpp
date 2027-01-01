#include "editor/terrainContact.h"
#include "compute/svo/terrainTiming.h"
#ifdef VOXEL_DX12_ONLY
#include "dxcompute/density.h"
#include "dxcompute/terrainSampler.h"
#endif
#include "compute/svo/csgTree.h"
#include "editor/collisionEmitter.h"
#include "editor/editorCamera.h"
#include "editor/input/cameraPreference.h"
#include "editor/input/editorShortcuts.h"
#include "editor/editorScene.h"
#include "editor/sceneEdits.h"
#include "editor/terrainCollisionSource.h"
#include "physics/terrainPublication.h"
#include "physics/physicsEngine.h"
#include "scene/sceneSerializer.h"
#include "core/logger.h"
#include <imgui.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>
#include <numeric>
#include <string_view>
#include <thread>
#include <tuple>

namespace editor {
using namespace physics;
namespace {
using Clock = std::chrono::steady_clock;
using Occupancy = TerrainOccupancy;
double elapsedMs(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
constexpr Double3 capsule{.35,.90,.35};
constexpr size_t residentLimit = 96u << 20;
// Six additional octree splits cost at most 42 leaves, leaving the contact
// budget available to other bodies. Release distant hints with hysteresis.
constexpr unsigned maxHints = 6;
struct Order {
    bool operator()(ChunkKey a, ChunkKey b) const {
        return std::tie(a.lod,a.x,a.y,a.z) < std::tie(b.lod,b.x,b.y,b.z);
    }
};
Double3 minus(Double3 a, Double3 b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
Double3 plus(Double3 a, Double3 b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
Double3 scale(Double3 a,double f) { return {a.x*f,a.y*f,a.z*f}; }
double length(Double3 a) { return std::hypot(a.x,a.y,a.z); }
// Every task retains its source and snapshot until publication or rejection.
// Frozen layers are not CSG primitives. Their bounds cannot be inferred from
// the live tree, and the journal alone omits them from the final density.
struct Snapshot {
    compute::svo::TerrainSampler live;
#ifdef VOXEL_DX12_ONLY
    dxcompute::HaloSampler halo;
#endif
    explicit operator bool() const {
#ifdef VOXEL_DX12_ONLY
        if (halo) return true;
#endif
        return bool(live);
    }
    bool read(const SceneEdits& source,ChunkKey k,uint64_t revision,CollisionSamples& out) const {
#ifdef VOXEL_DX12_ONLY
        if (halo) {
            return collisionRevision(*source,k)==revision && halo({k.lod,k.x,k.y,k.z},out) &&
                   collisionRevision(*source,k)==revision;
        }
#endif
        return collisionSamples(*source,k,revision,out,live);
    }
};
struct Task {
    SceneEdits source;
    TerrainTicket ticket;
    uint64_t rawRevision;
    Snapshot composed;
    Double3 origin;
    double step;
    int probe;
    Clock::time_point submitted;
};
struct Result {
    TerrainTicket ticket{};
    Occupancy kind = Occupancy::Missing;
    std::shared_ptr<const CookedChunk> shape;
    std::unique_ptr<CollisionSamples> field;
    bool loss = false;
    bool tested = false;
    double ms = 0, fenceMs = 0, queuedMs = 0;
    Clock::time_point submitted;
};

// Only the two producer threads may touch these GPU queues or block on I/O.
// Publication owns all eight tickets, including queued and completed results.
class Workers {
    std::mutex lock;
    std::condition_variable wake;
    bool stop = false;
    std::deque<Task> queue;
    std::deque<Result> ready;
    std::vector<std::thread> threads;

    static void generate(const Task& t, CollisionEmitter& emitter, Result& r) {
        const auto key = t.ticket.key;
        auto samples = std::make_unique<CollisionSamples>();
        if (!t.composed.read(t.source,key,t.rawRevision,*samples)) return;
        if (t.probe >= 0) {
            r.tested = true;
            if (t.composed) {
                const auto i=unsigned(t.probe);
                ChunkKey child{key.x*2+int(i&1),key.y*2+int((i>>1)&1),key.z*2+int(i>>2),key.lod-1};
                CollisionSamples fine;
                r.tested=t.composed.read(t.source,child,collisionRevision(*t.source,child),fine);
                r.loss=r.tested && collisionTopologyLoss(*samples,fine,i,float(t.step*.5));
            } else r.loss = collisionTopologyLoss(*t.source,key,*samples,unsigned(t.probe));
        }
        auto range = std::minmax_element(samples->begin(), samples->end());
        if (*range.second <= 127) { r.kind = Occupancy::Empty; return; }
        if (*range.first > 127) { r.kind = Occupancy::Solid; return; }
        TrianglePositions vertices;
        if (!emitter.emit(*samples,vertices) || vertices.empty() || vertices.size()%3 ||
            vertices.size() > 98304) return;
        for (auto& vertex : vertices)
            for (float& x : vertex) x *= float(t.step);
        std::vector<uint32_t> indices(vertices.size());
        std::iota(indices.begin(),indices.end(),0u);
        bool noArea = false;
        r.shape = VoxelCollisionBridge::cook({vertices.data(),vertices.size(),sizeof(vertices[0]),
                                             indices.data(),indices.size(),t.origin}, &noArea);
        if (!r.shape) {
            // A field with no negative distance from the solid side of
            // iso 127 and no surface area has no traversable interior.
            // Keep mixed or failed cooks guarded.
            if (noArea && *range.first == 127) r.kind = Occupancy::Solid;
            return;
        }
        r.kind = Occupancy::Mesh;
        r.field = std::move(samples);
    }
    void run(void* device) {
        std::unique_ptr<CollisionEmitter> emitter;
        try {
#ifdef VOXEL_DX12_ONLY
            auto* native=static_cast<ID3D12Device*>(device);
            if (native) emitter=makeCollisionEmitter(device,dxcompute::submissionQueue(*submissions,native));
#else
            emitter=makeCollisionEmitter(device);
#endif
        } catch (const std::exception& e) { LOG_ERROR("[Contact] {}",e.what()); }
        if (!emitter) LOG_ERROR("[Contact] Private emitter failed to initialize");
        for (;;) {
            Task t;
            {
                std::unique_lock guard(lock);
                wake.wait(guard,[this]{return stop || !queue.empty();});
                if (stop) return;
                t = std::move(queue.front());
                queue.pop_front();
            }
            Result r;
            r.ticket = t.ticket;
            r.submitted = t.submitted;
            const auto start = Clock::now();
            r.queuedMs = elapsedMs(r.submitted);
            const auto prior = compute::svo::terrainTiming.sampleWait;
            try { if (emitter) generate(t,*emitter,r); }
            catch (const std::exception& e) { LOG_WARN("[Contact] {}",e.what()); }
            r.ms = elapsedMs(start);
            r.fenceMs = std::chrono::duration<double,std::milli>(
                compute::svo::terrainTiming.sampleWait-prior).count();
            std::lock_guard guard(lock);
            ready.push_back(std::move(r));
        }
    }
public:
#ifdef VOXEL_DX12_ONLY
    // Keep density and both emitters on one private compute timeline. This
    // bounds concurrent GPU submissions during cold terrain activation while
    // retaining parallel file reads and CPU shape cooking. The render thread
    // never waits on these fences.
    const std::shared_ptr<dxcompute::SamplerQueue> submissions=dxcompute::makeSamplerQueue();
#endif
    void start(void* device) {
        for (int i=0;i<2;++i) threads.emplace_back([this,device]{run(device);});
    }
    ~Workers() {
        { std::lock_guard guard(lock); stop = true; }
        wake.notify_all();
        for (auto& t : threads) t.join();
    }
    void submit(Task task) {
        { std::lock_guard guard(lock); queue.push_back(std::move(task)); }
        wake.notify_one();
    }
    size_t cancelObsolete(TerrainPublication& publication) {
        // Only the owner inspects publication. Once dequeued by a worker, a
        // ticket remains charged until its completion returns to publish().
        std::vector<Task> retired;
        {
            std::lock_guard guard(lock);
            for (auto it=queue.begin();it!=queue.end();) {
                if (publication.current(it->ticket)) { ++it; continue; }
                publication.discard(it->ticket);
                retired.push_back(std::move(*it));
                it=queue.erase(it);
            }
        }
        // Release source references outside the mailbox lock.
        return retired.size();
    }
    bool take(Result& result) {
        std::lock_guard guard(lock);
        if (ready.empty()) return false;
        result = std::move(ready.front());
        ready.pop_front();
        return true;
    }
};

struct Page {
    TerrainSweepGuard changes;
    uint64_t rawRevision=0, token=0;
    size_t bytes = 0;
    uint64_t retryAfter = 0;
    double priority = 0;
    std::unique_ptr<CollisionSamples> field;
    uint64_t frame = 0;
    bool solid(Double3 local) const {
        if (!field || local.x<0 || local.x>32 || local.y<0 || local.y>32 ||
            local.z<0 || local.z>32) return false;
        int x=std::min(31,int(local.x)), y=std::min(31,int(local.y)), z=std::min(31,int(local.z));
        double value=0;
        for (int i=0;i<8;i++) {
            double w=(i&1 ? local.x-x : x+1-local.x)*(i&2 ? local.y-y : y+1-local.y)*
                     (i&4 ? local.z-z : z+1-local.z);
            value+=w*(*field)[x+(i&1)+33*(z+(i>>2))+1089*(y+((i>>1)&1))];
        }
        return value>127;
    }
};
}

struct TerrainContact::Runtime {
    PhysicsEngine world;
    VoxelCollisionBridge bridge;
    TerrainPublication publication;
    DemandPolicy policy;
    DemandGrid grid{};
    compute::svo::CsgTree model;
    Snapshot composed;
    uint64_t serial=0, samplerTerrain=0, samplerEdits=0;
    bool modelChanged=false, globalChange=false;
#ifdef VOXEL_DX12_ONLY
    dxcompute::LayerSet frozen;
    ID3D12Device* native=nullptr;
#endif
    bool needsSnapshot(ChunkKey key) const {
#ifdef VOXEL_DX12_ONLY
        if (!frozen.empty()) return true;
#endif
        return model.mayAffect(footprint(key));
    }
    compute::svo::WorldBounds footprint(ChunkKey key) const {
        Double3 a,b;
        terrainPageBounds(grid,key,a,b);
        const float band=float(std::ldexp(grid.pitch,int(key.lod))*2);
        return compute::svo::boundsDilate({{float(a.x),float(a.y),float(a.z)},
                                          {float(b.x),float(b.y),float(b.z)}},band);
    }
    bool dirty(ChunkKey key) const {
        if (!modelChanged) return false;
        if (globalChange) return true;
        auto box=footprint(key);
        for (const auto& region:model.dirtyRects())
            if (compute::svo::boundsOverlap(box,region)) return true;
        return false;
    }
    // A ticket names both a journal footprint and its captured expression.
    // Replacing a model must invalidate old coverage even when the new tree
    // is empty. Serial numbers avoid aliasing two independent revisions.
    void observe(ChunkKey key,Page& page,bool invalidate) {
        const auto raw=collisionRevision(*source,key);
        if (!page.token || invalidate || page.rawRevision!=raw) {
            if(!page.token || page.rawRevision!=raw || globalChange) page.changes.invalidateAll();
            else if(invalidate) {
                const auto domain=footprint(key);
                // The old-to-new CSG hull includes the smooth blend and density
                // band. Also protect adjacent cells and the positive owners.
                const auto margin=2*std::ldexp(grid.pitch,int(key.lod));
                for(const auto& region:model.dirtyRects()) {
                    if(!compute::svo::boundsOverlap(domain,region)) continue;
                    auto a=region.min,b=region.max;
                    page.changes.include({a.x,a.y,a.z},{b.x,b.y,b.z},margin);
                }
            }
            page.rawRevision=raw;
            page.token=++serial;
            page.retryAfter=0;
            publication.demand(key,page.token);
        }
    }
    void syncModel(const entt::registry& scene,const core::GlobalVoxelSettings& settings,
                   const TerrainContact::Capture& capture) {
        auto prior=model.version(), mask=model.stackMaskSignature();
        model.rebuild(scene,compute::svo::csgContextFromSettings(settings));
        globalChange=mask!=model.stackMaskSignature();
#ifdef VOXEL_DX12_ONLY
        // Match Density::refresh. A hide, reorder or replacement of immutable
        // backing assets changes the expression even without journal edits.
        auto visible=dxcompute::Density::sources(scene,true);
        globalChange |= visible!=frozen;
        frozen=std::move(visible);
#endif
        modelChanged=globalChange || prior!=model.version();
#ifdef VOXEL_DX12_ONLY
        // Each live page needs the complete 33-cubed halo. The ordinary
        // 32-cubed brush sampler would submit and wait for eight dispatches.
        if (modelChanged) composed={};
        if (!frozen.empty() || !model.layerStack().empty()) {
            if (!composed) {
                try {
                    // Density::stage reads current immutable journal versions
                    // for the eight owners on each request. Local edits need
                    // new tickets, but not a fresh queue or CSG capture.
                    auto sample=dxcompute::captureHaloSampler(workers.submissions,native,scene,source.get(),&model);
                    if (sample) {
                        composed.halo=[sample=std::move(sample),gate=std::make_shared<std::mutex>()]
                                     (compute::svo::VoxelChunkKey key,CollisionSamples& out) {
                            std::lock_guard lock(*gate);
                            return sample(key,out);
                        };
                    }
                } catch (const std::exception& e) {
                    if (modelChanged) LOG_WARN("[Contact] Cannot capture frozen layers. {}",e.what());
                }
            }
        }
#else
        const auto terrain=source->terrain().generation(), edits=source->generation();
        if (modelChanged || terrain!=samplerTerrain || edits!=samplerEdits) composed={};
        if (!composed && !model.layerStack().empty() && capture) {
            compute::svo::TerrainSampler sampler;
            try { sampler=capture(model); }
            catch (const std::exception& e) {
                if (modelChanged) LOG_WARN("[Contact] Cannot capture model. {}",e.what());
                return; // Hold the affected pages guarded until capture succeeds.
            }
            if (!sampler) return;
            // Each snapshot owns mutable GPU scratch. Only workers enter this
            // gate. The editor never waits on the collision readback fence.
            composed.live=[sample=std::move(sampler),gate=std::make_shared<std::mutex>()]
                     (compute::svo::VoxelChunkKey k,uint8_t* out) {
                std::lock_guard lock(*gate);
                return sample(k,out);
            };
            samplerTerrain=terrain;
            samplerEdits=edits;
        }
#endif
    }
    SceneEdits source;
    std::map<ChunkKey,Page,Order> pages;
    std::map<ChunkKey,uint64_t,Order> hints;
    size_t bytes=0, peak=0, missing=0;
    uint64_t frame=0, clamps=0, blocks=0, failures=0, tests=0, losses=0, generated=0;
    uint64_t exhausted=0, bodyClamps=0, meshCount=0, contactSteps=0;
    uint64_t terrainVersion=0, editVersion=0;
    double totalMs=0, maxMs=0;
    uint64_t cancelled=0;
    bool driving=false, validPlan=false;
    size_t byteLimit=residentLimit;
    DriveStats drive{};
    double insertMs=0, queueSum=0;
    unsigned completed=0;
    double gateMs=0, publishMs=0, peakGateMs=0, peakCpuMs=0, peakFrameMs=0;
    double peakFenceMs=0, peakQueueMs=0;
    auto publicationLock() {
        const auto start=Clock::now();
        auto gate=source->terrain().holdPublication();
        gateMs+=elapsedMs(start);
        return gate;
    }
    Double3 centre{}, route{}, goal{};
    bool adaptive=false, useRoute=false, probe=false, localProbe=false;
    BodyHandle ball;
    uint64_t replacements=0;
    double sphereRadius() const { return localProbe ? .45 : 2.; }
    void resetBall() {
        if (ball.isValid()) world.destroyBody(ball);
        ball={};
        accumulator=0;
    }
    double accumulator=0, routeSpeed=15;
    Workers workers; // join and destroy all pending shapes before closing Jolt

    bool init(void* device,int hz=0) {
        PhysicsEngineDesc config;
        config.numThreads=1;
        driving=hz!=0;
        config.maxBodies=driving?4096:1024;
        config.createDefaultGroundPlane=false;
        if (driving) config.fixedTimeStep=1.f/float(hz);
        if (!world.initialize(config) || !bridge.initialize(world,{driving?.9f:.6f,0.f,0,32768})) return false;
        world.setUniformGravity({0,-9.81f,0});
#ifdef VOXEL_DX12_ONLY
        native=static_cast<ID3D12Device*>(device);
#endif
        if (driving) {
            if (device) workers.start(device);
            return true;
        }
        if (auto* mode=std::getenv("ISOLITH_CONTACT")) {
            policy.nested=std::string_view(mode)!="baseline";
            adaptive=std::string_view(mode)=="adaptive";
        }
        if (auto* raw=std::getenv("ISOLITH_CONTACT_RADII")) {
            auto& a=policy.radii;
            DemandPolicy check;
            if (sscanf_s(raw,"%lf,%lf,%lf,%lf",&a[0],&a[1],&a[2],&a[3])!=4) return false;
            check.radii=a;
            if (planTerrainDemand({{0,0,0},{1,1,1},1},{},check).status==TerrainDemand::Status::Invalid)
                return false;
        }
        if (auto* raw=std::getenv("ISOLITH_CONTACT_SWEEP")) {
            useRoute=sscanf_s(raw,"%lf,%lf,%lf",&route.x,&route.y,&route.z)==3 && std::isfinite(length(route));
        }
        if (auto* raw=std::getenv("ISOLITH_CONTACT_SPEED")) {
            if (sscanf_s(raw,"%lf",&routeSpeed)!=1 || !(routeSpeed>0 && routeSpeed<=2000)) return false;
        }
        if (auto* mode=std::getenv("ISOLITH_CONTACT_BODY")) {
            probe=std::string_view(mode)!="0";
            localProbe=std::string_view(mode)=="local";
        }
        LOG_INFO("[Contact] Jolt initialized fixedHz={} defaultPlane=false",1.f/world.getFixedTimeStep());
        workers.start(device);
        return true;
    }
    bool bind(const SceneEdits& edits, const core::GlobalVoxelSettings& settings,
              const compute::svo::VoxelEditGrid& g, EditorScene& scene, size_t layerCount) {
        if (source==edits && grid.pitch==g.pitch && grid.low.x==g.originX &&
            grid.low.y==g.originY && grid.low.z==g.originZ && grid.high.x==settings.worldMax.x &&
            grid.high.y==settings.worldMax.y && grid.high.z==settings.worldMax.z) return false;
        clear();
        source=edits;
        const auto hi=settings.worldMax;
        grid={{g.originX,g.originY,g.originZ},{hi.x,hi.y,hi.z},g.pitch};
        LOG_INFO("[Contact] binding scene={} voxelLayers={} terrainRevision={} pitch={}",
                 scene.currentPath(),layerCount,edits->terrain().generation(),g.pitch);
        return true;
    }

    void clear() {
        resetBall();
        replacements=0;
        for (const auto& entry:pages) bridge.releaseChunk(entry.first);
        pages.clear();
        publication.replaceScene();
        cancelled+=workers.cancelObsolete(publication);
        hints.clear();
        policy.refine.clear();
        composed={};
#ifdef VOXEL_DX12_ONLY
        frozen.clear();
#endif
        model=compute::svo::CsgTree{};
        source.reset();
        bytes=0;
        validPlan=false;
    }

    // Reclaim less urgent payloads before installing a closer surface. Never
    // remove support from a current sweep for lookahead. Resetting ownership
    // also invalidates any in-flight ticket for the victim.
    void makeRoom(size_t extra, double priority) {
        while (bytes+extra>byteLimit) {
            auto victim=pages.end();
            for (auto it=pages.begin();it!=pages.end();++it) {
                const auto& page=it->second;
                if (page.bytes && page.priority>priority &&
                    (victim==pages.end() || page.priority>victim->second.priority))
                    victim=it;
            }
            if (victim==pages.end()) return;
            auto& page=victim->second;
            bytes-=page.bytes;
            page.bytes=0;
            page.field.reset();
            page.retryAfter=frame+60;
            bridge.releaseChunk(victim->first);
            publication.withdraw(victim->first);
            publication.demand(victim->first,page.token);
            ++drive.evictions;
        }
    }

    void publish() {
        publication.beginStep();
        Result r;
        for (unsigned n=0;n<TerrainPublication::maxPerStep && workers.take(r);++n) {
            const auto key=r.ticket.key;
            auto p=pages.find(key);
            // An obsolete job from an earlier scene cannot mutate a new key.
            auto gate=publicationLock();
            if (p!=pages.end()) observe(key,p->second,false);
            const size_t cost=VoxelCollisionBridge::cookedBytes(r.shape)+(r.field?sizeof(CollisionSamples):0);
            if (driving && p!=pages.end() && publication.current(r.ticket) &&
                cost<=byteLimit && cost>p->second.bytes)
                makeRoom(cost-p->second.bytes,p->second.priority);
            const auto insertStart=Clock::now();
            const auto status=publication.publish(r.ticket,r.kind,[&](const auto&,Occupancy kind) {
                if (p==pages.end()) return false;
                auto& page=p->second;
                if (bytes-page.bytes+cost>byteLimit) return false;
                if (kind==Occupancy::Mesh) {
                    if (!bridge.install(key,r.shape)) return false;
                } else bridge.releaseChunk(key);
                // Replacing a static shape does not wake sleeping Jolt bodies.
                // Recheck local support after edits, including a removed floor.
                if (publication.state(key).stale) {
                    ++replacements;
                    BodyState body;
                    Double3 a,b;
                    if (driving && terrainPageBounds(grid,key,a,b)) {
                        // Suspension contacts can be below the chassis AABB.
                        constexpr Double3 margin{2.,2.,2.};
                        bridge.wakeBounds(minus(a,margin),plus(b,margin));
                    }
                    if (ball.isValid() && world.getBodyState(ball,body) && !body.isActive &&
                        terrainPageBounds(grid,key,a,b)) {
                        const auto point=body.position;
                        const Double3 nearest{std::clamp(point.x,a.x,b.x),std::clamp(point.y,a.y,b.y),
                                              std::clamp(point.z,a.z,b.z)};
                        if (length(minus(point,nearest))<=sphereRadius()+grid.pitch)
                            world.activateBody(ball);
                    }
                }
                bytes=bytes-page.bytes+cost;
                peak=std::max(peak,bytes);
                page.bytes=cost;
                page.field=std::move(r.field);
                page.changes={};
                return true;
            });
            insertMs+=elapsedMs(insertStart);
            gate.unlock();
            ++completed;
            queueSum+=r.queuedMs;
            drive.generateMs+=r.ms;
            peakFenceMs=std::max(peakFenceMs,r.fenceMs);
            peakQueueMs=std::max(peakQueueMs,r.queuedMs);
            if (status==TerrainPublishResult::Failed) {
                if (p!=pages.end()) p->second.retryAfter=frame+15;
                if (++failures<=4) LOG_WARN("[Contact] Page failed L{} ({},{},{})",key.lod,key.x,key.y,key.z);
            }
            if (status!=TerrainPublishResult::Installed) continue;
            meshCount+=r.kind==Occupancy::Mesh;
            tests+=r.tested;
            losses+=r.loss;
            if (r.loss && adaptive && hints.size()<maxHints) hints[key]=p->second.rawRevision;
            ++generated;
            totalMs+=r.ms;
            maxMs=std::max(maxMs,r.ms);
            double latency=std::chrono::duration<double>(Clock::now()-r.submitted).count();
            policy.readySeconds=std::clamp(std::max(policy.readySeconds*.95,latency),.016,.5);
        }
    }

    bool plan(const std::vector<DemandBody>& bodies) {
        ++frame;
        const auto terrain=source->terrain().viewGeneration();
        const auto edits=source->generation();
        const bool changed=terrain!=terrainVersion || edits!=editVersion;
        terrainVersion=terrain;
        editVersion=edits;
        policy.refine.clear();
        for (auto it=hints.begin();it!=hints.end();) {
            Double3 a,b;
            const bool nearBody=terrainPageBounds(grid,it->first,a,b) &&
                std::any_of(bodies.begin(),bodies.end(),[&](const DemandBody& body) {
                    auto p=body.centre;
                    return length(minus(p,{std::clamp(p.x,a.x,b.x),std::clamp(p.y,a.y,b.y),
                                           std::clamp(p.z,a.z,b.z)}))<=125+length(body.halfExtent);
                });
            if (!adaptive || !policy.nested || !nearBody || dirty(it->first) ||
                (changed && collisionRevision(*source,it->first)!=it->second))
                it=hints.erase(it);
            else { policy.refine.push_back(it->first); ++it; }
        }
        const auto wanted=planTerrainDemand(grid,bodies,policy);
        if (wanted.status==TerrainDemand::Status::Invalid) return false;
        if (wanted.status==TerrainDemand::Status::Exhausted) ++exhausted;
        for (const auto& d:wanted.pages) {
            auto it=pages.find(d.key);
            if (it!=pages.end()) it->second.frame=frame;
        }
        for (auto it=pages.begin();it!=pages.end();) {
            if (it->second.frame==frame) {++it;continue;}
            bridge.releaseChunk(it->first);
            publication.withdraw(it->first);
            bytes-=it->second.bytes;
            if (driving && it->second.token) ++drive.evictions;
            it=pages.erase(it);
        }
        size_t refreshed=0, retained=0;
        for (const auto& d:wanted.pages) {
            auto [entry,added]=pages.try_emplace(d.key);
            entry->second.priority=d.distance;
            if (driving && d.distance==0 && !added && entry->second.retryAfter>frame+15)
                entry->second.retryAfter=0;
            const auto prior=entry->second.token;
            if (added || changed || modelChanged)
                observe(d.key,entry->second,dirty(d.key));
            if (!added && modelChanged) {
                if (prior!=entry->second.token) ++refreshed;
                else ++retained;
            }
        }
        if (modelChanged && useRoute)
            LOG_INFO("[Contact] model frame={} refreshed={} retained={} global={}",
                     frame,refreshed,retained,globalChange);
        if (driving && bytes>byteLimit) makeRoom(0,0);
        const auto beforePublish=Clock::now();
        cancelled+=workers.cancelObsolete(publication);
        publish();
        publishMs=elapsedMs(beforePublish);
        missing=0;
        for (const auto& d:wanted.pages) {
            auto state=publication.state(d.key);
            if (state.guarded || state.stale) ++missing;
            if (driving) {
                if (state.stale) ++drive.stale;
                if (state.installed!=Occupancy::Missing) ++drive.resident;
                if (!state.stale && !state.guarded) {
                    ++drive.hits;
                    continue;
                }
            }
            if (publication.outstanding()==TerrainPublication::maxOutstanding ||
                pages.at(d.key).retryAfter>frame) continue;
            const bool live=needsSnapshot(d.key);
            if (live && !composed) continue;
            const auto ticket=publication.request(d.key);
            if (!ticket) continue;
            Double3 low, high;
            terrainPageBounds(grid,d.key,low,high);
            const double step=std::ldexp(grid.pitch,int(d.key.lod));
            int child=-1;
            if (adaptive && policy.nested && d.key.lod>0 && d.key.lod<=4 &&
                d.distance<=100 && hints.size()<maxHints) {
                const auto midpoint=plus(low,{16*step,16*step,16*step});
                auto closest=bodies.front().centre;
                for (const auto& b:bodies)
                    if (length(minus(b.centre,midpoint))<length(minus(closest,midpoint))) closest=b.centre;
                child=(closest.x>=midpoint.x)+2*(closest.y>=midpoint.y)+4*(closest.z>=midpoint.z);
            }
            workers.submit({source,*ticket,pages.at(d.key).rawRevision,
                            live?composed:Snapshot{},low,step,child,Clock::now()});
        }
        // A distant shortfall cannot veto an independently verified local sweep.
        return true;
    }

    // Only authorize travel on the finest contact lattice. Coarse lookahead
    // and parent surfaces cannot grant passage across a missing child.
    bool covered(Double3 p, Double3 q, Double3 extent, bool checkEnd=true, Status* reason=nullptr) const {
        if (reason) *reason=Status::Pending;
        const auto lo=minus({std::min(p.x,q.x),std::min(p.y,q.y),std::min(p.z,q.z)},extent);
        const auto hi=plus({std::max(p.x,q.x),std::max(p.y,q.y),std::max(p.z,q.z)},extent);
        if (lo.x<grid.low.x || lo.y<grid.low.y || lo.z<grid.low.z ||
            hi.x>grid.high.x || hi.y>grid.high.y || hi.z>grid.high.z) {
            if (reason) *reason=Status::Outside;
            return false;
        }
        const unsigned level=policy.nested ? 0u : 4u;
        const double step=std::ldexp(grid.pitch,int(level));
        const auto a=scale(minus(lo,grid.low),1/(32*step)), b=scale(minus(hi,grid.low),1/(32*step));
        unsigned checked=0;
        for (int x=int(a.x);x<=int(b.x);++x)
            for (int y=int(a.y);y<=int(b.y);++y)
                for (int z=int(a.z);z<=int(b.z);++z) {
                    if (++checked>TerrainPublication::maxPages) return false;
                    const ChunkKey k{x,y,z,level};
                    auto it=pages.find(k);
                    if (it==pages.end()) return false;
                    auto s=publication.state(k);
                    // A sub-page procedural edit cannot freeze travel elsewhere
                    // in this page. Sweep against the retained shape only where
                    // every change since installation has disjoint support.
                    const bool retained=s.stale && it->second.changes.unchanged(lo,hi);
                    if (s.installed==Occupancy::Missing ||
                        (!retained && (s.guarded || s.installedRevision!=it->second.token)) ||
                        it->second.rawRevision!=collisionRevision(*source,k)) {
                        if (reason && (it->second.retryAfter>frame || (!composed && needsSnapshot(k))))
                            *reason=Status::Unavailable;
                        return false;
                    }
                    const Double3 origin=plus(grid.low,scale({double(x),double(y),double(z)},32*step));
                    // A car's conservative suspension envelope can overlap a
                    // wholly solid neighbour. It is the centre that must be in air.
                    auto inside=[&](Double3 point) {
                        auto v=minus(point,origin);
                        return v.x>=0 && v.y>=0 && v.z>=0 && v.x<32*step && v.y<32*step && v.z<32*step;
                    };
                    if ((s.installed==Occupancy::Solid && (!driving || inside(p) || (checkEnd && inside(q)))) ||
                        it->second.solid(scale(minus(p,origin),1/step)) ||
                        (checkEnd && it->second.solid(scale(minus(q,origin),1/step)))) {
                        if (reason) *reason=Status::Embedded;
                        return false;
                    }
                }
        return true;
    }

    Status tick(Double3 request, double dt, std::vector<DemandBody> bodies) {
        const auto v=scale(request,1/dt);
        bodies.insert(bodies.begin(),{centre,v,capsule});
        BodyState state{};
        const Double3 extent{sphereRadius(),sphereRadius(),sphereRadius()};
        if (!probe && ball.isValid()) resetBall();
        if (probe && !ball.isValid()) {
            contactSteps=bodyClamps=0;
            BodyDesc sphere;
            sphere.radius=float(sphereRadius());
            sphere.continuous=true;
            sphere.position=localProbe ? centre : Double3{
                grid.low.x+.75*(grid.high.x-grid.low.x),grid.high.y-12,
                grid.low.z+.75*(grid.high.z-grid.low.z)};
            ball=world.createBody(sphere);
            if (!ball.isValid()) {
                LOG_ERROR("[Contact] Could not create dynamic sphere");
                probe=false;
            } else {
                LOG_INFO("[Contact] sphere start={},{},{} radius={} CCD=true",sphere.position.x,
                         sphere.position.y,sphere.position.z,sphere.radius);
            }
        }
        const bool active=ball.isValid() && world.getBodyState(ball,state);
        if (active) {
            const auto vel=state.linearVelocity;
            bodies.insert(bodies.begin()+1,{state.position,{vel.x,vel.y,vel.z},extent});
        }
        if (bodies.size()>32) { bodies.resize(32); ++exhausted; }
        const bool valid=plan(bodies);
        // Keep authoring publication outside the query and installation windows.
        auto gate=publicationLock();
        Status stateAtEye=Status::Unavailable;
        if (valid && covered(centre,centre,capsule,true,&stateAtEye)) {
            stateAtEye=Status::Ready;
            Status ahead;
            if (!covered(centre,plus(centre,request),capsule,false,&ahead)) {
                if (ahead==Status::Pending || ahead==Status::Unavailable) stateAtEye=ahead;
                double lo=0,hi=1;
                for (int i=0;i<8;i++) {
                    const double f=(lo+hi)*.5;
                    if (covered(centre,plus(centre,scale(request,f)),capsule,false)) lo=f;
                    else hi=f;
                }
                request=scale(request,lo);
                ++clamps;
            }
            const auto move=bridge.moveCapsule(centre,request,.35f,.55f);
            if (covered(centre,move.position,capsule)) {
                centre=move.position;
                if (useRoute && move.blocked && !blocks)
                    LOG_INFO("[Contact] firstBlock frame={} centre={:.5f},{:.5f},{:.5f}",frame,centre.x,centre.y,centre.z);
                blocks+=move.blocked;
            } else ++clamps;
        } else ++clamps;
        if (active && valid) {
            const double fixed=world.getFixedTimeStep();
            accumulator=std::min(accumulator+dt,4*fixed);
            while (accumulator>=fixed) {
                accumulator-=fixed;
                if (!world.getBodyState(ball,state)) break;
                const auto vel=state.linearVelocity;
                auto next=plus(state.position,scale({vel.x,vel.y-9.81*fixed,vel.z},fixed));
                if (!covered(state.position,next,extent,false)) { ++bodyClamps; break; }
                world.step(float(fixed));
                contactSteps+=bridge.hadTerrainContact(ball);
            }
        }
        gate.unlock();
        if (frame==1 || frame%20==0) {
            std::array<unsigned,5> bins{};
            for (auto& p:pages) if(p.first.lod<5) ++bins[p.first.lod];
            if (active) world.getBodyState(ball,state);
            LOG_INFO("[Contact] frame={} mode={} pos={:.5f},{:.5f},{:.5f} pages={} pending={} bins={},{},{},{},{} generated={} meanMs={:.4f} maxMs={:.3f} peak={} tests={} losses={} hints={} clamps={} blocks={} failures={} rejected={} bodyY={:.4f} bodyClamps={} exhausted={} meshes={} bodyVy={:.4f} bodyXZ={:.4f},{:.4f} active={} contactSteps={} replacements={} cameraReady={}",
                frame,!policy.nested?"baseline":adaptive?"adaptive":"nested",centre.x,centre.y,centre.z,
                pages.size(),missing,bins[0],bins[1],bins[2],bins[3],bins[4],generated,totalMs/std::max<uint64_t>(1,generated),
                maxMs,peak,tests,losses,hints.size(),clamps,blocks,failures,publication.rejected(),state.position.y,
                bodyClamps,exhausted,meshCount,state.linearVelocity.y,state.position.x,state.position.z,state.isActive,contactSteps,replacements,stateAtEye==Status::Ready);
        }
        return stateAtEye;
    }
    void controls() {
        if (ImGui::Checkbox("Nested refinement",&policy.nested)) hints.clear();
        if (policy.nested) {
            if (ImGui::Checkbox("Probe for lost surfaces",&adaptive)) { clear(); }
            for (int i=0;i<4;i++) {
                ImGui::PushID(i);
                float r=float(policy.radii[i]);
                ImGui::Text("L%d",i); ImGui::SameLine();
                if (ImGui::SliderFloat("##distance",&r,i?float(policy.radii[i-1]):0.f,
                                       i==3?200.f:float(policy.radii[i+1]),"%.1f m",ImGuiSliderFlags_AlwaysClamp))
                    policy.radii[i]=r;
                ImGui::PopID();
            }
        }
        ImGui::Checkbox("Dynamic test sphere",&probe);
        if (probe) {
            if (ImGui::Checkbox("Drop at camera",&localProbe)) resetBall();
            ImGui::SameLine();
            if (ImGui::Button("Drop again")) resetBall();
            BodyState body;
            if (ball.isValid() && world.getBodyState(ball,body)) {
                ImGui::Text("Sphere Y %.2f m | %.2f m/s",body.position.y,body.linearVelocity.y);
                ImGui::Text("X %.2f m  Z %.2f m  |  contact steps %llu",
                            body.position.x,body.position.z,(unsigned long long)contactSteps);
            }
        }
        ImGui::Text("%zu pages | %zu pending | %zu jobs",pages.size(),missing,publication.outstanding());
        ImGui::Text("Clamps %llu | contacts %llu | failures %llu",
            (unsigned long long)clamps,(unsigned long long)blocks,(unsigned long long)failures);
        ImGui::Text("Payload %.2f MiB | %.2f ms/page",bytes/1048576.,totalMs/std::max<uint64_t>(1,generated));
        ImGui::Text("Peak CPU %.2f ms | lock %.3f ms",peakCpuMs,peakGateMs);
        ImGui::Text("Peak worker queue %.2f ms | density fence %.2f ms",peakQueueMs,peakFenceMs);
        ImGui::Text("Superseded before dispatch %llu",static_cast<unsigned long long>(cancelled));
    }
};

static std::filesystem::path cameraProfile() {
    auto path=EditorShortcuts::userProfilePath();
    if (!path.empty()) path.replace_filename("camera.json");
    return path;
}

TerrainContact::TerrainContact()=default;
TerrainContact::~TerrainContact()=default;
void TerrainContact::shutdown() { runtime.reset(); }

bool TerrainContact::startDriving(void* device,int hz) {
    if (runtime || hz<=0) return false;
    auto r=std::make_unique<Runtime>();
    if (!r->init(device,hz)) return false;
    runtime=std::move(r);
    return true;
}

PhysicsEngine& TerrainContact::driveWorld() { return runtime->world; }

DriveStats TerrainContact::prepareDrive(EditorScene& scene,const std::vector<DemandBody>& bodies,
                                        const DriveBudget& budget) {
    if (!runtime || !runtime->driving) return {};
    auto& s=*runtime;
    s.validPlan=false;
    auto& registry=scene.registry();
    auto edits=editsOf(registry);
    const auto settings=core::SceneSerializer::voxelSettingsOf(registry);
    const auto g=edits ? edits->terrain().grid() : compute::svo::VoxelEditGrid{};
    const auto layers=registry.view<core::VoxelLayerComponent>();
#ifdef VOXEL_DX12_ONLY
    const bool unsupported=!s.native || layers.size()!=dxcompute::Density::sources(registry).size();
#else
    const bool unsupported=!layers.empty();
#endif
    if (!edits || !(g.pitch>0) || unsupported || !settings.heightmapUri.empty() || bodies.empty()) {
        if (s.source) s.clear();
        return {};
    }
    s.bind(edits,settings,g,scene,layers.size());
    s.centre=bodies.front().centre;
    s.syncModel(registry,settings,capture);

    auto& d=s.drive;
    d.generateMs=0;
    d.stale=d.resident=s.completed=0;
    s.gateMs=s.insertMs=s.queueSum=0;
    s.byteLimit=size_t(std::clamp(budget.memoryMB,8,1024))<<20;
    s.policy.maxPages=size_t(std::clamp(budget.pages,32,int(TerrainPublication::maxPages)));
    s.policy.detail=std::clamp(double(budget.detail),1.,200.);
    s.policy.reach=std::clamp(double(budget.prepared),s.policy.detail,200.);
    s.policy.prediction=std::clamp(double(budget.predictive),s.policy.reach,400.);
    s.validPlan=s.plan(bodies);
    d.generateMs/=std::max(1u,s.completed);
    d.queueMs=s.queueSum/std::max(1u,s.completed);
    d.insertMs=s.insertMs;
    d.rejected=s.publication.rejected()+s.cancelled;
    d.pending=unsigned(s.publication.outstanding());
    d.missing=unsigned(s.missing)-d.stale;
    d.bytes=s.bytes;
    d.ready=s.validPlan && std::all_of(bodies.begin(),bodies.end(),[&](const auto& b) {
        return driveCovered(b,s.world.getFixedTimeStep());
    });
    return d;
}

bool TerrainContact::driveCovered(const DemandBody& body,double seconds) const {
    if (!runtime || !runtime->validPlan || !std::isfinite(seconds) || seconds<0) return false;
    auto& s=*runtime;
    auto gate=s.publicationLock();
    const auto next=plus(body.centre,scale(body.velocity,seconds));
    // Include possible fall from rest and collision skin in the swept envelope.
    const double fall=9.81*seconds*seconds;
    const auto extent=plus(body.halfExtent,{.05,.05+fall,.05});
    if (!std::isfinite(length(next)+length(extent)) || extent.x<0 || extent.y<0 || extent.z<0)
        return false;
    return s.covered(body.centre,next,extent,false);
}

Double3 TerrainContact::clipCamera(Double3 from,Double3 to) const {
    if (!runtime || !runtime->validPlan) return to;
    const auto delta=minus(to,from);
    auto hit=runtime->bridge.moveCapsule(from,delta,.16f,0.f);
    if (!hit.blocked) return hit.position;
    // moveCapsule slides along the obstacle. Keep the chase camera on its
    // requested sightline instead, stopping just before the first obstruction.
    double lo=0, hi=1;
    for (int i=0;i<8;++i) {
        const double f=(lo+hi)*.5;
        if (runtime->bridge.moveCapsule(from,scale(delta,f),.16f,0.f).blocked) hi=f;
        else lo=f;
    }
    return plus(from,scale(delta,lo));
}

void TerrainContact::driveDebug(std::vector<DrivePage>& pages,std::vector<DriveLine>& lines,
                                bool triangles) const {
    pages.clear();
    lines.clear();
    if (!runtime || !runtime->validPlan) return;
    const auto& s=*runtime;
    std::vector<Float3> vertices;
    for (const auto& [key,page]:s.pages) {
        DrivePage p;
        if (!terrainPageBounds(s.grid,key,p.low,p.high)) continue;
        const auto state=s.publication.state(key);
        p.ready=!state.guarded && !state.stale;
        p.stale=state.stale;
        pages.push_back(p);
        if (triangles && page.field && page.priority<=10)
            s.bridge.debugTriangles(key,s.centre,8.f,vertices,12000);
    }
    for (size_t i=0;i<vertices.size();i+=3)
        for (size_t j=0;j<3;++j) lines.push_back({vertices[i+j],vertices[i+(j+1)%3]});
}

void TerrainContact::configure(bool headless) {
    // Preserve deterministic scripted camera playback unless explicitly testing contact.
    if (auto* mode=std::getenv("ISOLITH_CONTACT"))
        enabled=std::string_view(mode)=="baseline" || std::string_view(mode)=="nested" ||
                std::string_view(mode)=="adaptive";
    else enabled=!headless && loadCameraCollision(cameraProfile());
    if (auto* body=std::getenv("ISOLITH_CONTACT_BODY"))
        showPanel=!headless && std::string_view(body)=="local";
    status=enabled ? Status::Pending : Status::Off;
    LOG_INFO("[Contact] camera collision requested={}",enabled);
}

void TerrainContact::suspend(Status reason) {
    if (runtime && runtime->source) runtime->clear();
    status=reason;
}
void TerrainContact::suspendReplay() {
    if (enabled) suspend(Status::Replay);
}

void TerrainContact::toggle(bool persist) {
    enabled=!enabled;
    suspend(enabled ? Status::Pending : Status::Off);
    if (!persist) {
        LOG_INFO("[Contact] replay camera collision requested={}",enabled);
        return;
    }
    saveFailed=!saveCameraCollision(cameraProfile(),enabled);
    LOG_INFO("[Contact] camera collision requested={} saved={}",enabled,!saveFailed);
    if (saveFailed) LOG_WARN("[Contact] Could not save camera preference");
}

const char* TerrainContact::description() const {
    switch (status) {
    case Status::Off: return "Off. Free flight.";
    case Status::Ready: return "On. Capsule collision is active.";
    case Status::Pending: return "On. Waiting for local terrain coverage. Travel is guarded.";
    case Status::Unsupported: return "Unavailable. Check the terrain journal and voxel sources. Legacy heightmaps are unsupported.";
    case Status::Replay: return "Unavailable during camera replay.";
    case Status::Outside: return "Camera outside the terrain grid. Turn collision off to reposition.";
    case Status::Embedded: return "Capsule inside solid terrain. Turn collision off to reposition.";
    case Status::Failed: return "Physics initialization failed. Toggle off and on to retry.";
    default: return "Local terrain coverage unavailable. Movement is guarded.";
    }
}

void TerrainContact::drawButton(const char* shortcut) {
    const bool ready=status==Status::Ready;
    const bool pending=status==Status::Pending;
    const ImU32 color=ready ? IM_COL32(105,235,181,255) : pending ? IM_COL32(255,199,80,255) :
                      enabled ? IM_COL32(255,139,112,255) : IM_COL32(185,190,198,255);
    const float h=ImGui::GetFrameHeight();
    const float w=h+ImGui::CalcTextSize("Wait").x+ImGui::GetStyle().FramePadding.x*2;
    const auto p=ImGui::GetCursorScreenPos();
    const bool clicked=ImGui::Button("##terrainContact",{w,h});
    const auto point=[&](float x,float y) { return ImVec2(p.x+x*h,p.y+y*h); };
    auto* pen=ImGui::GetWindowDrawList();
    pen->AddRect(point(.36f,.12f),point(.72f,.72f),color,h*.18f,0,1.6f);
    pen->AddLine(point(.13f,.87f),point(.95f,.87f),color,1.6f);
    if (!enabled) pen->AddLine(point(.15f,.12f),point(.91f,.8f),color,2.f);
    pen->AddText({p.x+h+ImGui::GetStyle().FramePadding.x,p.y+ImGui::GetStyle().FramePadding.y},color,
                 ready ? "On" : pending ? "Wait" : enabled ? "N/A" : "Off");
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Terrain camera collision    %s\n%s\nRight-click for Terrain capsule%s",
            *shortcut ? shortcut : "Unbound",description(),saveFailed ? "\nPreference could not be saved." : "");
    if (ImGui::IsItemClicked(ImGuiMouseButton_Right)) showPanel=!showPanel;
    if (clicked) toggle();
}

void TerrainContact::drawPanel(const char* shortcut) {
    if (!showPanel) return;
    ImGui::SetNextWindowSize(ImVec2(338,0),ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Terrain capsule",&showPanel)) {
        bool on=enabled;
        if (ImGui::Checkbox("Camera collision",&on)) toggle();
        ImGui::SameLine();
        ImGui::TextDisabled("%s",*shortcut ? shortcut : "Unbound");
        ImGui::TextWrapped("%s",description());
        if (saveFailed) ImGui::TextWrapped("Preference could not be saved.");
        if (runtime && runtime->source) runtime->controls();
    }
    ImGui::End();
}

void TerrainContact::update(void* device,EditorScene& scene,EditorCamera& camera,
                            Double3 start,float dt,bool driven,const std::vector<DemandBody>& bodies) {
    static const bool timing=std::getenv("ISOLITH_CONTACT_TIMING")!=nullptr;
    const auto startCpu=Clock::now();
    auto& registry=scene.registry();
    const auto procedural=[&] { return scene.hasSelection() &&
        registry.all_of<core::VoxelNodeComponent>(scene.selection()); };
    if (!enabled) {
        if (timing) LOG_INFO("[ContactTiming] enabled=false frameMs={:.3f} selected={}",1000.*dt,procedural());
        return;
    }
    auto edits=editsOf(registry);
    const auto settings=core::SceneSerializer::voxelSettingsOf(registry);
    const auto g=edits ? edits->terrain().grid() : compute::svo::VoxelEditGrid{};
    const auto layers=registry.view<core::VoxelLayerComponent>();
#ifdef VOXEL_DX12_ONLY
    const bool unsupportedLayers=layers.size()!=dxcompute::Density::sources(registry).size();
#else
    const bool unsupportedLayers=!layers.empty();
#endif
    if (!edits || !(g.pitch>0) || unsupportedLayers || !settings.heightmapUri.empty()) {
        if (status!=Status::Unsupported)
            LOG_WARN("[Contact] Capsule requires a bound terrain journal and supported voxel sources.");
        suspend(Status::Unsupported);
        return;
    }
    if (!runtime) {
        if (status==Status::Failed) return;
        auto r=std::make_unique<Runtime>();
        if (!r->init(device)) {
            LOG_ERROR("[Contact] Invalid configuration or unavailable physics engine");
            status=Status::Failed;
            return;
        }
        runtime=std::move(r);
    }
    auto& s=*runtime;
    auto eye=camera.getPosition();
    const Double3 target{eye.x,eye.y,eye.z};
    if (s.bind(edits,settings,g,scene,layers.size())) {
        s.centre=driven?target:start;
        s.goal=plus(s.centre,s.route);
        status=Status::Pending;
    }
    s.gateMs=s.publishMs=0;
    s.syncModel(registry,settings,capture);
    const auto syncMs=elapsedMs(startCpu);
    auto delta=minus(target,s.centre);
    if (driven && s.useRoute) {
        delta=minus(s.goal,s.centre);
        if (length(delta)>s.routeSpeed/60.) delta=scale(delta,s.routeSpeed/(60.*length(delta)));
    }
    const auto previous=status;
    const auto before=s.centre;
    const auto clamps=s.clamps, blocks=s.blocks;
    status=s.tick(delta,driven?1./60.:std::clamp(double(dt),.001,.1),bodies);
    const auto cpuMs=elapsedMs(startCpu);
    s.peakCpuMs=std::max(s.peakCpuMs,cpuMs);
    s.peakGateMs=std::max(s.peakGateMs,s.gateMs);
    s.peakFrameMs=std::max(s.peakFrameMs,1000.*dt);
    if (timing)
        LOG_INFO("[ContactTiming] enabled=true frame={} frameMs={:.3f} selected={} modelChanged={} "
                 "cpuMs={:.3f} syncMs={:.3f} publishMs={:.3f} lockMs={:.4f} "
                 "peakFrameMs={:.3f} peakCpuMs={:.3f} peakLockMs={:.4f} peakWorkerFenceMs={:.3f} "
                 "peakQueueMs={:.3f} cancelled={} requested={:.4f} moved={:.4f} guarded={} blocked={}",
                 s.frame,1000.*dt,procedural(),s.modelChanged,cpuMs,syncMs,s.publishMs,s.gateMs,
                 s.peakFrameMs,s.peakCpuMs,s.peakGateMs,s.peakFenceMs,s.peakQueueMs,s.cancelled,
                 length(delta),length(minus(s.centre,before)),s.clamps!=clamps,s.blocks!=blocks);
    if (status!=previous && !driven) LOG_INFO("[Contact] {}",description());
    camera.setPose({float(s.centre.x),float(s.centre.y),float(s.centre.z)},
                   camera.getYaw(),camera.getPitch(),camera.getFocusDistance());
}
}
