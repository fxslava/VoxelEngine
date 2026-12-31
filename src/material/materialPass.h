#pragma once
#include "rhi/device/gpuTimestampProfiler.h"
#include "material/atlas.h"
#include "material/streamPolicy.h"
#include "material/flightReadout.h"
#include "material/pageIndex.h"
#ifdef VOXEL_DX12_ONLY
#include "dxcompute/sectionClip.h"
#include "material/geologySource.h"
#ifdef ISOLITH_GRAPH_RUNTIME
#include "graph/Runtime.h"
#endif
#include "material/vegetationUpload.h"
#include "material/meadowTile.h"
#include "core/assetInput.h"
#endif
#include "material/terrainMaterialView.h"
#include "core/graphicsOptions.h"
#include "core/pageIdFeedback.h"
#include "compute/svo/wave41Trace.h"
#include "renderer/passes/iRenderPass.h"
#include "renderer/terrainDiagnostics.h"
#include "rhi/dxHelper.h"
#ifndef VOXEL_DX12_ONLY
#include "material/cudaBatch.h"
#endif
#include <cstdlib>
#include <chrono>
#include <unordered_set>
#include <memory>

namespace renderer {
class MaterialPass {
    using U=uint32_t;
    using Buffer=rhi::gpuBuffer;
    using List=ID3D12GraphicsCommandList;
    using Key=wave6::Key;
    using Sample=wave6::Sample;
    using Batch=wave6::Batch;
    // Feedback follows the targeted visible footprint, independently of physical slots.
    // Power-of-two capacities keep linear probing and the clear dispatch exact.
    const bool gpuDriven;
    const U capacity=65536u << core::graphicsOption("ISOLITH_MATERIAL_FEEDBACK_SHIFT",gpuDriven?3:0,0,3);
    // A compact 3-bit level cannot represent the extended hierarchy. Wide mode
    // stores exact signed relative coordinates and is selected before creating PSOs.
    const bool wide=core::graphicsOption("ISOLITH_MATERIAL_WIDE",1,0,1)!=0;
    const U words=capacity*(wide?2u:1u);
    const U scheduler=core::graphicsOption("ISOLITH_GEO_SCHEDULER",0,0,2);
    const bool distanceTrace=core::graphicsOption("ISOLITH_GEO_DISTANCE",0,0,1)!=0;
    const bool strategies=gpuDriven;
    // This controls dirty material job order only. Retain the old material
    // comparison flag for existing replay scripts without coupling mesh refresh.
    const bool editCoverage=core::graphicsOption(std::getenv("ISOLITH_MATERIAL_EDIT_COVERAGE")
        ? "ISOLITH_MATERIAL_EDIT_COVERAGE" : "ISOLITH_GEO_EDIT_COVERAGE",1,0,1)!=0;
    const bool demo=strategies && wave6::readout::label() && !distanceTrace;
    const U bandWords=distanceTrace?32u*6*(strategies?16:12):0;
    wave6::streaming::Controller controller;
    bool traceUma=false, traceP7a=false;
    wave6::streaming::BrushFirst brushFirst;
    // Classification is independent of the optional heightfield contract.
    // Bit 1 requires a position-on-sheet graph, bit 2 allows 2D Vista grain.
    const U surfaceMode=core::graphicsOption("ISOLITH_SURFACE_EXECUTION",1,0,7);
    const bool auditBake=gpuDriven && std::getenv("ISOLITH_MATERIAL_TRACE") &&
                         core::graphicsOption("ISOLITH_BAKE_AUDIT",0,0,1);
    const U auditThrough=core::graphicsOption("ISOLITH_BAKE_AUDIT_END",1000000,1,1000000);
    static constexpr U timeQueries=16, timingBytes=timeQueries*8+8;
    static constexpr U auditOffset=timingBytes+16, auditBytes=32;
    std::ofstream motionBands,policyLog;
    U feedbackBytes=(words+5+bandWords)*4;
    U heatBytes=0;
    std::unordered_set<U> heatFrames;
    std::string heatPrefix;
    std::ofstream bands;
    U pixelWidth=0,pixelHeight=0,pixelWords=0;
    U viewportPixels=0;
    static constexpr U batchSize=2048; // Legacy latent and CUDA storage.
    static constexpr U dispatchPages=16384;
    const U movingBudget=core::graphicsOption("ISOLITH_GEO_MOVING_BATCH",0,1,65535);
    const bool retain=core::graphicsOption("ISOLITH_GEO_RETAIN",1,0,1)!=0;
    using Clock=std::chrono::steady_clock;
    Clock::time_point started;
    DirectX::XMFLOAT4 previousEye{},previousAxis{};
    static uint64_t microsSince(Clock::time_point t) {
        return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-t).count();
    }
    static constexpr auto psRead=D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE; // Deferred shading and probe radiance hits
    static constexpr auto csRead=D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    static constexpr auto copyDst=D3D12_RESOURCE_STATE_COPY_DEST;
    static constexpr auto copySrc=D3D12_RESOURCE_STATE_COPY_SOURCE;
    static constexpr auto write=D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    static constexpr auto upload=D3D12_HEAP_TYPE_UPLOAD;
    static constexpr auto local=D3D12_HEAP_TYPE_DEFAULT;
    static constexpr auto readback=D3D12_HEAP_TYPE_READBACK;
    struct Record {
        U frame=0,requested=0,active=0,hits=0,generated=0,pending=0,traffic=0,overflows=0;
        U graphActive=0,surfaceBytes=0,surfaceMaskBytes=0;
        float micros=0;
        U repaired=0,patches=0;
        U chunks=0,spillChunks=0,spillPages=0,cleared=0;
        size_t metadata=0;
        U budget=0,admitted=0,published=0,direct=0,feedbackFrames=0,maxLatency=0,retained=0,backlog=0;
        uint64_t latencySum=0,planUs=0;
        U exact=0,exactHits=0,roots=0,unfunded=0,evicted=0,invalidated=0,refreshed=0;
        U completeChains=0,readyChains=0,readBytes=0;
        uint64_t chainUs=0;
        wave6::streaming::Decision decision;
        U queryIndex=0, cameraGrant=0, editGrant=0;
        float cameraUs=0,editUs=0,invalidateUs=0,gpuPlanUs=0;
        U editStats[12]{};
        U supply=0,currentMisses=0,cameraJobs=0,dirtyCandidates=0,renew=0,reserve=0;
        U width=0,height=0,reset=0,editRegions=0,stackBytes=0,generator=0;
        U density=0,autoLod=0,refinement=0,decode=0,octaves=0;
        float tiling=0,tpp=0,lodBias=0;
        float priorEstimate=0,nextEstimate=0,editDispatchUs=0;
        float detailUs=0;
        float vistaReplayUs=0,geologyReplayUs=0,substrateReplayUs=0;
        U counters[7]{},vistaBytes=0;
    };
    struct Ring {
        Buffer feedback, staging, jobs, table, time, chunkStarts;
        rhi::bindlessIndex jobView,oldView,patchView,clearView;
        std::unique_ptr<Buffer> retired;
        DirectX::XMFLOAT4 camera{},axis{};
        U scene=0,geometry=0,source=0;
        Record row;
        std::unordered_set<Key,wave6::Hash> published;
        std::vector<Key> removedKeys;
        wave6::Settings layout;
#ifdef VOXEL_DX12_ONLY
        Buffer fields,repairs,editBounds;
        rhi::bindlessIndex editView;
        U editCount=0;
        std::vector<rhi::bindlessIndex> jobSlices;
        rhi::bindlessIndex fieldView,repairView;
        uint64_t fieldRevision=0, vegetationRevision=0;
        bool auditEnabled=false;
        Buffer foliageStaging, foliage;
        rhi::bindlessIndex foliageView,foliageUpload;
#endif
    };
    graphicsDevice* device;
    ID3D12RootSignature* root;
    rhi::PipelineManager* manager;
    ID3D12PipelineState *clear=nullptr,*gather=nullptr,*decode=nullptr,*inspect=nullptr;
    bool policy=true;
#ifdef VOXEL_DX12_ONLY
    wave6::GeologySource fieldSource;
    Buffer heights, vegetationPages, meadowGpu, meadowStaging;
    wave6::MeadowTile tile;
    rhi::bindlessIndex tileView;
    bool triedTile=false;
    Ring* tileFence=nullptr;
    wave6::VegetationUpload vegetation;
    rhi::bindlessIndex vegetationRead,vegetationWrite;
    rhi::bindlessIndex heightRead,heightWrite;
    ID3D12PipelineState *bake=nullptr,*detail=nullptr,*authoredBake=nullptr,*authoredDetail=nullptr;
    ID3D12PipelineState* coatingBake=nullptr;
    ID3D12PipelineState* bakePipeline() const {
        return coatingBake ? coatingBake : (fieldSource.stack.active()?authoredBake:bake);
    }
    Buffer coatings,emptyCoverage,stageCounters,zeroCounters;
    rhi::bindlessIndex stageWrite;
    bool resetGeology=false;
    rhi::bindlessIndex coatingRead,coatingWrite;
    bool resetCoverage=false;
    // Retain the plane with the material pass. Never rotate an in-flight UAV
    // or allow untouched slots from an old binding to regain coverage.
    void beginCoating(List* cmd) {
        if(!coatingBake) return;
        if(resetCoverage) {
            barrier(cmd,coatings.getNative(),psRead,copyDst);
            cmd->CopyBufferRegion(coatings.getNative(),0,emptyCoverage.getNative(),0,atlas.decoded.capacity()*4);
            barrier(cmd,coatings.getNative(),copyDst,write);
            resetCoverage=false;
        } else barrier(cmd,coatings.getNative(),psRead,write);
    }
    void endCoating(List* cmd) {
        if(coatingBake) barrier(cmd,coatings.getNative(),write,psRead);
    }
    int activeGenerator=0;
    int quality=-1;
    float radius=0;
    std::vector<Key> repairs;
    std::vector<U> repairStamp;
#endif
    U bootstrapThrough=0;
    Microsoft::WRL::ComPtr<ID3D12QueryHeap> queries;
    uint64_t frequency=1;
    std::vector<std::unique_ptr<Ring>> frames;
    std::vector<rhi::bindlessIndex> descriptors;
    Buffer pool,table,dump;
    std::unique_ptr<Buffer> latent;
    rhi::bindlessIndex poolView, poolWrite, tableView, latentView;
    wave6::Atlas atlas;
    std::vector<Key> demand;
    wave6::PageIndex index;
    U tableBytes=0;
    ID3D12PipelineState *clearIndex=nullptr,*scatterIndex=nullptr,*clearChunks=nullptr;
    rhi::bindlessIndex tableWrite;
    bool directoryReset=true;
    std::ofstream trace,oracle;
    struct OwnedKey {Key key;U mask;};
    std::ofstream owners,pixels;
    std::vector<OwnedKey> ownedKeys;
    U frame=0,freeze=0,dumpCount=0;
    U revision=0,publication=0;
    Ring* dumpRing=nullptr;
    size_t scratch=0, cudaScratch=0, cudaLatent=0;
#ifndef VOXEL_DX12_ONLY
    wave6::CudaBatch cuda;
    std::vector<Sample> output;
#endif
    void allocate(const char* label,Buffer& b,U bytes,D3D12_HEAP_TYPE heap,D3D12_RESOURCE_STATES state,bool writable=false){
        if(!b.create(device->getAllocator(),bytes,heap,state,writable?D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS:D3D12_RESOURCE_FLAG_NONE))
            throw std::runtime_error("Wave 6 buffer allocation failed");
        b.setName(label);
    }
    rhi::bindlessIndex raw(Buffer& b,bool writable=false,U byteOffset=0) {
        auto* registry=device->getRegistry();
        auto i=registry->allocate(); descriptors.push_back(i);
        auto handle=registry->getCpuHandle(i);
        auto* native=device->getNativeDevice();
        if(writable){
            D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
            d.ViewDimension=D3D12_UAV_DIMENSION_BUFFER;d.Format=DXGI_FORMAT_R32_TYPELESS;
            d.Buffer.NumElements=U(b.getSize()/4);d.Buffer.Flags=D3D12_BUFFER_UAV_FLAG_RAW;
            native->CreateUnorderedAccessView(b.getNative(),nullptr,&d,handle);
        } else {
            D3D12_SHADER_RESOURCE_VIEW_DESC d{};
            d.ViewDimension=D3D12_SRV_DIMENSION_BUFFER;d.Format=DXGI_FORMAT_R32_TYPELESS;
            d.Shader4ComponentMapping=D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            d.Buffer.FirstElement=byteOffset/4;
            d.Buffer.NumElements=U((b.getSize()-byteOffset)/4);d.Buffer.Flags=D3D12_BUFFER_SRV_FLAG_RAW;
            native->CreateShaderResourceView(b.getNative(),&d,handle);
        }
        return i;
    }
    static void barrier(List* cmd,ID3D12Resource* b,D3D12_RESOURCE_STATES from,D3D12_RESOURCE_STATES to){
        D3D12_RESOURCE_BARRIER r{};
        r.Type=D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        r.Transition={b,D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,from,to};
        vgtrace::barriers(cmd,1,&r);
    }
    template<int Plane>
    static void traceMaterial(const char* event,Key k,U slot,U generation) {
        // Keep the signed brick level and the three physical namespaces distinct.
        using namespace compute::svo;
        if (auto* f=wave41Stream())
            std::fprintf(f,"%llu,material.%s.%s,%d,%d,%d,%d,%u,%u\n",
                static_cast<unsigned long long>(wave41Micros()),
                Plane==0 ? "surface" : Plane==1 ? "solid" : "decoded",
                event,k.lod,k.x,k.y,k.z,slot,generation);
    }
#include "material/geoStream.inl"
    const bool chainTrace=core::graphicsOption("ISOLITH_GEO_CHAINS",0,0,1)!=0;
    void initialize(){
        if (compute::svo::wave41Tracing())
            atlas.observeResidency(traceMaterial<0>,traceMaterial<1>,traceMaterial<2>);
        auto path=core::getAssetFullPath(L"shaders/w6Feedback.hlsl");
        policy=core::graphicsOption("ISOLITH_MATERIAL_POLICY",1,0,1)!=0;
        std::vector<rhi::ShaderMacro> feedbackDefines={{L"W6_KEY_COUNT",std::to_wstring(capacity)}};
        if(traceTerrainOwners()) feedbackDefines.push_back({L"ISOLITH_GEO_OWNERS",L"1"});
        if(traceTerrainDepth()) feedbackDefines.push_back({L"ISOLITH_GEO_DEPTH",L"1"});
        if(strategies) {
            D3D12_FEATURE_DATA_ARCHITECTURE architecture{};
            const bool uma=SUCCEEDED(device->getNativeDevice()->CheckFeatureSupport(
                D3D12_FEATURE_ARCHITECTURE,&architecture,sizeof architecture)) && architecture.UMA;
            traceUma=uma;
            controller.initialize(uma);
            LOG_INFO("[BrushFirst] generation_us={} preparation_us={} combined_us={}",
                     brushFirst.generationUs,brushFirst.preparationUs,brushFirst.combinedUs);
            feedbackDefines.push_back({L"W6_MOTION",L"1"});
        }
        if(distanceTrace) feedbackDefines.push_back({L"ISOLITH_GEO_DISTANCE",L"1"});
        if(wide) feedbackDefines.push_back({L"W6_WIDE_KEYS",L"1"});
        if(demo) feedbackDefines.push_back({L"W6_DEMO_COVERAGE",L"1"});
        if(demo || distanceTrace || core::graphicsOption("ISOLITH_MATERIAL_COVERAGE",0,0,1))
            inspect=manager->getComputePSO("W12Inspect",{path,L"Inspect",L"cs_6_2",feedbackDefines});
        clear=manager->getComputePSO("W6Clear",{path,L"Clear",L"cs_6_2",feedbackDefines});
#ifdef VOXEL_DX12_ONLY
        if(gpuDriven) createStream(feedbackDefines);
        else
#endif
        {
        // Every owner must reach the global mask even on a tile-local hit.
        if(!traceTerrainOwners() && core::renderingOption("ISOLITH_W6_COALESCE", device->integratedProfile()))
            feedbackDefines.push_back({L"W6_COALESCE",L"1"});
        gather=manager->getComputePSO("W6Gather",{path,L"Gather",L"cs_6_2",feedbackDefines});
        }
        // Feedback and the hash table keep their shader ABI. Only decoded slots scale.
        allocate("Material pool",pool,atlas.decoded.capacity()*1024,local,psRead,true);
        LOG_INFO("[Materials] Decoded atlas {} KiB", atlas.decoded.capacity());
        poolView=raw(pool);poolWrite=raw(pool,true);
        const U edge=core::graphicsOption("ISOLITH_MATERIAL_CHUNK",wave6::settings.geology?4:0,0,16);
        const U budget=core::graphicsOption("ISOLITH_INDIRECTION_MIB",64,1,512);
        tableBytes=gpuDriven?gpuTableBytes:index.init(atlas.decoded.capacity(),edge,budget);
        allocate("Material table",table,tableBytes,local,psRead,true);
        tableView=raw(table);
        tableWrite=raw(table,true);
        auto indexPath=core::getAssetFullPath(L"shaders/geoIndex.hlsl");
        clearIndex=manager->getComputePSO("ResetIndex",{indexPath,L"ResetIndex",L"cs_6_2",{}});
        clearChunks=manager->getComputePSO("ClearChunks",{indexPath,L"ClearChunks",L"cs_6_2",{}});
        scatterIndex=manager->getComputePSO("PatchIndex",{indexPath,L"PatchIndex",L"cs_6_2",{}});
        U count=device->getSettings().frameCount;
#ifdef VOXEL_DX12_ONLY
        decode=manager->getComputePSO("W6Decode",{core::getAssetFullPath(L"shaders/w6Material.hlsl"),L"Decode",L"cs_6_2",{}});
        D3D12_QUERY_HEAP_DESC q{D3D12_QUERY_HEAP_TYPE_TIMESTAMP,(strategies?timeQueries:2u)*count,0};
        core::throwIfFailed(device->getNativeDevice()->CreateQueryHeap(&q,IID_PPV_ARGS(&queries)),__FILE__,__LINE__);
        device->getMainQueue()->getNativeQueue()->GetTimestampFrequency(&frequency);
#endif
#ifdef VOXEL_DX12_ONLY
        if(auditBake) {
            allocate("Page classification totals",stageCounters,auditBytes,local,copyDst,true);
            stageWrite=raw(stageCounters,true);
            allocate("Page classification clear",zeroCounters,auditBytes,upload,D3D12_RESOURCE_STATE_GENERIC_READ);
            memset(zeroCounters.map(),0,auditBytes);
            zeroCounters.unmap();
        }
#endif
        scratch=words*8+feedbackBytes+heatBytes;
        if(gpuDriven) scratch+=gpuStateBytes+524288u*20+dispatchPages*112+256;
        for(U i=0;i<count;++i){
            auto& f=*frames.emplace_back(std::make_unique<Ring>());
            if(!gpuDriven || std::getenv("ISOLITH_MATERIAL_TRACE"))
                allocate("Material f.feedback",f.feedback,feedbackBytes+heatBytes,readback,copyDst);

#ifdef VOXEL_DX12_ONLY
            if(strategies) allocate("Retired generation cost",f.time,auditOffset+(auditBake?auditBytes:0),readback,copyDst);
            if(!gpuDriven) {
            allocate("Material f.jobs",f.jobs,batchSize*sizeof(wave6::Job),upload,D3D12_RESOURCE_STATE_GENERIC_READ);
            f.jobView=raw(f.jobs);
            allocate("Material f.time",f.time,16,readback,copyDst);
            }
#else
            allocate("Material f.staging",f.staging,batchSize*1024,upload,D3D12_RESOURCE_STATE_GENERIC_READ);
#endif
            scratch+=feedbackBytes+heatBytes+f.jobs.getSize()+f.time.getSize()+f.staging.getSize();
        }
        if(auto p=std::getenv("ISOLITH_MATERIAL_TRACE")){
            trace.open(p);
            if(strategies) {
                policyLog.open(std::string(p)+".policy.csv");
                if(!policyLog) throw std::runtime_error("Cannot log adaptive policy");
                policyLog<<"frame,policy,budget_us,capacity,pages,bake_us,detail_us,estimate_us,linear_mps,angular_rps,pixels_per_s,bias\n";
                if(distanceTrace) {
                    motionBands.open(std::string(p)+".motion.csv");
                    if(!motionBands) throw std::runtime_error("Cannot log target footprint");
                    motionBands<<"frame,band,target_q8,covered_target_q8,target_deficit_q8,resolved_at_least_target\n";
                }
            }
            if(distanceTrace) {
                heatPrefix=p;
                bands.open(heatPrefix+".bands.csv");
                if(!bands) throw std::runtime_error("Cannot open material distance trace");
                bands<<"frame,band,visible,exact,fine_only,coarse,uncovered,requested_q8,covered_requested_q8,"
                       "resolved_q8,deficit_q8,max_deficit_q8,coarse_le1,coarse_le2,complete_chains,ready_chains,chain_us\n";
            }
            if(traceTerrainOwners()) {
                owners.open(std::string(p)+".owners",std::ios::binary);
                pixels.open(std::string(p)+".pixels",std::ios::binary);
                if(!owners || !pixels) throw std::runtime_error("Cannot open material source diagnostics");
            }
            trace<<"frame,requested,active,hits,generated,pending,misses,gpu_us,latent_bytes,decoded_bytes,index_bytes,scratch_bytes,traffic_bytes,feedback_overflow,"
                   "exact_requests,exact_hits,roots,capacity_deficit,evicted,invalidated,refreshed,"
                   "visible_pixels,exact_pixels,fallback_pixels,uncovered_pixels,detail_pages,height_bytes,pool_slots,index_patches,cpu_metadata_bytes,chunk_edge,chunk_capacity,chunk_live,spill_chunks,spill_pages,chunk_clears,chunk_bytes,spill_bytes,request_keys,request_limit,readback_bytes,"
                   "budget,admitted,published,direct_published,feedback_frames,latency_sum_frames,latency_max_frames,cpu_plan_us,elapsed_us,useful_published,retained_published,retained_pending,"
                   "camera_grant,edit_grant,camera_bake_us,edit_bake_us,invalidate_us,gpu_plan_us,shared_detail_us,"
                   "edit_jobs,dirty_remaining,reinvalidated,recent_rebake,visible_dirty,visible_refreshed,visible_age_frames,visible_latency_frames,"
                   "boundary_pending,boundary_refreshed,hidden_pending,published_edit_frame,"
                   "uma,generator,stack_bytes,width,height,density,tiling,auto_lod,tpp,lod_bias,refinement,octaves,reduction,"
                   "decode,reset,edit_regions,policy,target_us,available_us,estimate_us,prior_grant,raw_grant,limit_grant,"
                   "deadband_grant,ramped_grant,supply,current_misses,retained_misses,camera_jobs,current_jobs,support_jobs,"
                   "dirty_candidates,renew_limit,support_reserve,dirty_evicted,edit_dispatch_us,camera_charge_us,"
                   "camera_bake_us_per_page,camera_charge_us_per_page,retire_estimate_before_us,retire_estimate_after_us,graph_active,surface_bytes,surface_mask_bytes,"
                   "vista_bytes,geological_pages,surface_pages,geology_skipped,sheet_pages,vista_pages,vista_sheet_pages,surface_evaluations,"
                   "vista_replay_us,geology_replay_us,substrate_replay_us\n";
        }
        if(traceTerrainOwners() && (!trace.is_open() || !inspect))
            throw std::runtime_error("ISOLITH_GEO_OWNERS requires material coverage and trace");
        if(distanceTrace && !trace.is_open()) throw std::runtime_error("ISOLITH_GEO_DISTANCE requires material trace");
        if(auto p=std::getenv("ISOLITH_MATERIAL_FREEZE"))freeze=U(std::atoi(p));
    }
    Key unpack(const U* p,U i,const DirectX::XMFLOAT4& cam,const wave6::Settings& s) const {
        int x,y,z,l;
        if(wide) {
            const U xz=p[2+i*2],yl=p[3+i*2];
            x=int16_t(xz); z=int16_t(xz>>16); y=int16_t(yl); l=int(yl>>16)-1;
        } else {
            const U v=p[2+i]-1;
            x=int(v&1023)-512; y=int((v>>10)&511)-256;
            z=int((v>>19)&1023)-512; l=int(v>>29);
        }
        if(l<0 || l>wave6::rootLod(s)+4) return {0,0,0,-5};
        const float pitch=(s.step/16.f)*float(4<<l);
        return {x+int(std::floor((cam.x-s.ox)/pitch)),y+int(std::floor((cam.y-s.oy)/pitch)),
                z+int(std::floor((cam.z-s.oz)/pitch)),l-4};
    }
    void writeOwners(Ring& f,const U* counters) {
        static_assert(sizeof(Key)==16 && sizeof(OwnedKey)==20);
        const auto* bucket=counters+words+5+bandWords;
        const auto* masks=bucket+capacity;
        const auto* raster=masks+2*capacity;
        const U count=std::min(counters[0],capacity);
        ownedKeys.resize(count);
        for(U i=0;i<count;++i) {
            if(bucket[i]>=2*capacity) throw std::runtime_error("Invalid material gather bucket");
            ownedKeys[i]={unpack(counters,i,f.camera,f.layout),masks[bucket[i]]};
        }
        const U header[]={f.row.frame,count,U(f.removedKeys.size())};
        owners.write(reinterpret_cast<const char*>(header),sizeof(header));
        if(count) owners.write(reinterpret_cast<const char*>(ownedKeys.data()),count*sizeof(OwnedKey));
        if(!f.removedKeys.empty())
            owners.write(reinterpret_cast<const char*>(f.removedKeys.data()),f.removedKeys.size()*sizeof(Key));
        const U info[]={f.row.frame,pixelWidth,pixelHeight,pixelWords};
        pixels.write(reinterpret_cast<const char*>(info),sizeof(info));
        pixels.write(reinterpret_cast<const char*>(raster),size_t(pixelWidth)*pixelHeight*pixelWords*4);
        if(!owners || !pixels) throw std::runtime_error("Material source trace write failed");
    }
    void writeBands(const Record& r,const U* counters) {
        const U* src=counters+words+5;
        for(U band=0;band<6;++band) {
            uint64_t values[12]{};
            for(U stripe=0;stripe<32;++stripe) {
                const U* block=src+12*(stripe*6+band);
                for(U k=0;k<12;++k) {
                    if(k==9) values[k]=std::max(values[k],uint64_t(block[k]));
                    else values[k]+=block[k];
                }
            }
            if(strategies) {
                uint64_t extra[4]{};
                for(U stripe=0;stripe<32;++stripe) {
                    const U* block=src+32*6*12+4*(stripe*6+band);
                    for(U k=0;k<4;++k)extra[k]+=block[k];
                }
                motionBands<<r.frame<<','<<band;
                for(auto v:extra)motionBands<<','<<v;
                motionBands<<'\n';
            }
            bands<<r.frame<<','<<band;
            for(auto value:values) bands<<','<<value;
            bands<<','<<r.completeChains<<','<<r.readyChains<<','<<r.chainUs<<'\n';
        }
        if(r.readBytes>feedbackBytes) {
            std::ofstream file(heatPrefix+".frame-"+std::to_string(r.frame)+".bin",std::ios::binary);
            U header[]={pixelWidth,pixelHeight,r.frame};
            file.write(reinterpret_cast<const char*>(header),sizeof(header));
            file.write(reinterpret_cast<const char*>(counters+feedbackBytes/4),heatBytes);
            if(!file) throw std::runtime_error("Material heatmap write failed");
        }
    }
    void finish(Ring& f) {
        if(f.retired){
            f.retired.reset();
            device->getRegistry()->free(f.oldView);
            descriptors.erase(std::remove_if(descriptors.begin(),descriptors.end(),
                [&](rhi::bindlessIndex v){return v.index==f.oldView.index;}),descriptors.end());
        }
        auto& r=f.row;
        if(!r.frame)return;
#ifdef VOXEL_DX12_ONLY
        if(strategies && r.decision.targetUs) {
            // The editor already retired this graphics frame before ring reuse.
            // These are only historical observations. No wait or query polling.
            const auto* ticks=static_cast<const uint64_t*>(f.time.mapForRead(auditBake?auditOffset+auditBytes:(demo?timingBytes+12:timingBytes)));
            if(!ticks) throw std::runtime_error("Retired generation costs unavailable");
            const auto* jobs=static_cast<const U*>(static_cast<const void*>(ticks+timeQueries));
            const U count=jobs[0], cameraJobs=jobs[1];
            if(cameraJobs>count || cameraJobs>r.cameraGrant || count-cameraJobs>r.editGrant)
                throw std::runtime_error("Generation count exceeded domain grant");
            auto duration=[&](U i) {return float(double(ticks[i+1]-ticks[i])*1.e6/frequency);};
            r.cameraUs=duration(0);
            r.detailUs=duration(2);
            r.editDispatchUs=duration(4);
            r.editUs=count>cameraJobs?duration(4):0;
            r.invalidateUs=f.editCount?duration(6):0;
            r.gpuPlanUs=duration(8);
            if(auditBake && r.frame<=auditThrough) {
                r.vistaReplayUs=duration(10);
                r.geologyReplayUs=duration(12);
                r.substrateReplayUs=duration(14);
                memcpy(r.counters,reinterpret_cast<const char*>(ticks)+auditOffset,sizeof(r.counters));
            }
            r.micros=r.cameraUs+r.editUs;
            if(demo) {
                const auto* bins=jobs+2;
                const U visible=bins[0]+bins[1]+bins[2];
                wave6::readout::validPercent=visible?100.f*(bins[0]+bins[1])/visible:-1.f;
                wave6::readout::generationUs=r.micros+r.detailUs;
            }
            f.time.unmapAfterRead();
            if(count>r.budget) throw std::runtime_error("Generation count exceeded grant");
            brushFirst.retire(cameraJobs,count-cameraJobs,r.cameraUs,r.editUs,r.detailUs,r.invalidateUs);
            r.priorEstimate=controller.traceEstimate();
            controller.retire(cameraJobs,r.cameraUs+r.detailUs*cameraJobs/std::max(count,1u),
                              r.cameraGrant,r.decision.targetUs);
            r.nextEstimate=controller.traceEstimate();
            if(policyLog.is_open()) {
                const auto& d=r.decision;
                policyLog<<r.frame<<','<<U(d.policy)<<','<<d.targetUs<<','<<r.cameraGrant<<','<<cameraJobs
                         <<','<<r.cameraUs<<','<<r.detailUs*cameraJobs/std::max(count,1u)<<','<<d.estimate<<','<<d.motion.linear
                         <<','<<d.motion.angular<<','<<d.motion.pixels<<','<<d.bias<<'\n';
            }
        } else if(!gpuDriven && r.generated){
            auto ticks=static_cast<const uint64_t*>(f.time.mapForRead(16));
            if(ticks){
                r.micros=float(double(ticks[1]-ticks[0])*1.e6/frequency);
                f.time.unmapAfterRead();
            }
        }
#endif
        if(&f==dumpRing){
            auto ptr=static_cast<const char*>(dump.mapForRead(dumpCount*1024));
            if(ptr){
                oracle.write(ptr,dumpCount*1024);
                dump.unmapAfterRead();
            } else oracle.setstate(std::ios::failbit);
            oracle.close();
            dumpRing=nullptr;
        }
        if(trace.is_open()) {
            auto counters=static_cast<const U*>(f.feedback.mapForRead(r.readBytes));
            if(!counters) throw std::runtime_error("Material counters unavailable");
            const auto exact=counters[2+words],fallback=counters[3+words],holes=counters[4+words];
            const U uniqueKeys=counters[0];
            if(owners.is_open()) writeOwners(f,counters);
            if(distanceTrace) writeBands(r,counters);
            r.overflows=counters[1];
            if(gpuDriven) {
                // Compact diagnostic header copied in place of the key list.
                // This retired record has no influence on future admission.
                const U* h=counters+2;
                r.generated=r.published=r.admitted=h[0];
                r.requested=h[1]; r.hits=h[2]; r.overflows+=h[3]+h[33];
                r.invalidated=h[16]; r.refreshed=r.published-h[17];
                std::copy_n(h+36,12,r.editStats);
                if(h[17]>r.cameraGrant || r.refreshed>r.editGrant || r.refreshed!=h[36] ||
                   h[37]!=h[40]+h[44]+h[46] || h[41]+h[45]>h[36] ||
                   h[36]>h[19] || h[36]+h[37]>h[18] || h[17]>h[7])
                    throw std::runtime_error("Invalid BrushFirst publication counters");
                r.supply=h[5]; r.currentMisses=h[13]; r.cameraJobs=h[17];
                r.dirtyCandidates=h[18]; r.renew=h[19]; r.reserve=h[20];
                r.evicted=h[6]; r.pending=(h[7]-h[17])+h[37];
                r.exact=uniqueKeys; r.exactHits=h[8]; r.backlog=h[9];
                r.unfunded=h[10]; r.direct=h[11]; r.retained=h[14];
                r.repaired=h[32]; r.active=h[34]; r.patches=h[34];
                if(h[4]!=uniqueKeys || r.published>r.budget || r.published>h[7]+h[18] ||
                   r.active>atlas.decoded.capacity() || r.repaired>r.active)
                    throw std::runtime_error("Invalid GPU material counters");
            }
            // Intersect publications with *this* frame's gather, even when
            // the next view rejects the retiring ring's feedback as stale.
            U useful=gpuDriven?r.direct:0;
            if(!f.published.empty()) {
                for(U i=0;i<std::min(uniqueKeys,capacity) && !f.published.empty();++i)
                    useful+=U(f.published.erase(unpack(counters,i,f.camera,f.layout)));
                f.published.clear();
            }
            f.feedback.unmapAfterRead();
            trace<<r.frame<<','<<r.requested<<','<<r.active<<','<<r.hits<<','<<r.generated<<','<<r.pending<<','
                 <<r.requested-r.hits<<','<<r.micros<<','<<(latent?latent->getSize():atlas.features.size()*2)<<','
                 <<pool.getSize()<<','<<tableBytes<<','<<(scratch+cudaScratch)<<','<<r.traffic<<','<<r.overflows<<','
                 <<r.exact<<','<<r.exactHits<<','<<r.roots<<','<<r.unfunded<<','<<r.evicted<<','
                 <<r.invalidated<<','<<r.refreshed<<','<<exact+fallback+holes<<','<<exact<<','
                 <<fallback<<','<<holes<<','<<r.repaired<<','<<heightBytes()<<','<<atlas.decoded.capacity()<<','<<r.patches<<','<<r.metadata
                 <<','<<(index.chunkShift()?1u<<index.chunkShift():0u)<<','<<index.chunkCapacity()<<','<<r.chunks
                 <<','<<r.spillChunks<<','<<r.spillPages<<','<<r.cleared<<','<<index.chunkBytes()<<','<<index.spillBytes()
                 <<','<<uniqueKeys<<','<<capacity<<','<<(gpuDriven?gpuTraceBytes(r):r.readBytes)
                 <<','<<r.budget<<','<<r.admitted<<','<<r.published<<','<<r.direct<<','<<r.feedbackFrames
                 <<','<<r.latencySum<<','<<r.maxLatency<<','<<r.planUs<<','<<microsSince(started)
                 <<','<<useful<<','<<r.retained<<','<<r.backlog
                 <<','<<r.cameraGrant<<','<<r.editGrant<<','<<r.cameraUs<<','<<r.editUs<<','<<r.invalidateUs
                 <<','<<r.gpuPlanUs<<','<<r.detailUs;
            for(U value:r.editStats) trace<<','<<value;
            const auto& d=r.decision;
            const auto charge=r.cameraUs+r.detailUs*r.cameraJobs/std::max(r.generated,1u);
            const auto pages=float(r.cameraJobs);
            const U currentJobs=r.cameraJobs-std::min(r.cameraJobs,r.retained);
            trace<<','<<U(traceUma)<<','<<r.generator<<','<<r.stackBytes<<','<<r.width<<','<<r.height
                 <<','<<r.density<<','<<r.tiling<<','<<r.autoLod<<','<<r.tpp<<','<<r.lodBias
                 <<','<<r.refinement<<','<<r.octaves<<','<<reduction<<','<<r.decode<<','<<r.reset<<','<<r.editRegions
                 <<','<<U(d.policy)<<','<<d.targetUs<<','<<d.availableUs<<','<<d.estimate
                 <<','<<d.previous<<','<<d.raw<<','<<d.limited<<','<<d.afterBand<<','<<d.capacity
                 <<','<<r.supply<<','<<r.currentMisses<<','<<(gpuDriven?r.requested-r.hits-r.currentMisses:0u)
                 <<','<<r.cameraJobs<<','<<currentJobs<<','<<(gpuDriven?currentJobs-r.direct:0u)
                 <<','<<r.dirtyCandidates<<','<<r.renew<<','<<r.reserve
                 <<','<<(gpuDriven?r.dirtyCandidates-r.refreshed-r.editStats[1]:0u)
                 <<','<<r.editDispatchUs<<','<<charge<<','<<(pages?r.cameraUs/pages:0.f)
                 <<','<<(pages?charge/pages:0.f)<<','<<r.priorEstimate<<','<<r.nextEstimate
                 <<','<<r.graphActive<<','<<r.surfaceBytes<<','<<r.surfaceMaskBytes<<','<<r.vistaBytes;
            for(U count:r.counters) trace<<','<<count;
            trace<<','<<r.vistaReplayUs<<','<<r.geologyReplayUs<<','<<r.substrateReplayUs;
            trace<<'\n';
        }
        r={};
    }
    bool readDemand(Ring& f,const LightingData& light) {
        auto& s=wave6::settings;
        demand.clear();
        if(!f.row.frame)return false;
        finish(f);
        auto cam=f.camera;
        if(f.scene!=s.scene || f.source!=s.source || (s.geometry-f.geometry)>frames.size() ||
           core::virtualPages::cut(cam.x-light.cameraPos.x,cam.y-light.cameraPos.y,
                                  cam.z-light.cameraPos.z,4*wave6::span(s,wave6::rootLod(s))))return false;
        auto p=static_cast<const U*>(f.feedback.mapForRead(feedbackBytes));
        if(!p) throw std::runtime_error("Material feedback readback failed");
        U count=std::min(p[0],capacity);
        for(U i=0;i<count;++i){
            Key k=unpack(p,i,cam,s);
            if(k.lod>=-4) demand.push_back(k);
        }
        f.feedback.unmapAfterRead();
#ifdef VOXEL_DX12_ONLY
        // W6 Gather already rejects cap pixels via the terrain marker.
        // On ring retirement a moved cut can also hide a previously seen
        // brick. Include the low halo sampled by Gather's (q+1)>>2 tap.
        const auto plane = dxcompute::sectionClip();
        const auto& box = core::fields::overlay().box;
        const auto signBox = dxcompute::BoxClip(box).lo.w;
        if (plane.x != 0 || plane.y != 0 || plane.z != 0 || signBox) {
            const float sign = plane.x + plane.y + plane.z;
            const float origin = plane.x*s.ox + plane.y*s.oy + plane.z*s.oz;
            const float support = sign > 0 ? 1.f : .25f;
            demand.erase(std::remove_if(demand.begin(),demand.end(),[&](Key k) {
                const float position = plane.x*k.x + plane.y*k.y + plane.z*k.z;
                const float pitch = (s.step/16.f) * float(4 << (k.lod+4));
                if (origin + plane.w + (position + support)*pitch < -pitch*.001f) return true;
                if (!signBox) return false;
                const float start[3] = {s.ox+k.x*pitch,s.oy+k.y*pitch,s.oz+k.z*pitch};
                bool enclosed = true;
                for (int i=0; i<3; ++i) {
                    const auto low = start[i]-.251f*pitch, high = start[i]+1.001f*pitch;
                    if (low>box.bounds.hi[i] || high<box.bounds.lo[i]) return signBox>0;
                    enclosed &= low>box.bounds.lo[i] && high<box.bounds.hi[i];
                }
                return signBox<0 && enclosed;
            }),demand.end());
            vgtrace::mark("Section material rejects",count-demand.size());
        }
#endif
        return true;
    }
    void growUpload(Buffer& buffer,rhi::bindlessIndex& view,U bytes,const char* name) {
        if(buffer.getSize()>=bytes) return;
        // This frame ring has retired. Other ring descriptors remain valid.
        if(buffer.getSize()) {
            scratch-=buffer.getSize();
            device->getRegistry()->free(view);
            descriptors.erase(std::remove_if(descriptors.begin(),descriptors.end(),
                [&](auto v){return v.index==view.index;}),descriptors.end());
            buffer.destroy();
        }
        allocate(name,buffer,(bytes+65535u)&~65535u,upload,D3D12_RESOURCE_STATE_GENERIC_READ);
        view=raw(buffer);
        scratch+=buffer.getSize();
    }
    void updateIndex(List* cmd,Ring& f) {
        index.update(directoryReset,atlas.removed,atlas.jobs,atlas.preview);
        const auto count=U(index.patches.size());
        f.row.patches=count;
        f.row.cleared=U(index.clears.size());
        if(!directoryReset && !count && index.clears.empty()) return;
        barrier(cmd,table.getNative(),psRead,write);
        if(directoryReset) {
            U constants[]={index.chunkShift(),index.previewOffset(),tableWrite.index,index.buckets()};
            cmd->SetComputeRoot32BitConstants(0,4,constants,0);
            cmd->SetPipelineState(clearIndex);
            vgtrace::dispatch(cmd,(index.buckets()+127)/128,1,1);
            D3D12_RESOURCE_BARRIER uav{};
            uav.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;
            uav.UAV.pResource=table.getNative();
            vgtrace::barriers(cmd,1,&uav);
            directoryReset=false;
        }
        // The retiring ring owns the upload. A recycled chunk must be empty
        // before any new directory pointer or individual owner becomes visible.
        if(!index.clears.empty()) {
            const U n=U(index.clears.size()), bytes=4*n;
            growUpload(f.chunkStarts,f.clearView,bytes,"New indirection chunks");
            memcpy(f.chunkStarts.map(),index.clears.data(),bytes);
            f.chunkStarts.unmap();
            U constants[]={f.clearView.index,index.chunkShift(),tableWrite.index,n};
            cmd->SetComputeRoot32BitConstants(0,4,constants,0);
            cmd->SetPipelineState(clearChunks);
            vgtrace::dispatch(cmd,std::min(n,65535u),(n+65534)/65535,1);
            D3D12_RESOURCE_BARRIER uav{};
            uav.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;
            uav.UAV.pResource=table.getNative();
            vgtrace::barriers(cmd,1,&uav);
            f.row.traffic+=bytes;
        }
        if(count) {
            const U bytes=count*sizeof(wave6::PageIndex::Patch);
            growUpload(f.table,f.patchView,bytes,"Index deltas");
            memcpy(f.table.map(),index.patches.data(),bytes);
            f.table.unmap();
            U constants[]={f.patchView.index,index.previewOffset(),tableWrite.index,count};
            cmd->SetComputeRoot32BitConstants(0,4,constants,0);
            cmd->SetPipelineState(scatterIndex);
            const U groups=(count+127)/128;
            vgtrace::dispatch(cmd,std::min(groups,65535u),(groups+65534)/65535,1);
            f.row.traffic+=bytes;
        }
        barrier(cmd,table.getNative(),write,psRead);
    }
    size_t heightBytes() const {
#ifdef VOXEL_DX12_ONLY
        return heights.getSize();
#else
        return 0;
#endif
    }
#ifdef VOXEL_DX12_ONLY
    void prepareGeology(const GrassSettings& grass,const DirectX::XMFLOAT4& eye) {
        auto& settings=wave6::settings;
        if(!bake || activeGenerator!=settings.generator) {
            const char* choice=std::getenv("ISOLITH_GEO_GENERATOR");
            const std::string generator=settings.generator==2?"P7a":settings.generator==1?"P14b":choice?choice:"P14b";
            if(generator!="P14b" && generator!="P7a")
                throw std::invalid_argument("ISOLITH_GEO_GENERATOR must be P14b or P7a");
            if(bake) ++settings.source;
            activeGenerator=settings.generator;
            traceP7a=generator=="P7a";
            const auto shader=generator=="P7a"?L"shaders/geoBakeP7a.hlsl":L"shaders/geoBake.hlsl";
            bake=manager->getComputePSO(generator=="P7a"?"GeoBakeP7a":"GeoBake",
                {core::getAssetFullPath(shader),L"Bake",L"cs_6_2",{}});
            const auto& config=controller.configuration();
            const auto& recipe=wave6::settings;
            LOG_INFO("[Geology] generator={} GPU={} policy={} budget_us={} slots={} tiling={} tpp={} refinement={} phases={}",
                generator,gpuDriven,unsigned(config.policy),gpuDriven?config.targetUs:0,
                atlas.decoded.capacity(),recipe.tiling,recipe.texelsPerPixel,recipe.refinement,
                gpuDriven?reduction*reduction:1);
            detail=manager->getComputePSO("GeoDetail",{core::getAssetFullPath(L"shaders/geoDetail.hlsl"),L"Detail",L"cs_6_2",{}});
            authoredBake=manager->getComputePSO(generator=="P7a"?"GeoAssetsP7a":"GeoAssets",
                {core::getAssetFullPath(shader),L"Bake",L"cs_6_2",{{L"GEO_AUTHORED",L"1"}}});
            authoredDetail=manager->getComputePSO("GeoDetailAssets",
                {core::getAssetFullPath(L"shaders/geoDetail.hlsl"),L"Detail",L"cs_6_2",{{L"GEO_AUTHORED",L"1"}}});
            if(!bake || !detail || !authoredBake || !authoredDetail)
                throw std::runtime_error("Geology pipeline unavailable");
        }
        if(!heights.getNative()) {
            const auto slots=atlas.decoded.capacity();
            allocate("Geology height",heights,slots*256,local,psRead,true);
            heightRead=raw(heights);
            heightWrite=raw(heights,true);
            const auto alloc=[&](Buffer& b) {
                auto d=b.getNative()->GetDesc();
                return device->getNativeDevice()->GetResourceAllocationInfo(0,1,&d).SizeInBytes;
            };
            LOG_INFO("[Geology] allocation pool={} height={} table={}",alloc(pool),alloc(heights),alloc(table));
            LOG_INFO("[Geology] {} slots, {} bytes albedo/detail and {} bytes heights",slots,pool.getSize(),heights.getSize());
        }
#ifdef ISOLITH_GRAPH_RUNTIME
        const auto& stack=isolith::materials::current();
        const bool assigned=settings.surfacesOn() && !stack.surfaces.empty();
        if(assigned && sg::assigned()!=stack.surfaceGraph) sg::assign(stack.surfaceGraph);
        fieldSource.sync(settings,assigned?sg::revision():0);
        if(fieldSource.surface.stream(eye.x,eye.z,[&](auto lo,auto hi){fieldSource.invalidateSurface(settings,lo,hi);})) {
            ++fieldSource.generation;
            if(std::getenv("ISOLITH_MASK_TRACE")) LOG_INFO("[MaskStream] frame {} snapshot {} bytes {} rings",
                frame,fieldSource.surface.words.size()*4,frames.size());
        }
        ID3D12PipelineState* ready=nullptr;
        // Disabled or erased layers drain through BrushFirst. Retain the
        // previous SRV until each replaced owner has a geological payload.
        if(settings.surfacesOn() && (!fieldSource.surface.words.empty() || (coatingBake && (surfaceMode&1)))) {
            const bool authored=fieldSource.stack.active();
            sg::variant(authored,traceP7a);
            ready=sg::bakePSO(authored,traceP7a);
        }
        if(ready && !coatingBake) {
            if(!coatings.getNative()) {
                const auto slots=atlas.decoded.capacity();
                allocate("Surface material fragments",coatings,slots*516u,local,psRead,true);
                coatingRead=raw(coatings);
                coatingWrite=raw(coatings,true);
                allocate("Surface occupancy reset",emptyCoverage,slots*4u,upload,D3D12_RESOURCE_STATE_GENERIC_READ);
                memset(emptyCoverage.map(),0,slots*4u);
                emptyCoverage.unmap();
            }
            resetCoverage=true;
            for(const auto& r:stack.surfaces) wave6::StackUpload::invalidateLayer(r,[&](auto lo,auto hi) {
                fieldSource.invalidateSurface(settings,lo,hi);
            });
            LOG_INFO("[Surface] {} slots, {} bytes, {} mask words, graph {}",
                     atlas.decoded.capacity(),coatings.getSize(),fieldSource.surface.words.size(),stack.surfaceGraph);
        }
        if(!ready && coatingBake && (surfaceMode&1)) resetGeology=true;
        coatingBake=ready;
#else
        fieldSource.sync(settings);
#endif
        vegetation.sync(settings,fieldSource,grass,isolith::vegetation::revision(),isolith::vegetation::resolve);
        if(settings.vegetation && !vegetationPages.getNative()) {
            const U bytes=wave6::VegetationUpload::stride*atlas.decoded.capacity();
            allocate("Vegetation material page records",vegetationPages,bytes,local,psRead,true);
            vegetationRead=raw(vegetationPages);
            vegetationWrite=raw(vegetationPages,true);
            LOG_INFO("[VegetationMaterial] {} bytes, {} layers, {} input bytes, compact={} mode={}",bytes,
                     vegetation.words.front(),vegetation.words.size()*4,vegetation.compact,settings.vistaMode);
        }
    }
    void uploadVegetation(List* cmd,Ring& f) {
        if(tileFence==&f) {
            // Reusing this allocator proves its upload has retired.
            scratch-=meadowStaging.getSize();
            meadowStaging.destroy();
            tileFence=nullptr;
        }
        if(vegetation.words.empty()) return;
        if(!triedTile && wave6::settings.vegetationStyle>0 && wave6::settings.vegetationStyle!=5 && wave6::settings.vegetationStyle!=6) {
            triedTile=true;
            const char* path=std::getenv("ISOLITH_VEGETATION_TILE");
            const auto source=path ? std::filesystem::path(path)
                : core::assetInput("assets/distributions/meadow-0-1024.isotile");
            if((path && *path) || (!path && wave6::settings.vistaMode && std::filesystem::is_regular_file(source))) {
                try { tile=wave6::MeadowTile::load(source); }
                catch(const std::exception& e) { LOG_WARN("[Meadow] {}. Keeping the analytic footprint.",e.what()); }
            }
            if(tile.side) {
                const U bytes=U(4*tile.payload.size());
                allocate("Meadow source",meadowStaging,bytes,upload,D3D12_RESOURCE_STATE_GENERIC_READ);
                allocate("Meadow tile",meadowGpu,bytes,local,copyDst);
                tileView=raw(meadowGpu);
                scratch+=meadowGpu.getSize()+meadowStaging.getSize();
                memcpy(meadowStaging.map(),tile.payload.data(),bytes);
                meadowStaging.unmap();
                cmd->CopyBufferRegion(meadowGpu.getNative(),0,meadowStaging.getNative(),0,bytes);
                barrier(cmd,meadowGpu.getNative(),copyDst,psRead);
                tileFence=&f;
                std::vector<U>().swap(tile.payload);
                LOG_INFO("[Meadow] tile={} levels={} alpha={} localBytes={}",tile.side,tile.levels,tile.alpha,bytes);
            } else LOG_WARN("[Meadow] No cluster tile loaded. Analytic coverage remains available.");
        }
        if(f.vegetationRevision==vegetation.generation) return;
        // The retired ring can resize. Keep pixel shader texture taps local
        // even on discrete GPUs. No fence, CPU readback or descriptor reuse
        // across in-flight frames.
        if(vegetation.words.size()>(UINT32_MAX-65535u)/4)
            throw std::length_error("Vegetation snapshot exceeds DX12 address range");
        const U bytes=U(vegetation.words.size())*4;
        growUpload(f.foliageStaging,f.foliageUpload,bytes,"Vegetation material staging");
        memcpy(f.foliageStaging.map(),vegetation.words.data(),bytes);
        f.foliageStaging.unmap();
        if(f.foliage.getSize()<bytes) {
            if(f.foliage.getSize()) {
                scratch-=f.foliage.getSize();
                device->getRegistry()->free(f.foliageView);
                descriptors.erase(std::remove_if(descriptors.begin(),descriptors.end(),
                    [&](auto v){ return v.index==f.foliageView.index; }),descriptors.end());
                f.foliage.destroy();
            }
            allocate("Vegetation material inputs",f.foliage,U(f.foliageStaging.getSize()),local,copyDst);
            scratch+=f.foliage.getSize();
            f.foliageView=raw(f.foliage);
            LOG_INFO("[VegetationMaterial] frame-ring input {} bytes plus matching staging",f.foliage.getSize());
        } else barrier(cmd,f.foliage.getNative(),psRead,copyDst);
        cmd->CopyBufferRegion(f.foliage.getNative(),0,f.foliageStaging.getNative(),0,bytes);
        barrier(cmd,f.foliage.getNative(),copyDst,psRead);
        f.vegetationRevision=vegetation.generation;
        f.row.traffic+=bytes;
    }
    void uploadFields(Ring& f) {
        const bool audit=auditBake && f.row.frame<=auditThrough;
        if(f.fieldRevision==fieldSource.generation && f.auditEnabled==audit) return;
        f.auditEnabled=audit;
        const auto& tail=fieldSource.stack.words;
        const auto& masks=fieldSource.surface.words;
        const size_t count=fieldSource.words.size()+tail.size()+masks.size();
        if(count>(UINT32_MAX-65535u)/4) throw std::length_error("Material field buffer exceeds DX12 address range");
        const U bytes=U(count)*4;
        growUpload(f.fields,f.fieldView,bytes,"Geology fields");
        auto dst=static_cast<U*>(f.fields.map());
        memcpy(dst,fieldSource.words.data(),fieldSource.words.size()*4);
        dst[18]=surfaceMode | (wave6::settings.baseOn()?0u:8u);
        dst[19]=audit ? stageWrite.index : 0u;
        if(!tail.empty()) memcpy(dst+fieldSource.words.size(),tail.data(),tail.size()*4);
        if(!masks.empty()) memcpy(dst+fieldSource.words.size()+tail.size(),masks.data(),masks.size()*4);
        f.fields.unmap();
        if(!f.fieldRevision && std::getenv("ISOLITH_GEO_AUDIT"))
            LOG_INFO("[LayerUpload] fields={} stack={} buffer={} bytes",fieldSource.words.size()*4,
                     tail.size()*4,f.fields.getSize());
        f.fieldRevision=fieldSource.generation;
        f.row.traffic+=bytes;
    }
    // A changed owner affects finite differences and horizons in nearby
    // resident bricks. Each such brick is dispatched once, without re-baking.
    void repairDetails(List* cmd,Ring& f) {
        const auto& s=wave6::settings;
        repairs.clear();
        if(repairStamp.size()<atlas.decoded.size()) repairStamp.resize(atlas.decoded.size());
        auto queue=[&](Key k,U slot) {
            if(slot==~0u || repairStamp[slot]==frame) return;
            repairStamp[slot]=frame;
            k.lod=int((slot<<4)|U(k.lod+4));
            repairs.push_back(k);
        };
        auto neighbors=[&](Key k) {
            for(int z=-1;z<=1;z++) for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++) {
                int axes=(x!=0)+(y!=0)+(z!=0);
                if(axes>(s.aoQuality==2 ? 2 : 1)) continue;
                Key n{k.x+x,k.y+y,k.z+z,k.lod};
                queue(n,atlas.decoded.slotOf(n));
            }
        };
        if(quality!=s.aoQuality || radius!=s.aoRadius) {
            quality=s.aoQuality;
            radius=s.aoRadius;
            atlas.decoded.resident(queue);
        } else {
            for(auto& j:atlas.jobs) neighbors(j.key);
            for(auto& k:atlas.removed) neighbors(k);
        }
        if(repairs.empty()) return;
        f.row.repaired=U(repairs.size());
        f.row.traffic+=f.row.repaired*16;
        growUpload(f.repairs,f.repairView,f.row.repaired*16,"Detail owners");
        memcpy(f.repairs.map(),repairs.data(),repairs.size()*16);
        f.repairs.unmap();
        barrier(cmd,pool.getNative(),psRead,write);
        uploadFields(f);
        cmd->SetPipelineState(fieldSource.stack.active()?authoredDetail:detail);
        rhi::GraphicsDetail time(cmd,"Geology gradients and AO");
        for(U offset=0;offset<repairs.size();offset+=65535) {
            U constants[]={f.repairView.index,f.fieldView.index,poolWrite.index,offset};
            cmd->SetComputeRoot32BitConstants(0,4,constants,0);
            vgtrace::dispatch(cmd,std::min(65535u,U(repairs.size())-offset),1,1);
        }
        barrier(cmd,pool.getNative(),write,psRead);
    }
#endif
    void generate(List* cmd,Ring& f,U slot,const Batch& b){
        if(!b.count) {
#ifdef VOXEL_DX12_ONLY
            if(coatingBake && resetCoverage && wave6::settings.geology) {
                beginCoating(cmd);
                endCoating(cmd);
            }
#endif
            return;
        }
        U bytes=0;
        for(auto u:atlas.updates)bytes+=2*u.count;
        f.row.traffic+=bytes+b.count*sizeof(wave6::Job);
#ifdef VOXEL_DX12_ONLY
        const bool geology=wave6::settings.geology;
        if(geology) {
            uploadFields(f);
            beginCoating(cmd);
            barrier(cmd,heights.getNative(),psRead,write);
            if(!vegetation.words.empty()) barrier(cmd,vegetationPages.getNative(),psRead,write);
        } else {
        // Layout edits retire the old descriptor and resource on this
        // frame's graphics fence. The common 32-wide case costs 5 MiB.
        if(!latent || latent->getSize()!=b.halfCapacity*2){
            f.retired=std::move(latent); f.oldView=latentView;
            latent=std::make_unique<Buffer>();
            allocate("Material latent",*latent,b.halfCapacity*2,local,csRead);latentView=raw(*latent);
        }
        if(bytes){
            if(f.staging.getSize()<bytes) {
                scratch-=f.staging.getSize();f.staging.destroy();
                allocate("Material f.staging",f.staging,(bytes+65535u)&~65535u,upload,D3D12_RESOURCE_STATE_GENERIC_READ);
                scratch+=f.staging.getSize();
            }
            auto ptr=static_cast<char*>(f.staging.map());U offset=0;
            barrier(cmd,latent->getNative(),csRead,copyDst);
            for(auto u:atlas.updates){
                memcpy(ptr+offset,b.features+u.first,u.count*2);
                cmd->CopyBufferRegion(latent->getNative(),2*u.first,f.staging.getNative(),offset,2*u.count);
                offset+=2*u.count;
            }
            f.staging.unmap();barrier(cmd,latent->getNative(),copyDst,csRead);
        }
        }
        // Only the retired ring's upload can grow. Slice descriptors shift
        // the existing shader ABI without inserting fences between pages.
        const U jobBytes=b.count*sizeof(wave6::Job);
        if(f.jobs.getSize()<jobBytes) {
            for(auto view:f.jobSlices) {
                device->getRegistry()->free(view);
                descriptors.erase(std::remove_if(descriptors.begin(),descriptors.end(),
                    [&](auto v){return v.index==view.index;}),descriptors.end());
            }
            f.jobSlices.clear();
            growUpload(f.jobs,f.jobView,std::max(jobBytes,U(f.jobs.getSize()*2)),"Material f.jobs");
        }
        while((f.jobSlices.size()+1)*dispatchPages<b.count) {
            U offset=U(f.jobSlices.size()+1)*dispatchPages*sizeof(wave6::Job);
            f.jobSlices.push_back(raw(f.jobs,false,offset));
        }
        memcpy(f.jobs.map(),b.jobs,jobBytes);f.jobs.unmap();
        barrier(cmd,pool.getNative(),psRead,write);
        U constants[]={f.jobView.index,geology?f.fieldView.index:latentView.index,poolWrite.index,geology?heightWrite.index:0u};
        cmd->SetComputeRoot32BitConstants(0,4,constants,0);
        cmd->SetPipelineState(geology?bakePipeline():decode);
        cmd->EndQuery(queries.Get(),D3D12_QUERY_TYPE_TIMESTAMP,2*slot);
        {
            rhi::GraphicsDetail decodeQuery(cmd,"Material decode");
            for(U offset=0;offset<b.count;offset+=dispatchPages) {
                if(offset) cmd->SetComputeRoot32BitConstant(0,f.jobSlices[offset/dispatchPages-1].index,0);
                vgtrace::dispatch(cmd,std::min(dispatchPages,b.count-offset),1,1);
            }
        }
        cmd->EndQuery(queries.Get(),D3D12_QUERY_TYPE_TIMESTAMP,2*slot+1);
        if(geology) {
            endCoating(cmd);
            barrier(cmd,heights.getNative(),write,psRead);
            if(!vegetation.words.empty()) barrier(cmd,vegetationPages.getNative(),write,psRead);
        }
        cmd->ResolveQueryData(queries.Get(),D3D12_QUERY_TYPE_TIMESTAMP,2*slot,2,f.time.getNative(),0);
        barrier(cmd,pool.getNative(),write,psRead);
#else
        (void)slot;
        output.resize(b.count*64);
        f.row.micros=cuda.run(b,output.data());
        if(cudaLatent!=size_t(b.halfCapacity)*2){
            cudaLatent=size_t(b.halfCapacity)*2;
            f.row.traffic+=U(cudaLatent)-bytes;
        }
        cudaScratch=cuda.physicalBytes()-cudaLatent;
        memcpy(f.staging.map(),output.data(),b.count*1024);f.staging.unmap();
        f.row.traffic+=b.count*2048;
        barrier(cmd,pool.getNative(),psRead,copyDst);
        for(U i=0;i<b.count;){
            U n=1;
            while(i+n<b.count&&b.jobs[i+n].slot==b.jobs[i].slot+n)++n;
            cmd->CopyBufferRegion(pool.getNative(),b.jobs[i].slot*1024,f.staging.getNative(),i*1024,n*1024);
            i+=n;
        }
        barrier(cmd,pool.getNative(),copyDst,psRead);
#endif
        if(auto path=std::getenv("ISOLITH_MATERIAL_DUMP");path&&!dumpCount){
            dumpCount=b.count;dumpRing=&f;
            oracle.open(path,std::ios::binary);
            oracle.write(reinterpret_cast<const char*>(&b.count),4);
            oracle.write(reinterpret_cast<const char*>(&b.halfCapacity),4);
            oracle.write(reinterpret_cast<const char*>(b.jobs),b.count*sizeof(wave6::Job));
            oracle.write(reinterpret_cast<const char*>(b.features),b.halfCapacity*2);
            allocate("Material dump",dump,b.count*1024,readback,copyDst);
            barrier(cmd,pool.getNative(),psRead,copySrc);
            for(U i=0;i<b.count;++i)cmd->CopyBufferRegion(dump.getNative(),i*1024,pool.getNative(),b.jobs[i].slot*1024,1024);
            barrier(cmd,pool.getNative(),copySrc,psRead);
        }
    }
    static U slotBudget(bool gpu) {
        // Explicit physical budget includes the separate FP32 height plane.
        // Old W6 controls use 1 KiB slots and keep their historical capacity.
        if(gpu || std::getenv("ISOLITH_MATERIAL_POOL_MIB")) {
            U mib=core::graphicsOption("ISOLITH_MATERIAL_POOL_MIB",gpu?512:256,8,gpu?640:2048);
            return U((uint64_t(mib)<<20)/1280/256)*256;
        }
        return core::graphicsOption("ISOLITH_MATERIAL_MIB",64,8,2048)*1024;
    }
public:
    MaterialPass(graphicsDevice* d,ID3D12RootSignature* r,rhi::PipelineManager* m,bool gpu=false)
        :gpuDriven(gpu),device(d),root(r),manager(m),atlas(slotBudget(gpu)){}
    ~MaterialPass(){
        // Device removal also completes fences, but invalidates pending GPU
        // writes. Do not consume timestamps or dumps during exception unwind.
        if(!frames.empty() && SUCCEEDED(device->getNativeDevice()->GetDeviceRemovedReason()))
            for(auto& f:frames)finish(*f);
        for(auto i:descriptors)device->getRegistry()->free(i);
    }
    void bind(LightingData& l,U ring)const{
        auto& s=wave6::settings;
        l.w6Pool=poolView.index;l.w6Table=tableView.index;
        l.w6Enabled=s.enabled;l.w6View=U(s.view);l.w6Grid={s.ox,s.oy,s.oz,s.step/16.f};
#ifdef VOXEL_DX12_ONLY
        if(s.geology && s.enabled) {
            l.w6Enabled=2;
            l.geoHeight=heightRead.index;
#ifdef ISOLITH_GRAPH_RUNTIME
            if(coatingBake) l.graphViews={sg::parameters(),coatingRead.index,coatingWrite.index,atlas.decoded.capacity()*4u};
            else l.graphViews={};
#endif
            if(s.vegetation && !vegetation.words.empty() && !frames.empty()) {
                auto& f=*frames[ring%frames.size()];
                if(f.vegetationRevision==vegetation.generation) {
                    l.vegViews={vegetationRead.index,vegetationWrite.index,f.foliageView.index,U(1+(wave6::reviewVegetationView<0 ? s.vegetationView : wave6::reviewVegetationView))};
                    l.vegDistance={s.vegetationNear,s.vegetationFar,float(s.vegetationLod),s.vegetationStrength};
                    l.vegControls={s.vegetationVariation,s.vegetationNormal,s.vegetationRough,float(vegetation.compact ? s.vistaMode : -s.vistaMode)};
                    l.vistaContact={s.contactAmount,s.contactRadius,s.contactFalloff,s.contactDensity};
                    l.vistaSurface={s.contactCluster,s.contactFloor,s.canopyAO,s.canopyRough};
                    l.vegBoost={s.vegetationBoostStart,s.vegetationBoostEnd,s.vegetationBoost,s.vegetationGrazing};
                    l.vegTexture={tile.side?tileView.index:0u,tile.side,tile.levels,U(s.vegetationStyle)};
                    l.vegGrainParams={s.granuleSize,s.granuleIntensity,s.clusterVariation,s.albedoVariation};
                    l.vegMorph={s.vegetationMicro,s.geologySuppression,tile.inverseWidth,tile.alpha};
                    l.vegStatsParams={s.vegetationFarLod,s.vegetationExtremeLod,s.soilInfluence,s.hueVariation};
                    // Isolate the measured patch in projection-only mode.
                    // Keep the same page layout when toggling statistical detail.
                    if(s.vistaMode==1) { l.vegGrainParams.y=0; l.vegStatsParams.w=0; }
                }
            }
            l.geoQuality=U(s.aoQuality);
            l.geoIsolated=s.isolated();
            auto az=s.azimuth*.01745329252f,el=s.elevation*.01745329252f;
            l.geoLight={std::sin(az)*std::cos(el),std::sin(el),std::cos(az)*std::cos(el),s.specular};
            l.geoBump={s.normals?s.bump:0,s.intensity[0],float(s.density),s.tiling};
            l.geoLayerBump=DirectX::XMFLOAT4(s.intensity.data()+1);
            l.geoFootprint={s.texelsPerPixel,s.lodBias,float(s.refinement),wave6::reviewMaterialLevel>=0 ? -1.f-wave6::reviewMaterialLevel : s.automaticLod?1.f:0.f};
            l.geoAO={s.aoStrength,s.aoDirect,s.aoRadius,s.ambient};
        }
#endif
    }
    TerrainMaterialView materialView() const {
        const auto& s=wave6::settings;
        if(!s.enabled || frames.empty()) return {};
        TerrainMaterialView view{pool.getGpuAddress(),table.getGpuAddress(),
                {s.ox,s.oy,s.oz,s.step/16.f}, revision, publication, s.geology ? U(s.refinement) : 0u};
#ifdef ISOLITH_GRAPH_RUNTIME
        if(s.geology && coatingBake) {
            view.coatings=coatings.getGpuAddress();
            view.coatingOffset=atlas.decoded.capacity()*4u;
        }
#endif
        return view;
    }
    void schedule(renderGraph& graph,const RenderContext& ctx,
                  const core::virtualPages::Vista* vista=nullptr){
        auto& s=wave6::settings;
        if(!s.enabled){
            if(!frames.empty()){auto& old=*frames[ctx.frameIndex%frames.size()];finish(old);old.scene=0;}
            return;
        }
        if(!wide && s.geology && s.refinement)
            throw std::invalid_argument("Extended geology LODs require wide material feedback");
        const core::FeedbackGrid grid{ctx.renderWidth,ctx.renderHeight,gpuDriven?reduction:1u};
        if(!grid.valid()) throw std::invalid_argument("Invalid material feedback grid");
        const bool resized=viewportPixels!=grid.packedPixels();
        viewportPixels=grid.packedPixels();
        // Render resolution changes only after the direct queue has drained.
        // Consume trace rows with the *producing* dimensions. Never reuse
        // previous-view requests in the CPU planner after a resize.
        if(resized && (!gpuDriven || traceTerrainOwners() || distanceTrace)) {
            for(auto& prior:frames) finish(*prior);
            demand.clear();
        }
        if(resized && (traceTerrainOwners() || distanceTrace)) {
            const size_t oldBytes=feedbackBytes+heatBytes;
            {
                pixelWidth=ctx.renderWidth;
                pixelHeight=ctx.renderHeight;
                pixelWords=traceTerrainOwners()?(traceTerrainDepth()?2u:1u):0u;
                const auto area=uint64_t(pixelWidth)*pixelHeight;
                const auto groups=((pixelWidth+7ull)/8)*((pixelHeight+7ull)/8);
                if(distanceTrace && ((groups+31)/32)*64*12*256>UINT32_MAX)
                    throw std::invalid_argument("Viewport exceeds Q8 stripe capacity");
                if(distanceTrace) if(const char* p=std::getenv("ISOLITH_GEO_HEATMAP")) {
                    const char* end=p+std::char_traits<char>::length(p);
                    while(p!=end) {
                        U n=0;
                        auto parsed=std::from_chars(p,end,n);
                        if(!n || parsed.ec!=std::errc{} || (parsed.ptr!=end && (*parsed.ptr!=',' || parsed.ptr+1==end)))
                            throw std::invalid_argument("Expected comma-separated positive heatmap frames");
                        heatFrames.insert(n);
                        p=parsed.ptr+(parsed.ptr!=end);
                    }
                }
                const uint64_t bytes=(words+5ull+bandWords)*4+(pixelWords?4*(3*capacity+area*pixelWords):0);
                const uint64_t extra=heatFrames.empty()?0:4*area;
                if(bytes+extra>UINT32_MAX) throw std::invalid_argument("Material trace too large");
                feedbackBytes=U(bytes);
                heatBytes=U(extra);
            }
            const size_t newBytes=feedbackBytes+heatBytes;
            if(!frames.empty()) {
                scratch=scratch-oldBytes+newBytes;
                for(auto& prior:frames) if(prior->feedback.getSize()<newBytes) {
                    scratch=scratch-prior->feedback.getSize()+newBytes;
                    prior->feedback.destroy();
                    allocate("Material f.feedback",prior->feedback,U(newBytes),readback,copyDst);
                }
            }
        }
        if(frames.empty()) { initialize(); started=Clock::now(); }
        U slot=ctx.frameIndex%U(frames.size());
        auto& f=*frames[slot];
        LightingData light{};
        auto inv=DirectX::XMMatrixInverse(nullptr,ctx.viewMatrix);
        DirectX::XMStoreFloat4(&light.cameraPos,inv.r[3]);bind(light,slot);
#ifdef VOXEL_DX12_ONLY
        if(s.geology) prepareGeology(ctx.grass,light.cameraPos);
#endif
        const U feedbackFrame=f.row.frame;
        const bool current=gpuDriven?(finish(f),false):readDemand(f,light);
        ++frame;
        if(freeze&&frame>=freeze)s.decode=false;
        bool reset=atlas.configure(s);
#ifdef VOXEL_DX12_ONLY
        if(resetGeology) {reset=true;resetGeology=false;}
#endif
        directoryReset|=reset;
        const bool changed=gpuDriven?!s.dirty.empty():atlas.invalidate(s)!=0;
        if(gpuDriven) {
            if(!s.geology || !wide) throw std::runtime_error("GPU residency requires native wide geology");
            s.dirty.clear();
#ifdef VOXEL_DX12_ONLY
            f.editCount=U(fieldSource.regions.size());
            if(f.editCount) {
                const U bytes=f.editCount*sizeof(fieldSource.regions.front());
                growUpload(f.editBounds,f.editView,bytes,"Geology changed cell support");
                memcpy(f.editBounds.map(),fieldSource.regions.data(),bytes);
                f.editBounds.unmap();
            }
            reset|=quality!=s.aoQuality || radius!=s.aoRadius;
            quality=s.aoQuality; radius=s.aoRadius;
#endif
        }
        const auto eye=light.cameraPos;
        // A newly cut surface may not appear in delayed feedback until
        // geometry publishes. Protect the local Vista during the handoff.
        if (reset) bootstrapThrough=0;
        if (current && f.geometry!=s.geometry) bootstrapThrough=frame+12;
        wave6::MaterialCamera camera{eye.x,eye.y,eye.z,
            !current || frame<=bootstrapThrough ? vista : nullptr};
#ifdef VOXEL_DX12_ONLY
        const auto& overlay=core::fields::overlay();
        if (!overlay.clips() && !overlay.box.enabled) {
            DirectX::XMFLOAT3 forward;
            DirectX::XMStoreFloat3(&forward,inv.r[2]);
            camera.direction={forward.x,forward.y,forward.z};
            camera.recall=!current;
            camera.remember=current && !camera.bootstrap &&
                !core::virtualPages::cut(f.camera.x-eye.x,f.camera.y-eye.y,f.camera.z-eye.z,s.step*.25f);
        }
#endif
        wave6::streaming::Decision decision;
        uint64_t controllerUs=0;
        U budget=batchSize;
#ifdef VOXEL_DX12_ONLY
        if(s.geology) {
            DirectX::XMFLOAT4 axis;
            DirectX::XMStoreFloat4(&axis,inv.r[2]);
            const bool moving=frame>1 && !reset &&
                (core::virtualPages::cut(eye.x-previousEye.x,eye.y-previousEye.y,eye.z-previousEye.z,.0001f) ||
                 core::virtualPages::cut(axis.x-previousAxis.x,axis.y-previousAxis.y,axis.z-previousAxis.z,.00001f));
            if(strategies) {
                const auto start=Clock::now();
                auto length=[](const auto& a,const auto& b) {
                    float x=a.x-b.x,y=a.y-b.y,z=a.z-b.z;
                    return std::sqrt(x*x+y*y+z*z);
                };
                float angle=2.f*std::asin(std::min(1.f,.5f*length(axis,previousAxis)));
                float focal=.5f*ctx.renderHeight*std::abs(DirectX::XMVectorGetY(ctx.projMatrix.r[1]));
                decision=controller.decide(frame,dispatchPages,length(eye,previousEye),angle,focal,reset);
                controllerUs=microsSince(start);
            }
            previousEye=eye;
            previousAxis=axis;
            budget=s.geoBatch?U(s.geoBatch):atlas.decoded.capacity();
            if(moving && movingBudget) budget=std::min(budget,movingBudget);
            if(strategies) budget=decision.targetUs?decision.capacity:std::min(budget,dispatchPages);
            camera.frame=frame;
            camera.feedbackFrame=current && (retain || trace.is_open())?feedbackFrame:0;
            camera.continuous=current && !moving && !reset && !changed && f.geometry==s.geometry && camera.remember &&
                !core::virtualPages::cut(axis.x-f.axis.x,axis.y-f.axis.y,axis.z-f.axis.z,.00001f);
            f.axis=axis;
            camera.retain=retain;
            camera.scheduler=scheduler;
        }
#endif
        const auto planStart=Clock::now();
        if(gpuDriven && (!budget || budget>dispatchPages))
            throw std::invalid_argument("GPU residency budget must be 1..16384");
        auto batch=gpuDriven?Batch{}:atlas.plan(demand,s,budget,policy?&camera:nullptr);
        const auto planUs=microsSince(planStart);
        // Changes to the field, layout, seed or gain invalidate baked colors.
        // Ordinary residency changes only wake incomplete footprints.
        // Preserve the GPU owner map on local edits. The tint consumer
        // still needs a new revision even for a same-slot publication.
        if(!gpuDriven) reset|=changed;
        if(reset || changed) ++revision;
        if(gpuDriven || reset || batch.count) ++publication;
        f.row={frame,s.requested,s.active,s.hits,s.generated,s.pending,feedbackBytes};
        if(heatBytes && heatFrames.count(frame)) f.row.traffic+=heatBytes;
        f.row.readBytes=f.row.traffic;
        if(gpuDriven) f.row.traffic=trace.is_open()?gpuTraceBytes(f.row):0;
        f.row.planUs=gpuDriven?controllerUs:planUs;
        f.row.decision=decision;
        if(trace.is_open()) {
            f.row.width=ctx.renderWidth; f.row.height=ctx.renderHeight;
            f.row.decode=s.decode; f.row.reset=reset;
            f.row.density=s.density; f.row.tiling=s.tiling;
            f.row.autoLod=s.automaticLod; f.row.tpp=s.texelsPerPixel;
            f.row.lodBias=s.lodBias; f.row.refinement=s.refinement; f.row.octaves=s.octaves;
#ifdef VOXEL_DX12_ONLY
            f.row.generator=traceP7a?2u:1u;
            f.row.graphActive=s.geology && coatingBake;
            f.row.surfaceBytes=U(coatings.getSize());
            f.row.vistaBytes=U(vegetationPages.getSize());
            f.row.surfaceMaskBytes=U(4*fieldSource.surface.words.size());
            f.row.stackBytes=U(4*(fieldSource.stack.words.size()+vegetation.words.size()));
            f.row.editRegions=f.editCount;
#endif
        }
        f.row.queryIndex=slot*timeQueries;
        if(decision.targetUs) f.row.traffic+=timingBytes;
#ifdef VOXEL_DX12_ONLY
        if(gpuDriven) {
            // Reserve room only when unthrottled camera demand alone could
            // fill the entire indirect job buffer. Production never hits it.
            budget=std::min(budget,dispatchPages-1);
            f.row.editGrant=brushFirst.grant(budget,dispatchPages,f.editCount!=0);
        }
#endif
        f.row.cameraGrant=budget;
        f.row.budget=budget+f.row.editGrant;
        f.row.admitted=atlas.admitted;
        f.row.feedbackFrames=current?frame-feedbackFrame:0;
        if(policy) {
            f.row.direct=atlas.frontier.direct;
            f.row.latencySum=atlas.frontier.latencySum;
            f.row.maxLatency=atlas.frontier.maxLatency;
            f.row.retained=atlas.frontier.retained;
            f.row.backlog=atlas.frontier.backlog();
            f.row.exact=atlas.frontier.exact;
            f.row.exactHits=atlas.frontier.exactHits;
            f.row.roots=atlas.frontier.roots;
            f.row.unfunded=atlas.frontier.unfunded;
        } else {
            f.row.exact=s.requested;
            f.row.exactHits=s.hits;
        }
        f.row.evicted=atlas.decoded.evictions;
        f.row.refreshed=atlas.decoded.refreshes;
        f.row.invalidated=atlas.invalidated;
        f.scene=s.scene;f.geometry=s.geometry;f.source=s.source;f.camera=light.cameraPos;
        if(owners.is_open()) {
            f.layout=s;
            f.removedKeys=atlas.removed;
        }
        struct Data {rgResourceHandle world,hash,list,depth;};
        graph.addPass<Data>("Material_Residency",[&](rgBuilder& builder,Data& data){
            data.world=builder.getTexture("GBuffer_WorldPos");builder.readCompute(data.world);
            data.hash=builder.createBuffer("MaterialHash",bufferDesc::structured(words*2,4,true));
            const uint64_t tail=std::max<uint64_t>(heatBytes/4,gpuDriven?4ull*grid.area():0ull);
            const uint64_t elements=feedbackBytes/4+tail;
            if(elements>UINT32_MAX/4) throw std::invalid_argument("Material feedback exceeds address range");
            data.list=builder.createBuffer("MaterialKeys",bufferDesc::structured(U(elements),4,true));
            if(traceTerrainDepth()) {
                data.depth=builder.getBuffer("TraceOwnerDepth");
                builder.writeCompute(data.depth);
            }
            builder.writeCompute(data.hash);builder.writeCompute(data.list);
        },[this,ctx,slot,batch,reset,grid,resized](const Data& data,rgExecutionContext& rg,d3d12CommandList& list){
            auto& target=*frames[slot];
            auto cmd=list.getGraphicsCommandList();
            list.setComputeRootSignature(root);
            list.bindComputeBindlessHeaps(device->getRegistry()->getHeap());
#ifdef VOXEL_DX12_ONLY
            if(wave6::settings.geology) uploadVegetation(cmd,target);
#endif
            LightingData light{}; light.cameraPos=target.camera; bind(light,slot);
            const auto viewInverse=DirectX::XMMatrixInverse(nullptr,ctx.viewMatrix);
            DirectX::XMStoreFloat4(&light.cine[0],viewInverse.r[2]);
            DirectX::XMStoreFloat4(&light.cine[1],DirectX::XMVectorScale(viewInverse.r[0],1/DirectX::XMVectorGetX(ctx.projMatrix.r[0])));
            DirectX::XMStoreFloat4(&light.cine[2],DirectX::XMVectorScale(viewInverse.r[1],1/DirectX::XMVectorGetY(ctx.projMatrix.r[1])));
            if(gpuDriven) {
                const U planFlags=(resized?1u:0u)|(editCoverage?2u:0u);
                light.cine[4]={float(U(target.row.decision.policy)),target.row.decision.bias,
                               wave6::settings.decode?float(target.row.editGrant):0.f,float(planFlags)};
                light.cine[3]={float(target.row.frame),float(atlas.decoded.capacity()),
                               wave6::settings.decode?float(target.row.cameraGrant):0.f,0.f};
                memcpy(&light.cine[3].w,&wave6::settings.seed,sizeof(U));
            }
            auto cb=ctx.dynamicBuffers->allocate(ctx.frameIndex,sizeof(light),256);
            memcpy(cb.cpuAddress,&light,sizeof(light));
            cmd->SetComputeRootConstantBufferView(3,cb.gpuAddress);
            U constants[]={rg.getSrvIndex(data.world),rg.getUavIndex(data.hash),rg.getUavIndex(data.list),
                           grid.packedPixels()};
            cmd->SetComputeRoot32BitConstants(0,4,constants,0);
            rhi::GraphicsDetail feedbackQuery(cmd,"Material feedback");
            cmd->SetPipelineState(clear);vgtrace::dispatch(cmd,capacity/64,1,1);
            D3D12_RESOURCE_BARRIER uav{};uav.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;vgtrace::barriers(cmd,1,&uav);
            const U gx=grid.groupsX(),gy=grid.groupsY();
            cmd->SetPipelineState(gather);vgtrace::dispatch(cmd,gx,gy,1);
            feedbackQuery.finish();
#ifdef VOXEL_DX12_ONLY
            if(gpuDriven) {
                {
                    rhi::GraphicsDetail time(cmd,"Material compaction");
                    vgtrace::barriers(cmd,1,&uav);
                    cmd->SetPipelineState(stream.compact);
                    vgtrace::dispatch(cmd,gx,gy,1);
                }
                executeStream(list,target,constants[2],reset);
            } else
#endif
            {
            generate(cmd,target,slot,batch);
            atlas.publish();
            if(reset||batch.count) {
                rhi::GraphicsDetail publishQuery(cmd,"Material index publication");
                updateIndex(cmd,target);
            }
#ifdef VOXEL_DX12_ONLY
            if(wave6::settings.geology) repairDetails(cmd,target);
#endif
            target.row.published=batch.count;
            if(distanceTrace && chainTrace) {
                auto startedChains=Clock::now();
                atlas.frontier.measureChains(demand,wave6::settings,atlas.decoded,atlas.jobs);
                target.row.completeChains=atlas.frontier.completeChains;
                target.row.readyChains=atlas.frontier.readyChains;
                target.row.chainUs=microsSince(startedChains);
            }
            if(trace.is_open() && batch.count) {
                target.layout=wave6::settings;
                target.published.reserve(batch.count);
                for(const auto& j:atlas.jobs) target.published.insert(j.key);
            }
            target.row.chunks=index.chunkCount();
            target.row.spillChunks=index.spillChunks();
            target.row.spillPages=index.spillPages();
            target.row.metadata=index.metadataBytes()+atlas.metadataBytes();
            }
            if(inspect) {
                // Optional measurement after publication, before lighting.
                // No extra per-pixel table probes in the normal profile.
                rhi::GraphicsDetail coverageQuery(cmd,"Material pixel coverage");
                vgtrace::barriers(cmd,1,&uav);
                if(data.depth.isValid()) constants[1]=rg.getUavIndex(data.depth);
                if(target.row.readBytes>feedbackBytes) constants[1]|=0x80000000u;
                cmd->SetComputeRootConstantBufferView(3,cb.gpuAddress);
                cmd->SetComputeRoot32BitConstants(0,4,constants,0);
                cmd->SetPipelineState(inspect);
                const U tile=demo?64:8;
                vgtrace::dispatch(cmd,(ctx.renderWidth+tile-1)/tile,(ctx.renderHeight+tile-1)/tile,1);
                if(demo) {
                    auto* counters=rg.getResource(data.list)->getNative();
                    barrier(cmd,counters,write,copySrc);
                    cmd->CopyBufferRegion(target.time.getNative(),timingBytes,counters,(words+2)*4,12);
                    barrier(cmd,counters,copySrc,write);
                }
            }
            if(gpuDriven && !trace.is_open()) return;
            auto src=rg.getResource(data.list)->getNative();
            barrier(cmd,src,write,copySrc);
#ifdef VOXEL_DX12_ONLY
            if(gpuDriven) {
                // Transfer counters only after all consumers. Never copy PageIDs.
                auto dst=target.feedback.getNative();
                barrier(cmd,stream.plan.getNative(),write,copySrc);
                cmd->CopyBufferRegion(dst,0,src,0,8);
                cmd->CopyBufferRegion(dst,8,stream.plan.getNative(),0,gpuHeaderBytes);
                const U offset=(words+2)*4;
                cmd->CopyBufferRegion(dst,offset,src,offset,target.row.readBytes-offset);
                barrier(cmd,stream.plan.getNative(),copySrc,write);
            } else
#endif
            cmd->CopyBufferRegion(target.feedback.getNative(),0,src,0,target.row.readBytes);
            barrier(cmd,src,copySrc,write);
        });
    }
};
}
