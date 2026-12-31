// Included inside MaterialPass. All GPU state belongs to this editor instance.
// Render graph submits in direct queue order. No fence or map is required to
// decide what to bake, which slot to use, or which index updates to expose.
static constexpr U gpuHeaderBytes=192;
static constexpr U gpuTableBytes=16+1048576u*16;
static constexpr U gpuStateBytes=128u<<20;
U gpuTraceBytes(const Record& r) const { return gpuHeaderBytes+r.readBytes-words*4+(r.decision.targetUs?timingBytes:0u); }

#ifdef VOXEL_DX12_ONLY
// Both stream variants are selected by LightingPass at the scene boundary.
const U reduction=core::graphicsOption("ISOLITH_GEO_REDUCTION",8,1,8);
const bool aggregate=core::graphicsOption("ISOLITH_GEO_AGGREGATE",1,0,1)!=0;
static constexpr auto indirect=D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
struct StreamBuffers {
    Buffer plan,jobs,repairs,args;
    rhi::bindlessIndex state,jobWrite,jobRead,repairWrite,repairRead,argWrite;
    Microsoft::WRL::ComPtr<ID3D12CommandSignature> signature;
    ID3D12PipelineState *invalidate=nullptr,*compact=nullptr,*clearMap=nullptr,*publish=nullptr,*bakeArgs=nullptr,
                        *audit=nullptr,*initStamp=nullptr,*repair=nullptr,*detailArgs=nullptr;
    struct Stage { ID3D12PipelineState* pipeline; U groups; };
    std::vector<Stage> stages;
} stream;

void createStream(std::vector<rhi::ShaderMacro> defines) {
    if(!wide || capacity!=524288u || atlas.decoded.capacity()>524288u ||
       traceTerrainOwners() || (reduction&(reduction-1)))
        throw std::invalid_argument("GPU feedback needs wide shift 3, 1/2/4/8 reduction, <=524288 slots and no ownership probe");
    auto shader=[&](const char* name,const wchar_t* entry,const wchar_t* file,bool feedback=false) {
        auto result=manager->getComputePSO(name,{core::getAssetFullPath(file),entry,L"cs_6_2",
            feedback?defines:std::vector<rhi::ShaderMacro>{}});
        if(!result) throw std::runtime_error(std::string("Missing material kernel ")+name);
        return result;
    };
    defines.push_back({L"W6_REDUCTION",std::to_wstring(reduction)});
    if(aggregate) defines.push_back({L"W6_COALESCE",L"1"});
    gather=shader("GatherSamples",L"GatherSamples",L"shaders/w6Feedback.hlsl",true);
    stream.compact=shader("CompactSamples",L"CompactSamples",L"shaders/w6Feedback.hlsl",true);
    auto stage=[&](const char* name,const wchar_t* entry,U groups) {
        stream.stages.push_back({shader(name,entry,L"shaders/geoPlan.hlsl"),groups});
    };
    stream.invalidate=shader("GPInvalidate",L"GPInvalidate",L"shaders/geoPlan.hlsl");
    stage("GPInit",L"GPInit",2048);
    stage("GPClear",L"GPClear",8192);
    stage("GPDirect",L"GPDirect",2048);
    stage("GPMerge",L"GPMerge",4096);
    stage("GPExpand",L"GPExpand",4096);
    stage("GPCount",L"GPCount",8192);
    stage("GPEvict",L"GPEvict",2048);
    stage("GPScan",L"GPScan",1);
    stage("GPPick",L"GPPick",8192);
    stage("GPCommit",L"GPCommit",64);
    const auto file=L"shaders/geoPublish.hlsl";
    if(core::graphicsOption("ISOLITH_GEO_AUDIT",0,0,1)) stream.audit=shader("GPCheckMap",L"CheckMap",file);
    stream.clearMap=shader("GPResetMap",L"ResetMap",file);
    stream.publish=shader("GPScatter",L"Scatter",file);
    stream.bakeArgs=shader("GPBakeArgs",L"BakeArgs",file);
    stream.initStamp=shader("GPInitStamp",L"InitStamp",file);
    stream.repair=shader("GPRepairs",L"Repairs",file);
    stream.detailArgs=shader("GPDetailArgs",L"DetailArgs",file);

    D3D12_INDIRECT_ARGUMENT_DESC arg{};
    arg.Type=D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
    D3D12_COMMAND_SIGNATURE_DESC sig{sizeof(D3D12_DISPATCH_ARGUMENTS),1,&arg,0};
    core::throwIfFailed(device->getNativeDevice()->CreateCommandSignature(&sig,nullptr,
        IID_PPV_ARGS(&stream.signature)),__FILE__,__LINE__);
    allocate("Material GPU plan",stream.plan,gpuStateBytes,local,write,true);
    allocate("Material GPU jobs",stream.jobs,112*dispatchPages,local,write,true);
    allocate("Material GPU repairs",stream.repairs,524288u*20,local,write,true);
    allocate("Material GPU arguments",stream.args,256,local,write,true);
    stream.state=raw(stream.plan,true);
    stream.jobWrite=raw(stream.jobs,true);
    stream.jobRead=raw(stream.jobs);
    stream.repairWrite=raw(stream.repairs,true);
    stream.repairRead=raw(stream.repairs,false,524288u*4);
    stream.argWrite=raw(stream.args,true);
    LOG_INFO("[MaterialGPU] reduction={} aggregate={} rawReadback=0 indirect=true",reduction,aggregate);
}

void executeStream(rhi::d3d12CommandList& list,Ring& target,U listUav,bool reset) {
    auto* cmd=list.getGraphicsCommandList();
    auto bindArgs=[&](U a,U b,U c,U d){
        U constants[]={a,b,c,d};
        cmd->SetComputeRoot32BitConstants(0,4,constants,0);
    };
    auto sync=[&] {
        D3D12_RESOURCE_BARRIER b{};
        b.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;
        vgtrace::barriers(cmd,1,&b);
    };
    auto run=[&](ID3D12PipelineState* p,U count) {
        cmd->SetPipelineState(p);
        vgtrace::dispatch(cmd,count,1,1);
        sync();
    };
    auto invoke=[&](U offset) {
        cmd->ExecuteIndirect(stream.signature.Get(),1,stream.args.getNative(),offset,nullptr,0);
    };
    const bool timing=target.row.decision.targetUs!=0;
    const bool replay=auditBake && target.row.frame<=auditThrough;
    auto stamp=[&](U i) {
        if(timing) cmd->EndQuery(queries.Get(),D3D12_QUERY_TYPE_TIMESTAMP,target.row.queryIndex+i);
    };
    list.setMarker(190,130,80,"Material planning");
    uploadFields(target);
    barrier(cmd,table.getNative(),psRead,write);
    {
        rhi::GraphicsDetail time(cmd,"Material GPU planning");
        stamp(8);
        sync();
        if(reset) {
            bindArgs(0,stream.state.index,tableWrite.index,0);
            run(stream.clearMap,4096);
            bindArgs(0,stream.state.index,stream.repairWrite.index,0);
            run(stream.initStamp,2048);
        }
        bindArgs(listUav,stream.state.index,tableWrite.index,stream.jobWrite.index);
        for(size_t i=reset?0:1;i<stream.stages.size();++i) {
            // After GPClear, before GPDirect. GPInit has no owners to invalidate.
            if(i==2) stamp(6);
            if(i==2 && !reset && target.editCount) {
                bindArgs(target.editView.index,stream.state.index,0,target.editCount);
                run(stream.invalidate,(atlas.decoded.capacity()+255)/256);
                bindArgs(listUav,stream.state.index,tableWrite.index,stream.jobWrite.index);
            }
            if(i==2) stamp(7);
            run(stream.stages[i].pipeline,stream.stages[i].groups);
        }
        bindArgs(0,stream.state.index,0,stream.argWrite.index);
        run(stream.bakeArgs,1);
        stamp(9);
    }
    barrier(cmd,stream.args.getNative(),write,indirect);
    barrier(cmd,stream.jobs.getNative(),write,csRead);
    barrier(cmd,pool.getNative(),psRead,write);
    if(replay) {
        cmd->CopyBufferRegion(stageCounters.getNative(),0,zeroCounters.getNative(),0,auditBytes);
        barrier(cmd,stageCounters.getNative(),copyDst,write);
    }
    beginCoating(cmd);
    barrier(cmd,heights.getNative(),psRead,write);
    if(!vegetation.words.empty()) barrier(cmd,vegetationPages.getNative(),psRead,write);
    {
        rhi::GraphicsDetail time(cmd,"Material decode");
        bindArgs(stream.jobRead.index,target.fieldView.index,poolWrite.index,heightWrite.index);
        cmd->SetPipelineState(bakePipeline());
        stamp(0);
        list.setMarker(190,130,80,"Camera generation");
        invoke(0);
        stamp(1);
        // Same generator, immutable field upload and atlas. Partition jobs
        // in GPU memory and timestamp both domains without reading job IDs.
        // GPCommit has assigned disjoint physical slots to each dispatch.
        bindArgs(stream.jobRead.index|0x80000000u,target.fieldView.index,poolWrite.index,heightWrite.index);
        stamp(4);
        list.setMarker(190,130,80,"BrushFirst generation");
        invoke(192);
        stamp(5);
    }
    // Diagnostic replays use identical job IDs and stores. Camera and
    // BrushFirst policy timing above only includes the production dispatch.
    if(replay && timing) {
        for(U phase=1;phase<=3;++phase) {
            sync();
            const U encoded=stream.jobRead.index|(phase<<28);
            bindArgs(encoded,target.fieldView.index,poolWrite.index,heightWrite.index);
            stamp(8+2*phase);
            invoke(0);
            bindArgs(encoded|0x80000000u,target.fieldView.index,poolWrite.index,heightWrite.index);
            invoke(192);
            stamp(9+2*phase);
        }
    }
    if(replay) {
        barrier(cmd,stageCounters.getNative(),write,copySrc);
        cmd->CopyBufferRegion(target.time.getNative(),auditOffset,stageCounters.getNative(),0,auditBytes);
        barrier(cmd,stageCounters.getNative(),copySrc,copyDst);
    }
    endCoating(cmd);
    barrier(cmd,heights.getNative(),write,psRead);
    if(!vegetation.words.empty()) barrier(cmd,vegetationPages.getNative(),write,psRead);
    barrier(cmd,stream.args.getNative(),indirect,write);
    {
        rhi::GraphicsDetail time(cmd,"Material index publication");
        sync();
        bindArgs(0,stream.state.index,tableWrite.index,0);
        run(stream.clearMap,4096);
        list.setMarker(190,130,80,"Material directory scatter");
        run(stream.publish,(atlas.decoded.capacity()+255)/256);
        barrier(cmd,table.getNative(),write,psRead);
    }
    {
        rhi::GraphicsDetail time(cmd,"Geology gradients and AO");
        bindArgs(stream.jobRead.index,stream.state.index,stream.repairWrite.index,stream.argWrite.index);
        if(stream.audit) run(stream.audit,(atlas.decoded.capacity()+255)/256);
        stamp(2);
        list.setMarker(190,130,80,"Material repairs");
        run(stream.repair,target.row.budget);
        run(stream.detailArgs,1);
        barrier(cmd,stream.args.getNative(),write,indirect);
        barrier(cmd,stream.repairs.getNative(),write,csRead);
        list.setMarker(190,130,80,"Material gradients and AO");
        cmd->SetPipelineState(fieldSource.stack.active()?authoredDetail:detail);
        for(U offset=0,i=0;offset<atlas.decoded.capacity();offset+=65535,++i) {
            bindArgs(stream.repairRead.index,target.fieldView.index,poolWrite.index,offset);
            invoke(16*i);
        }
        stamp(3);
        if(timing) {
            auto* retired=target.time.getNative();
            cmd->ResolveQueryData(queries.Get(),D3D12_QUERY_TYPE_TIMESTAMP,target.row.queryIndex,replay?timeQueries:10u,retired,0);
            barrier(cmd,stream.plan.getNative(),write,copySrc);
            cmd->CopyBufferRegion(retired,timeQueries*8,stream.plan.getNative(),0,4);
            cmd->CopyBufferRegion(retired,timeQueries*8+4,stream.plan.getNative(),68,4);
            barrier(cmd,stream.plan.getNative(),copySrc,write);
        }
        barrier(cmd,pool.getNative(),write,psRead);
        barrier(cmd,stream.args.getNative(),indirect,write);
        barrier(cmd,stream.jobs.getNative(),csRead,write);
        barrier(cmd,stream.repairs.getNative(),csRead,write);
    }
}
#else

static constexpr U reduction=1;
#endif
