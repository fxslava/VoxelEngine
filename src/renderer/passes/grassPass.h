#include "core/vgTrace.h"
#pragma once
#include "core/assetInput.h"
#include "renderer/passes/voxelMaskPass.h"
#include "renderer/passes/grassEdits.h"
#include "renderer/passes/grassSurface.h"
#include "renderer/passes/grassFields.h"
#include "renderer/passes/grassModels.h"
#include "renderer/terrainDiagnostics.h"
#include "core/fields.h"
#include "dxcompute/sectionClip.h"
#include "renderer/passes/grassPools.h"
#include "material/terrainMaterialView.h"
#include "material/exteriorMask.h"
#include <d3dcompiler.h>
#include <filesystem>
#include <chrono>

namespace renderer {
// Direct-queue compute and indirect raster. No readback wait: votes are
// consumed only when the renderer recycles an already fenced frame.
class GrassPass {
    using U=uint32_t;
    template<class T> using Ptr=Microsoft::WRL::ComPtr<T>;
    using Buffer=Ptr<ID3D12Resource>;
    using State=D3D12_RESOURCE_STATES;
    using Stats=std::array<grass::PoolStats,3>;
    struct Params {
        DirectX::XMFLOAT4X4 vp;
        DirectX::XMFLOAT3 eye;
        float spacing=.24f;
        U width,height,frame,displayMode;
        U realMask,level,hizOffset,hizPrev;
        U hizWidth,hizHeight,prevWidth,prevHeight;
        float origin[3],pitch;
        U buckets,stride; float tolerance; U sectionAxis;
        float radius,tint,falloff,darkness;
        U counts[3]; float sectionPlane;
        U vertices[3],indexed;
        U bases[3]; float sectionSign;
        U patchCount,bitWords; float lod0,lod1;
        float rangeM,thinStart,thinPower,thinFloor;
    };
    static_assert(sizeof(Params)==256);
    Params layout{};
    struct TintParams {
        DirectX::XMFLOAT4 grid;
        U revision,publication,legacy;
        float grassInfluence;
        float grassColor[3],brightness;
        DirectX::XMFLOAT2 jitter{};
        U temporal=0,pad=0;
        DirectX::XMFLOAT4X4 previousVP{};
    };
    static_assert(sizeof(TintParams)==128);
    bool legacy=core::graphicsOption("ISOLITH_GRASS_LEGACY_TINT",0,0,1)!=0;
    U chunkCount=0,votes=0;
    struct ColorParams {
        float origin[3]{},pitch=1;
        U buckets=0,stride=0;
        float tolerance=1,refinement=0;
        float fallback[3]{};
        U terrainRefinement=0;
        grass::Correction vegetation,color;
        dxcompute::BoxClip box;
        float bladeScale=1;
        U onlyMesh=0,subdivisions=0,voxel=0;
        DirectX::XMFLOAT3 volumeMin{};
        float pagePitch=0;
        U meshRules=0,coatingOffset=0;
    };
    static_assert(sizeof(ColorParams)==184);
    static constexpr U colorOffset=31*256;
    float lastRefinement=-1,overrideRefinement=-1;
    U lastSource=0,lastMaterial=0,lastColor=0,revision=0;
    U lastPublication=0,retry=0;
    std::array<U,3> capacities{};
    U configure() {
        auto option=[](const char* key,float value,float lo,float hi){
            const auto* string=std::getenv(key);
            if(!string || !*string) return value;
            char* end=nullptr;
            float number=std::strtof(string,&end);
            if(*end || !std::isfinite(number) || number<lo || number>hi)
                throw std::invalid_argument(key);
            return number;
        };
        U maximum=core::graphicsOption("ISOLITH_GRASS_MAX_PATCHES",262144,256,1048576);
        chunkCount=maximum/256; // full chunks only, never exceed the requested cap
        layout.patchCount=chunkCount*256;
        layout.bitWords=layout.patchCount/32;
        votes=chunkCount*16;
        zones.configure(chunkCount);
        const float density=option("ISOLITH_GRASS_DENSITY",1.f/(.24f*.24f),.01f,400.f);
        layout.spacing=1/std::sqrt(density);
        layout.rangeM=option("ISOLITH_GRASS_DISTANCE",60,1,1000);
        layout.lod0=option("ISOLITH_GRASS_LOD0",std::min(14.f,.30f*layout.rangeM),.1f,layout.rangeM);
        layout.lod1=option("ISOLITH_GRASS_LOD1",std::min(32.f,.65f*layout.rangeM),.2f,layout.rangeM);
        if(layout.lod0>=layout.lod1 || layout.lod1>layout.rangeM)
            throw std::invalid_argument("Expected GRASS_LOD0 < LOD1 <= DISTANCE");
        layout.thinStart=option("ISOLITH_GRASS_THIN_START",layout.rangeM*(28.f/60.f),0,layout.rangeM-.01f);
        layout.thinPower=option("ISOLITH_GRASS_THIN_POWER",1,.05f,10);
        layout.thinFloor=option("ISOLITH_GRASS_THIN_FLOOR",0,0,1);
        layout.radius=option("ISOLITH_GRASS_RADIUS",.172f,.03f,.23f);
        overrideRefinement=option("ISOLITH_GRASS_REFINEMENT",-1,0,1);
        layout.tint=option("ISOLITH_GRASS_TINT",.98f,0,1);
        layout.falloff=option("ISOLITH_GRASS_FALLOFF",2.4f,.1f,8);
        layout.darkness=option("ISOLITH_GRASS_DARKNESS",.36f,0,1);
        layout.counts[0]=core::graphicsOption("ISOLITH_GRASS_BLADES0",24,1,30);
        layout.counts[1]=core::graphicsOption("ISOLITH_GRASS_BLADES1",8,1,10);
        layout.counts[2]=core::graphicsOption("ISOLITH_GRASS_BLADES2",3,1,3);
        layout.indexed=indexed;
        constexpr U references[]={15,9,3};
        constexpr U unique[]={7,5,3};
        U total=0;
        for(U l=0;l<3;++l) {
            layout.bases[l]=total;
            layout.vertices[l]=layout.counts[l]*(indexed ? unique[l] : references[l]);
            // Preserve slot counts for existing budget presets, including
            // dense Mountain. Index reuse returns the savings to the adapter.
            const U slotBytes=256*layout.counts[l]*references[l]*16;
            const auto key=std::string("ISOLITH_GRASS_POOL_MIB")+std::to_string(l);
            // The small-window default must not preallocate a geometry
            // copy of the complete patch lattice. Above 256K there is no
            // automatic increase in the geometry allowance.
            const U defaults=std::max(1u,grass::Slots[l]*std::min(chunkCount,1024u)/1024u);
            const float mib=option(key.c_str(),defaults*slotBytes/1048576.f,0,1024);
            const U slots=U(double(mib)*1048576.0/slotBytes);
            if(!slots) throw std::invalid_argument(key+" must fit at least one full chunk");
            capacities[l]=std::min(chunkCount,slots);
            total+=capacities[l]*256*layout.vertices[l];
        }
        pools.configure(capacities);
        LOG_INFO("[Grass] chunks={} patches={} density={} spacing={} LOD ends={}/{}/{} thinning={}/{}/{} "
                 "slots={}/{}/{} geometryBytes={} source={}",chunkCount,layout.patchCount,density,layout.spacing,
                 layout.lod0,layout.lod1,layout.rangeM,layout.thinStart,layout.thinPower,layout.thinFloor,
                 capacities[0],capacities[1],capacities[2],total*16,real?"VVM":"constant");
        return total*16;
    }
    static constexpr U meshCapacity=grass::GrassFields::maxMeshLayers;
    static constexpr U meshArguments=4*sizeof(D3D12_DRAW_ARGUMENTS);
    struct Frame {
        std::vector<Buffer> meshModels;
        U meshBytes=0,densityPages=0,colorPages=0,dirtyChunks=0;
        double fieldUpdateUs=0,discoverUs=0;
        U pageCount=0,composed=0,tested=0,retired=0,cubeEvictions=0,empty=0,pressure=0,deferred=0;
        Buffer upload,readback,pyramid,depth,corrections,exterior;
        Ptr<ID3D12DescriptorHeap> dsv;
        Stats pools;
        U number=0;
        bool valid=false;
    };
    struct Data {rgResourceHandle world,albedo,output,velocity,normals;};
    const bool filterAlpha=core::graphicsOption("ISOLITH_GRASS_MIPS",1,0,1)!=0;
    const bool enableHDR=core::graphicsOption("ISOLITH_GRASS_HDR",1,0,1)!=0;
    bool automatic=!std::getenv("ISOLITH_GRASS_MODE");
    bool active() const {
        if(!automatic) return mode!=0;
        for(auto& row:isolith::materials::current().distributions)
            if(row.enabled && row.weight>0 &&
               (row.uri==isolith::materials::grassUri || row.uri.compare(0,7,"dist://")==0)) return mode!=0;
        return false;
    }
    // Both automatic Grass and explicitly shaded blades use Mountain
    // suitability. LOD and residency colors require diagnostic modes 4/5.
    U mode=core::graphicsOption("ISOLITH_GRASS_MODE",3,0,5);
    bool real=core::graphicsOption("ISOLITH_GRASS_REAL",mode==3?1:0,0,1)!=0;
    bool profileLayers=core::graphicsOption("ISOLITH_GRASS_PROFILE",0,0,1)!=0;
    bool fusedHiZ=core::graphicsOption("ISOLITH_GRASS_FUSED_HIZ",1,0,1)!=0;
    grass::SurfaceDensity surface;
    const U coldFrame=core::graphicsOption("ISOLITH_GRASS_COLD_FRAME",0,0,1000000);
    const U brushBudget=core::graphicsOption("ISOLITH_GRASS_BRUSH_CUBES",32,1,4096);
    const U cubeBudget=core::graphicsOption("ISOLITH_GRASS_CUBES_PER_FRAME",256,1,4096);
    grass::GrassZones zones;
    grass::GrassPools pools;
    grass::GrassEdits edits;
    grass::GrassFields fields;
    Buffer corrections,exterior;
    std::shared_ptr<core::masks::Store> exteriorSource;
    std::vector<Frame> frames;
    std::ofstream trace;
    ID3D12Device* device=nullptr;
    rhi::PipelineManager& manager;
    Ptr<ID3D12RootSignature> root;
    Ptr<ID3D12CommandSignature> indirect;
    Ptr<ID3D12PipelineState> cs[6],draw;
    struct CachedModel {
        std::shared_ptr<const isolith::vegetation::Asset> asset;
        grass::MeshParams params;
        U baseBytes=0;
        Buffer data;
    };
    std::map<std::string,CachedModel> models;
    Buffer meshScratch,meshArgs;
    Ptr<ID3D12CommandSignature> meshIndirect;
    Ptr<ID3D12PipelineState> meshCull,meshDraw,drawHDR,meshHDR;
    Buffer buffers[8],heights,indices;
    const bool indexed=mode>=3 && core::graphicsOption("ISOLITH_GRASS_INDEXED",1,0,1);
    const U argStride=indexed ? sizeof(D3D12_DRAW_INDEXED_ARGUMENTS) : sizeof(D3D12_DRAW_ARGUMENTS);
    D3D12_INDEX_BUFFER_VIEW indexViews[3]{};

    void createBladeIndices() {
        // One tiny immutable R16 list per LOD for every patch instance.
        // Each quad shares its upper pair with the next quad or the tip.
        std::vector<uint16_t> data;
        for(U lod=0;lod<3;++lod) {
            U start=U(data.size());
            for(U blade=0;blade<layout.counts[lod];++blade) {
                U base=blade*(7-2*lod);
                for(U q=0;q<2-lod;++q,base+=2)
                    for(U offset:{0u,1u,2u,2u,1u,3u}) data.push_back(uint16_t(base+offset));
                for(U offset=0;offset<3;++offset) data.push_back(uint16_t(base+offset));
            }
            indexViews[lod]={2ull*start,2u*(U(data.size())-start),DXGI_FORMAT_R16_UINT};
        }
        indices=allocate(data.size()*2,D3D12_HEAP_TYPE_UPLOAD,L"Grass blade index templates");
        std::memcpy(map(indices),data.data(),data.size()*2);
        indices->Unmap(0,nullptr);
        for(auto& view:indexViews) view.BufferLocation+=indices->GetGPUVirtualAddress();
    }
    static constexpr U chunkOffset=32*256;
    static void check(HRESULT hr,const char* operation="resource") {
        if(FAILED(hr)) throw std::runtime_error(std::string("Grass DX12 ")+operation+" failed "+std::to_string(hr));
    }
    Buffer allocate(size_t size,D3D12_HEAP_TYPE type,const wchar_t* name) {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type=type;
        D3D12_RESOURCE_DESC d{};
        d.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;
        d.Width=size; d.Height=1; d.DepthOrArraySize=1; d.MipLevels=1;
        d.SampleDesc.Count=1;
        d.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        State state=D3D12_RESOURCE_STATE_GENERIC_READ;
        if(type==D3D12_HEAP_TYPE_DEFAULT) {
            d.Flags=D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            state=D3D12_RESOURCE_STATE_COMMON;
        } else if(type==D3D12_HEAP_TYPE_READBACK) state=D3D12_RESOURCE_STATE_COPY_DEST;
        Buffer b;
        check(device->CreateCommittedResource(&heap,D3D12_HEAP_FLAG_NONE,&d,state,nullptr,IID_PPV_ARGS(&b)));
        b->SetName(name);
        return b;
    }
    static void* map(Buffer& b,bool read=false) {
        D3D12_RANGE empty{};
        void* data=nullptr;
        check(b->Map(0,read?nullptr:&empty,&data));
        return data;
    }
    static Ptr<ID3DBlob> compile(const char* entry,const char* profile) {
        Ptr<ID3DBlob> blob,error;
        auto path=core::getAssetFullPath(L"shaders/grass.hlsl");
        const D3D_SHADER_MACRO traceDefines[]={{"GRASS_TRACE_WRITES","1"},{nullptr,nullptr}};
        const D3D_SHADER_MACRO auditDefines[]={{"GRASS_TRACE_WRITES","1"},{"GRASS_AUDIT","1"},{nullptr,nullptr}};
        auto* defines=std::getenv("ISOLITH_GRASS_AUDIT") ? auditDefines :
                      std::getenv("ISOLITH_GRASS_TRACE") ? traceDefines : nullptr;
        auto hr=D3DCompileFromFile(path.c_str(),defines,D3D_COMPILE_STANDARD_FILE_INCLUDE,
                                   entry,profile,D3DCOMPILE_OPTIMIZATION_LEVEL3,0,&blob,&error);
        if(FAILED(hr) && error) throw std::runtime_error(static_cast<char*>(error->GetBufferPointer()));
        check(hr,entry);
        return blob;
    }
    void pipelines(bool waveProbe) {
        // b0, two texture tables, t2..8, u0..7, three b1 draw constants.
        D3D12_ROOT_PARAMETER p[29]{};
        D3D12_DESCRIPTOR_RANGE ranges[3]{};
        p[0].ParameterType=D3D12_ROOT_PARAMETER_TYPE_CBV;
        for(U i=0;i<2;++i) {
            ranges[i]={D3D12_DESCRIPTOR_RANGE_TYPE_SRV,1,i,0,0};
            p[i+1].ParameterType=D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            p[i+1].DescriptorTable={1,&ranges[i]};
        }
        for(U i=2;i<=8;++i) {
            p[i+1].ParameterType=D3D12_ROOT_PARAMETER_TYPE_SRV;
            p[i+1].Descriptor={i,0};
        }
        for(U i=0;i<8;++i) {
            p[i+10].ParameterType=D3D12_ROOT_PARAMETER_TYPE_UAV;
            p[i+10].Descriptor={i,0};
        }
        p[18].ParameterType=D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        p[18].Constants={1,0,3};
        // Shared Wave 6 raw pool/table SRVs and grass material constants.
        for(U i=0;i<2;++i) {
            p[19+i].ParameterType=D3D12_ROOT_PARAMETER_TYPE_SRV;
            p[19+i].Descriptor={9+i,0};
        }
        p[21].ParameterType=D3D12_ROOT_PARAMETER_TYPE_CBV;
        p[21].Descriptor={2,0};
        p[22].ParameterType=D3D12_ROOT_PARAMETER_TYPE_SRV;
        p[22].Descriptor={11,0};
        p[23].ParameterType=D3D12_ROOT_PARAMETER_TYPE_CBV;
        p[23].Descriptor={3,0};
        ranges[2]={D3D12_DESCRIPTOR_RANGE_TYPE_SRV,1,12,0,0};
        p[24].ParameterType=D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        p[24].DescriptorTable={1,&ranges[2]};
        p[25].ParameterType=D3D12_ROOT_PARAMETER_TYPE_SRV;
        p[25].Descriptor={13,0};
        p[26].ParameterType=D3D12_ROOT_PARAMETER_TYPE_CBV;
        p[26].Descriptor={4,0};
        p[27].ParameterType=D3D12_ROOT_PARAMETER_TYPE_SRV;
        p[27].Descriptor={14,0};
        p[28].ParameterType=D3D12_ROOT_PARAMETER_TYPE_SRV;
        p[28].Descriptor={15,0};
        D3D12_ROOT_SIGNATURE_DESC desc{29,p,0,nullptr,D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT};
        Ptr<ID3DBlob> blob;
        check(D3D12SerializeRootSignature(&desc,D3D_ROOT_SIGNATURE_VERSION_1,&blob,nullptr));
        check(device->CreateRootSignature(0,blob->GetBufferPointer(),blob->GetBufferSize(),IID_PPV_ARGS(&root)));
        D3D12_INDIRECT_ARGUMENT_DESC arg{};
        arg.Type=indexed ? D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED : D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;
        D3D12_COMMAND_SIGNATURE_DESC sig{argStride,1,&arg,0};
        check(device->CreateCommandSignature(&sig,nullptr,IID_PPV_ARGS(&indirect)));
        const char* names[]={"ResetGrass",fusedHiZ?"HiZFused":"HiZ","Distribute","Visibility","Generate","Compact"};
        for(U i=0;i<6;++i) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
            d.pRootSignature=root.Get();
            Ptr<ID3DBlob> code;
            Ptr<IDxcBlob> probe;
            if(waveProbe && i==3) {
                // Only this diagnostic permutation uses wave intrinsics. The
                // measured width describes DXC Visibility, not the FXC shaders.
                probe=manager.getShaderBytecode({core::getAssetFullPath(L"shaders/grass.hlsl"),
                    L"Visibility",L"cs_6_2",{{L"GRASS_WAVE_PROBE",L"1"}}});
                if(!probe) throw std::runtime_error("Grass wave probe compilation failed");
                d.CS={probe->GetBufferPointer(),probe->GetBufferSize()};
            } else {
                code=compile(names[i],"cs_5_1");
                d.CS={code->GetBufferPointer(),code->GetBufferSize()};
            }
            check(device->CreateComputePipelineState(&d,IID_PPV_ARGS(&cs[i])),names[i]);
        }
        createDrawPipeline("GrassVS","GrassPS",draw);
    }
    void createDrawPipeline(const char* vertex,const char* pixel,Ptr<ID3D12PipelineState>& result,bool full=false) {
        Ptr<ID3DBlob> vs,ps;
        Ptr<IDxcBlob> vsHDR,psHDR;
        auto state=rhi::RenderStateDesc::Opaque();
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
        d.pRootSignature=root.Get();
        if(full) {
            const auto path=core::getAssetFullPath(L"shaders/grass.hlsl");
            std::vector<rhi::ShaderMacro> defines{{L"GRASS_HDR",L"1"}};
            std::string v=vertex,f=pixel;
            vsHDR=manager.getShaderBytecode({path,std::wstring(v.begin(),v.end()),L"vs_6_2",defines});
            psHDR=manager.getShaderBytecode({path,std::wstring(f.begin(),f.end()),L"ps_6_2",defines});
            if(!vsHDR || !psHDR) throw std::runtime_error("Vegetation HDR shader compilation failed");
            d.VS={vsHDR->GetBufferPointer(),vsHDR->GetBufferSize()};
            d.PS={psHDR->GetBufferPointer(),psHDR->GetBufferSize()};
        } else {
            vs=compile(vertex,"vs_5_1"); ps=compile(pixel,"ps_5_1");
            d.VS={vs->GetBufferPointer(),vs->GetBufferSize()};
            d.PS={ps->GetBufferPointer(),ps->GetBufferSize()};
        }
        d.RasterizerState=state.rasterizer;
        d.RasterizerState.CullMode=D3D12_CULL_MODE_NONE;
        d.BlendState=state.blend;
        d.SampleMask=~0u;
        d.SampleDesc.Count=1;
        d.PrimitiveTopologyType=D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        d.DepthStencilState=state.depthStencil;
        d.DSVFormat=DXGI_FORMAT_D32_FLOAT;
        d.NumRenderTargets=full ? 3 : 1;
        d.RTVFormats[0]=full ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM;
        if(full) {
            d.RTVFormats[1]=DXGI_FORMAT_R16G16_FLOAT;
            d.RTVFormats[2]=DXGI_FORMAT_R8G8B8A8_UNORM;
        }
        check(device->CreateGraphicsPipelineState(&d,IID_PPV_ARGS(&result)),pixel);
    }
    void initMeshes() {
        createDrawPipeline("MeshVS","MeshPS",meshDraw);
        D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
        d.pRootSignature=root.Get();
        auto code=compile("MeshVisibility","cs_5_1");
        d.CS={code->GetBufferPointer(),code->GetBufferSize()};
        check(device->CreateComputePipelineState(&d,IID_PPV_ARGS(&meshCull)),"MeshVisibility");
        D3D12_INDIRECT_ARGUMENT_DESC arg{};
        arg.Type=D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;
        D3D12_COMMAND_SIGNATURE_DESC sig{sizeof(D3D12_DRAW_ARGUMENTS),1,&arg,0};
        check(device->CreateCommandSignature(&sig,nullptr,IID_PPV_ARGS(&meshIndirect)));
        meshScratch=allocate(layout.patchCount*48,D3D12_HEAP_TYPE_DEFAULT,L"Distribution visible instances");
        meshArgs=allocate(meshArguments,D3D12_HEAP_TYPE_DEFAULT,L"Distribution counts");
    }
    U meshUploadOffset() const { return (chunkOffset+chunkCount*U(sizeof(grass::Chunk))+255u)&~255u; }
    static constexpr U statsBytes=45*4;
    U meshTraceOffset() const { return votes+statsBytes+3*argStride; }

    void planMeshes(Frame& f,uint8_t* upload) {
        namespace veg=isolith::vegetation;
        f.meshModels.clear();
        f.meshBytes=0;
        std::map<std::string,CachedModel> next;
        constexpr U budget=64u<<20;
        // Extra mip space must never displace an admitted model.
        U originalBytes=0,mipBudget=enableHDR && filterAlpha ? 24u<<20 : 0;
        for(const auto& layer:fields.meshes) {
            auto& current=next[layer.uri];
            if(!current.asset) {
                auto source=veg::resolve(layer.uri);
                if(!source) continue;
                U available=budget-originalBytes;
                auto it=models.find(layer.uri);
                if(it!=models.end() && it->second.asset==source &&
                   it->second.baseBytes<=available &&
                   it->second.data->GetDesc().Width-it->second.baseBytes<=mipBudget) {
                    current=it->second;
                } else {
                    std::vector<uint8_t> bytes;
                    if(!grass::packModel(*source,available,current.params,bytes)) {
                        LOG_WARN("[Distribution] Invalid model or 64 MiB payload limit exceeded: {}",layer.uri);
                        next.erase(layer.uri);
                        continue;
                    }
                    current.baseBytes=U(bytes.size());
                    if(mipBudget) grass::appendCutouts(*source,mipBudget,current.params,bytes);
                    current.data=allocate(bytes.size(),D3D12_HEAP_TYPE_UPLOAD,L"Distribution model");
                    std::memcpy(map(current.data),bytes.data(),bytes.size());
                    current.data->Unmap(0,nullptr);
                    current.asset=std::move(source);
                }
                originalBytes+=current.baseBytes;
                mipBudget-=U(current.data->GetDesc().Width)-current.baseBytes;
                f.meshBytes+=U(current.data->GetDesc().Width);
            }
            auto params=current.params;
            params.rule=layer.address;
            std::memcpy(upload+meshUploadOffset()+f.meshModels.size()*sizeof(params),&params,sizeof(params));
            f.meshModels.push_back(current.data);
        }
        // Fenced frames hold the old model generations until the adapter has
        // consumed all outstanding draws. Never overwrite an uploaded model.
        models=std::move(next);
        if(!f.meshModels.empty() && !meshScratch) initMeshes();
        if(meshScratch) f.meshBytes+=layout.patchCount*48+meshArguments;
    }
    bool loadSeed() {
        if(heights) return true;
        auto file=std::filesystem::path(core::getAssetFullPath("Mountain.grass.f32"));
        if(!std::filesystem::is_regular_file(file))
            file=core::assetInput("assets/distributions/Mountain.grass.f32");
        std::ifstream input(file,std::ios::binary);
        if(!input) return false;
        constexpr U bytes=4097*4097*4;
        heights=allocate(bytes,D3D12_HEAP_TYPE_UPLOAD,L"Mountain distribution seed");
        input.read(static_cast<char*>(map(heights)),bytes);
        heights->Unmap(0,nullptr);
        if(!input) throw std::runtime_error("Truncated Mountain.grass.f32");
        return true;
    }
    void init(const RenderContext& ctx) {
        device=ctx.device->getNativeDevice();
        D3D12_FEATURE_DATA_D3D12_OPTIONS1 waves{};
        if(SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1,&waves,sizeof(waves))))
            LOG_INFO("[Grass] SM5.1 group=256 waveOps={} laneMin={} laneMax={} lanesTotal={}",
                     waves.WaveOps,waves.WaveLaneCountMin,waves.WaveLaneCountMax,waves.TotalLaneCount);
        else LOG_INFO("[Grass] Wave capabilities unavailable");
        const bool probe=core::graphicsOption("ISOLITH_GRASS_WAVE_PROBE",0,0,1)!=0;
        if(probe && !waves.WaveOps) throw std::runtime_error("Grass wave probe requires WaveOps");
        if(probe) LOG_INFO("[Grass] DXC cs_6_2 Visibility wave probe enabled, trace column s31");
        pipelines(probe);
        const U geometry=configure();
        if(indexed) createBladeIndices();
        const U sizes[]={layout.patchCount*48,geometry,3*layout.bitWords*4,votes,
                         3*layout.patchCount*4,3*argStride,0,statsBytes};
        for(U i=0;i<8;++i) if(sizes[i])
            buffers[i]=allocate(sizes[i],D3D12_HEAP_TYPE_DEFAULT,L"Grass persistent storage");
        frames.resize(ctx.device->getSettings().frameCount);
        for(auto& f:frames) {
            f.upload=allocate(meshUploadOffset()+meshCapacity*sizeof(grass::MeshParams),D3D12_HEAP_TYPE_UPLOAD,L"Grass plan");
            f.readback=allocate(meshTraceOffset()+meshCapacity*meshArguments,D3D12_HEAP_TYPE_READBACK,L"Grass demand");
        }
        if(auto path=std::getenv("ISOLITH_GRASS_TRACE")) {
            trace.open(path);
            trace<<"frame";
            for(U i=0;i<32;++i) trace<<",s"<<i;
            trace<<",draw0,draw1,draw2";
            for(U i=0;i<3;++i) trace<<",resident"<<i<<",evicted"<<i<<",denied"<<i;
            trace<<",capacity0,capacity1,capacity2,indexed,instanceBytes,offscreenColor,offscreenFallback,blending,refineMiss";
            trace<<",mesh0,mesh1,mesh2,billboards,meshBytes,meshLayers,densityPages,colorPages,admissionChunks,fieldUpdateUs,discoverUs,surfacePages,composed,tested,retired,cubeEvictions,empty,pressure,meshTriangles,anchorCount,anchorXor,anchorSum,deferred,downwardBlades,islandRoots,islandUp,islandDown,meshRuleSum,coatedRoots";
            trace<<'\n';
        }
    }
    void updateExterior(const core::masks::View& view,Params& p,Frame& f,bool voxelMode) {
        // t4 is free in voxel mode. Keep the immutable reference separate
        // from sparse brush data and camera-driven diagnostic residency.
        const auto& rows=isolith::materials::current().distributions;
        const bool use=voxelMode && std::any_of(rows.begin(),rows.end(),[](const auto& r) {
            return r.enabled && r.weight>0 && r.exterior && (!r.field || r.densityOverride);
        });
        auto source=use ? view.store : std::shared_ptr<core::masks::Store>{};
        if(source!=exteriorSource) {
            auto data=isolith::materials::exteriorMask(source,1.f);
            Buffer next;
            if(!data.empty()) {
                const auto size=U(data.size()*sizeof(U));
                next=allocate(size,D3D12_HEAP_TYPE_UPLOAD,L"Original distribution height and density");
                std::memcpy(map(next),data.data(),size);
                next->Unmap(0,nullptr);
            }
            exterior=std::move(next);
            exteriorSource=std::move(source);
            zones.reset(); // cached roots contain samples of the old reference
        }
        f.exterior=exterior; // hold each prior upload through its frame fence
        if(voxelMode) p.buckets=exterior ? 1u : 0u;
    }
    void plan(const RenderContext& ctx,Frame& f,const Params& p,ColorParams colors) {
        edits.update(ctx,zones,p.eye.x,p.eye.z,p.spacing);
        using Clock=std::chrono::steady_clock;
        const auto start=trace.is_open()?Clock::now():Clock::time_point{};
        if(colors.voxel ? fields.update(zones,p.eye.x,p.eye.z,p.eye.y) : fields.update(zones,p.eye.x,p.eye.z)) {
            corrections.Reset();
            if(!fields.bytes.empty()) {
                corrections=allocate(U(fields.bytes.size()),D3D12_HEAP_TYPE_UPLOAD,L"Grass field corrections");
                std::memcpy(map(corrections),fields.bytes.data(),fields.bytes.size());
                corrections->Unmap(0,nullptr);
            }
        }
        const auto elapsed=trace.is_open()?std::chrono::duration<double,std::micro>(Clock::now()-start).count():0;
        f.corrections=corrections;
        colors.vegetation=fields.vegetation;
        colors.color=fields.color;
        colors.bladeScale=fields.bladeScale;
        colors.meshRules=U(fields.meshes.size());
        colors.onlyMesh=fields.suppressImplicitGrass();
        auto* v=f.valid?static_cast<const U*>(map(f.readback,true)):nullptr;
        std::vector<grass::Chunk> chunks;
        double discoverUs=0;
        if(colors.voxel) {
            const auto begin=Clock::now();
            if(coldFrame && p.frame==coldFrame && trace.is_open()) {
                zones.reset();
                surface.coldRebuild();
            }
            { vgtrace::Scope prepare("Grass page preparation"); surface.prepare(ctx,p.eye,p.rangeM); }
            colors.pagePitch=surface.pagePitch;
            colors.volumeMin=surface.worldMin;
            colors.subdivisions=zones.subdivisions(surface.pagePitch,p.spacing);
            vgtrace::Scope rank("Grass rank and tag");
            zones.reviseVolume(surface);
            chunks=zones.planVolume(p.eye.x,p.eye.y,p.eye.z,p.spacing,p.rangeM,cubeBudget,surface,v,brushBudget);
            fields.tag(chunks,surface.pagePitch/colors.subdivisions,&colors.volumeMin.x);
            discoverUs=std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
        } else {
            chunks=zones.plan(p.eye.x,p.eye.z,p.spacing,p.frame);
            fields.tag(chunks,16*p.spacing);
        }
        { vgtrace::Scope plan("Grass pool plan"); pools.plan(chunks,v,p.frame); }
        if(v) {
            if(trace.is_open()) {
                trace<<f.number;
                for(U i=0;i<32;++i) trace<<','<<v[votes/4+i];
                for(U i=0;i<3;++i) trace<<','<<v[(votes+statsBytes)/4+1+i*(argStride/4)];
                for(auto& s:f.pools) trace<<','<<s.resident<<','<<s.evicted<<','<<s.denied;
                for(U capacity:capacities) trace<<','<<capacity;
                const U stores=v[votes/4+30];
                const U seeded=v[votes/4+2];
                trace<<','<<U(indexed)<<','<<(legacy ? 48*stores : 48*seeded+8*(stores-seeded));
                for(U i=0;i<4;++i) trace<<','<<v[votes/4+32+i];
                for(U lod=0;lod<4;++lod) {
                    U count=0;
                    for(U j=0;j<f.meshModels.size();++j)
                        count+=v[(meshTraceOffset()+j*meshArguments)/4+lod*4+1];
                    trace<<','<<count;
                }
                trace<<','<<f.meshBytes<<','<<f.meshModels.size()<<','<<f.densityPages
                     <<','<<f.colorPages<<','<<f.dirtyChunks<<','<<f.fieldUpdateUs
                     <<','<<f.discoverUs<<','<<f.pageCount<<','<<f.composed<<','<<f.tested
                     <<','<<f.retired<<','<<f.cubeEvictions<<','<<f.empty<<','<<f.pressure;
                uint64_t triangles=0;
                for(U j=0;j<f.meshModels.size();++j) for(U lod=0;lod<4;++lod) {
                    const auto* args=v+(meshTraceOffset()+j*meshArguments)/4+lod*4;
                    triangles+=uint64_t(args[0]/3)*args[1];
                }
                trace<<','<<triangles;
                for(U i=36;i<39;++i) trace<<','<<v[votes/4+i];
                trace<<','<<f.deferred<<','<<v[votes/4+39];
                for(U i=40;i<45;++i) trace<<','<<v[votes/4+i];
                trace<<'\n';
            }
            f.readback->Unmap(0,nullptr);
        }
        f.pools=pools.stats();
        f.number=p.frame;
        f.fieldUpdateUs=elapsed;
        f.discoverUs=discoverUs;
        if(colors.voxel) {
            f.pageCount=U(surface.pages.size());
            f.composed=surface.submitted;
            f.tested=surface.tested;
            f.retired=surface.removed;
            auto stats=zones.volumeStats();
            f.cubeEvictions=stats.evicted;
            f.empty=stats.empty;
            f.pressure=stats.pressure;
            f.deferred=stats.deferred+surface.deferred;
        } else f.pageCount=f.composed=f.tested=f.retired=f.cubeEvictions=f.empty=f.pressure=f.deferred=0;
        f.densityPages=fields.densityPages;
        f.colorPages=fields.colorPages;
        if(trace.is_open())
            f.dirtyChunks=U(std::count_if(chunks.begin(),chunks.end(),[](auto& c){return c.dirty&16u;}));
        f.valid=true;
        auto* data=static_cast<uint8_t*>(map(f.upload));
        planMeshes(f,data);
        std::memcpy(data+chunkOffset,chunks.data(),chunks.size()*sizeof(grass::Chunk));
        std::memcpy(data+colorOffset,&colors,sizeof(colors));
        auto mip=p;
        for(;;) {
            std::memcpy(data+256*mip.level,&mip,sizeof(mip));
            if(mip.hizWidth==1 && mip.hizHeight==1) break;
            mip.hizPrev=mip.hizOffset;
            mip.hizOffset+=mip.hizWidth*mip.hizHeight;
            mip.prevWidth=mip.hizWidth;
            mip.prevHeight=mip.hizHeight;
            mip.hizWidth=(mip.hizWidth+1)/2;
            mip.hizHeight=(mip.hizHeight+1)/2;
            ++mip.level;
        }
        f.upload->Unmap(0,nullptr);
        U bytes=(mip.hizOffset+1)*4;
        if(!buffers[6] || buffers[6]->GetDesc().Width<bytes)
            buffers[6]=allocate(bytes,D3D12_HEAP_TYPE_DEFAULT,L"Grass farthest depth");
    }
    void run(const RenderContext& ctx,const core::masks::View& view,VoxelMaskPass::Binding pool,
             TerrainMaterialView terrain,VoxelMaskPass::Binding color,const Data& data,rgExecutionContext& resources,d3d12CommandList& list,
             bool full,bool jitter,bool temporal) {
        using namespace DirectX;
        Params p=layout;
        const auto& section=core::fields::overlay();
        if(section.clips()) {
            p.sectionAxis=U(section.axis);
            p.sectionPlane=section.plane;
            p.sectionSign=section.clipSign();
        }
        const auto& g=ctx.grass;
        if(!legacy) {
            p.tint=g.terrainTint;
            p.falloff=g.tintExponent;
        }
        const float refinement=overrideRefinement>=0 ? overrideRefinement : g.materialRefinement;
        const U published=color.publication ? *color.publication : 0;
        // Colormap-only blades do not depend on terrain generation.
        const U materialRevision=refinement>0 ? terrain.revision : 0;
        const U materialPublication=refinement>0 ? terrain.publication : 0;
        if(lastSource!=color.revision || lastMaterial!=materialRevision || lastRefinement!=refinement) {
            ++revision;
            lastSource=color.revision;
            lastMaterial=materialRevision;
            lastRefinement=refinement;
        }
        // A publication wakes pending roots without requesting a terrain brick.
        if(lastColor!=published || lastPublication!=materialPublication) {
            ++retry;
            lastColor=published;
            lastPublication=materialPublication;
        }
        TintParams tint{terrain.grid,revision,retry,U(legacy),
                              g.grassInfluence,{g.grassColor[0],g.grassColor[1],g.grassColor[2]},g.brightness};
        const U targetWidth=full ? ctx.renderWidth : ctx.displayWidth;
        const U targetHeight=full ? ctx.renderHeight : ctx.displayHeight;
        if(full) {
            if(jitter) tint.jitter=terrainJitter(ctx.absoluteFrameCount,ctx.renderWidth,ctx.renderHeight);
            tint.temporal=temporal;
            XMStoreFloat4x4(&tint.previousVP,ctx.prevViewMatrix*ctx.prevProjMatrix);
        }
        auto material=ctx.dynamicBuffers->allocate(ctx.frameIndex,sizeof(tint),256);
        std::memcpy(material.cpuAddress,&tint,sizeof(tint));
        ColorParams colors{};
        colors.box=dxcompute::BoxClip(section.box);
        colors.refinement=refinement;
        colors.terrainRefinement=terrain.refinement;
        colors.coatingOffset=terrain.coatingOffset;
        std::copy_n(view.fallback.data(),3,colors.fallback);
        if(color.address && view.colormap) {
            const auto h=view.colormap->header();
            std::copy_n(h.origin,3,colors.origin);
            colors.pitch=h.pitch;
            colors.tolerance=view.options.tolerance;
            colors.buckets=color.buckets;
            colors.stride=color.stride;
        }
        XMStoreFloat4x4(&p.vp,ctx.viewMatrix*ctx.projMatrix);
        XMStoreFloat3(&p.eye,XMMatrixInverse(nullptr,ctx.viewMatrix).r[3]);
        p.width=p.hizWidth=ctx.renderWidth;
        p.height=p.hizHeight=ctx.renderHeight;
        p.frame=U(ctx.absoluteFrameCount);
        p.displayMode=mode;
        colors.voxel=voxel();
        p.realMask=real && !colors.voxel;
        p.pitch=1;
        if(p.realMask && pool.address) {
            const auto h=view.store->header();
            std::memcpy(p.origin,h.origin,sizeof(p.origin));
            p.pitch=h.pitch;
            p.tolerance=view.options.tolerance;
            p.stride=pool.stride;
            p.buckets=pool.buckets;
        }
        auto& f=frames[ctx.frameIndex];
        {
            vgtrace::Scope residency("Grass CPU residency");
            updateExterior(view,p,f,colors.voxel!=0);
            plan(ctx,f,p,colors);
        }
        f.pyramid=buffers[6];
        auto* cmd=list.getGraphicsCommandList();
        auto* registry=ctx.device->getRegistry();
        auto transition=[&](U i,State from,State to) {
            D3D12_RESOURCE_BARRIER b{};
            b.Transition={buffers[i].Get(),D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,from,to};
            cmd->ResourceBarrier(1,&b);
        };
        auto addr=[&](U i){return buffers[i]->GetGPUVirtualAddress();};
        constexpr auto ua=D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        constexpr auto copy=D3D12_RESOURCE_STATE_COPY_SOURCE;
        constexpr auto vs=D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        constexpr auto indirectState=D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
        constexpr auto pixel=D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        D3D12_GPU_VIRTUAL_ADDRESS height;
        if(colors.voxel) {
            rhi::GraphicsDetail densityTime(cmd,"Grass surface density");
            vgtrace::Scope record("Grass composition recording",surface.submitted);
            height=surface.record(cmd,ctx.frameIndex);
        } else height=heights->GetGPUVirtualAddress();
        rhi::GraphicsDetail setup(cmd,"Grass reset and acquire");
        for(U i=0;i<8;++i) transition(i,D3D12_RESOURCE_STATE_COMMON,ua);
        auto cb=f.upload->GetGPUVirtualAddress();
        ID3D12DescriptorHeap* heap=registry->getHeap();
        cmd->SetDescriptorHeaps(1,&heap);
        cmd->SetComputeRootSignature(root.Get());
        cmd->SetComputeRootDescriptorTable(1,registry->getGpuHandle(rhi::bindlessIndex{resources.getSrvIndex(data.world)}));
        cmd->SetComputeRootDescriptorTable(2,registry->getGpuHandle(rhi::bindlessIndex{resources.getSrvIndex(data.albedo)}));
        cmd->SetComputeRootShaderResourceView(3,cb+chunkOffset);
        cmd->SetComputeRootShaderResourceView(4,height);
        cmd->SetComputeRootShaderResourceView(5,f.exterior ? f.exterior->GetGPUVirtualAddress() :
                                              (pool.address?pool.address:height));
        cmd->SetComputeRootShaderResourceView(19,terrain.pool?terrain.pool:height);
        cmd->SetComputeRootShaderResourceView(20,terrain.table?terrain.table:height);
        cmd->SetComputeRootShaderResourceView(28,terrain.coatings?terrain.coatings:height);
        cmd->SetComputeRootShaderResourceView(22,color.address?color.address:height);
        cmd->SetComputeRootConstantBufferView(23,cb+colorOffset);
        cmd->SetComputeRootShaderResourceView(25,corrections ? corrections->GetGPUVirtualAddress() : height);
        auto atlas=color.atlas.isValid() ? color.atlas : rhi::bindlessIndex{resources.getSrvIndex(data.world)};
        cmd->SetComputeRootDescriptorTable(24,registry->getGpuHandle(atlas));
        cmd->SetComputeRootConstantBufferView(21,material.gpuAddress);
        for(U i=0;i<8;++i) cmd->SetComputeRootUnorderedAccessView(10+i,addr(i));
        auto dispatch=[&](U i,U x,U y=1,U level=0) {
            cmd->SetComputeRootConstantBufferView(0,cb+256*level);
            list.setPipelineState(cs[i].Get());
            cmd->Dispatch(x,y,1);
            D3D12_RESOURCE_BARRIER b{};
            b.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;
            cmd->ResourceBarrier(1,&b);
        };
        dispatch(0,(3*p.bitWords+255)/256);
        setup.finish();
        {
            rhi::GraphicsDetail time(cmd,"Grass HiZ");
            U w=p.width,h=p.height;
            for(U mip=0;;++mip) {
                // Each fused group writes four levels. The intervening
                // constants still describe the identical linear mip layout.
                if(!fusedHiZ || mip%4==0) dispatch(1,(w+7)/8,(h+7)/8,mip);
                if(w==1 && h==1) break;
                w=(w+1)/2; h=(h+1)/2;
            }
        }
        {rhi::GraphicsDetail time(cmd,"Grass placement"); dispatch(2,chunkCount);}
        {rhi::GraphicsDetail time(cmd,"Grass visibility"); dispatch(3,chunkCount);}
        {rhi::GraphicsDetail time(cmd,"Grass geometry"); dispatch(4,chunkCount);}
        {rhi::GraphicsDetail time(cmd,"Grass compaction"); dispatch(5,chunkCount);}
        rhi::GraphicsDetail transfer(cmd,"Grass transitions and votes");
        const State states[]={vs,vs,ua,copy,vs,indirectState,pixel,copy};
        for(U i=0;i<8;++i) if(states[i]!=ua) transition(i,ua,states[i]);
        cmd->CopyBufferRegion(f.readback.Get(),0,buffers[3].Get(),0,votes);
        cmd->CopyBufferRegion(f.readback.Get(),votes,buffers[7].Get(),0,statsBytes);
        transfer.finish();
        rhi::GraphicsDetail time(cmd,"Grass indirect raster");
        // All layers share depth at their actual target resolution. Opaque
        // surfaces still use the explicit clip-W test against level zero.
        if(!f.depth || f.depth->GetDesc().Width!=targetWidth ||
           f.depth->GetDesc().Height!=targetHeight) {
            f.depth.Reset();
            f.dsv.Reset();
            D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_DSV,1};
            check(device->CreateDescriptorHeap(&hd,IID_PPV_ARGS(&f.dsv)));
            D3D12_HEAP_PROPERTIES heapProperties{};
            heapProperties.Type=D3D12_HEAP_TYPE_DEFAULT;
            D3D12_RESOURCE_DESC d{};
            d.Dimension=D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            d.Width=targetWidth;
            d.Height=targetHeight;
            d.Format=DXGI_FORMAT_D32_FLOAT;
            d.DepthOrArraySize=d.MipLevels=1;
            d.SampleDesc.Count=1;
            d.Flags=D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
            D3D12_CLEAR_VALUE clear{};
            clear.Format=d.Format;
            clear.DepthStencil.Depth=1;
            check(device->CreateCommittedResource(&heapProperties,D3D12_HEAP_FLAG_NONE,&d,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,&clear,IID_PPV_ARGS(&f.depth)));
            device->CreateDepthStencilView(f.depth.Get(),nullptr,f.dsv->GetCPUDescriptorHandleForHeapStart());
        }
        auto depth=f.dsv->GetCPUDescriptorHandleForHeapStart();
        D3D12_CPU_DESCRIPTOR_HANDLE targets[3]{resources.getRtv(data.output)};
        if(full) {
            targets[1]=resources.getRtv(data.velocity);
            targets[2]=resources.getRtv(data.normals);
        }
        cmd->ClearDepthStencilView(depth,D3D12_CLEAR_FLAG_DEPTH,1,0,0,nullptr);
        cmd->OMSetRenderTargets(full ? 3 : 1,targets,FALSE,&depth);
        cmd->SetGraphicsRootSignature(root.Get());
        cmd->SetGraphicsRootDescriptorTable(1,registry->getGpuHandle(rhi::bindlessIndex{resources.getSrvIndex(data.world)}));
        cmd->SetGraphicsRootDescriptorTable(2,registry->getGpuHandle(rhi::bindlessIndex{resources.getSrvIndex(data.albedo)}));
        cmd->SetGraphicsRootConstantBufferView(0,cb);
        cmd->SetGraphicsRootConstantBufferView(23,cb+colorOffset);
        cmd->SetGraphicsRootShaderResourceView(3,cb+chunkOffset);
        cmd->SetGraphicsRootShaderResourceView(25,corrections ? corrections->GetGPUVirtualAddress() : height);
        cmd->SetGraphicsRootShaderResourceView(6,addr(0));
        cmd->SetGraphicsRootShaderResourceView(7,addr(1));
        cmd->SetGraphicsRootShaderResourceView(8,addr(4));
        cmd->SetGraphicsRootShaderResourceView(9,addr(6));
        cmd->SetGraphicsRootConstantBufferView(21,material.gpuAddress);
        list.setPipelineState(full ? drawHDR.Get() : draw.Get());
        list.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        D3D12_VIEWPORT viewport{0,0,float(targetWidth),float(targetHeight),0,1};
        D3D12_RECT rect{0,0,LONG(targetWidth),LONG(targetHeight)};
        cmd->RSSetViewports(1,&viewport);
        cmd->RSSetScissorRects(1,&rect);
        for(U lod=0;lod<3;++lod) {
            static constexpr const char* labels[]={"Grass LOD0","Grass LOD1","Grass LOD2"};
            rhi::GraphicsDetail drawTime(cmd,labels[lod],true);
            struct {U lod;float width,height;} constants{lod,viewport.Width,viewport.Height};
            cmd->SetGraphicsRoot32BitConstants(18,3,&constants,0);
            if(indexed) cmd->IASetIndexBuffer(&indexViews[lod]);
            cmd->ExecuteIndirect(indirect.Get(),1,buffers[5].Get(),lod*argStride,nullptr,0);
            if(vgtrace::recording) {
                ++vgtrace::recording->indirect;
                ++vgtrace::recording->limit;
            }
        }
        time.finish();
        // Mesh layers execute serially on this command list. Only immutable
        // source meshes scale with layer count. Reuse the same bounded visible
        // scratch, HiZ pyramid and depth target for every layer.
        if(!f.meshModels.empty()) {
            rhi::GraphicsDetail distributionTime(cmd,"Distribution meshes");
            auto barrier=[&](Buffer& buffer,State from,State to) {
                D3D12_RESOURCE_BARRIER b{};
                b.Transition={buffer.Get(),D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,from,to};
                cmd->ResourceBarrier(1,&b);
            };
            constexpr auto common=D3D12_RESOURCE_STATE_COMMON;
            constexpr auto dest=D3D12_RESOURCE_STATE_COPY_DEST;
            for(U layer=0;layer<f.meshModels.size();++layer) {
                U offset=meshUploadOffset()+layer*U(sizeof(grass::MeshParams));
                barrier(meshArgs,common,dest);
                cmd->CopyBufferRegion(meshArgs.Get(),0,f.upload.Get(),offset+offsetof(grass::MeshParams,draws),meshArguments);
                barrier(meshArgs,dest,ua);
                barrier(meshScratch,common,ua);
                transition(6,pixel,ua);
                cmd->SetComputeRootConstantBufferView(0,cb);
                cmd->SetComputeRootConstantBufferView(26,cb+offset);
                cmd->SetComputeRootShaderResourceView(6,addr(0));
                cmd->SetComputeRootUnorderedAccessView(14,meshScratch->GetGPUVirtualAddress());
                cmd->SetComputeRootUnorderedAccessView(15,meshArgs->GetGPUVirtualAddress());
                // Detailed profiling reserves 192 zones. Three optional
                // timestamp pairs per layer cost at most 48 of those zones.
                auto* profiled=profileLayers ? cmd : nullptr;
                rhi::GraphicsDetail visibilityTime(profiled,"Vegetation visibility");
                list.setPipelineState(meshCull.Get());
                cmd->Dispatch(chunkCount,1,1);
                transition(6,ua,pixel);
                barrier(meshScratch,ua,vs);
                barrier(meshArgs,ua,indirectState);
                visibilityTime.finish();
                list.setPipelineState(full ? meshHDR.Get() : meshDraw.Get());
                cmd->SetGraphicsRootConstantBufferView(26,cb+offset);
                cmd->SetGraphicsRootShaderResourceView(27,f.meshModels[layer]->GetGPUVirtualAddress());
                cmd->SetGraphicsRootShaderResourceView(8,meshScratch->GetGPUVirtualAddress());
                auto issue=[&](U lod) {
                    struct {U lod;float width,height;} constants{lod,viewport.Width,viewport.Height};
                    cmd->SetGraphicsRoot32BitConstants(18,3,&constants,0);
                    cmd->ExecuteIndirect(meshIndirect.Get(),1,meshArgs.Get(),lod*sizeof(D3D12_DRAW_ARGUMENTS),nullptr,0);
                    if(vgtrace::recording) {
                        ++vgtrace::recording->indirect;
                        ++vgtrace::recording->limit;
                    }
                };
                {
                    rhi::GraphicsDetail meshTime(profiled,"Vegetation mesh");
                    for(U lod=0;lod<3;++lod) issue(lod);
                }
                {
                    rhi::GraphicsDetail cardTime(profiled,"Vegetation billboard");
                    issue(3);
                }
                if(trace.is_open()) {
                    barrier(meshArgs,indirectState,copy);
                    cmd->CopyBufferRegion(f.readback.Get(),meshTraceOffset()+layer*meshArguments,meshArgs.Get(),0,meshArguments);
                    barrier(meshArgs,copy,common);
                } else barrier(meshArgs,indirectState,common);
                barrier(meshScratch,vs,common);
            }
        }
        rhi::GraphicsDetail release(cmd,"Grass feedback and release");
        transition(5,indirectState,copy);
        cmd->CopyBufferRegion(f.readback.Get(),votes+statsBytes,buffers[5].Get(),0,3*argStride);
        for(U i=0;i<8;++i) transition(i,i==5?copy:states[i],D3D12_RESOURCE_STATE_COMMON);
    }
public:
    explicit GrassPass(rhi::PipelineManager& p):manager(p) {}
    bool voxel() const {
        return core::graphicsOption("ISOLITH_GRASS_VOXEL",isolith::materials::current().voxelPlacement?1:0,0,1)!=0;
    }
    bool hdr() const {return enableHDR && mode==3;}
    bool needsColor() const {return active() && mode>=3 && !legacy;}
    bool needsMask() const {return active() && real && !voxel();}
    bool add(renderGraph& graph,const RenderContext& ctx,core::masks::View view,VoxelMaskPass::Binding pool,TerrainMaterialView terrain,VoxelMaskPass::Binding color,
             bool full,bool jitter,bool temporal) {
        if(!active()) return false;
        // Unsupported scenes and missing weight groups are maskless. Never
        // substitute the constant diagnostic source for an absent real map.
        if(!voxel() && real && (!pool.address || !view.store || !view.store->header().surface)) return false;
        if(!device) init(ctx);
        if(!mode || (!voxel() && !loadSeed())) return false;
        if(full && !drawHDR) {
            createDrawPipeline("GrassVS","GrassPS",drawHDR,true);
            createDrawPipeline("MeshVS","MeshPS",meshHDR,true);
        }
        graph.addPass<Data>("Grass_Render",
            [full,&ctx](rgBuilder& builder,Data& data) {
                data.world=builder.getTexture("GBuffer_WorldPos");
                data.albedo=builder.getTexture("GBuffer_Albedo");
                builder.readCompute(data.world);
                builder.readCompute(data.albedo);
                if(full) {
                    // Positive clip W in alpha marks the winning vegetation sample.
                    data.output=builder.createTexture("Foliage_Albedo",textureDesc::renderTarget(
                        ctx.renderWidth,ctx.renderHeight,DXGI_FORMAT_R16G16B16A16_FLOAT,0,0,0,0));
                    data.velocity=builder.getTexture("GBuffer_Velocity");
                    data.normals=builder.createTexture("Foliage_Normal",textureDesc::renderTarget(
                        ctx.renderWidth,ctx.renderHeight,DXGI_FORMAT_R8G8B8A8_UNORM,0,0,0,0));
                    builder.writeRenderTarget(data.output,true);
                    builder.writeRenderTarget(data.velocity,false);
                    builder.writeRenderTarget(data.normals,false);
                } else {
                    data.output=builder.getTexture("BackBuffer");
                    builder.writeRenderTarget(data.output,false);
                }
            },
            [this,ctx,view,pool,terrain,color,full,jitter,temporal](const Data& data,rgExecutionContext& resources,d3d12CommandList& list){
                run(ctx,view,pool,terrain,color,data,resources,list,full,jitter,temporal);
            });
        return true;
    }
};
}
