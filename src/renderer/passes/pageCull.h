#pragma once
#include "core/graphicsOptions.h"
#include "dxcompute/renderPacket.h"
#include "renderer/passes/renderContext.h"
#include "rhi/device/gpuTimestampProfiler.h"
#include <d3dcompiler.h>
#include <algorithm>
#include <cstring>

namespace renderer {
// One 64-page parent per consecutive span of a LOD range. Keep the original
// command order, even for equal-depth fragments. All buffers stay on direct.
// The original argument buffer remains the compute publisher's property.
class PageCull {
    using Packet = compute::render::VoxelRenderManager;
    static constexpr unsigned Width=64, Capacity=1536;
    struct Block {
        unsigned first,count;
        DirectX::XMFLOAT3 lo,hi;
        DirectX::XMFLOAT4 plane[6];
    };
    static_assert(sizeof(Block)==128);
    Microsoft::WRL::ComPtr<ID3D12RootSignature> root;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> pipeline;
    rhi::gpuBuffer compact;
    D3D12_GPU_VIRTUAL_ADDRESS centers=0;
    static constexpr char shader[]=R"(
struct Block { uint first,count; float3 lo,hi; float4 plane[6]; };
StructuredBuffer<uint4> original : register(t0);
StructuredBuffer<float3> centers : register(t1);
StructuredBuffer<Block> blocks : register(t2);
RWByteAddressBuffer compact : register(u0);
groupshared uint votes[2];
groupshared uint reject;
[numthreads(64,1,1)]
void Cull(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    Block b=blocks[group.x];
    uint start=b.first*20;
    uint counter=start+b.count*16;
    if(lane<2) votes[lane]=0;
    if(lane==0) {
        reject=0;
        [unroll] for(uint j=0;j<6;++j) {
            float4 p=b.plane[j];
            // The plane already includes the leaf radius. Test the most
            // positive center in this parent before fetching child commands.
            float3 v=max(b.lo*p.xyz,b.hi*p.xyz);
            precise float d=v.x+v.y+v.z+p.w;
            if(d<0) reject=1;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint4 args=0;
    bool keep=false;
    uint word=lane>>5;
    uint bit=1u<<(lane&31);
    if(!reject && lane<b.count) {
        args=original[b.first+lane];
        if(args.x && args.y) {
            keep=true;
            float3 c=centers[b.first+lane];
            [unroll] for(uint k=0;k<6;++k) {
                float4 p=b.plane[k];
                precise float d=p.x*c.x+p.y*c.y+p.z*c.z+p.w;
                if(d<0) keep=false;
            }
            if(keep) InterlockedOr(votes[word],bit);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint lower=countbits(votes[0]);
    if(keep) {
        uint rank=countbits(votes[word] & (bit-1))+(word?lower:0);
        compact.Store4(start+rank*16,args);
    }
    if(!lane) compact.Store(counter,lower+countbits(votes[1]));
}
)";
public:
    const unsigned mode;
    explicit PageCull(rhi::graphicsDevice* device)
        : mode(core::renderingOption("ISOLITH_CULL", device->integratedProfile(), 7)) {
        if(!mode) return;
        auto native=device->getNativeDevice();
        D3D12_ROOT_PARAMETER params[4]{};
        for(unsigned i=0;i<4;++i) {
            params[i].ParameterType=i<3 ? D3D12_ROOT_PARAMETER_TYPE_SRV : D3D12_ROOT_PARAMETER_TYPE_UAV;
            params[i].Descriptor.ShaderRegister=i<3 ? i : 0;
        }
        D3D12_ROOT_SIGNATURE_DESC signature{4,params};
        Microsoft::WRL::ComPtr<ID3DBlob> blob,error;
        DX_CHECK(D3D12SerializeRootSignature(&signature,D3D_ROOT_SIGNATURE_VERSION_1,&blob,&error));
        DX_CHECK(native->CreateRootSignature(0,blob->GetBufferPointer(),blob->GetBufferSize(),IID_PPV_ARGS(&root)));
        blob.Reset();
        if(FAILED(D3DCompile(shader,sizeof(shader)-1,"PageCull",nullptr,nullptr,"Cull","cs_5_1",
                            D3DCOMPILE_ENABLE_STRICTNESS,0,&blob,&error)))
            throw std::runtime_error(error ? (const char*)error->GetBufferPointer() : "Page cull compilation failed");
        D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
        desc.pRootSignature=root.Get();
        desc.CS={blob->GetBufferPointer(),blob->GetBufferSize()};
        DX_CHECK(native->CreateComputePipelineState(&desc,IID_PPV_ARGS(&pipeline)));
        if(!compact.create(device->getAllocator(),Capacity*20,D3D12_HEAP_TYPE_DEFAULT,
                           D3D12_RESOURCE_STATE_COMMON,D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
            throw std::runtime_error("Page draw allocation failed");
        compact.setName("Pass-local compact terrain draws");
    }
    void begin(const RenderContext& ctx, const Packet& packet) {
        centers=0;
        const auto count=packet.gridCenters.size();
        if(!mode || !count || count>Capacity || packet.ranges.empty()) return;
        const auto& last=packet.ranges.back();
        if(last.first+last.count!=count) return;
        auto upload=ctx.dynamicBuffers->allocate(ctx.frameIndex,count*sizeof(DirectX::XMFLOAT3),16);
        std::memcpy(upload.cpuAddress,packet.gridCenters.data(),count*sizeof(DirectX::XMFLOAT3));
        centers=upload.gpuAddress;
        // DX12 buffers decay at submission boundaries.
        compact.setState(D3D12_RESOURCE_STATE_COMMON);
    }
    template<class Project>
    bool filter(const RenderContext& ctx,rhi::d3d12CommandList& cmd,const Packet& packet,
                unsigned bit,ID3D12PipelineState* restore,Project project,const LightingData* gi=nullptr) {
        if(!centers || !(mode&bit)) return false;
        rhi::GraphicsDetail timing(cmd.getGraphicsCommandList(),
            bit==1 ? "Cull camera" : bit==2 ? "Cull shadow" : "Cull GI");
        std::vector<Block> blocks;
        for(const auto& range:packet.ranges) {
            using namespace DirectX;
            Block b{};
            auto& p=b.plane;
            if(gi) {
                // Capture includes the exterior sky witness at every Y.
                const float s=packet.world.getVoxelSizeX()*(1u<<range.lod);
                const float extent=gi->volume.w*gi->captureGrid;
                const float x=packet.world.worldMin.x-gi->volume.x;
                const float z=packet.world.worldMin.z-gi->volume.z;
                p[0]={s,0,0,x}; p[1]={-s,0,0,extent-x};
                p[2]={0,0,s,z}; p[3]={0,0,-s,extent-z};
            } else {
                const auto matrix=project(range.lod);
                const auto& m=matrix.r;
                XMStoreFloat4(&p[0], XMVectorAdd(m[3],m[0]));
                XMStoreFloat4(&p[1], XMVectorSubtract(m[3],m[0]));
                XMStoreFloat4(&p[2], XMVectorAdd(m[3],m[1]));
                XMStoreFloat4(&p[3], XMVectorSubtract(m[3],m[1]));
                XMStoreFloat4(&p[4], m[2]);
                XMStoreFloat4(&p[5], XMVectorSubtract(m[3],m[2]));
            }
            for(auto& plane:p)
                plane.w+=18.f*(fabsf(plane.x)+fabsf(plane.y)+fabsf(plane.z));
            const unsigned end=range.first+range.count;
            for(unsigned i=range.first;i<end;i+=Width) {
                b.first=i;
                b.count=(std::min)(Width,end-i);
                auto lo=XMLoadFloat3(&packet.gridCenters[i]),hi=lo;
                for(unsigned j=i+1;j<i+b.count;++j) {
                    const auto v=XMLoadFloat3(&packet.gridCenters[j]);
                    lo=XMVectorMin(lo,v);
                    hi=XMVectorMax(hi,v);
                }
                XMStoreFloat3(&b.lo,lo);
                XMStoreFloat3(&b.hi,hi);
                blocks.push_back(b);
            }
        }
        const auto size=blocks.size()*sizeof(Block);
        auto upload=ctx.dynamicBuffers->allocate(ctx.frameIndex,size,16);
        std::memcpy(upload.cpuAddress,blocks.data(),size);
        auto* list=cmd.getGraphicsCommandList();
        cmd.transitionBarrier(packet.commands,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        cmd.transitionBarrier(&compact,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cmd.setComputeRootSignature(root.Get());
        cmd.setPipelineState(pipeline.Get());
        list->SetComputeRootShaderResourceView(0,packet.commands->getGpuAddress());
        list->SetComputeRootShaderResourceView(1,centers);
        list->SetComputeRootShaderResourceView(2,upload.gpuAddress);
        list->SetComputeRootUnorderedAccessView(3,compact.getGpuAddress());
        cmd.dispatch(unsigned(blocks.size()),1,1);
        cmd.transitionBarrier(&compact,D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
        cmd.transitionBarrier(packet.commands,D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
        cmd.setPipelineState(restore);
        return true;
    }
    void draw(rhi::d3d12CommandList& cmd, ID3D12CommandSignature* signature, unsigned first,unsigned count) {
        const auto end=first+count;
        for(auto i=first;i<end;i+=Width) {
            const auto n=(std::min)(Width,end-i);
            cmd.executeIndirect(signature,n,&compact,i*20,&compact,i*20+n*16);
        }
    }
};
}
