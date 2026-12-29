// Native Intel DX12 timestamp and readback harness. Build via build.ps1.
// Run under the workstation adapter lease. No WARP or CPU timing fallback.
#define NOMINMAX
#include <windows.h>
#include <dxgi1_6.h>
#include <d3d12.h>
#include <wrl/client.h>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <string>
using Microsoft::WRL::ComPtr;

static void check(HRESULT hr) {
    if (FAILED(hr)) {
        std::ostringstream error;
        error << "DX12 failure 0x" << std::hex << hr;
        throw std::runtime_error(error.str());
    }
}

struct Settings {
    UINT width,height,depth,preset;
    UINT seed,octaves,view,flags;
    float x,y,z,zoom;
    float relief,warp,bedding,infill;
};
static_assert(sizeof(Settings)==64);

struct Device {
    static constexpr UINT64 MaxBytes=32ull*2048*1536;
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12QueryHeap> queries;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12Resource> output, data;
    UINT64 frequency=0, signal=0;
    std::map<std::string,ComPtr<ID3D12PipelineState>> pipelines;
    ComPtr<ID3D12Resource> buffer(bool read) {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type=read ? D3D12_HEAP_TYPE_READBACK : D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width=MaxBytes+256;
        desc.Height=desc.SampleDesc.Count=1;
        desc.DepthOrArraySize=desc.MipLevels=1;
        desc.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if(!read) desc.Flags=D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        ComPtr<ID3D12Resource> resource;
        check(device->CreateCommittedResource(&heap,D3D12_HEAP_FLAG_NONE,&desc,
            read ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            nullptr,IID_PPV_ARGS(&resource)));
        return resource;
    }
    Device() {
        ComPtr<IDXGIFactory4> factory;
        check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
        ComPtr<IDXGIAdapter1> adapter;
        DXGI_ADAPTER_DESC1 desc{};
        for(UINT index=0;;++index) {
            check(factory->EnumAdapters1(index,adapter.ReleaseAndGetAddressOf()));
            check(adapter->GetDesc1(&desc));
            if(desc.VendorId==0x8086 && wcsstr(desc.Description,L"630") &&
               !(desc.Flags&DXGI_ADAPTER_FLAG_SOFTWARE)) break;
        }
        check(D3D12CreateDevice(adapter.Get(),D3D_FEATURE_LEVEL_11_0,IID_PPV_ARGS(&device)));
        D3D12_COMMAND_QUEUE_DESC q{};
        check(device->CreateCommandQueue(&q,IID_PPV_ARGS(&queue)));
        check(queue->GetTimestampFrequency(&frequency));
        std::wcerr << desc.Description << L" timestamp Hz " << frequency << L"\n";
        check(device->CreateCommandAllocator(q.Type,IID_PPV_ARGS(&allocator)));
        check(device->CreateCommandList(0,q.Type,allocator.Get(),nullptr,IID_PPV_ARGS(&list)));
        check(list->Close());
        check(device->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence)));
        D3D12_QUERY_HEAP_DESC query{D3D12_QUERY_HEAP_TYPE_TIMESTAMP,2,0};
        check(device->CreateQueryHeap(&query,IID_PPV_ARGS(&queries)));
        D3D12_ROOT_PARAMETER params[2]{};
        params[0].ParameterType=D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants.Num32BitValues=sizeof(Settings)/4;
        params[1].ParameterType=D3D12_ROOT_PARAMETER_TYPE_UAV;
        D3D12_ROOT_SIGNATURE_DESC signature{2,params};
        ComPtr<ID3DBlob> blob;
        check(D3D12SerializeRootSignature(&signature,D3D_ROOT_SIGNATURE_VERSION_1,&blob,nullptr));
        check(device->CreateRootSignature(0,blob->GetBufferPointer(),blob->GetBufferSize(),IID_PPV_ARGS(&root)));
        output=buffer(false);
        data=buffer(true);
    }

    ID3D12PipelineState* pipeline(const std::string& name) {
        auto& pipeline=pipelines[name];
        if(!pipeline) {
            std::ifstream input(name+".cso",std::ios::binary);
            if(!input) throw std::runtime_error("Missing "+name+".cso");
            std::vector<char> code((std::istreambuf_iterator<char>(input)),{});
            D3D12_COMPUTE_PIPELINE_STATE_DESC pso{};
            pso.pRootSignature=root.Get();
            pso.CS={code.data(),code.size()};
            check(device->CreateComputePipelineState(&pso,IID_PPV_ARGS(&pipeline)));
        }
        return pipeline.Get();
    }

    double run(const Settings& s, const std::string& shader, const std::string& dump) {
        const UINT64 samples=UINT64(s.width)*s.height*s.depth;
        if(!samples || samples%64!=0 || samples>MaxBytes/32 || !(s.zoom>0))
            throw std::runtime_error("Invalid dispatch dimensions or zoom");
        check(allocator->Reset());
        check(list->Reset(allocator.Get(),pipeline(shader)));
        list->SetComputeRootSignature(root.Get());
        list->SetComputeRoot32BitConstants(0,sizeof(s)/4,&s,0);
        list->SetComputeRootUnorderedAccessView(1,output->GetGPUVirtualAddress());
        list->EndQuery(queries.Get(),D3D12_QUERY_TYPE_TIMESTAMP,0);
        list->Dispatch(UINT(samples/64),1,1);
        list->EndQuery(queries.Get(),D3D12_QUERY_TYPE_TIMESTAMP,1);
        list->ResolveQueryData(queries.Get(),D3D12_QUERY_TYPE_TIMESTAMP,0,2,data.Get(),0);
        if(!dump.empty()) {
            D3D12_RESOURCE_BARRIER b{};
            b.Transition={output.Get(),0,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COPY_SOURCE};
            list->ResourceBarrier(1,&b);
            list->CopyBufferRegion(data.Get(),256,output.Get(),0,samples*32);
            std::swap(b.Transition.StateBefore,b.Transition.StateAfter);
            list->ResourceBarrier(1,&b);
        }
        check(list->Close());
        ID3D12CommandList* batch[]={list.Get()};
        queue->ExecuteCommandLists(1,batch);
        check(queue->Signal(fence.Get(),++signal));
        check(fence->SetEventOnCompletion(signal,nullptr));
        check(device->GetDeviceRemovedReason());
        UINT64* ptr=nullptr;
        check(data->Map(0,nullptr,reinterpret_cast<void**>(&ptr)));
        double ms=1000.*double(ptr[1]-ptr[0])/double(frequency);
        if(!dump.empty()) {
            std::ofstream out(dump+".bin",std::ios::binary);
            out.write(reinterpret_cast<char*>(ptr)+256,samples*32);
            if(!out) throw std::runtime_error("Failed to save "+dump);
        }
        D3D12_RANGE empty{};
        data->Unmap(0,&empty);
        return ms;
    }
};

int main(int argc,char** argv) try {
    if(argc!=2) throw std::runtime_error("Expected one job list");
    std::ifstream jobs(argv[1]);
    if(!jobs) throw std::runtime_error("Cannot open job list");
    Device device;
    std::string line;
    std::cout << "job,path,preset,octaves,samples,groups,repeat,ms\n" << std::setprecision(9);
    while(std::getline(jobs,line)) {
        if(line.empty() || line[0]=='#') continue;
        Settings s{};
        UINT repeat=0,dump=0;
        std::istringstream input(line);
        std::string name,shader;
        if(!(input >> name >> shader >> s.width >> s.height >> s.depth >> s.preset >>
             s.seed >> s.octaves >> s.view >> s.flags >> s.x >> s.y >> s.z >> s.zoom >>
             s.relief >> s.warp >> s.bedding >> s.infill >> repeat >> dump))
            throw std::runtime_error("Bad job "+line);
        for(UINT n=0;n<repeat;++n) {
            auto ms=device.run(s,shader,dump && n+1==repeat ? name : "");
            auto samples=s.width*s.height*s.depth;
            std::cout << name << ',' << shader << ',' << s.preset << ',' << s.octaves << ','
                      << samples << ',' << samples/64 << ',' << n << ',' << ms << std::endl;
        }
    }
    return 0;
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

