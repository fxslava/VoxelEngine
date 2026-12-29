// DX12 replay of Wave 12.1 job and field captures. Build in an x64 MSVC shell:
// cl /O2 /EHsc /std:c++17 replay.cpp d3d12.lib dxgi.lib
#include <windows.h>
#include <dxgi1_6.h>
#include <d3d12.h>
#include <wrl/client.h>
#include <algorithm>
#include <numeric>
#include <random>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <memory>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <stdexcept>
using Microsoft::WRL::ComPtr;
using Bytes=std::vector<unsigned char>;
using U=unsigned;
using Buffer=ComPtr<ID3D12Resource>;
using PSO=ComPtr<ID3D12PipelineState>;
void check(HRESULT hr) {
    if(FAILED(hr)) throw std::runtime_error("HRESULT "+std::to_string(hr));
}
Bytes read(const std::string& path){
    std::ifstream in(path,std::ios::binary|std::ios::ate);
    if(!in || in.tellg()<=0) throw std::runtime_error(path);
    Bytes bytes(size_t(in.tellg()));
    if(!in.seekg(0).read((char*)bytes.data(),bytes.size())) throw std::runtime_error(path);
    return bytes;
}
U hashKey(U x,U y,U z,U lod){
    U v=x*73856093u ^ y*19349663u ^ z*83492791u ^ (lod-4)*2654435761u;
    v^=v>>16; v*=0x7feb352du; v^=v>>15; v*=0x846ca68bu;
    return v^(v>>16);
}
struct Candidate {
    std::string id;
    PSO bake,detail,rock;
};
int main(int argc,char** argv) try {
    if(argc<6) throw std::runtime_error("dataset rounds quality output-prefix reference [candidates...]");
    using namespace std;
    string dataset=argv[1],prefix=argv[4];
    int rounds=stoi(argv[2]);
    U quality=stoul(argv[3]);
    if(rounds<2 || rounds%2 || quality>2 || string(argv[5])!="Ref")
        throw runtime_error("Use even rounds, AO quality 0..2 and Ref first");
    Bytes jobs=read(dataset+".bin"),fields=read("fields.bin");
    U pages=U(jobs.size()/112);
    if(!pages || pages>65535 || jobs.size()!=pages*112 || fields.size()<80) throw runtime_error("invalid input");
    U mask;
    memcpy(&mask,fields.data(),4);
    if(fields.size()%4 || (mask && ((mask&(mask+1)) || 80ull+16ull*(mask+1ull)>fields.size())))
        throw runtime_error("invalid field directory size");
    for(U i=0;mask && i<=mask;i++){
        U page;
        memcpy(&page,fields.data()+80+i*16+12,4);
        if(page && (page<20ull+4ull*(mask+1ull) || 4ull*(page+64ull)>fields.size()))
            throw runtime_error("invalid field page offset");
    }
    memcpy(fields.data()+64,&pages,4); // reserved field word for split PSO
    U buckets=16;
    while(buckets<2*pages) buckets*=2;
    vector<U> table(4+4*buckets),repair(4*pages);
    table[0]=buckets-1; // flat resident directory, shift 0
    float step;
    memcpy(&step,jobs.data()+92,4);
    if(!isfinite(step) || step<=0) throw runtime_error("invalid grid pitch");
    for(U i=0;i<pages;++i){
        U k[5]; memcpy(k,jobs.data()+112*i,sizeof k);
        U lod=k[3]+4;
        if(k[4]!=i || lod>15) throw runtime_error("slot or lod");
        U j=hashKey(k[0],k[1],k[2],lod)&table[0];
        if(memcmp(jobs.data()+112*i+80,jobs.data()+80,16)) throw runtime_error("multiple grids");
        while(table[4*j+7]){
            if((table[4*j+7]&15)==lod && !memcmp(&table[4*j+4],k,12))
                throw runtime_error("duplicate page");
            j=(j+1)&table[0];
        }
        memcpy(&table[4*j+4],k,12); table[4*j+7]=((i+1)<<4)|lod;
        memcpy(&repair[4*i],k,12); repair[4*i+3]=(i<<4)|lod;
    }
    ComPtr<IDXGIFactory4> factory;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
    ComPtr<IDXGIAdapter1> adapter;
    DXGI_ADAPTER_DESC1 desc{};
    for(U i=0;;i++){
        check(factory->EnumAdapters1(i,&adapter));
        check(adapter->GetDesc1(&desc));
        const wchar_t* match=_wgetenv(L"GEO_ADAPTER");
        if(!(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) &&
           (match?wcsstr(desc.Description,match)!=nullptr:(desc.VendorId==0x8086 && wcsstr(desc.Description,L"630")))) break;
        adapter.Reset();
    }
    ComPtr<ID3D12Device> device;
    check(D3D12CreateDevice(adapter.Get(),D3D_FEATURE_LEVEL_12_0,IID_PPV_ARGS(&device)));
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 waves{};
    check(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1,&waves,sizeof waves));
    D3D12_COMMAND_QUEUE_DESC qd{};
    ComPtr<ID3D12CommandQueue> queue;
    check(device->CreateCommandQueue(&qd,IID_PPV_ARGS(&queue)));
    UINT64 frequency;
    check(queue->GetTimestampFrequency(&frequency));
    wcerr<<desc.Description<<L" supported lanes "<<waves.WaveLaneCountMin<<L".."<<waves.WaveLaneCountMax
         <<L" timestamp Hz "<<frequency<<L" pages "<<pages<<endl;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    check(device->CreateCommandAllocator(qd.Type,IID_PPV_ARGS(&alloc)));
    check(device->CreateCommandList(0,qd.Type,alloc.Get(),nullptr,IID_PPV_ARGS(&list)));
    check(list->Close());
    ComPtr<ID3D12Fence> fence;
    check(device->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence)));
    UINT64 ticket=0;
    D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,7,D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
    ComPtr<ID3D12DescriptorHeap> heap;
    check(device->CreateDescriptorHeap(&hd,IID_PPV_ARGS(&heap)));
    D3D12_DESCRIPTOR_RANGE ranges[]={{D3D12_DESCRIPTOR_RANGE_TYPE_SRV,UINT_MAX,0,1,0},
                                      {D3D12_DESCRIPTOR_RANGE_TYPE_UAV,UINT_MAX,0,1,0}};
    D3D12_ROOT_PARAMETER params[4]{};
    params[0].ParameterType=D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants={0,0,4};
    params[1].ParameterType=D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[1].Descriptor={3,0};
    for(U i=0;i<2;i++) {
        params[2+i].ParameterType=D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[2+i].DescriptorTable={1,&ranges[i]};
    }
    D3D12_ROOT_SIGNATURE_DESC rd{4,params};
    ComPtr<ID3DBlob> blob,error;
    check(D3D12SerializeRootSignature(&rd,D3D_ROOT_SIGNATURE_VERSION_1,&blob,&error));
    ComPtr<ID3D12RootSignature> root;
    check(device->CreateRootSignature(0,blob->GetBufferPointer(),blob->GetBufferSize(),IID_PPV_ARGS(&root)));
    auto pso=[&](string file){
        Bytes code=read(file);
        D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
        d.pRootSignature=root.Get(); d.CS={code.data(),code.size()};
        PSO p; check(device->CreateComputePipelineState(&d,IID_PPV_ARGS(&p)));
        return p;
    };
    vector<Candidate> candidates;
    bool split=false;
    for(int i=5;i<argc;i++){
        string id=argv[i];
        Candidate c{id,pso(id+"/Bake.dxil"),pso(id+"/Detail.dxil")};
        if(filesystem::exists(id+"/Rock.dxil")) {
            c.rock=pso(id+"/Rock.dxil"); split=true;
        }
        candidates.push_back(c);
    }
    auto buffer=[&](U bytes,D3D12_HEAP_TYPE type, const void* src=nullptr){
        D3D12_HEAP_PROPERTIES props{type};
        D3D12_RESOURCE_DESC d{};
        d.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;
        d.Width=bytes; d.Height=d.DepthOrArraySize=d.MipLevels=d.SampleDesc.Count=1;
        d.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        auto state=D3D12_RESOURCE_STATE_GENERIC_READ;
        if(type==D3D12_HEAP_TYPE_DEFAULT){
            d.Flags=D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            state=D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        } else if(type==D3D12_HEAP_TYPE_READBACK) state=D3D12_RESOURCE_STATE_COPY_DEST;
        Buffer b;
        check(device->CreateCommittedResource(&props,D3D12_HEAP_FLAG_NONE,&d,state,nullptr,IID_PPV_ARGS(&b)));
        if(src){
            void* ptr; check(b->Map(0,nullptr,&ptr));
            memcpy(ptr,src,bytes); b->Unmap(0,nullptr);
        }
        return b;
    };
    U colors=pages*1024,heights=pages*256;
    auto input=buffer(U(jobs.size()),D3D12_HEAP_TYPE_UPLOAD,jobs.data());
    auto field=buffer(U(fields.size()),D3D12_HEAP_TYPE_UPLOAD,fields.data());
    auto owners=buffer(U(repair.size()*4),D3D12_HEAP_TYPE_UPLOAD,repair.data());
    auto index=buffer(U(table.size()*4),D3D12_HEAP_TYPE_UPLOAD,table.data());
    auto height=buffer(heights+(split?pages*64*36:0),D3D12_HEAP_TYPE_DEFAULT);
    auto pool=buffer(colors,D3D12_HEAP_TYPE_DEFAULT);
    U count=U(candidates.size());
    auto readback=buffer(count*32,D3D12_HEAP_TYPE_READBACK);
    vector<Buffer> snapshots;
    for(U i=0;i<count;i++) snapshots.push_back(buffer(colors+heights,D3D12_HEAP_TYPE_READBACK));
    U lighting[256]{};
    lighting[21]=3; lighting[22]=2;
    lighting[225]=4; lighting[226]=quality;
    auto put=[&](int i,float x){memcpy(lighting+i,&x,4);};
    put(27,step/16); put(235,8); put(242,1);
    auto cb=buffer(sizeof lighting,D3D12_HEAP_TYPE_UPLOAD,lighting);
    D3D12_QUERY_HEAP_DESC qm{D3D12_QUERY_HEAP_TYPE_TIMESTAMP,4*count};
    ComPtr<ID3D12QueryHeap> queries;
    check(device->CreateQueryHeap(&qm,IID_PPV_ARGS(&queries)));
    U base=0;
    auto stamp=[&](U i){list->EndQuery(queries.Get(),D3D12_QUERY_TYPE_TIMESTAMP,base+i);};
    auto transition=[&](Buffer& b,D3D12_RESOURCE_STATES from,D3D12_RESOURCE_STATES to){
        D3D12_RESOURCE_BARRIER bar{};
        bar.Transition={b.Get(),0,from,to}; list->ResourceBarrier(1,&bar);
    };
    auto order=[&](Buffer& b){
        D3D12_RESOURCE_BARRIER bar{};
        bar.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV; bar.UAV={b.Get()}; list->ResourceBarrier(1,&bar);
    };
    const auto write=D3D12_RESOURCE_STATE_UNORDERED_ACCESS, load=D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               copy=D3D12_RESOURCE_STATE_COPY_SOURCE;
    auto submit=[&]{
        check(list->Close());
        ID3D12CommandList* cmds[]={list.Get()};
        queue->ExecuteCommandLists(1,cmds); check(queue->Signal(fence.Get(),++ticket));
        check(fence->SetEventOnCompletion(ticket,nullptr));
        check(device->GetDeviceRemovedReason());
    };
    check(alloc->Reset()); check(list->Reset(alloc.Get(),nullptr));
    vector<Buffer> staging;
    for(auto b:{std::addressof(input),std::addressof(field),std::addressof(owners),std::addressof(index),std::addressof(cb)}){
        staging.push_back(*b);
        auto local=buffer(U((*b)->GetDesc().Width),D3D12_HEAP_TYPE_DEFAULT);
        transition(local,write,D3D12_RESOURCE_STATE_COPY_DEST);
        list->CopyResource(local.Get(),b->Get());
        transition(local,D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_STATE_GENERIC_READ);
        *b=local;
    }
    submit();
    staging.clear();
    auto handle=heap->GetCPUDescriptorHandleForHeapStart();
    U stride=device->GetDescriptorHandleIncrementSize(hd.Type);
    for(auto b:{input,field,owners,index,height}){
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format=DXGI_FORMAT_R32_TYPELESS; d.ViewDimension=D3D12_SRV_DIMENSION_BUFFER;
        d.Shader4ComponentMapping=D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Buffer.NumElements=U(b->GetDesc().Width/4); d.Buffer.Flags=D3D12_BUFFER_SRV_FLAG_RAW;
        device->CreateShaderResourceView(b.Get(),&d,handle);
        handle.ptr+=stride;
    }
    for(auto b:{pool,height}){
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
        d.Format=DXGI_FORMAT_R32_TYPELESS; d.ViewDimension=D3D12_UAV_DIMENSION_BUFFER;
        d.Buffer.NumElements=U(b->GetDesc().Width/4); d.Buffer.Flags=D3D12_BUFFER_UAV_FLAG_RAW;
        device->CreateUnorderedAccessView(b.Get(),nullptr,&d,handle);
        handle.ptr+=stride;
    }
    Bytes reference;
    vector<Bytes> initial(count);
    D3D12_FEATURE_DATA_D3D12_OPTIONS4 fp{};
    if(SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4,&fp,sizeof fp)))
        wcerr<<L"Native 16-bit shader ops "<<fp.Native16BitShaderOpsSupported<<endl;
    Bytes poisonData(colors,0xcd);
    auto poison=buffer(colors,D3D12_HEAP_TYPE_UPLOAD,poisonData.data());
    fill(poisonData.begin(),poisonData.end(),0x76);
    auto alternate=buffer(colors,D3D12_HEAP_TYPE_UPLOAD,poisonData.data());
    cout<<"round,position,id,pages,bake_us,barrier_us,detail_us,total_us,different_bytes,height_bytes,unstable_bytes\n";
    vector<U> diff(count),hdiff(count);
    // By default preserve the original fixed forward/reverse comparison.
    // Seeded mode shuffles each pair, then mirrors the entire second round.
    // Keep poison checks in registry order so Ref remains the first readback.
    const char* seed=getenv("GEO_PAIR_SEED");
    mt19937 rng(seed ? stoul(seed) : 0);
    vector<U> permutation(count);
    const int warmups=seed ? 4 : 0;
    if(seed) wcerr<<L"Pair seed "<<stoul(seed)<<L" warmup rounds "<<warmups<<endl;
    for(int pass=-1;pass<=warmups+rounds;pass++) {
      const int r=pass-warmups;
      bool validate=pass<0 || r==rounds;
      if(validate || pass%2==0){
          iota(permutation.begin(),permutation.end(),0u);
          if(seed && !validate) shuffle(permutation.begin(),permutation.end(),rng);
      } else {
          reverse(permutation.begin(),permutation.end());
      }
      check(alloc->Reset()); check(list->Reset(alloc.Get(),nullptr));
      for(U pos=0;pos<count;pos++){
        auto& c=candidates[permutation[pos]];
        base=4*pos;
        if(validate) {
            for(auto b:{pool,height}) {
                transition(b,write,D3D12_RESOURCE_STATE_COPY_DEST);
                list->CopyBufferRegion(b.Get(),0,(r<0?poison:alternate).Get(),0,b.Get()==pool.Get()?colors:heights);
                transition(b,D3D12_RESOURCE_STATE_COPY_DEST,write);
            }
        }
        auto h=heap.Get(); list->SetDescriptorHeaps(1,&h);
        list->SetComputeRootSignature(root.Get());
        list->SetComputeRootConstantBufferView(1,cb->GetGPUVirtualAddress());
        for(int i=2;i<=3;i++) list->SetComputeRootDescriptorTable(i,heap->GetGPUDescriptorHandleForHeapStart());
        U bake[]={0,1,5,6},detail[]={2,0,5,0};
        list->SetComputeRoot32BitConstants(0,4,bake,0);
        list->SetPipelineState(c.rock?c.rock.Get():c.bake.Get());
        stamp(0);
        if(c.rock){
            list->Dispatch(pages,1,1); order(height);
            list->SetPipelineState(c.bake.Get());
        }
        list->Dispatch(pages,1,1); stamp(1);
        transition(height,write,load); order(pool);
        list->SetPipelineState(c.detail.Get());
        list->SetComputeRoot32BitConstants(0,4,detail,0);
        stamp(2); list->Dispatch(pages,1,1); stamp(3);
        if(validate){
            transition(height,load,copy); transition(pool,write,copy);
            list->CopyBufferRegion(snapshots[pos].Get(),0,pool.Get(),0,colors);
            list->CopyBufferRegion(snapshots[pos].Get(),colors,height.Get(),0,heights);
            transition(height,copy,write); transition(pool,copy,write);
        } else {
            transition(height,load,write); order(pool);
        }
      }
      list->ResolveQueryData(queries.Get(),D3D12_QUERY_TYPE_TIMESTAMP,0,4*count,readback.Get(),0);
      submit(); // one fence per paired round, never between timed dispatches
      if(!validate && r<0) continue; // unreported warm-up dispatches
      void* ptr; check(readback->Map(0,nullptr,&ptr));
      for(U pos=0;pos<count;++pos){
        U j=permutation[pos];
        auto& c=candidates[j];
        U unstable=0;
        if(validate){
            void* data; check(snapshots[j]->Map(0,nullptr,&data));
            auto bytes=(unsigned char*)data;
            if(r<0) initial[j].assign(bytes,bytes+colors+heights);
            else for(U i=0;i<colors+heights;i++) unstable+=bytes[i]!=initial[j][i];
            if(reference.empty()) reference.assign(bytes,bytes+colors+heights);
            diff[j]=hdiff[j]=0;
            for(U i=0;i<colors+heights;i++) if(bytes[i]!=reference[i]){
                ++diff[j]; if(i>=colors) ++hdiff[j];
            }
            if(r<0 && getenv("GEO_SAVE_RAW")){
                ofstream file(prefix+"-"+c.id+".raw",ios::binary);
                if(!file.write((char*)bytes,colors+heights)) throw runtime_error("output");
            }
            snapshots[j]->Unmap(0,nullptr);
        }
        auto t=(UINT64*)ptr+4*pos;
        auto us=[&](int a,int b){return double(t[b]-t[a])*1.e6/frequency;};
        cout<<(validate?(r<0?-1:-2):r)<<','<<pos<<','<<c.id<<','<<pages<<','<<us(0,1)<<','<<us(1,2)<<','
            <<us(2,3)<<','<<us(0,3)<<','<<diff[j]<<','<<hdiff[j]<<','<<unstable<<endl;
      }
      readback->Unmap(0,nullptr);
    }
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
