#pragma once
#include "core/vgTrace.h"
#include "core/resourceTrace.h"
#include <d3d12.h>
#include <wrl/client.h>
#include <stdexcept>

namespace dxcompute {
    // Brush kernels and sampler already retire one submission at a time.
    // Read this pair only AFTER their own existing worker fence has retired.
    class WorkerTimestamps {
        Microsoft::WRL::ComPtr<ID3D12QueryHeap> heap;
        Microsoft::WRL::ComPtr<ID3D12Resource> read;
        UINT64 frequency=0, gpu=0;
        double cpu=0;
    public:
        void begin(ID3D12CommandQueue* queue, ID3D12GraphicsCommandList* cmd) {
            if (!vgtrace::stream()) return;
            if (!heap) {
                Microsoft::WRL::ComPtr<ID3D12Device> device;
                D3D12_QUERY_HEAP_DESC desc{D3D12_QUERY_HEAP_TYPE_TIMESTAMP,2,0};
                D3D12_HEAP_PROPERTIES props{};
                props.Type=D3D12_HEAP_TYPE_READBACK;
                D3D12_RESOURCE_DESC buffer{};
                buffer.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;
                buffer.Width=16;
                buffer.Height=buffer.DepthOrArraySize=buffer.MipLevels=buffer.SampleDesc.Count=1;
                buffer.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
                UINT64 qpc;
                if (FAILED(queue->GetDevice(IID_PPV_ARGS(&device))) ||
                    FAILED(device->CreateQueryHeap(&desc,IID_PPV_ARGS(&heap))) ||
                    FAILED(device->CreateCommittedResource(&props,D3D12_HEAP_FLAG_NONE,&buffer,
                        D3D12_RESOURCE_STATE_COPY_DEST,nullptr,IID_PPV_ARGS(&read))) ||
                    FAILED(queue->GetTimestampFrequency(&frequency)) || !frequency ||
                    FAILED(queue->GetClockCalibration(&gpu,&qpc)))
                    throw std::runtime_error("Worker timestamp initialization failed");
                resourceTrace::track(read.Get(), "Worker timestamps");
                LARGE_INTEGER now,hz;
                QueryPerformanceFrequency(&hz);
                QueryPerformanceCounter(&now);
                cpu=vgtrace::now()+(double(qpc)-now.QuadPart)*1e6/hz.QuadPart;
            }
            cmd->EndQuery(heap.Get(),D3D12_QUERY_TYPE_TIMESTAMP,0);
        }
        void resolve(ID3D12GraphicsCommandList* cmd) {
            if (!heap) return;
            cmd->EndQuery(heap.Get(),D3D12_QUERY_TYPE_TIMESTAMP,1);
            cmd->ResolveQueryData(heap.Get(),D3D12_QUERY_TYPE_TIMESTAMP,0,2,read.Get(),0);
        }
        void retire(const char* lane, const char* name, UINT64 signal) {
            if (!heap) return;
            void* ptr;
            D3D12_RANGE range{0,16}, empty{};
            if (FAILED(read->Map(0,&range,&ptr))) throw std::runtime_error("Worker timestamp map");
            auto t=static_cast<const UINT64*>(ptr);
            auto micros=[&](UINT64 v){return int64_t(cpu+(double(v)-gpu)*1e6/frequency);};
            vgtrace::span(vgtrace::frame,lane,name,micros(t[0]),micros(t[1]),0,signal);
            read->Unmap(0,&empty);
        }
    };
}
