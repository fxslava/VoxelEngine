#pragma once
#include "core/vgTrace.h"
#include "compute/svo/wave41Trace.h"
#include "compute/svo/virtualGeometryFrame.h"
#include "dxcompute/mesh.h"
#include "core/graphicsOptions.h"
#include "rhi/device/graphicsDevice.h"
#include "rhi/dxHelper.h"
#include <algorithm>
#include <cstdio>
#include <memory>
#include <string>

namespace dxcompute {

// Optional diagnostics for the compute queue. Each frame owns its snapshot
// until VirtualGeometryManager::inspect observes the existing ready fence.
class GeometryTrace {
    struct Slice { unsigned offset, body; };
    static constexpr unsigned Empty = UINT_MAX;
    static constexpr size_t TimeBytes = MeshTimestamps::Limit * sizeof(uint64_t);
    using File = std::unique_ptr<FILE, decltype(&std::fclose)>;
    File stages_, pages_;
    Microsoft::WRL::ComPtr<ID3D12QueryHeap> heap_;
    uint64_t frequency_ = 0;
    std::vector<Slice> previous_;
    const bool mirror_;

public:
    struct Slot {
        rhi::gpuBuffer readback;
        MeshTimestamps times;
        uint64_t calGpu = 0;
        double calUs = 0;
        bool reuse = false;
    };

    GeometryTrace(const char* path, ID3D12Device* device, ID3D12CommandQueue* queue,
                  unsigned frames, unsigned slots, bool mirror)
        : stages_(std::fopen(path, "wb"), std::fclose),
          pages_(std::fopen((std::string(path) + ".pages.csv").c_str(), "wb"), std::fclose),
          previous_(slots, Slice{Empty,0}), mirror_(mirror) {
        if (!stages_ || !pages_) throw std::runtime_error("Cannot open ISOLITH_VG_TRACE files");
        std::setvbuf(pages_.get(), nullptr, _IOFBF, 256*1024);
        std::fputs("frame,stage,start_us,end_us,duration_us,gpu_begin,gpu_end,gpu_hz,cal_gpu,cal_cpu_us,"
                   "capacity,emitted,required,incoming,reuse,scratch_bytes,minimum_lod,uncovered\n", stages_.get());
        std::fputs("frame,lod,x,y,z,revision,slot,kind,offset,body,draw,previous_offset,capacity,buffer,"
                   "copied,reserved,packed\n", pages_.get());
        D3D12_QUERY_HEAP_DESC desc{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, frames * MeshTimestamps::Limit, 0};
        DX_CHECK(device->CreateQueryHeap(&desc, IID_PPV_ARGS(&heap_)));
        DX_CHECK(queue->GetTimestampFrequency(&frequency_));
        if (!frequency_) throw std::runtime_error("No compute timestamp frequency");
    }

    void allocate(Slot& slot, D3D12MA::Allocator* allocator) {
        if (!slot.readback.create(allocator, TimeBytes + previous_.size()*sizeof(Slice)*(mirror_ ? 2 : 1),
                D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST))
            throw std::runtime_error("Cannot allocate geometry trace");
        slot.readback.setName("Geometry timestamps and slices");
    }

    void begin(Slot& slot, unsigned index, ID3D12CommandQueue* queue,
               ID3D12GraphicsCommandList* cmd, bool reuse) {
        uint64_t cpu;
        DX_CHECK(queue->GetClockCalibration(&slot.calGpu, &cpu));
        LARGE_INTEGER qpc{}, hz{};
        QueryPerformanceFrequency(&hz);
        QueryPerformanceCounter(&qpc);
        slot.calUs = compute::svo::wave41Micros() + (double(cpu) - qpc.QuadPart)*1e6/hz.QuadPart;
        slot.reuse = reuse;
        slot.times = {heap_.Get(), index * MeshTimestamps::Limit};
        slot.times.mark(cmd, nullptr);
    }

    void resolve(Slot& slot, ID3D12GraphicsCommandList* cmd, ID3D12Resource* slices) {
        auto& t = slot.times;
        t.mark(cmd, "diagnostics");
        cmd->ResolveQueryData(t.heap, D3D12_QUERY_TYPE_TIMESTAMP, t.base, t.used,
                              slot.readback.getNative(), 0);
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = {slices,0,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COPY_SOURCE};
        vgtrace::barriers(cmd,1,&b);
        cmd->CopyBufferRegion(slot.readback.getNative(), TimeBytes, slices, 0, slices->GetDesc().Width);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        vgtrace::barriers(cmd,1,&b);
    }

    template<class Frame>
    void retire(Frame& f, uint64_t frame, unsigned buffer, const MeshStats& stats, uint64_t scratch) {
        using namespace compute::svo;
        auto& slot = f.trace;
        const auto* ticks = static_cast<const uint64_t*>(slot.readback.mapForRead(slot.readback.getSize()));
        const auto* args = static_cast<const D3D12_DRAW_ARGUMENTS*>(
            f.bindings.empty() ? nullptr : f.indirectProof.mapForRead(f.bindings.size()*sizeof(D3D12_DRAW_ARGUMENTS)));
        if (!ticks || (!f.bindings.empty() && !args)) throw std::runtime_error("Geometry trace readback failed");
        const auto* slices = reinterpret_cast<const Slice*>(ticks + MeshTimestamps::Limit);
        const auto time = [&](uint64_t t) { return slot.calUs + (double(t)-slot.calGpu)*1e6/frequency_; };
        for (unsigned i=1; i<slot.times.used; ++i) {
            const auto a=ticks[i-1], b=ticks[i];
            std::fprintf(stages_.get(), "%llu,%s,%.3f,%.3f,%.3f,%llu,%llu,%llu,%llu,%.3f,%u,%u,%u,%zu,%d,%llu,%u,%u\n",
                         frame,slot.times.names[i],time(a),time(b),(double(b)-a)*1e6/frequency_,
                         a,b,frequency_,slot.calGpu,slot.calUs,f.capacity,stats.emittedVertices,
                         stats.requiredVertices,f.incoming,int(slot.reuse),scratch,stats.minimumLod,stats.uncoveredPages);
        }
        // Only a survivor or refresh can own the previous slice of this slot.
        // Leave deferred and empty offsets distinct. Never read unready slots.
        auto write = [&](const auto& b, const char* kind, Slice slice, unsigned draw, bool retain, bool survivor) {
            auto& prev = previous_[b.slot];
            const bool valid = slice.offset < UINT_MAX-1;
            const auto meta = mirror_ && valid ? slices[previous_.size()+b.slot] :
                Slice{valid ? (std::max)(slice.body, draw) : 0u, valid ? slice.body : 0u};
            const unsigned copied = survivor && !slot.reuse && prev.offset < UINT_MAX-1 ?
                meta.body & 0x7fffffffu : 0u;
            std::fprintf(pages_.get(), "%llu,%u,%d,%d,%d,%llu,%u,%s,%u,%u,%u,%u,%u,%u,%u,%u,%u\n",
                         frame,unsigned(pageKeyLod(b.key)),int(pageKeyX(b.key)),int(pageKeyY(b.key)),
                         int(pageKeyZ(b.key)),b.revision,b.slot,kind,slice.offset,slice.body,draw,
                         retain ? prev.offset : Empty,f.capacity,buffer,copied,meta.offset,meta.body >> 31);
            prev = slice;
        };
        for (size_t i=0; i<f.bindings.size(); ++i) {
            const auto& b=f.bindings[i];
            const bool survivor=i>=f.incoming;
            write(b, survivor ? "survivor" : b.refresh ? "refresh" : "add",
                  slices[b.slot],args[i].VertexCountPerInstance,survivor || b.refresh,survivor);
        }
        for (const auto& b : f.waiting) write(b,"waiting",{Empty,0},0,false,false);
        if (args) f.indirectProof.unmapAfterRead();
        slot.readback.unmapAfterRead();
        if (std::ferror(stages_.get()) || std::ferror(pages_.get()))
            throw std::runtime_error("Geometry trace write failed");
    }
};
}
