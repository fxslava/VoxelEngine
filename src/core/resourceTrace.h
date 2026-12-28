#pragma once
// Development census. Store descriptions only. Holding ID3D12Resource references
// here would change both residency and when a DXGI swap chain can be resized.
#include <d3d12.h>
#include <wrl/client.h>
#include <atomic>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace resourceTrace {
struct Entry {
    D3D12_RESOURCE_DESC desc;
    UINT64 bytes;
    D3D12_HEAP_TYPE heap;
    std::string name;
    unsigned created;
    bool managed;
};
struct Census {
    std::mutex guard;
    unsigned frame = 0;
    std::unordered_map<ID3D12Resource*, Entry> live;
};
inline const char* path() {
    static const char* value = std::getenv("ISOLITH_RESOURCE_TRACE");
    return value && *value ? value : nullptr;
}
inline const std::shared_ptr<Census>& census() {
    static const auto state = std::make_shared<Census>();
    return state;
}

// A private COM tag follows the native resource across wrapper moves, delayed
// retirement and cross-thread releases. No device calls under the census lock.
class Lifetime final : public IUnknown {
    std::atomic<ULONG> references{1};
    std::shared_ptr<Census> state = census();
    ID3D12Resource* key;
public:
    explicit Lifetime(ID3D12Resource* p) : key(p) {}
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID id, void** out) override {
        if (!out) return E_POINTER;
        *out = nullptr;
        if (id != __uuidof(IUnknown)) return E_NOINTERFACE;
        *out = static_cast<IUnknown*>(this);
        AddRef();
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++references; }
    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG left = --references;
        if (!left) {
            {
                std::lock_guard lock(state->guard);
                state->live.erase(key);
            }
            delete this;
        }
        return left;
    }
};

inline void track(ID3D12Resource* p, const char* label, UINT64 allocated = 0) {
    if (!path() || !p) return;
    static constexpr GUID tag{0x39f38b41,0x9284,0x4581,{0x8e,0x36,0x70,0x73,0x47,0xab,0x04,0xa9}};
    const auto desc = p->GetDesc();
    D3D12_HEAP_PROPERTIES heap{};
    D3D12_HEAP_FLAGS flags{};
    p->GetHeapProperties(&heap, &flags);
    const bool managed = allocated != 0;
    if (!managed) {
        Microsoft::WRL::ComPtr<ID3D12Device> device;
        if (FAILED(p->GetDevice(IID_PPV_ARGS(&device)))) return;
        allocated = device->GetResourceAllocationInfo(0, 1, &desc).SizeInBytes;
    }
    auto* life = new Lifetime(p);
    const auto hr = p->SetPrivateDataInterface(tag, life);
    life->Release();
    if (FAILED(hr)) return;
    auto& state = *census();
    std::lock_guard lock(state.guard);
    state.live[p] = {desc, allocated, heap.Type, label, state.frame, managed};
}
inline void name(ID3D12Resource* p, const std::string& label) {
    if (!path() || !p) return;
    auto& state = *census();
    std::lock_guard lock(state.guard);
    auto i = state.live.find(p);
    if (i != state.live.end()) i->second.name = label;
}

template<class Edges>
void snapshot(Edges edges) {
    if (!path()) return;
    static const auto requested = [] {
        const auto* n = std::getenv("ISOLITH_RESOURCE_FRAME");
        return n ? std::strtoul(n, nullptr, 10) : 48ul;
    }();
    auto& state = *census();
    std::unordered_map<ID3D12Resource*, Entry> live;
    {
        std::lock_guard lock(state.guard);
        if (++state.frame != requested) return;
        live = state.live;
    }
    std::ofstream out(path());
    out << "graph\t" << requested << '\n';
    for (const auto& [id, e] : live) {
        const auto& d = e.desc;
        out << "resource\t" << static_cast<void*>(id) << '\t' << e.name << '\t'
            << d.Width << '\t' << d.Height << '\t' << d.DepthOrArraySize << '\t' << d.MipLevels
            << '\t' << unsigned(d.Format) << '\t' << d.SampleDesc.Count << '\t' << e.bytes
            << '\t' << unsigned(e.heap) << '\t' << e.created << '\t' << e.managed << '\n';
    }
    edges(out);
}
}
