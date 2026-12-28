// Standalone x64 Developer Prompt: cl /std:c++17 /EHsc /MT tools\dx12_inventory.cpp
// Run inside the same adapter lock as the editor. Budgets are a snapshot for
// this probe process on node zero. Never sum UMA local and shared capacities.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <dxgi1_6.h>
#include <d3d12.h>
#include <wrl/client.h>
#include <intrin.h>
#include <cstdio>
#include <cstring>

#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "d3d12.lib")

using Microsoft::WRL::ComPtr;

namespace {
void check(HRESULT hr, const char* operation) {
    if (FAILED(hr)) {
        std::fprintf(stderr, "%s failed (0x%08lx)\n", operation, static_cast<unsigned long>(hr));
        throw hr;
    }
}

void host() {
    int regs[4]{};
    __cpuid(regs, static_cast<int>(0x80000000u));
    if (static_cast<unsigned>(regs[0]) >= 0x80000004u) {
        char brand[49]{};
        for (int i = 0; i < 3; ++i) {
            __cpuid(regs, static_cast<int>(0x80000002u) + i);
            std::memcpy(brand + 16 * i, regs, sizeof(regs));
        }
        std::printf("CPU=%s\n", brand);
    }
    MEMORYSTATUSEX ram{};
    ram.dwLength = sizeof(ram);
    if (!GlobalMemoryStatusEx(&ram)) check(HRESULT_FROM_WIN32(GetLastError()), "GlobalMemoryStatusEx");
    std::printf("PhysicalBytes=%llu AvailablePhysicalBytes=%llu\n", ram.ullTotalPhys, ram.ullAvailPhys);
}

void budget(IDXGIAdapter3* adapter, DXGI_MEMORY_SEGMENT_GROUP segment) {
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    check(adapter->QueryVideoMemoryInfo(0, segment, &info), "QueryVideoMemoryInfo");
    std::printf("%s BudgetBytes=%llu ProbeUsageBytes=%llu ReservationBytes=%llu AvailableForReservationBytes=%llu\n",
        segment == DXGI_MEMORY_SEGMENT_GROUP_LOCAL ? "Local" : "NonLocal",
        info.Budget, info.CurrentUsage, info.CurrentReservation, info.AvailableForReservation);
}

void survey() {
    // Match graphicsDevice::initialize exactly. No fallback to a different device.
    ComPtr<IDXGIFactory1> factory;
    ComPtr<IDXGIAdapter1> adapter;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
    check(factory->EnumAdapters1(0, &adapter), "EnumAdapters1");
    DXGI_ADAPTER_DESC1 desc{};
    check(adapter->GetDesc1(&desc), "GetDesc1");
    std::printf("Adapter[0]=%ls VendorID=%04x DeviceID=%04x LUID=%08lx:%08lx Software=%d\n",
        desc.Description, desc.VendorId, desc.DeviceId, static_cast<unsigned long>(desc.AdapterLuid.HighPart),
        desc.AdapterLuid.LowPart, (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0);
    if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) check(DXGI_ERROR_UNSUPPORTED, "Hardware adapter required");
    LARGE_INTEGER driver{};
    if (SUCCEEDED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &driver)))
        std::printf("UserModeDriver=%u.%u.%u.%u\n", HIWORD(driver.HighPart), LOWORD(driver.HighPart),
                    HIWORD(driver.LowPart), LOWORD(driver.LowPart));
    else
        std::puts("UserModeDriver=unavailable");
    std::printf("DedicatedVideoBytes=%zu SharedSystemBytes=%zu\n", desc.DedicatedVideoMemory, desc.SharedSystemMemory);

    ComPtr<ID3D12Device> device;
    check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)), "D3D12CreateDevice");
    const auto luid = device->GetAdapterLuid();
    if (luid.HighPart != desc.AdapterLuid.HighPart || luid.LowPart != desc.AdapterLuid.LowPart)
        check(E_FAIL, "Device LUID mismatch");
    const D3D_FEATURE_LEVEL requested[]{ D3D_FEATURE_LEVEL_12_2, D3D_FEATURE_LEVEL_12_1,
        D3D_FEATURE_LEVEL_12_0, D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };
    D3D12_FEATURE_DATA_FEATURE_LEVELS levels{ ARRAYSIZE(requested), requested, {} };
    check(device->CheckFeatureSupport(D3D12_FEATURE_FEATURE_LEVELS, &levels, sizeof(levels)), "Feature levels");
    // Older runtimes reject newer SDK model numbers even on capable adapters.
    D3D12_FEATURE_DATA_SHADER_MODEL model{};
    for (int sm = D3D_HIGHEST_SHADER_MODEL; ; --sm) {
        model.HighestShaderModel = static_cast<D3D_SHADER_MODEL>(sm);
        const auto hr = device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &model, sizeof(model));
        if (hr == E_INVALIDARG && sm > D3D_SHADER_MODEL_6_0) continue;
        check(hr, "Shader model");
        break;
    }
    std::printf("MaxFeatureLevel=%u.%u ShaderModel=%u.%u\n", levels.MaxSupportedFeatureLevel >> 12,
        (levels.MaxSupportedFeatureLevel >> 8) & 15, model.HighestShaderModel >> 4, model.HighestShaderModel & 15);

    D3D12_FEATURE_DATA_D3D12_OPTIONS options{};
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 waves{};
    D3D12_FEATURE_DATA_ARCHITECTURE1 arch{};
    check(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof(options)), "Options");
    check(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &waves, sizeof(waves)), "Options1");
    check(device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &arch, sizeof(arch)), "Architecture1");
    std::printf("ResourceBindingTier=%d TiledResourcesTier=%d ResourceHeapTier=%d\n",
        options.ResourceBindingTier, options.TiledResourcesTier, options.ResourceHeapTier);
    std::printf("WaveOps=%d WaveLaneCountMin=%u WaveLaneCountMax=%u TotalLaneCount=%u Int64ShaderOps=%d\n",
        waves.WaveOps, waves.WaveLaneCountMin, waves.WaveLaneCountMax, waves.TotalLaneCount, waves.Int64ShaderOps);
    std::printf("UMA=%d CacheCoherentUMA=%d TileBasedRenderer=%d\n", arch.UMA, arch.CacheCoherentUMA, arch.TileBasedRenderer);
    ComPtr<IDXGIAdapter3> memory;
    check(adapter.As(&memory), "IDXGIAdapter3");
    budget(memory.Get(), DXGI_MEMORY_SEGMENT_GROUP_LOCAL);
    budget(memory.Get(), DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL);
}
}

int main() {
    try {
        host();
        survey();
        return 0;
    } catch (HRESULT) {
        return 1;
    }
}
