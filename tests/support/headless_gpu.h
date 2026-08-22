#pragma once

#include <gtest/gtest.h>

#include "rhi/device/d3d12CommandList.h"
#include "rhi/device/d3d12CommandQueue.h"
#include "rhi/memory/bindlessRegistry.h"
#include "rhi/memory/poolDescriptorAllocator.h"
#include "rhi/memory/renderTargetManager.h"

#include <D3D12MemAlloc.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl.h>

#include <string>

namespace test_gpu {
    using Microsoft::WRL::ComPtr;

    struct HeadlessDevice {
        ComPtr<IDXGIFactory4> factory;
        ComPtr<IDXGIAdapter1> adapter;
        ComPtr<ID3D12Device> device;
        ComPtr<D3D12MA::Allocator> allocator;

        std::string unavailableReason;

        bool isAvailable() const { return device != nullptr; }

        bool create() {
            if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
                unavailableReason = "CreateDXGIFactory1 failed";
                return false;
            }

            if (SUCCEEDED(factory->EnumAdapters1(0, &adapter))) {
                if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)))) {
                    device.Reset();
                    adapter.Reset();
                }
            }

            if (!device) {
                if (FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter))) ||
                    FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)))) {
                    unavailableReason = "no D3D12 device (hardware or WARP)";
                    return false;
                }
            }

            D3D12MA::ALLOCATOR_DESC allocatorDesc = {};
            allocatorDesc.pDevice = device.Get();
            allocatorDesc.pAdapter = adapter.Get();
            if (FAILED(D3D12MA::CreateAllocator(&allocatorDesc, &allocator))) {
                unavailableReason = "D3D12MA::CreateAllocator failed";
                device.Reset();
                return false;
            }

            return true;
        }
    };

    class HeadlessGraphicsTest : public ::testing::Test {
    protected:
        static constexpr uint32_t kFrameCount = 2;

        static constexpr uint32_t kRtvsPerGraphFrame = 8;

        HeadlessDevice gpu;
        rhi::d3d12CommandQueue queue;
        rhi::poolDescriptorAllocator rtvHeap;
        rhi::poolDescriptorAllocator dsvHeap;
        rhi::bindlessRegistry registry;
        rhi::d3d12CommandList commandList;
        renderer::renderTargetManager targets;

        uint32_t rtvCapacity = 0;

        void SetUp() override {
            if (!gpu.create()) {
                GTEST_SKIP() << "Headless D3D12 unavailable: " << gpu.unavailableReason;
            }

            ASSERT_TRUE(queue.initialize(gpu.device.Get(), D3D12_COMMAND_LIST_TYPE_DIRECT));

            rtvCapacity = kFrameCount + 1
                        + renderer::renderTargetManager::suggestedRtvBudget(kRtvsPerGraphFrame);

            ASSERT_TRUE(rtvHeap.initialize(gpu.device.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV, rtvCapacity, false));
            ASSERT_TRUE(dsvHeap.initialize(gpu.device.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 16, false));

            registry.initialize(gpu.device.Get(), 4096);

            ASSERT_TRUE(commandList.initialize(gpu.device.Get(), D3D12_COMMAND_LIST_TYPE_DIRECT, kFrameCount));

            targets.initialize(gpu.device.Get(), gpu.allocator.Get(), &queue, &rtvHeap, &registry);
        }

        void TearDown() override {
            if (!gpu.isAvailable()) return;

            queue.flush();
            targets.destroy();
            registry.destroy();
        }

        uint32_t liveRtvs() const { return rtvHeap.getLiveCount(); }
    };
}
