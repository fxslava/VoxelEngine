#pragma once

/**
 * @file headless_gpu.h
 * @brief A D3D12 device with no window, no swap chain and no message loop.
 *
 * Everything the render graph and the render target pool need in order to
 * allocate real resources and real descriptors, and nothing else. The point is
 * that descriptor lifetime is a property of those two classes alone: it does not
 * involve presentation, so a test of it must not involve presentation either.
 *
 * graphicsDevice cannot be used here -- its initialize() creates a swap chain
 * and therefore needs an HWND -- which is precisely why renderTargetManager and
 * renderGraph were changed to take the pieces they use rather than the whole
 * device. If either ever needs graphicsDevice again, this file stops compiling,
 * which is the intended alarm.
 *
 * Falls back to WARP so a runner with no display adapter still executes the
 * suite; if even WARP is unavailable the fixture reports it and the tests skip.
 */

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

    /// A live device, or a reason there is not one.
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

            // Hardware first, WARP second. A CI box with no GPU still exercises
            // every line of the allocator and the pool -- the accounting under
            // test is CPU-side bookkeeping, and WARP keeps it honest about
            // whether the D3D12 calls around it are actually valid.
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

    // ==========================================================================
    // FIXTURE
    //
    // Mirrors what EditorRenderer wires up, minus the swap chain: an RTV pool, a
    // DSV pool, the bindless registry, a direct queue and the target manager,
    // brought up in the same order and with the same ownership.
    //
    // The RTV heap is deliberately sized exactly as the editor sizes it, from
    // renderTargetManager::suggestedRtvBudget(). A test that gave itself a
    // generous heap would pass while the shipping configuration still crashed.
    // ==========================================================================
    class HeadlessGraphicsTest : public ::testing::Test {
    protected:
        static constexpr uint32_t kFrameCount = 2;

        // What one deferred frame declares that carries an RTV: five GBuffer
        // targets, SceneColor, and the two persistent TAA histories.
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

        /// RTV slots currently handed out. The number every leak assertion in
        /// this suite is written against.
        uint32_t liveRtvs() const { return rtvHeap.getLiveCount(); }
    };
}
