#include <gtest/gtest.h>

#include "renderer/graph/renderGraph.h"
#include "support/headless_gpu.h"

#include <algorithm>
#include <random>
#include <string>
#include <vector>

using renderer::bufferDesc;
using renderer::renderGraph;
using renderer::renderTargetManager;
using renderer::rgBuilder;
using renderer::rgExecutionContext;
using renderer::textureDesc;
using rhi::d3d12CommandList;

namespace {
    struct DeferredFrameDecl {
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t frameIndex = 0;
        uint32_t frameCount = 2;
        rhi::gpuTexture* backBuffer = nullptr;
        rhi::gpuTexture* depth = nullptr;
    };

    void declareGeometry(renderGraph& graph, const DeferredFrameDecl& frame) {
        struct GeomData {
            renderer::rgResourceHandle albedo, normal, emissive, worldPos, velocity, depth;
        };

        graph.addPass<GeomData>("Geometry_Pass",
            [&](rgBuilder& builder, GeomData& data) {
                const uint32_t w = frame.width;
                const uint32_t h = frame.height;

                data.albedo   = builder.createTexture("GBuffer_Albedo",
                    textureDesc::renderTarget(w, h, DXGI_FORMAT_R8G8B8A8_UNORM, 0.1f, 0.1f, 0.1f, 1.0f));
                data.normal   = builder.createTexture("GBuffer_Normal",
                    textureDesc::renderTarget(w, h, DXGI_FORMAT_R8G8B8A8_UNORM, 0.0f, 0.0f, 0.0f, 1.0f));
                data.emissive = builder.createTexture("GBuffer_Emissive",
                    textureDesc::renderTarget(w, h, DXGI_FORMAT_R8G8B8A8_UNORM, 0.0f, 0.0f, 0.0f, 1.0f));
                data.worldPos = builder.createTexture("GBuffer_WorldPos",
                    textureDesc::renderTarget(w, h, DXGI_FORMAT_R32G32B32A32_FLOAT, 0.0f, 0.0f, 0.0f, 1.0f));
                data.velocity = builder.createTexture("GBuffer_Velocity",
                    textureDesc::renderTarget(w, h, DXGI_FORMAT_R16G16_FLOAT, 0.0f, 0.0f, 0.0f, 0.0f));

                builder.writeRenderTarget(data.albedo);
                builder.writeRenderTarget(data.normal);
                builder.writeRenderTarget(data.emissive);
                builder.writeRenderTarget(data.worldPos);
                builder.writeRenderTarget(data.velocity);

                data.depth = builder.importResource("MainDepth", frame.depth, D3D12_RESOURCE_STATE_DEPTH_WRITE);
                builder.writeDepthStencil(data.depth, true);
            },
            [](const GeomData&, rgExecutionContext&, d3d12CommandList&) {});
    }

    void declareLighting(renderGraph& graph, const DeferredFrameDecl& frame) {
        struct LightData {
            renderer::rgResourceHandle albedo, normal, emissive, worldPos, velocity, sceneColor;
        };

        graph.addPass<LightData>("Lighting_Pass",
            [&](rgBuilder& builder, LightData& data) {
                data.albedo   = builder.getTexture("GBuffer_Albedo");
                data.normal   = builder.getTexture("GBuffer_Normal");
                data.emissive = builder.getTexture("GBuffer_Emissive");
                data.worldPos = builder.getTexture("GBuffer_WorldPos");
                data.velocity = builder.getTexture("GBuffer_Velocity");

                data.sceneColor = builder.createTexture("SceneColor",
                    textureDesc::renderTarget(frame.width, frame.height,
                                              DXGI_FORMAT_R16G16B16A16_FLOAT, 0.0f, 0.0f, 0.0f, 1.0f));

                builder.read(data.albedo);
                builder.read(data.normal);
                builder.read(data.emissive);
                builder.read(data.worldPos);
                builder.read(data.velocity);
                builder.writeRenderTarget(data.sceneColor);
            },
            [](const LightData&, rgExecutionContext&, d3d12CommandList&) {});
    }

    void declareTaa(renderGraph& graph, const DeferredFrameDecl& frame) {
        struct TaaData {
            renderer::rgResourceHandle sceneColor, velocity, historyRead, historyWrite;
        };

        graph.addPass<TaaData>("TAA_Pass",
            [&](rgBuilder& builder, TaaData& data) {
                const uint32_t previousIndex =
                    (frame.frameIndex + frame.frameCount - 1) % frame.frameCount;

                textureDesc desc = textureDesc::renderTarget(frame.width, frame.height,
                                                             DXGI_FORMAT_R16G16B16A16_FLOAT,
                                                             0.0f, 0.0f, 0.0f, 0.0f);
                desc.allowUAV = true;

                data.historyRead  = builder.createPersistentTexture(
                    "TAA_History_" + std::to_string(previousIndex), desc);
                data.historyWrite = builder.createPersistentTexture(
                    "TAA_History_" + std::to_string(frame.frameIndex), desc);

                data.sceneColor = builder.getTexture("SceneColor");
                data.velocity   = builder.getTexture("GBuffer_Velocity");

                builder.readCompute(data.sceneColor);
                builder.readCompute(data.velocity);
                builder.readCompute(data.historyRead);
                builder.writeCompute(data.historyWrite);
            },
            [](const TaaData&, rgExecutionContext&, d3d12CommandList&) {});
    }

    void declareOutput(renderGraph& graph, const DeferredFrameDecl& frame) {
        struct OutData { renderer::rgResourceHandle src, dst; };

        graph.addPass<OutData>("Tonemap_Pass",
            [&](rgBuilder& builder, OutData& data) {
                data.src = builder.getTexture("TAA_History_" + std::to_string(frame.frameIndex));
                data.dst = builder.importResource("BackBuffer", frame.backBuffer,
                                                  frame.backBuffer->getState());
                builder.read(data.src);
                builder.writeRenderTarget(data.dst, false);
            },
            [](const OutData&, rgExecutionContext&, d3d12CommandList&) {});

        struct HandoffData { renderer::rgResourceHandle target; };
        graph.addPass<HandoffData>("Output_Handoff",
            [&](rgBuilder& builder, HandoffData& data) {
                data.target = builder.getTexture("BackBuffer");
                builder.setShaderResourceState(data.target);
            },
            [](const HandoffData&, rgExecutionContext&, d3d12CommandList&) {});
    }

    void declareDeferredFrame(renderGraph& graph, const DeferredFrameDecl& frame) {
        declareGeometry(graph, frame);
        declareLighting(graph, frame);
        declareTaa(graph, frame);
        declareOutput(graph, frame);
    }

    class ViewportResizeTest : public test_gpu::HeadlessGraphicsTest {
    protected:
        renderGraph graph;

        rhi::gpuTexture sceneTarget;
        rhi::gpuTexture depthTarget;

        uint32_t currentWidth = 0;
        uint32_t currentHeight = 0;
        uint32_t frameIndex = 0;
        uint64_t frameFence[kFrameCount] = {};

        void SetUp() override {
            test_gpu::HeadlessGraphicsTest::SetUp();
            if (::testing::Test::IsSkipped()) return;

            graph.initialize(&targets);
            resizeViewport(1280, 720);
        }

        void TearDown() override {
            if (gpu.isAvailable()) {
                queue.flush();
                graph.clear();
                sceneTarget.destroy();
                depthTarget.destroy();
            }
            test_gpu::HeadlessGraphicsTest::TearDown();
        }

        void resizeViewport(uint32_t width, uint32_t height) {
            if (width == 0 || height == 0) return;
            if (currentWidth == width && currentHeight == height) return;

            queue.flush();
            sceneTarget.destroy();

            graph.clear();
            targets.retireAllTransients();

            D3D12_CLEAR_VALUE clearValue = {};
            clearValue.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            clearValue.Color[3] = 1.0f;

            ASSERT_TRUE(sceneTarget.createTexture2DWithViews(
                gpu.device.Get(), gpu.allocator.Get(), &registry, &rtvHeap,
                width, height, DXGI_FORMAT_R8G8B8A8_UNORM,
                 false,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                &clearValue));
            sceneTarget.setName("EditorSceneTarget");

            depthTarget.destroy();
            ASSERT_TRUE(depthTarget.createDepthWithViews(
                gpu.device.Get(), gpu.allocator.Get(), &dsvHeap,
                width, height, DXGI_FORMAT_D32_FLOAT));
            depthTarget.setName("MainDepth");

            currentWidth = width;
            currentHeight = height;
        }

        void renderOneFrame() {
            queue.waitForFence(frameFence[frameIndex]);
            commandList.reset(frameIndex);

            DeferredFrameDecl frame;
            frame.width = currentWidth;
            frame.height = currentHeight;
            frame.frameIndex = frameIndex;
            frame.frameCount = kFrameCount;
            frame.backBuffer = &sceneTarget;
            frame.depth = &depthTarget;

            declareDeferredFrame(graph, frame);
            ASSERT_TRUE(graph.compile()) << "the graph could not allocate this frame's transients";
            graph.execute(&commandList);
            graph.clear();

            commandList.close();
            queue.executeCommandList(&commandList);
            frameFence[frameIndex] = queue.signal();

            targets.endFrame();

            frameIndex = (frameIndex + 1) % kFrameCount;
        }

        void renderFrames(uint32_t count) {
            for (uint32_t i = 0; i < count; ++i) renderOneFrame();
        }

        uint32_t settledRtvs() {
            queue.flush();
            targets.retireAllTransients();
            targets.flushRetired( true);
            return liveRtvs();
        }
    };

    TEST_F(ViewportResizeTest, SteadyStateReusesEveryTarget) {
        renderFrames(4);
        const uint32_t afterWarmup = liveRtvs();

        renderFrames(120);

        EXPECT_EQ(liveRtvs(), afterWarmup)
            << "the pool minted new targets while the viewport size never changed";
        EXPECT_LE(afterWarmup, rtvCapacity);
    }

    TEST_F(ViewportResizeTest, DraggingTheViewportDoesNotLeakDescriptors) {
        resizeViewport(800, 600);
        renderFrames(4);

        const uint32_t baseline = settledRtvs();
        renderFrames(2);

        constexpr uint32_t kSteps = 120;
        uint32_t peak = 0;

        for (uint32_t step = 1; step <= kSteps; ++step) {
            const float t = static_cast<float>(step) / static_cast<float>(kSteps);
            const uint32_t width  = 800 + static_cast<uint32_t>((1920 - 800) * t);
            const uint32_t height = 600 + static_cast<uint32_t>((1080 - 600) * t);

            resizeViewport(width, height);
            renderOneFrame();

            peak = std::max(peak, liveRtvs());

            ASSERT_LE(liveRtvs(), rtvCapacity)
                << "RTV heap overflowed at step " << step
                << " (" << width << "x" << height << ")";
        }

        EXPECT_EQ(currentWidth, 1920u);
        EXPECT_EQ(currentHeight, 1080u);

        EXPECT_EQ(settledRtvs(), baseline)
            << "descriptors survived the drag: " << settledRtvs()
            << " live, expected " << baseline << " (peak during the drag was " << peak << ")";
    }

    TEST_F(ViewportResizeTest, OscillatingDragStaysWithinTheHeap) {
        resizeViewport(1280, 720);
        renderFrames(4);
        const uint32_t baseline = settledRtvs();

        for (uint32_t sweep = 0; sweep < 6; ++sweep) {
            for (uint32_t step = 0; step < 24; ++step) {
                const uint32_t width  = 960 + step * 40;
                const uint32_t height = 540 + step * 22;
                resizeViewport(width, height);
                renderOneFrame();
                ASSERT_LE(liveRtvs(), rtvCapacity) << "overflow growing, sweep " << sweep;
            }
            for (uint32_t step = 24; step > 0; --step) {
                const uint32_t width  = 960 + (step - 1) * 40;
                const uint32_t height = 540 + (step - 1) * 22;
                resizeViewport(width, height);
                renderOneFrame();
                ASSERT_LE(liveRtvs(), rtvCapacity) << "overflow shrinking, sweep " << sweep;
            }
        }

        resizeViewport(1280, 720);
        renderFrames(4);
        EXPECT_EQ(settledRtvs(), baseline);
    }

    TEST_F(ViewportResizeTest, RandomResizeStormNeverExhaustsTheHeap) {
        std::mt19937 rng(20260812u);
        std::uniform_int_distribution<uint32_t> widths(320, 2560);
        std::uniform_int_distribution<uint32_t> heights(240, 1440);

        for (uint32_t frame = 0; frame < 400; ++frame) {
            resizeViewport(widths(rng), heights(rng));
            renderOneFrame();
            ASSERT_LE(liveRtvs(), rtvCapacity) << "RTV heap overflowed on frame " << frame;
        }

        EXPECT_LE(targets.getPooledTextureCount(), size_t{ 32 })
            << "the pool grew without bound under a resize storm";
    }

    TEST_F(ViewportResizeTest, PersistentHistoryIsRebuiltNotAccumulated) {
        renderFrames(4);
        const size_t pooledAfterWarmup = targets.getPooledTextureCount();

        for (uint32_t step = 0; step < 20; ++step) {
            resizeViewport(640 + step * 64, 480 + step * 36);
            renderFrames(2);
        }

        queue.flush();
        targets.retireAllTransients();
        targets.flushRetired( true);

        EXPECT_LE(targets.getPooledTextureCount(), pooledAfterWarmup)
            << "persistent targets accumulated across resolution changes";
        EXPECT_EQ(targets.getRetiredCount(), size_t{ 0 });
    }

    TEST_F(ViewportResizeTest, RetiredResourcesAreReleasedOnceTheGpuIsDone) {
        renderFrames(4);

        resizeViewport(1600, 900);
        renderOneFrame();

        targets.flushRetired( true);
        EXPECT_EQ(targets.getRetiredCount(), size_t{ 0 })
            << "the retirement queue did not drain after the GPU caught up";
    }

    using PersistentBufferTest = test_gpu::HeadlessGraphicsTest;

    TEST_F(PersistentBufferTest, SameSizeReturnsTheSameBuffer) {
        const renderer::bufferDesc desc = renderer::bufferDesc::structured(1024, 16, true, false);

        rhi::gpuBuffer* first  = targets.getPersistentBuffer(desc, "TestPool");
        rhi::gpuBuffer* second = targets.getPersistentBuffer(desc, "TestPool");

        ASSERT_NE(first, nullptr);
        EXPECT_EQ(first, second) << "an unchanged persistent buffer was rebuilt";
    }

    TEST_F(PersistentBufferTest, ADifferentSizeUnderTheSameNameIsRebuilt) {
        const renderer::bufferDesc modest = renderer::bufferDesc::structured(1024, 16, true, false);
        const renderer::bufferDesc large  = renderer::bufferDesc::structured(4096, 16, true, false);

        rhi::gpuBuffer* first = targets.getPersistentBuffer(modest, "TestPool");
        ASSERT_NE(first, nullptr);
        const size_t pooledAfterFirst = targets.getPooledBufferCount();

        rhi::gpuBuffer* grown = targets.getPersistentBuffer(large, "TestPool");
        ASSERT_NE(grown, nullptr);

        EXPECT_NE(grown, first) << "the old buffer came back for a request four times its size";
        EXPECT_EQ(grown->getSize(), large.numElements * large.elementStride);

        EXPECT_EQ(targets.getPooledBufferCount(), pooledAfterFirst)
            << "the rebuild added an entry instead of replacing one";

        targets.flushRetired( true);
        EXPECT_EQ(targets.getRetiredCount(), size_t{ 0 });
    }

    using DescriptorPoolTest = test_gpu::HeadlessGraphicsTest;

    TEST_F(DescriptorPoolTest, AllocateAndFreeBalance) {
        const uint32_t before = rtvHeap.getLiveCount();

        std::vector<rhi::descriptorHandle> handles;
        for (uint32_t i = 0; i < 8; ++i) handles.push_back(rtvHeap.allocate());

        EXPECT_EQ(rtvHeap.getLiveCount(), before + 8);

        for (const auto& handle : handles) rtvHeap.free(handle);
        EXPECT_EQ(rtvHeap.getLiveCount(), before);
        EXPECT_EQ(rtvHeap.getFreeCount() + rtvHeap.getLiveCount(), rtvHeap.getCapacity());
    }

    TEST_F(DescriptorPoolTest, DoubleFreeIsRefused) {
        const rhi::descriptorHandle handle = rtvHeap.allocate();
        const uint32_t live = rtvHeap.getLiveCount();

        rtvHeap.free(handle);
        rtvHeap.free(handle);

        EXPECT_EQ(rtvHeap.getLiveCount(), live - 1);

        const rhi::descriptorHandle first  = rtvHeap.allocate();
        const rhi::descriptorHandle second = rtvHeap.allocate();
        EXPECT_NE(first.index, second.index) << "the same slot was handed out twice";

        rtvHeap.free(first);
        rtvHeap.free(second);
    }

    TEST_F(DescriptorPoolTest, ExhaustionIsReportedRatherThanSilent) {
        std::vector<rhi::descriptorHandle> handles;
        while (rtvHeap.getFreeCount() > 0) handles.push_back(rtvHeap.allocate());

        EXPECT_THROW(rtvHeap.allocate(), std::runtime_error);
        EXPECT_EQ(rtvHeap.getPeakLiveCount(), rtvHeap.getCapacity());

        for (const auto& handle : handles) rtvHeap.free(handle);
    }

    using ImportedResourceTest = test_gpu::HeadlessGraphicsTest;

    TEST_F(ImportedResourceTest, AnImportedBufferKeepsItsUavIndex) {
        const renderer::bufferDesc desc = renderer::bufferDesc::structured(1024, 4, true, false);

        rhi::gpuBuffer* buffer = targets.getPersistentBuffer(desc, "ImportedTestBuffer");
        ASSERT_NE(buffer, nullptr);
        ASSERT_TRUE(buffer->getUav().isValid()) << "the fixture buffer has no UAV to look up";

        renderGraph graph;
        graph.initialize(&targets);

        struct ImportData { renderer::rgResourceHandle imported; };

        uint32_t seenIndex = rhi::bindlessIndex::InvalidIndex;
        bool     foundByName = false;

        graph.addPass<ImportData>("ImportedBuffer_Pass",
            [&](rgBuilder& builder, ImportData& data) {
                data.imported = builder.importResource("ImportedTestBuffer", buffer, buffer->getState());
                builder.writeCompute(data.imported);

                try {
                    builder.getBuffer("ImportedTestBuffer");
                    foundByName = true;
                } catch (const std::runtime_error&) {
                    foundByName = false;
                }
            },
            [&](const ImportData& data, rgExecutionContext& rgCtx, d3d12CommandList&) {
                seenIndex = rgCtx.getUavIndex(data.imported);
            });

        ASSERT_TRUE(graph.compile());

        commandList.reset(0);
        graph.execute(&commandList);
        commandList.close();
        queue.executeCommandList(&commandList);
        queue.flush();
        graph.clear();

        EXPECT_EQ(seenIndex, buffer->getUav().index)
            << "getUavIndex() did not take the buffer branch for an imported buffer";
        EXPECT_TRUE(foundByName)
            << "getBuffer() could not find an imported buffer by name";
    }
}
