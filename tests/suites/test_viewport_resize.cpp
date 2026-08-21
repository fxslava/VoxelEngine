/**
 * @file test_viewport_resize.cpp
 * @brief Descriptor lifetime across internal viewport resizes.
 *
 * The bug these exist for: dragging the editor's Viewport splitter exhausted the
 * RTV descriptor heap in well under a second of dragging, and the overflow threw
 * from inside a render pass.
 *
 * The cause was not the resize path itself but the arithmetic that decided when
 * a pooled target could be reclaimed. renderTargetManager stamped every release
 * with graphicsDevice::getFrameIndex() -- the swap chain's *ring* index, 0, 1,
 * 0, 1 -- and then aged entries with `currentFrame - lastUsedFrame` over
 * unsigned values. Half those subtractions wrapped to ~1.8e19 and the other half
 * never reached the threshold, so a target released on the wrong parity was
 * never collected at all. Since acquire() matches by description, every new
 * viewport size orphaned a whole GBuffer generation, and each orphan held six
 * RTVs for the rest of the process's life.
 *
 * So these tests are written against the descriptor pool's occupancy rather than
 * against any particular reclamation policy. They assert what the user
 * experiences -- a drag that does not crash, and a heap that comes back to where
 * it started -- and they drive the real renderGraph, not a re-creation of it, so
 * a pass added to the pipeline later is covered by construction.
 *
 * They need a D3D12 device but no window: see tests/support/headless_gpu.h.
 */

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

    // ==========================================================================
    // ONE DEFERRED FRAME
    //
    // The transient set HybridPipeline and EditorPipeline actually declare, with
    // the same names, formats and clear values -- because acquire() matches on
    // exactly those, and a test that got a clear value wrong would be testing a
    // pool that never reuses anything.
    //
    // The pass bodies are empty. Nothing here is about what is drawn; it is
    // about which resources are asked for, when they are handed back, and how
    // long their descriptors stay occupied.
    // ==========================================================================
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

        // The editor's OutputTarget::Offscreen handoff: leave the target
        // readable instead of presentable, because the viewport samples it.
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

    // ==========================================================================
    // A DRIVER SHAPED LIKE EditorRenderer
    //
    // Same order, same rules: the graph is declared, compiled and executed; the
    // command list is closed and submitted; and only then does the pool end the
    // frame. Getting that order wrong is itself a bug the manager cannot defend
    // against -- the fence it retires against would not cover the list that
    // still references the resources -- so the driver models it rather than
    // paraphrasing it.
    // ==========================================================================
    class ViewportResizeTest : public test_gpu::HeadlessGraphicsTest {
    protected:
        renderGraph graph;

        // The offscreen target the Viewport panel samples, plus the depth buffer
        // graphicsDevice would own. Both are reallocated on a resize, exactly as
        // EditorRenderer::resizeSceneTarget() reallocates them.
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

        /// EditorRenderer::resizeSceneTarget(), reproduced call for call.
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
                /*createUAV*/ false,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                &clearValue));
            sceneTarget.setName("EditorSceneTarget");

            // graphicsDevice::setRenderResolution() rebuilds the shared depth
            // buffer here. Leaving it at the old size is a device removal the
            // moment it is bound alongside a correctly sized GBuffer.
            depthTarget.destroy();
            ASSERT_TRUE(depthTarget.createDepthWithViews(
                gpu.device.Get(), gpu.allocator.Get(), &dsvHeap,
                width, height, DXGI_FORMAT_D32_FLOAT));
            depthTarget.setName("MainDepth");

            currentWidth = width;
            currentHeight = height;
        }

        void renderOneFrame() {
            // Double buffered, so the frame two submissions ago has to be done
            // before its allocator is reused. This is what leaves real work in
            // flight -- a driver that flushed every frame would let every
            // retirement complete instantly and never exercise the deferred path.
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

        /// Occupancy once nothing is in flight and every retirement has drained.
        /// The number a leak test has to compare against: an assertion made
        /// while the pool is still holding a generation warm measures the
        /// retention policy, not a leak.
        uint32_t settledRtvs() {
            queue.flush();
            targets.retireAllTransients();
            targets.flushRetired(/*waitForGpu*/ true);
            return liveRtvs();
        }
    };

    // ==========================================================================

    TEST_F(ViewportResizeTest, SteadyStateReusesEveryTarget) {
        renderFrames(4);
        const uint32_t afterWarmup = liveRtvs();

        renderFrames(120);

        // Nothing new is asked for once the pool is warm: every target matches
        // by description and is handed straight back.
        EXPECT_EQ(liveRtvs(), afterWarmup)
            << "the pool minted new targets while the viewport size never changed";
        EXPECT_LE(afterWarmup, rtvCapacity);
    }

    // The mandated case, and the one that used to crash: the client area is
    // dragged from 800x600 up to 1920x1080 one frame at a time.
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

            // The assertion that matters. Before the fix this passed the heap's
            // capacity within a handful of steps and allocate() threw.
            ASSERT_LE(liveRtvs(), rtvCapacity)
                << "RTV heap overflowed at step " << step
                << " (" << width << "x" << height << ")";
        }

        EXPECT_EQ(currentWidth, 1920u);
        EXPECT_EQ(currentHeight, 1080u);

        // And back to where it started once the drag stops: 120 distinct sizes
        // passed through the pool and none of them is still holding descriptors.
        EXPECT_EQ(settledRtvs(), baseline)
            << "descriptors survived the drag: " << settledRtvs()
            << " live, expected " << baseline << " (peak during the drag was " << peak << ")";
    }

    // The same drag run backwards and forwards, which is what a user actually
    // does with a splitter. Sizes repeat, so this also checks the pool reuses a
    // generation it has already seen rather than minting another.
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

    // A deliberately hostile pattern: a new random size every frame for long
    // enough that any per-resize leak, however small, would run the heap dry.
    TEST_F(ViewportResizeTest, RandomResizeStormNeverExhaustsTheHeap) {
        std::mt19937 rng(20260812u);
        std::uniform_int_distribution<uint32_t> widths(320, 2560);
        std::uniform_int_distribution<uint32_t> heights(240, 1440);

        for (uint32_t frame = 0; frame < 400; ++frame) {
            resizeViewport(widths(rng), heights(rng));
            renderOneFrame();
            ASSERT_LE(liveRtvs(), rtvCapacity) << "RTV heap overflowed on frame " << frame;
        }

        // The pool is bounded, not merely non-throwing. Three generations is
        // what the retention policy allows to be alive at once.
        EXPECT_LE(targets.getPooledTextureCount(), size_t{ 32 })
            << "the pool grew without bound under a resize storm";
    }

    // Persistent targets take a different path: getPersistentTarget() matches by
    // name and rebuilds in place when the size no longer matches. The rebuild
    // must replace the entry rather than add one, and must not drop the old
    // texture's descriptors on the floor.
    TEST_F(ViewportResizeTest, PersistentHistoryIsRebuiltNotAccumulated) {
        renderFrames(4);
        const size_t pooledAfterWarmup = targets.getPooledTextureCount();

        for (uint32_t step = 0; step < 20; ++step) {
            resizeViewport(640 + step * 64, 480 + step * 36);
            renderFrames(2);
        }

        queue.flush();
        targets.retireAllTransients();
        targets.flushRetired(/*waitForGpu*/ true);

        // Two TAA histories exist at any resolution and only two ever should.
        EXPECT_LE(targets.getPooledTextureCount(), pooledAfterWarmup)
            << "persistent targets accumulated across resolution changes";
        EXPECT_EQ(targets.getRetiredCount(), size_t{ 0 });
    }

    // Retirement is fence-driven, so a resource released while the GPU is still
    // reading it must survive until the fence is passed -- and must actually be
    // destroyed once it is. Both halves, because a queue that never drains is
    // just a slower leak.
    TEST_F(ViewportResizeTest, RetiredResourcesAreReleasedOnceTheGpuIsDone) {
        renderFrames(4);

        resizeViewport(1600, 900);
        renderOneFrame();

        targets.flushRetired(/*waitForGpu*/ true);
        EXPECT_EQ(targets.getRetiredCount(), size_t{ 0 })
            << "the retirement queue did not drain after the GPU caught up";
    }

    // ==========================================================================
    // PERSISTENT BUFFERS ARE SIZED, NOT JUST NAMED
    //
    // getPersistentBuffer() used to match on the name ALONE and hand back
    // whatever it found, ignoring the description entirely. That was invisible
    // while every persistent buffer was created once at a size fixed in the
    // source -- and it stopped being invisible when the geometry cache's pools
    // became a user setting that can change at runtime.
    //
    // The failure it produces is not a stale size on screen. The caller imports
    // the returned buffer into CUDA for the number of bytes it ASKED for, so a
    // grown pool hands the driver a mapping past the end of the allocation and
    // the corruption lands wherever D3D12 happened to put the next resource.
    // ==========================================================================

    using PersistentBufferTest = test_gpu::HeadlessGraphicsTest;

    TEST_F(PersistentBufferTest, SameSizeReturnsTheSameBuffer) {
        const renderer::bufferDesc desc = renderer::bufferDesc::structured(1024, 16, true, false);

        rhi::gpuBuffer* first  = targets.getPersistentBuffer(desc, "TestPool");
        rhi::gpuBuffer* second = targets.getPersistentBuffer(desc, "TestPool");

        ASSERT_NE(first, nullptr);
        EXPECT_EQ(first, second) << "an unchanged persistent buffer was rebuilt";
    }

    TEST_F(PersistentBufferTest, ADifferentSizeUnderTheSameNameIsRebuilt) {
        // Not `small` -- rpcndr.h defines that as `char`, and the error it
        // produces names the type on the next line rather than this one.
        const renderer::bufferDesc modest = renderer::bufferDesc::structured(1024, 16, true, false);
        const renderer::bufferDesc large  = renderer::bufferDesc::structured(4096, 16, true, false);

        rhi::gpuBuffer* first = targets.getPersistentBuffer(modest, "TestPool");
        ASSERT_NE(first, nullptr);
        const size_t pooledAfterFirst = targets.getPooledBufferCount();

        rhi::gpuBuffer* grown = targets.getPersistentBuffer(large, "TestPool");
        ASSERT_NE(grown, nullptr);

        EXPECT_NE(grown, first) << "the old buffer came back for a request four times its size";
        EXPECT_EQ(grown->getSize(), large.numElements * large.elementStride);

        // Replaced in place, not added beside: a rebuild that appended would
        // leave the old entry to be matched by the NEXT lookup of this name,
        // which is the same bug with an extra step.
        EXPECT_EQ(targets.getPooledBufferCount(), pooledAfterFirst)
            << "the rebuild added an entry instead of replacing one";

        // And the old one is held against a fence rather than destroyed under a
        // command list that may still name it.
        targets.flushRetired(/*waitForGpu*/ true);
        EXPECT_EQ(targets.getRetiredCount(), size_t{ 0 });
    }

    // ==========================================================================
    // THE ALLOCATOR ITSELF
    // ==========================================================================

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

    // A double free used to push the same index onto the free list twice, so a
    // later pair of allocations handed one slot to two resources and the second
    // CreateRenderTargetView silently overwrote the first. Nothing reported an
    // error; the frame was simply wrong.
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

    // ==========================================================================
    // AN IMPORTED BUFFER IS A BUFFER, AND FOR A LONG TIME THE GRAPH SAID
    // OTHERWISE
    //
    // `VirtualResource::isBuffer` defaults to false and only createBuffer() ever
    // set it, so every resource arriving through importResource() was filed as a
    // texture. getSrvIndex()/getUavIndex() branch on that flag, so an imported
    // buffer took the texture branch: static_cast<gpuTexture*> applied to a
    // gpuBuffer, then getUav() on the result.
    //
    // ⚠️ THE FAILURE IS A TYPE CONFUSION AND NOT A BAD POINTER, WHICH IS WHY NO
    // NULL CHECK CAN STAND IN FOR THIS TEST. The pointer is valid, non-null and
    // the wrong type; the read comes back as `Access violation reading
    // 0xFFFFFFFFFFFFFFFF` from inside getUavIndex. Reproduced end to end as
    // exit code 0xC0000005 from `EditorApp --view-mode spikeholes`, and exit 0
    // with the classification restored.
    //
    // It stayed hidden because IndirectVoxelPass, the only importer of buffers
    // before the Spike view, reads its imports back through getResource() and
    // casts them itself -- so nothing had ever asked the graph for an imported
    // buffer's descriptor index.
    // ==========================================================================

    using ImportedResourceTest = test_gpu::HeadlessGraphicsTest;

    TEST_F(ImportedResourceTest, AnImportedBufferKeepsItsUavIndex) {
        const renderer::bufferDesc desc = renderer::bufferDesc::structured(1024, 4, true, false);

        rhi::gpuBuffer* buffer = targets.getPersistentBuffer(desc, "ImportedTestBuffer");
        ASSERT_NE(buffer, nullptr);
        ASSERT_TRUE(buffer->getUav().isValid()) << "the fixture buffer has no UAV to look up";

        renderGraph graph;
        graph.initialize(&targets);

        struct ImportData { renderer::rgResourceHandle imported; };

        // Sentinel rather than 0: 0 is a legitimate descriptor index, so a pass
        // body that never ran would otherwise pass this test.
        uint32_t seenIndex = rhi::bindlessIndex::InvalidIndex;
        bool     foundByName = false;

        graph.addPass<ImportData>("ImportedBuffer_Pass",
            [&](rgBuilder& builder, ImportData& data) {
                data.imported = builder.importResource("ImportedTestBuffer", buffer, buffer->getState());
                builder.writeCompute(data.imported);

                // The other consumer of the same flag. getBuffer() filters on
                // isBuffer, so a misfiled import is invisible to every pass that
                // looks its dependency up by name instead of importing it again.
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
