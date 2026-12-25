# ============================================================================
# Source manifest, grouped by build target.
#
# The layering is enforced by the targets in the root CMakeLists.txt:
#
#     engine_core  <-  engine_rhi  <-  engine_compute  <-  engine_renderer
#                   \                                   /
#                    <-  engine_physics  --------------
#
# Each variable below feeds exactly one target. Adding a file to the wrong group
# is how the old monolith accumulated cycles, so keep the following rules:
#   * engine_core must not include rhi/, renderer/, compute/, physics/ or assets/ headers.
#   * engine_rhi must not include renderer/, compute/, physics/, assets/ or scene/ headers.
#   * engine_compute must not include renderer/, physics/ or assets/ headers.
#   * engine_physics must not include rhi/, compute/, renderer/ or assets/ headers.
# ============================================================================

# --- ROOT (Main Entry) ---
set(SOURCE_ROOT
    src/main.cpp
)

# ============================================================================
# ENGINE_CORE -- foundation. No DirectX device code, no CUDA driver calls.
# Note: scene/components.h and scene/simComponents.h embed a
# D3D12_VERTEX_BUFFER_VIEW and a CUdeviceptr respectively, so this target needs
# the d3d12 and CUDA *headers* even though it links neither. Replacing those two
# fields with PODs would let engine_core drop both include paths.
# ============================================================================
set(SOURCE_CORE
    src/core/logger.h src/core/logger.cpp
    src/core/window.h src/core/window.cpp
    # The frame profiler's STORE: lanes, a 120-frame ring and the RAII CPU scope.
    # Device-free, so it lives here and the two GPU halves (CUDA events in
    # engine_compute, D3D12 timestamps in engine_rhi) push their results back into
    # it rather than each keeping a ring of its own.
    src/core/profiler.h src/core/profiler.cpp
    src/core/engineContext.h
    src/core/debugVariable.h src/core/debugRegistry.h src/core/debugRegistry.cpp
    # Settings with the lifetime of the INSTALLATION rather than of the scene:
    # how much VRAM this card's geometry-cache pool may take. See the header for
    # why that is not the scene's meshCacheBudgetMB and not a DebugVariable.
    src/core/engineConfig.h src/core/engineConfig.cpp
    src/core/asyncProgress.h
    src/core/hash.h
    # Cross-layer contracts and interfaces (the seams between targets)
    src/core/renderContracts.h
    # The CUDA/D3D12 frame handshake's value schedule. Header-only and device-free so the
    # test binary can assert the parity split without a card.
    src/core/frameSync.h
    # The screen-space visibility feedback's wire format, mirrored in
    # src/shaders/pageid_feedback.hlsl. Header-only and device-free, so the test
    # binary can assert the packing without a GPU.
    src/core/pageIdFeedback.h
    src/core/shaderContracts.h
    src/core/graphicsSettings.h
    src/core/iAssetSource.h
    src/core/iRenderer.h
)

# ECS data shared by engine_compute and engine_renderer.
#
# sceneComponents.h / sceneSerializer.* are the authored half of that data -- the
# part a .scene file holds. They sit here rather than in SOURCE_SCENE_RUNTIME
# because they depend on nothing above engine_core: the serialiser writes PODs
# and never touches the GPU, the asset system or the editor.
set(SOURCE_SCENE_DATA
    src/scene/camera.h src/scene/transform.h
    src/scene/components.h
    src/scene/simComponents.h
    src/scene/sceneComponents.h
    src/scene/uuid.h src/scene/uuid.cpp
    src/scene/sceneSerializer.h src/scene/sceneSerializer.cpp
)

set(SOURCE_INPUT
    src/input/inputManager.h
)

# GPU/CPU struct contracts consumed by both engine_core and engine_compute.
set(SOURCE_COMPUTE_CONTRACTS
    src/compute/contracts/simContracts.h
)

set(ENGINE_CORE_SOURCES
    ${SOURCE_CORE}
    ${SOURCE_SCENE_DATA}
    ${SOURCE_INPUT}
    ${SOURCE_COMPUTE_CONTRACTS}
)

# ============================================================================
# ENGINE_PHYSICS -- rigid body simulation. Owns Jolt Physics.
#
# Jolt is linked PRIVATE (see the root CMakeLists), which is what keeps its
# /arch:AVX2 flag and its PUBLIC defines out of the rest of the engine. That
# only holds as long as no public header of this target includes a Jolt header:
#   * physicsTypes.h and physicsEngine.h are Jolt-free and are the public API.
#   * planetGravity.h derives from JPH::PhysicsStepListener and is INTERNAL --
#     it may only be included from src/physics/*.cpp.
# ============================================================================
set(ENGINE_PHYSICS_SOURCES
    src/physics/physicsTypes.h
    src/physics/physicsEngine.h src/physics/physicsEngine.cpp
    src/physics/physicsInternal.h
    src/physics/planetGravity.h src/physics/planetGravity.cpp
    src/physics/voxelCollisionBridge.h src/physics/voxelCollisionBridge.cpp
    src/physics/characterController.h src/physics/characterController.cpp
)

# ============================================================================
# ENGINE_RHI -- Render Hardware Interface. Owns d3d12 and D3D12MemoryAllocator.
# ============================================================================
set(SOURCE_RHI_DEVICE
    src/rhi/device/displayManager.h src/rhi/device/displayManager.cpp
    # The GPU Graphics lane: a timestamp query heap per in-flight frame, resolved
    # into a readback buffer and mapped only once the queue's fence has passed it.
    # Correlated to the CPU clock through GetClockCalibration, which is what puts
    # the GPU bars underneath the CPU scopes that submitted them.
    src/rhi/device/gpuTimestampProfiler.h src/rhi/device/gpuTimestampProfiler.cpp
    src/rhi/device/graphicsDevice.h src/rhi/device/graphicsDevice.cpp
    src/rhi/device/d3d12CommandQueue.h src/rhi/device/d3d12CommandQueue.cpp
    src/rhi/device/d3d12CommandList.h src/rhi/device/d3d12CommandList.cpp
)

set(SOURCE_RHI_MEMORY
    src/rhi/memory/poolDescriptorAllocator.h src/rhi/memory/poolDescriptorAllocator.cpp
    src/rhi/memory/linearDescriptorAllocator.h src/rhi/memory/linearDescriptorAllocator.cpp
    src/rhi/memory/dynamicBufferManager.h src/rhi/memory/dynamicBufferManager.cpp
    src/rhi/memory/stagingManager.h src/rhi/memory/stagingManager.cpp
    src/rhi/memory/bindlessRegistry.h src/rhi/memory/bindlessRegistry.cpp
    # Moved down from renderer/: this is a GPU resource allocator, and keeping it
    # in the renderer layer forced engine_compute to depend on engine_renderer.
    src/rhi/memory/renderTargetManager.h src/rhi/memory/renderTargetManager.cpp
    src/rhi/memory/textureDesc.h src/rhi/memory/bufferDesc.h
)

set(SOURCE_RHI_PIPELINE
    src/rhi/pipeline/shaderSystem.h src/rhi/pipeline/shaderSystem.cpp
    src/rhi/pipeline/psoSystem.h src/rhi/pipeline/psoSystem.cpp
    src/rhi/pipeline/rootSignatureBuilder.h src/rhi/pipeline/rootSignatureBuilder.cpp
    src/rhi/pipeline/commandSignatureBuilder.h src/rhi/pipeline/commandSignatureBuilder.cpp
    src/rhi/pipeline/shaderReflector.h src/rhi/pipeline/shaderReflector.cpp
    src/rhi/pipeline/pipelineManager.h src/rhi/pipeline/pipelineManager.cpp
)

set(SOURCE_RHI_RESOURCES
    src/rhi/resources/gpuResource.h src/rhi/resources/gpuResource.cpp
    src/rhi/resources/gpuTexture.h src/rhi/resources/gpuTexture.cpp
)

set(ENGINE_RHI_SOURCES
    src/rhi/dxHelper.h
    ${SOURCE_RHI_DEVICE}
    ${SOURCE_RHI_MEMORY}
    ${SOURCE_RHI_PIPELINE}
    ${SOURCE_RHI_RESOURCES}
)

# ============================================================================
# ENGINE_COMPUTE -- CUDA and GPGPU. Owns the CUDA driver API.
# ============================================================================
set(SOURCE_COMPUTE_CORE
    src/compute/cudaHelper.h
    src/compute/cudaManager.h src/compute/cudaManager.cpp
    src/compute/simulationEngine.h src/compute/simulationEngine.cpp
)

set(SOURCE_COMPUTE_GRAPH
    src/compute/graph/simGraph.h
    src/compute/graph/iSimNode.h
    src/compute/graph/nodes/CompactionNode.h
    src/compute/graph/nodes/EmitterNode.h
    src/compute/graph/nodes/ExtractionNode.h
    src/compute/graph/nodes/KinematicsNode.h
    src/compute/graph/nodes/CollisionNode.h
    src/compute/graph/nodes/ErosionNode.h
    src/compute/graph/nodes/ErosionEmitterNode.h
    src/compute/graph/nodes/ThermalErosionNode.h
    src/compute/graph/nodes/MarchingCubesNode.h
)

set(SOURCE_COMPUTE_MEMORY
    src/compute/memory/vramBudgetManager.h src/compute/memory/vramBudgetManager.cpp
    src/compute/memory/meshBlockAllocator.h src/compute/memory/meshBlockAllocator.cpp
    # The eviction POLICY, split from the cache that carries it out so the
    # decision can be exercised without a device. See the header.
    src/compute/memory/meshBudget.h src/compute/memory/meshBudget.cpp
    # One contiguous region of uniform 32 KiB pages behind ALL eleven cascades:
    # every page fits every request, so the density half cannot externally
    # fragment. adopt() takes a null base, so the free list tests without a card.
    src/compute/memory/unifiedPagePool.h src/compute/memory/unifiedPagePool.cpp
)

set(SOURCE_COMPUTE_SVO
    src/compute/svo/svoManager.h src/compute/svo/svoManager.cpp
    src/compute/svo/voxelizer.h src/compute/svo/voxelizer.cpp
    src/compute/svo/voxelizeContracts.h
    src/compute/svo/mcContracts.h
    src/compute/svo/voxelRenderManager.h src/compute/svo/voxelRenderManager.cpp
    # Draw resolution over cached geometry -- LOD selection, coarsening
    # fallbacks, plugs, cross-fades and hole accounting. Storage-agnostic and
    # device-free: it holds runs, not device pointers.
    src/compute/svo/meshResolution.h src/compute/svo/meshResolution.cpp
    src/compute/svo/geometryTrace.h src/compute/svo/geometryTrace.cpp
    # The transient density arena's bookkeeping: who holds a slot, who has
    # written to it, and which ones may be taken away. No CUDA, deliberately --
    # the residency policy is the provable half and its test must not need a GPU.
    src/compute/svo/densityArena.h src/compute/svo/densityArena.cpp
    # The addressing algebra for uniform 32^3 pages covering 1/8/64 chunks --
    # the piece of the coarse-page migration every consumer has to agree about.
    # Device-free and, as of shift 18, called by nothing yet; see its header.
    src/compute/svo/coarsePageSpace.h src/compute/svo/coarsePageSpace.cpp
    src/compute/svo/coarsePager.h src/compute/svo/coarsePager.cpp
    # Who holds a page of the unified pool and who loses one when it runs out:
    # priority, never recency, and a victim never coarser than its requester.
    # Device-free -- the residency decision is the provable half.
    src/compute/svo/cascadeBudgetCoordinator.h src/compute/svo/cascadeBudgetCoordinator.cpp
    # One per cascade: the only thing that stamps a page table when the global
    # ledger takes a page away. Without it an evicted entry keeps pointing at a
    # page that has already been handed to somebody else.
    src/compute/svo/cascadePageOwner.h src/compute/svo/cascadePageOwner.cpp
    # The one entry point both pagers allocate through: pool + coordinator + one
    # page-table owner per cascade, and the pin ledger for the cascades that have
    # no arena of their own. Owns no memory; wires the pieces above together.
    src/compute/svo/globalPageManager.h src/compute/svo/globalPageManager.cpp
    # The adapter that makes the coordinator LOD0's residency master. The arena
    # slot index IS the pool page index now -- the two spaces this file used to
    # keep apart were merged when the coordinator was handed the real pool, and
    # the arena is sized to span it. It vetoes eviction on the arena's behalf,
    # supplies LOD0's pins, and unbinds the mirror when a revoke lands.
    src/compute/svo/coordinatorResidency.h src/compute/svo/coordinatorResidency.cpp
    # The geometry half: two linear buffers plus a scratch, compaction instead of
    # a free list, and an indirection table so a handle survives the compaction.
    src/compute/svo/pingPongMeshCache.h src/compute/svo/pingPongMeshCache.cpp
    # Raw voxel sculpting on private scratch: allocates no page, evicts nothing,
    # and injects into whatever is already resident. Header only until the ABM's
    # read path lands -- see ARCHITECTURE_ROADMAP.md.
    src/compute/svo/autonomousBrushManager.h
    # The 4x4x4 unit the codec batches in, at every cascade, plus the key that
    # tells one cascade's sectors from another's. Device-free: this is the
    # arithmetic whose failure mode is geometry in a cell nobody authored.
    src/compute/svo/sectorSpace.h src/compute/svo/sectorSpace.cpp
    # The L2 warm cache: pooled, budgeted, compressed density that may be
    # FORGOTTEN. Device-free -- the bytes arrive from a readback and leave on
    # their way to an upload, so which entry gets dropped is decidable with no
    # card at all, and a wrong answer there re-derives a chunk silently.
    src/compute/svo/bitstreamArena.h src/compute/svo/bitstreamArena.cpp
    # ...and the routing over it, because the pager has ONE store slot and the
    # save format already occupies it whenever packet streaming is on. Installing
    # the cache without this DISPLACES the save.
    src/compute/svo/tieredBitstreamStore.h src/compute/svo/tieredBitstreamStore.cpp
    # L2's schema over that pool: one entry per (cascade, 4x4x4 sector), spliced
    # by packetContainer so a partial sector accumulates instead of replacing.
    # Device-free for the same reason everything around it is.
    src/compute/svo/sectorBitstreamStore.h src/compute/svo/sectorBitstreamStore.cpp
    # ...and the device half of the batch: 64 pages gathered into one encode, and
    # one container scattered back into 64 pages. The encoder is single-flight
    # (design.md R4) and shared; the decoder is per-caller, deliberately.
    src/compute/svo/sectorCodec.h src/compute/svo/sectorCodec.cpp
    # ...and where the COMPRESSED container lives between the disk and that decode: a VRAM
    # ring the decoder reads its input from, so a sector faulted twice uploads once. It is
    # also the landing pad a DirectStorage read needs -- once bytes arrive by DMA there is
    # no host copy for anyone to rewrite, which is why the container trim moved onto the GPU
    # as a skip mask at the same time.
    src/compute/svo/gpuBitstreamCache.h src/compute/svo/gpuBitstreamCache.cpp
    # The "Voxelize Procedural Layer" pass: a CURSOR over a layer's footprint at
    # every cascade, a few chunks a tick, that writes CSG density and declares it
    # irreproducible. It compresses NOTHING itself -- ordinary arena pressure and
    # the sector batch do that, which is the whole point.
    # Device-free coordinate arithmetic for a bake: world box -> page box per
    # cascade, and the page-index <-> page-coordinate round trip. Its own file so
    # a GPU-less runner can walk whole grids through it -- the drift it exists to
    # prevent was a whole chunk row on the Y axis and shipped for four shifts.
    src/compute/svo/voxelizeFootprint.h src/compute/svo/voxelizeFootprint.cpp
    # The bake itself: synchronous, on its own scratch pool, evaluator, encoder
    # and stream. Reaches no global cache by construction.
    src/compute/svo/offlineVoxelizer.h src/compute/svo/offlineVoxelizer.cpp
    # ...and the worker thread that runs it while the editor stays live.
    src/compute/svo/voxelizeTask.h src/compute/svo/voxelizeTask.cpp

    # ── THE COMPOSITING PIPELINE ────────────────────────────────────────────
    # A voxelized layer owns its own bitstreams and its own unpack cache, and
    # the global density arena becomes composited OUTPUT rather than a store.
    # See densityCompositor.h for why that ordering is the whole design.
    src/compute/svo/voxelLayer.h src/compute/svo/voxelLayer.cpp
    src/compute/svo/voxelLayerCache.h src/compute/svo/voxelLayerCache.cpp
    src/compute/svo/voxelLayerFile.h src/compute/svo/voxelLayerFile.cpp
    # ...and the merge of a layer's LOCAL SVO into the GLOBAL page tables, which
    # is what stops a cold-loaded `.voxel` being invisible: an unstamped layer
    # leaves the table EMPTY, EMPTY means "there was never anything here", and
    # every reader of the tables treats the whole world as air. Also
    # holds rule 3's ancestor expansion and rule 4's walk up the tree, because
    # the two must agree about which group a chunk belongs to.
    src/compute/svo/svoLayerTopology.h src/compute/svo/svoLayerTopology.cpp
    src/compute/svo/densityCompositor.h src/compute/svo/densityCompositor.cpp
    # The only thing in the engine that writes density into a page: given a chunk
    # key it walks the source systems in composite order and produces that chunk
    # from scratch. One evaluation at a time -- CsgEvaluator holds one scratch
    # buffer and a second driver costs an illegal address.
    src/compute/svo/voxelGenerationSource.h src/compute/svo/voxelGenerationSource.cpp
    # Invalidation is global or it is not invalidation: one call kills a chunk in
    # the density page table, the L2 sector record, the geometry pool and the
    # resolution record, in the same act.
    src/compute/svo/chunkInvalidation.h src/compute/svo/chunkInvalidation.cpp
    # The arena's device half: decode a chunk's bitstream into its slot's page,
    # encode it back out on eviction, and flip the page table between the page
    # index and SVO_PAGE_COMPRESSED.
    src/compute/svo/densityPager.h src/compute/svo/densityPager.cpp
    # Where a victim is chosen, and the only place one is. The ledger holds the
    # pages and refuses to search; this plans against the same sorted queues the
    # geometry frame uses, so density pages and mesh vertices obey one law.
    # The four-phase frame. Device-free by construction: phase 1 builds the two
    # queues from the ledger and mutates nothing, phase 2 zips them into the
    # frame's one batch, and phases 3 and 4 drive a sink. It knows nothing about
    # CUDA, which is what makes the ordering laws provable against fakes.
    src/compute/svo/virtualGeometryFrame.h src/compute/svo/virtualGeometryFrame.cpp
    src/compute/svo/vistaManager.h src/compute/svo/vistaManager.cpp
    # What is DRAWN, decided top-down from the vista's own list rather than by
    # walking whatever the cache happens to hold. Device-free: it takes the shells
    # and a residency query and produces draw items and plug commands, so the
    # overlap and hole laws are provable against fakes.
    src/compute/svo/vistaRenderManager.h src/compute/svo/vistaRenderManager.cpp
    # Tool B's geometry half: a viewport pick unprojected into a world ray, and the
    # macro chunks it crosses in order. Device-free and cache-free ON PURPOSE -- a
    # picker that asked the renderer what is there would agree with the renderer by
    # construction, which is the one thing it must not do.
    src/compute/svo/svoRayPicker.h src/compute/svo/svoRayPicker.cpp
    # The machine the frame drives: the ledger and the sink over the real mesh
    # pool. One batch per frame, estimate and mesh chained on one stream inside
    # the tick, so nothing can supersede a batch mid-flight.
    src/compute/svo/virtualGeometryManager.h src/compute/svo/virtualGeometryManager.cpp
    src/compute/svo/meshBuilder.h src/compute/svo/meshBuilder.cpp
    src/compute/svo/rockModifier.h src/compute/svo/rockModifier.cpp
    src/compute/svo/rockContracts.h
    # The AST CSG tree's CPU half: the bounds algebra every prune is tested
    # against, and the service that owns parentage, ordering, the composed
    # global transforms and the dirty rects. No CUDA in either -- see the
    # headers for why that is load-bearing rather than incidental.
    src/compute/svo/csgBounds.h src/compute/svo/csgBounds.cpp
    src/compute/svo/csgTree.h src/compute/svo/csgTree.cpp
    # The ISA, and the per-chunk compiler that emits it. csgContracts.h is the
    # host half of a layout written twice -- keep it adjacent to
    # src/kernels/csg_eval.cu in review.
    src/compute/svo/csgContracts.h
    src/compute/svo/csgCompiler.h src/compute/svo/csgCompiler.cpp
    # The host-side shape contract: bounds, an SDF, and -- the new half -- a primitive's
    # ability to bound its own field over a box in closed form. A sphere can; a rock
    # cannot, and says so. NOT the evaluator: the field that reaches a voxel is
    # csg_eval.cu's, and this is a second description of the same shapes for culling.
    src/compute/svo/proceduralPrimitive.h src/compute/svo/proceduralPrimitive.cpp
    # ...and the index built over them, partitioned by the SVO's own cascade units rather
    # than by a free-floating BVH. Replaces a per-query union over the whole tree; see the
    # header for why conservatism, not speed, is the property that had to be preserved.
    src/compute/svo/csgSpatialIndex.h src/compute/svo/csgSpatialIndex.cpp
    # Compile -> dedupe -> one launch per distinct program. The replacement for
    # the old N-launch stamping loop.
    src/compute/svo/csgEvaluator.h src/compute/svo/csgEvaluator.cpp
    src/compute/svo/sphereContracts.h
    src/compute/svo/sphereModifier.h src/compute/svo/sphereModifier.cpp
    src/compute/svo/caveContracts.h
    src/compute/svo/caveModifier.h src/compute/svo/caveModifier.cpp
    src/compute/svo/terrainFootprint.h src/compute/svo/terrainFootprint.cpp
    src/compute/svo/canvasContracts.h
    src/compute/svo/terrainCanvas.h src/compute/svo/terrainCanvas.cpp
    src/compute/svo/rockModifierSystem.h src/compute/svo/rockModifierSystem.cpp
    src/compute/svo/voxelStreamer.h src/compute/svo/voxelStreamer.cpp
    # The one path off disk for a layer's compressed sector: a priority queue the render
    # path pulls on and the radial sweep pushes into. It replaced a distance test that
    # gated the whole tier, at LOD0 only.
)

set(SOURCE_COMPUTE_CUDA
    # The GPU Compute lane: CUDA event pairs measured against a per-frame origin
    # event and harvested with cuEventQuery only -- nothing in it can make the frame
    # loop wait on the device.
    src/compute/cuda/cudaGpuProfiler.h src/compute/cuda/cudaGpuProfiler.cpp
    src/compute/cuda/cudaScratchAllocator.h
    src/compute/cuda/cudaAlgorithm.h
    src/compute/cuda/pyramidBuilder.h src/compute/cuda/pyramidBuilder.cpp
    src/compute/cuda/voxelEncoder.h src/compute/cuda/voxelEncoder.cpp
    src/compute/cuda/voxelDecoder.h src/compute/cuda/voxelDecoder.cpp
    src/compute/cuda/voxelTranscoderToUint4.h src/compute/cuda/voxelTranscoderToUint4.cpp
)

set(SOURCE_COMPUTE_DEBUG
    src/compute/debug/dumpIntermediateBuffers.h
    src/compute/debug/dumpIntermediateBuffers.cpp
)

# The tiered streaming pipeline ("the waterfall"): Disk <-> RAM <-> VRAM over a
# macro-grid of packets. Layered strictly bottom-up -- packetSpace has no engine
# dependency at all, the store and the cache have no CUDA, and only
# vramPacketManager and waterfallStreamer touch the device. That ordering is
# what lets three of the four suites run on a machine with no GPU.
set(SOURCE_COMPUTE_STREAMING
    src/compute/streaming/packetSpace.h        src/compute/streaming/packetSpace.cpp
    src/compute/streaming/voxelPacket.h        src/compute/streaming/voxelPacket.cpp
    # The joint to the codec: pairs a container's chunks with destination pages.
    # Sits at this level because it needs the packet vocabulary and the codec's
    # wire format and nothing else -- notably no CUDA, so it is testable headless.
    src/compute/streaming/packetDecodePlan.h   src/compute/streaming/packetDecodePlan.cpp
    # The other joint to the codec, in the opposite direction: merges the
    # pager's one-chunk containers into a packet's container and splits them
    # back out. Byte manipulation over header/TOC/blocks with no decode, which
    # is what lets the pager keep encoding per chunk while the tiers keep
    # storing per packet. Device-free for the same reason as the plan.
    src/compute/streaming/packetContainer.h    src/compute/streaming/packetContainer.cpp
    src/compute/streaming/packetStore.h        src/compute/streaming/packetStore.cpp
    src/compute/streaming/packetIoThread.h     src/compute/streaming/packetIoThread.cpp
    src/compute/streaming/toroidalTable.h
    # The two sort keys the streaming queues are ranked by, and the UDC's sector
    # allocator. Both are device-free bookkeeping -- see test_sector_index_pool.
    src/compute/streaming/sectorStreamKeys.h
    src/compute/streaming/sectorIndexPool.h  src/compute/streaming/sectorIndexPool.cpp
    src/compute/streaming/streamingManager.h   src/compute/streaming/streamingManager.cpp
    src/compute/streaming/ramStagingCache.h    src/compute/streaming/ramStagingCache.cpp
    # DensityPager's IBitstreamStore, over the RAM tier. Sits above the cache
    # and below the coordinator, and is device-free because the splice it drives
    # is: it never decodes, so a GPU adds nothing but a reason not to test it.
    src/compute/streaming/waterfallBitstreamStore.h
    src/compute/streaming/waterfallBitstreamStore.cpp
    src/compute/streaming/vramPacketManager.h  src/compute/streaming/vramPacketManager.cpp
    src/compute/streaming/waterfallStreamer.h  src/compute/streaming/waterfallStreamer.cpp
)

set(ENGINE_COMPUTE_SOURCES
    ${SOURCE_COMPUTE_CORE}
    ${SOURCE_COMPUTE_GRAPH}
    ${SOURCE_COMPUTE_MEMORY}
    ${SOURCE_COMPUTE_SVO}
    ${SOURCE_COMPUTE_CUDA}
    ${SOURCE_COMPUTE_STREAMING}
    ${SOURCE_COMPUTE_DEBUG}
)

# ============================================================================
# ENGINE_RENDERER -- high-level pipeline, asset I/O, app composition root.
# ============================================================================
set(SOURCE_RENDERER_GRAPH
    src/renderer/graph/rgBuilder.h src/renderer/graph/rgHandle.h
    src/renderer/graph/renderGraph.h src/renderer/graph/renderGraph.cpp
)

set(SOURCE_RENDERER_PASSES
    src/renderer/passes/iRenderPass.h src/renderer/passes/iRenderPipeline.h
    src/renderer/passes/renderContext.h src/renderer/passes/hybridPipeline.h
    src/renderer/passes/geometryPass.h src/renderer/passes/geometryPass.cpp
    src/renderer/passes/standardPasses.h src/renderer/passes/standardPasses.cpp
    src/renderer/passes/indirectVoxelPass.h src/renderer/passes/indirectVoxelPass.cpp
    src/renderer/passes/pageIdFeedbackPass.h src/renderer/passes/pageIdFeedbackPass.cpp
    src/renderer/passes/worldPosProbePass.h src/renderer/passes/worldPosProbePass.cpp
    src/renderer/passes/gridPass.h src/renderer/passes/gridPass.cpp
    src/renderer/passes/cursorBoxPass.h src/renderer/passes/cursorBoxPass.cpp
    src/renderer/passes/debugBoxPass.h src/renderer/passes/debugBoxPass.cpp
    src/renderer/passes/debugViewPass.h src/renderer/passes/debugViewPass.cpp
)

set(SOURCE_RENDERER_CORE
    src/renderer/dx12Renderer.h src/renderer/dx12Renderer.cpp
    src/renderer/vertex.h
    src/renderer/materials/materialManager.h
)

set(SOURCE_ASSETS
    src/assets/assetManager.h src/assets/assetManager.cpp
    src/assets/systemAssetFactory.h src/assets/systemAssetFactory.cpp
    # The authored-material half of the asset system: reads .mat files and
    # resolves their texture URIs into the bindless indices MaterialData carries.
    src/assets/materialLibrary.h src/assets/materialLibrary.cpp
    # Recovers a MaterialAsset from a .gltf document, including the channel
    # routing the format fixes for its packed metallic-roughness map.
    src/assets/gltfMaterialImport.h src/assets/gltfMaterialImport.cpp
)

# Gameplay scene graph -- depends on engine_compute, so it cannot sit in engine_core.
set(SOURCE_SCENE_RUNTIME
    src/scene/iScene.h src/scene/scene.h
    src/scene/cameraController.h
)

# Application composition root. Wires every layer together, so it belongs to the
# topmost target rather than to engine_core.
set(SOURCE_APP
    src/core/engine.h src/core/engine.cpp
    src/core/particleSystemManager.h src/core/particleSystemManager.cpp
    src/core/debugUI.h
)

set(ENGINE_RENDERER_SOURCES
    ${SOURCE_RENDERER_GRAPH}
    ${SOURCE_RENDERER_PASSES}
    ${SOURCE_RENDERER_CORE}
    ${SOURCE_ASSETS}
    ${SOURCE_SCENE_RUNTIME}
    ${SOURCE_APP}
)

# ============================================================================
# TESTS
#
# reference/ holds the CPU golden models the GPU implementations are validated
# against -- they are the oracle, not helpers, and must stay free of GTest and of
# any engine header so a divergence cannot be explained by shared code.
# support/  holds shared fixtures and comparison helpers.
# suites/   holds the GTest runners.
# ============================================================================
set(TEST_REFERENCE
    tests/reference/cpu_voxel_codec_common.h
    tests/reference/cpu_voxel_encoder.h
    tests/reference/cpu_voxel_decoder.h
    tests/reference/cpu_voxel_transcoder.h
)

set(TEST_SUPPORT
    tests/support/test_utils.h
    tests/support/mc_test_scene.h
    tests/support/headless_gpu.h
    tests/support/z_fill.h
)

set(TEST_SUITES
    tests/suites/cuda_algo_tests.cpp
    tests/suites/test_end_to_end.cpp
    tests/suites/test_equivalence.cpp
    tests/suites/test_robustness.cpp
    tests/suites/test_volumetric_prep.cpp
    tests/suites/test_marching_cubes.cpp
    tests/suites/test_scene_identity.cpp
    tests/suites/test_vram_budget.cpp
    # Device-free: the page ledger and the pool under it. adopt(0, n) needs no
    # card, and these are the invariants whose failure is silent -- a double
    # release hands one page to two owners, and a holed MIP pyramid leaves a
    # page whose parent is missing for the ancestor walk to read straight past.
    tests/suites/test_cascade_budget_coordinator.cpp
    # Device-free: the eviction ORDER, now that it belongs to the planner rather
    # than to a search inside the ledger. Fine before coarse, coldest first, never
    # a page the plan needs, never a parent with resident children.
    tests/suites/test_page_residency_planner.cpp
    # Device-free: the four-phase frame against fakes. The ordering laws the
    # whole migration rests on, asserted before any of the GPU halves move.
    tests/suites/test_virtual_geometry_frame.cpp
    # Device-free: the value schedule on the shared CUDA/D3D12 fence. Pure arithmetic,
    # but it is the arithmetic that decides whether the queue's Wait orders anything --
    # two parties signalling the same value makes every wait satisfiable by its own
    # previous signal.
    tests/suites/test_frame_sync.cpp
    tests/suites/test_vista_manager.cpp
    # Device-free: the two render modes over a fake cache. Mode B may never overlap
    # and may never hole; Mode A may hole, but only where it also commanded a plug.
    tests/suites/test_vista_render_manager.cpp
    # Device-free replay of a recorded headless run: the frame's queues are re-derived
    # from the trace and the draw walk is re-run against the recorded record table, so a
    # hole that needs a GPU and a camera route to appear is reproduced from a file.
    tests/suites/test_cache_replay.cpp
    # Device-free: Tool B's traversal. The picker is only worth anything if it is an
    # INDEPENDENT answer, so the DDA is asserted on its own terms -- contiguity, order,
    # no repeats, and the X-uniform grid pitch on the Y axis.
    tests/suites/test_svo_ray_picker.cpp
    tests/suites/test_iso_tile_layout.cpp
    # Device-free: what a density BYTE means. The quantisation is the only thing that
    # separates "the mesher failed" from "the surface is not in this box", so the band,
    # the isovalue and the strictly-greater test the mesher applies are pinned here.
    tests/suites/test_density_band.cpp
    # Device-free: the camera state's JSON round trip. A text format a person hand-edits,
    # so what is asserted is that a partial paste moves only what it names and that no
    # document can put a NaN or a singular frustum into the view matrix.
    tests/suites/test_camera_state.cpp
    tests/suites/test_mesh_cache_sizing.cpp
    tests/suites/test_mesh_cache.cpp
    # Needs CUDA *and* D3D12: the geometry pool's device paths. Every assertion
    # reads the indirection table off the device and then the vertices it points
    # at -- a compaction that mis-copies geometry while keeping the host mirror
    # tidy is the failure this class exists to prevent, and it cannot be seen
    # from the host side alone.
    tests/suites/test_ping_pong_mesh_cache.cpp
    tests/suites/test_rock_modifier.cpp
    tests/suites/test_csg_bounds.cpp
    tests/suites/test_csg_tree.cpp
    tests/suites/test_csg_compiler.cpp
    # Device-free: the SVO-aligned occupancy index and the primitive contract under it.
    # What is asserted is CONSERVATISM, not speed -- the traversal takes a false "empty"
    # as permission to stop descending and never asks again, so every claim here is of the
    # form "wherever it says nothing is, prove nothing is".
    tests/suites/test_csg_spatial_index.cpp
    # Device-free: what "Delete" takes with it. An orphaned operand is a ROOT,
    # and a root is composited -- which is the whole of the phantom bug.
    tests/suites/test_csg_deletion.cpp
    tests/suites/test_mesh_budget.cpp
    # HARD LOD PRIORITY: coverage is never surrendered while detail remains.
    # Device-free, and deliberately not the headless editor -- RULE A
    # visibility is near-empty on a static camera, which is the one thing
    # that makes the ranking untestable there.
    tests/suites/test_mesh_eviction_governor.cpp
    tests/suites/test_rock_kernel.cpp
    tests/suites/test_cave_kernel.cpp
    tests/suites/test_editor_rock_world.cpp
    tests/suites/test_editor_undo.cpp
    # Device-free: the viewport unprojection the sculpt brush marches along.
    # Moved out of EditorApp in shift 27; a wrong ray does not fail, it puts the
    # dab somewhere else.
    tests/suites/test_editor_camera_ray.cpp
    tests/suites/test_toroidal_cache_layout.cpp
    # Device-free: the UDC's O(1) sector index swap and the two 64-bit radix keys.
    # Index STABILITY is the claim -- a sector neither added nor evicted keeps its
    # slot, which is the mesher's whole spatial mapping and cannot be seen in a
    # picture: a swap that moves one extra sector still draws a plausible world.
    tests/suites/test_sector_index_pool.cpp
    tests/suites/test_vista_mip_guarantee.cpp
    tests/suites/test_viewport_resize.cpp
    # Device-free, and the only part of the geometry-cache profiler a machine
    # can check: that a cell's area really is its block's share of the pool.
    tests/suites/test_treemap_layout.cpp
    # Device-free: which registered voxel layers get unregistered, and the two
    # uuids a voxelize juggles. The reconcile is the only DELETE in the voxel
    # path driven by an absence rather than by a user action.
    tests/suites/test_voxel_layer_reconcile.cpp
    # Two halves in one file, and the split is the point. The first needs NO
    # DEVICE: the world-box -> page-box -> sector -> slot chain, walked
    # exhaustively, against the shipping world's ANISOTROPIC voxel sizes -- which
    # is where a whole-chunk-row Y drift lived for four shifts. The second needs
    # CUDA and proves the bake's bytes come back as the layer's own density, in
    # the chunk it was authored in, with the global arena untouched.
    tests/suites/test_offline_voxelizer.cpp
    # Needs CUDA: the codec's losslessness oracle. Bakes one layer TWICE -- once
    # Compressed, once Raw -- decodes both back to dense pages and compares them
    # byte for byte at EVERY cascade, with the destination poisoned first so that
    # "the decoder wrote air" and "the decoder wrote nothing" are different
    # answers. Both bakes run through VoxelizeTask rather than the synchronous
    # core, because the path that ships is the background one.
    tests/suites/test_voxelizer_compression.cpp
    # Needs CUDA: the VRAM bitstream ring, and the GPU skip mask that replaced the
    # CPU container trim. The mask half is only reachable HERE -- on every scene
    # measured, a sector fault takes all of its siblings, so `taken == occupancy`
    # and the engine's own fixtures never build a mask that skips anything. It
    # decodes a real baked sector twice, whole and then masked, and asserts both
    # that the kept chunks land by RANK and that no unnamed page is written at all.
    tests/suites/test_gpu_bitstream_cache.cpp
    tests/suites/test_toroidal_streaming.cpp
    # The cold-load fixed point, and the two walks of the cascade chain that
    # rules 3 and 4 make in opposite directions. The ancestor algebra half needs
    # no device; the stamp half does, because the thing under test is a REAL
    # bake's directory transcribed into a REAL page table. Its headline case
    # reads the tables before and after the stamp -- the before half is the bug.
    tests/suites/test_svo_layer_topology.cpp
    # Needs CUDA: rule 4's mesher plug. A chunk whose density is missing, meshed
    # from its resident coarse parent, and every vertex of the result inside the
    # missing chunk's own AABB -- which is the property a draw-side fallback
    # cannot have and is why that design was reverted. Also pins the depth bound,
    # whose absence shipped for one build as chunk-sized plates.
    tests/suites/test_mesher_plug.cpp
    tests/suites/test_mesher_batch.cpp
    # Device-free: the settings file the cache's pool sizes are read from, and
    # in particular that a missing or hand-broken one cannot produce a 0 MB pool.
    tests/suites/test_engine_config.cpp
    # Device-free: the frame profiler's ring, its depth bookkeeping and what it does
    # with a GPU result that comes back after its frame has been recycled. The picture
    # needs a window and the two GPU halves need a device, but everything they rest on
    # is decidable here -- and a wrong answer in any of it does not look wrong, it looks
    # like a finding about the engine.
    tests/suites/test_profiler.cpp
    # Device-free: the progress struct every async pass publishes into. Its whole
    # job is to be read by the render thread while a worker writes it, so the
    # suite runs a reader against a writer and asserts the reader never sees a
    # half-written status or a fraction outside [0,1] -- the two failures that
    # would show up as a flickering loading screen and nowhere else.
    tests/suites/test_async_progress.cpp
    tests/suites/test_page_id_feedback.cpp
    # Device-free: the two PageID DEBUG VIEWS. A debug view that is wrong does not
    # look wrong -- it looks like a finding -- and this is the only direct evidence
    # anywhere about what the paging feedback is asking for. Pins the no-page bound
    # (which shipped as a cascade count and reported the whole deep field as sky)
    # and parses the shader's palette against the C++ one the legend draws from.
    tests/suites/test_page_id_visualizer.cpp
    tests/suites/test_benchmarks.cpp
    # The waterfall, one suite per tier. See the file headers for which of them
    # need a device: only test_packet_vram.cpp does.
    # Device-free: the arena's residency policy, which is where an eviction bug
    # would destroy user data rather than merely cost a rebuild.
    tests/suites/test_density_arena.cpp
    tests/suites/test_coarse_page_space.cpp
    tests/suites/test_coarse_draw.cpp
    # Needs CUDA: the Zero-VRAM loop end to end -- encode, evict, decode, compare.
    tests/suites/test_density_pager.cpp
    # Half device-free (the L2 pool's block accounting and eviction priority),
    # half needing CUDA (the forced L1 -> L2 -> L1 round trip, which is the only
    # thing that can prove the compressor and the decompressor agree).
    tests/suites/test_bitstream_l2.cpp
    tests/suites/test_compositor.cpp
    tests/suites/test_voxel_layer_io.cpp
    # Device-free: the empty-space culling oracle. A bake destroys the primitives it
    # baked, so the AST alone cannot answer "could this box hold anything" once a layer
    # is frozen -- and answering it wrong culls the whole world.
    tests/suites/test_layer_occupancy.cpp
    tests/suites/test_sector_space.cpp
    tests/suites/test_packet_space.cpp
    # Device-free: merging the pager's one-chunk containers into a packet's, by
    # slot. The failure mode is a container that decodes perfectly into the
    # wrong cells of the world, so these assert the correspondence rather than
    # the round trip.
    tests/suites/test_packet_container.cpp
    tests/suites/test_packet_io.cpp
    tests/suites/test_packet_vram.cpp
    tests/suites/test_waterfall.cpp
    # Device-free: the pager's bitstream store spliced into the RAM tier.
    # The failure it guards is a chunk stored against the wrong SLOT, which
    # decodes perfectly into the wrong cell of the world.
    tests/suites/test_waterfall_store.cpp
)

# Editor translation units the test executable compiles into itself.
#
# There is no engine library holding these -- the editor is an executable, and
# the dependency rule says no engine target may include an editor header. A test
# binary is not an engine target, so it may, and compiling the three files the
# undo suite needs is cheaper and more honest than carving out a library for
# them.
#
# Deliberately not editorUndo.cpp: it is the only file in the undo stack that
# includes <imgui.h>, because it is the part that turns a widget's press and
# release into a transaction. That boundary needs a UI frame to exercise and is
# out of reach here; everything under it is what these three files hold.
set(TEST_EDITOR_SOURCES
    src/editor/editorScene.cpp
    src/editor/commands/commandHistory.cpp
    src/editor/commands/editorCommands.cpp
    # The treemap's geometry. The only headless-provable part of the profiler
    # panel: everything above it is a picture, and area proportionality is the
    # one claim that picture makes which a machine can check.
    src/editor/treemapLayout.cpp
    # The isometric tile view's projection, split off the picker panel for the
    # same reason: the picture cannot be checked without a window, but the claims
    # it makes -- a cascade is a height, cubes are spaced, near faces paint last --
    # are arithmetic, and they are asserted directly.
    src/editor/panels/isoTileLayout.cpp
    # The toroidal clipmap view's projection and slicing, split off its panel for the
    # same reason as isoTileLayout above. The picture needs a window; the claim it
    # makes -- that a cell at cascade L lands at (sectorEdge << L) chunks, so eleven
    # nested windows nest instead of coinciding -- is arithmetic, and dropping the
    # "<< L" produces a clipmap that looks entirely plausible and is wrong.
    src/editor/panels/toroidalCacheLayout.cpp
    # The voxel-layer reconcile's decision. Device-free, registry-free, and the
    # thing that decides whether a freshly voxelized layer is kept or collected
    # -- shift 24 lost a whole pass to it being fed a claim list built from the
    # wrong uuid. See src/editor/voxelLayerReconcile.h.
    src/editor/voxelLayerReconcile.cpp
    # The viewport camera. DirectXMath and nothing else -- no ImGui, no engine
    # header -- which is what lets the unprojection the sculpt brush depends on
    # be asserted directly rather than only through a running editor.
    src/editor/editorCamera.cpp
    # The camera pose as JSON. Same reason as editorCamera.cpp above: it is a text
    # format a person hand-edits and pastes between machines, so the round trip and
    # the tolerance of a partial document are asserted rather than eyeballed.
    src/editor/cameraState.cpp
)

set(TEST_SOURCES
    ${TEST_REFERENCE}
    ${TEST_SUPPORT}
    ${TEST_SUITES}
)

# --- KERNELS & SHADERS ---
set(CUDA_KERNELS
    "src/kernels/emitter.cu"
    "src/kernels/extract.cu"
    "src/kernels/kinematics.cu"
    "src/kernels/compact.cu"
    "src/kernels/collision.cu"
    "src/kernels/voxelize.cu"
    "src/kernels/mc.cu"
    "src/kernels/svo.cu"
    "src/kernels/render.cu"
    "src/kernels/pyramid.cu"
    "src/kernels/erosion.cu"
    "src/kernels/erosion_emitter.cu"
    "src/kernels/thermal_erosion.cu"
    "src/kernels/voxel_encoder.cu"
    "src/kernels/rock.cu"
    # The AST interpreter. Mirrors src/compute/svo/csgContracts.h -- keep the
    # two adjacent in review; nothing but the static_asserts stops them drifting.
    "src/kernels/csg_eval.cu"
    "src/kernels/sphere.cu"
    "src/kernels/cave.cu"
    "src/kernels/terrain_canvas.cu"
    # Blends one VoxelLayer's unpacked page into the global canvas page. Shares
    # density_csg.cuh's combine with csg_eval.cu, deliberately: voxelizing a
    # layer must not change what unioning it meant.
    "src/kernels/composite.cu"
)

set(HLSL_SHADER_SOURCES
    src/shaders/common.hlsli
    src/shaders/pbr.hlsl
    src/shaders/lighting.hlsl
    src/shaders/taa.hlsl
    src/shaders/postprocess.hlsl
    src/shaders/compute_tess.hlsl
    src/shaders/generate_mips.hlsl
    src/shaders/particles.hlsl
    src/shaders/voxel_shell.hlsl
    src/shaders/voxel_tile.hlsl
    src/shaders/grid.hlsl
    src/shaders/cursor_box.hlsl
    src/shaders/debug_boxes.hlsl
    src/shaders/editor_mesh.hlsl
    src/shaders/debug_view.hlsl
    src/shaders/pageid_feedback.hlsl
)

# Kept for tooling that still expects the aggregate list (e.g. SourceFilters).
set(ENGINE_SOURCES
    ${ENGINE_CORE_SOURCES}
    ${ENGINE_PHYSICS_SOURCES}
    ${ENGINE_RHI_SOURCES}
    ${ENGINE_COMPUTE_SOURCES}
    ${ENGINE_RENDERER_SOURCES}
)
