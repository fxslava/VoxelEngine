# --- ROOT (Main Entry) ---
set(SOURCE_ROOT
    src/main.cpp
)

# --- CORE LAYER (Foundation, System, Utils) ---
set(SOURCE_CORE
    src/core/logger.h src/core/logger.cpp
    src/core/debugUI.h
    src/core/window.h src/core/window.cpp
    src/core/engine.h src/core/engine.cpp
    src/core/engineContext.h
    src/core/debugVariable.h src/core/debugRegistry.h src/core/debugRegistry.cpp
    src/core/hash.h src/core/dxHelper.h src/core/iRenderer.h
    src/core/particleSystemManager.h src/core/particleSystemManager.cpp
)

# --- SCENE LAYER (Gameplay, ECS, Math) ---
set(SOURCE_SCENE
    src/scene/iScene.h src/scene/scene.h
    src/scene/camera.h src/scene/cameraController.h src/scene/transform.h
    src/scene/components.h
    src/scene/simComponents.h
)

# --- INPUT LAYER ---
set(SOURCE_INPUT
    src/input/inputManager.h
)

# --- ASSETS LAYER (I/O, Loaders, Registries) ---
set(SOURCE_ASSETS
    src/assets/assetManager.h src/assets/assetManager.cpp
    src/assets/systemAssetFactory.h src/assets/systemAssetFactory.cpp
)

# --- RHI LAYER (Render Hardware Interface) ---
set(SOURCE_RHI_DEVICE
    src/rhi/device/displayManager.h src/rhi/device/displayManager.cpp
    src/rhi/device/graphicsDevice.h src/rhi/device/graphicsDevice.cpp
    src/rhi/device/graphicsSettings.h
    src/rhi/device/d3d12CommandQueue.h src/rhi/device/d3d12CommandQueue.cpp
    src/rhi/device/d3d12CommandList.h src/rhi/device/d3d12CommandList.cpp
)

set(SOURCE_RHI_MEMORY
    src/rhi/memory/poolDescriptorAllocator.h src/rhi/memory/poolDescriptorAllocator.cpp
    src/rhi/memory/linearDescriptorAllocator.h src/rhi/memory/linearDescriptorAllocator.cpp
    src/rhi/memory/dynamicBufferManager.h src/rhi/memory/dynamicBufferManager.cpp
    src/rhi/memory/stagingManager.h src/rhi/memory/stagingManager.cpp
    src/rhi/memory/bindlessRegistry.h src/rhi/memory/bindlessRegistry.cpp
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

# --- RENDERER LAYER (High-level Pipeline) ---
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
)

set(SOURCE_RENDERER_CORE
    src/renderer/dx12Renderer.h src/renderer/dx12Renderer.cpp
    src/renderer/vertex.h src/renderer/renderContracts.h
    src/renderer/memory/textureDesc.h src/renderer/memory/bufferDesc.h
    src/renderer/memory/renderTargetManager.h src/renderer/memory/renderTargetManager.cpp
    src/renderer/materials/materialManager.h
)

# --- COMPUTE LAYER (CUDA & GPGPU) ---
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

set(SOURCE_COMPUTE_SVO
    src/compute/svo/svoManager.h src/compute/svo/svoManager.cpp
    src/compute/svo/voxelizer.h src/compute/svo/voxelizer.cpp
    src/compute/svo/voxelizeContracts.h
    src/compute/svo/mcContracts.h
    src/compute/svo/voxelRenderManager.h src/compute/svo/voxelRenderManager.cpp
    src/compute/svo/meshBuilder.h src/compute/svo/meshBuilder.cpp
    #src/compute/svo/voxelCompressorContracts.h
    #src/compute/svo/voxelBlockCompressor.h src/compute/svo/voxelBlockCompressor.cpp
    #src/compute/svo/lossless8BitCodec.h src/compute/svo/lossless8BitCodec.cpp
    #src/compute/graph/nodes/VoxelizationNode.h
)

set(SOURCE_COMPUTE_CUDA
    src/compute/cuda/сudaScratchAllocator.h
    src/compute/cuda/cudaAlgorithm.h
    src/compute/cuda/pyramidBuilder.h src/compute/cuda/pyramidBuilder.cpp
    src/compute/cuda/voxelEncoder.h src/compute/cuda/voxelEncoder.cpp
)

set(SOURCE_COMPUTE_DEBUG
    src/compute/debug/dumpIntermediateBuffers.h
    src/compute/debug/dumpIntermediateBuffers.cpp
)

set(SOURCE_COMPUTE
    ${SOURCE_COMPUTE_CORE}
    ${SOURCE_COMPUTE_GRAPH}
    ${SOURCE_COMPUTE_SVO}
    ${SOURCE_COMPUTE_CUDA}
    ${SOURCE_COMPUTE_DEBUG}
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
)

# --- FINAL COMBINATION ---
set(ENGINE_SOURCES
    ${SOURCE_CORE} 
    ${SOURCE_SCENE} 
    ${SOURCE_INPUT} 
    ${SOURCE_ASSETS} 
    ${SOURCE_COMPUTE}
    ${SOURCE_RHI_DEVICE} 
    ${SOURCE_RHI_MEMORY} 
    ${SOURCE_RHI_PIPELINE} 
    ${SOURCE_RHI_RESOURCES}
    ${SOURCE_RENDERER_GRAPH} 
    ${SOURCE_RENDERER_PASSES} 
    ${SOURCE_RENDERER_CORE}
)