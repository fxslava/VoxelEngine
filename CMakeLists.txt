cmake_minimum_required(VERSION 3.15)
project(DX12App LANGUAGES CXX CUDA)

set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS} "-gencode arch=compute_75,code=compute_75")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Configuration Types setup
if(CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_CONFIGURATION_TYPES "Debug;Release;Retail" CACHE STRING "Available configurations" FORCE)
endif()

# ---------------------------------------------------------------------------
# Source Files Definition (Organized by Architectural Layers)
# ---------------------------------------------------------------------------

set(SOURCE_ROOT src/main.cpp)

# --- CORE LAYER (Foundation, System, Utils) ---
set(SOURCE_CORE
    src/core/logger.h
    src/core/logger.cpp
    src/core/debugUI.h
    src/core/window.h src/core/window.cpp
    src/core/engine.h src/core/engine.cpp
    src/core/engineContext.h
    src/core/debugVariable.h src/core/debugRegistry.h src/core/debugRegistry.cpp
    src/core/hash.h src/core/dxHelper.h src/core/iRenderer.h
    src/core/particleSystemManager.h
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
    src/renderer/materials/materialManager.h # Перенесли сюда!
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
    src/compute/graph/nodes/MarchingCubesNode.h
)

set(SOURCE_COMPUTE_SVO
    src/compute/svo/svoManager.h src/compute/svo/svoManager.cpp
    src/compute/svo/voxelizer.h src/compute/svo/voxelizer.cpp
    src/compute/svo/voxelizeContracts.h
    src/compute/svo/mcContracts.h
    src/compute/svo/voxelRenderManager.h src/compute/svo/voxelRenderManager.cpp
    src/compute/svo/meshBuilder.h src/compute/svo/meshBuilder.cpp
)

set(SOURCE_COMPUTE_CUDA
    src/compute/cuda/cudaAlgorithm.h
    src/compute/cuda/pyramidBuilder.h src/compute/cuda/pyramidBuilder.cpp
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

# --- KERNELS (CUDA & GPGPU) ---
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
    # "src/kernels/erosion.cu"
)

# Combine all sources
set(ALL_SOURCES
    ${SOURCE_ROOT} ${SOURCE_CORE} ${SOURCE_SCENE} ${SOURCE_INPUT} ${SOURCE_ASSETS} ${SOURCE_COMPUTE}
    ${SOURCE_RHI_DEVICE} ${SOURCE_RHI_MEMORY} ${SOURCE_RHI_PIPELINE} ${SOURCE_RHI_RESOURCES}
    ${SOURCE_RENDERER_GRAPH} ${SOURCE_RENDERER_PASSES} ${SOURCE_RENDERER_CORE}
)

# ---------------------------------------------------------------------------
# Visual Studio Filters (IDE Organization)
# ---------------------------------------------------------------------------
source_group("Root" FILES ${SOURCE_ROOT})
source_group("Core" FILES ${SOURCE_CORE})
source_group("Scene" FILES ${SOURCE_SCENE})
source_group("Input" FILES ${SOURCE_INPUT})
source_group("Assets" FILES ${SOURCE_ASSETS})
source_group("Kernels" FILES ${CUDA_KERNELS})
source_group("Compute\\Core"   FILES ${SOURCE_COMPUTE_CORE})
source_group("Compute\\Graph"  FILES ${SOURCE_COMPUTE_GRAPH})
source_group("Compute\\SVO"    FILES ${SOURCE_COMPUTE_SVO})
source_group("Compute\\CUDA"   FILES ${SOURCE_COMPUTE_CUDA})
source_group("Compute\\Debug"  FILES ${SOURCE_COMPUTE_DEBUG})

source_group("Compute\\SVO" FILES
    src/compute/svo/svoManager.h src/compute/svo/svoManager.cpp
    src/compute/svo/voxelizer.h src/compute/svo/voxelizer.cpp
    src/compute/svo/voxelizeContracts.h
    src/compute/svo/mcContracts.h
    src/compute/svo/meshBuilder.h src/compute/svo/meshBuilder.cpp
    src/compute/svo/voxelCompressorContracts.h
    src/compute/svo/voxelBlockCompressor.h src/compute/svo/voxelBlockCompressor.cpp
    src/compute/svo/lossless8BitCodec.h src/compute/svo/lossless8BitCodec.cpp
    src/compute/graph/nodes/VoxelizationNode.h
    src/compute/graph/nodes/MarchingCubesNode.h
)

source_group("RHI\\Device" FILES ${SOURCE_RHI_DEVICE})
source_group("RHI\\Memory" FILES ${SOURCE_RHI_MEMORY})
source_group("RHI\\Pipeline" FILES ${SOURCE_RHI_PIPELINE})
source_group("RHI\\Resources" FILES ${SOURCE_RHI_RESOURCES})

source_group("Renderer\\Graph" FILES ${SOURCE_RENDERER_GRAPH})
source_group("Renderer\\Passes" FILES ${SOURCE_RENDERER_PASSES})
source_group("Renderer\\Core" FILES ${SOURCE_RENDERER_CORE})

# ==========================================
# CUDA Toolkit
# ==========================================
find_package(CUDAToolkit REQUIRED)

# =========================================
# Package Management (FetchContent)
# =========================================
include(FetchContent)

FetchContent_Declare(
    D3D12MemoryAllocator
    GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/D3D12MemoryAllocator.git
    GIT_TAG        v2.0.1
)
FetchContent_MakeAvailable(D3D12MemoryAllocator)

# =========================================
# DirectX 12 Agility SDK (Pre-compiled binaries & modern modular headers)
# =========================================
FetchContent_Declare(
    AgilitySDK
    URL "https://www.nuget.org/api/v2/package/Microsoft.Direct3D.D3D12/1.614.0#.zip"
)
FetchContent_GetProperties(AgilitySDK)
if(NOT agilitysdk_POPULATED)
    FetchContent_Populate(AgilitySDK)
endif()

# =========================================
# Profiling Options
# =========================================
option(ENABLE_PROFILING "Enable GPU Profiling Markers (PIX/RenderDoc)" ON)

if(ENABLE_PROFILING)
    message(STATUS "GPU Profiling is ENABLED")
    
    FetchContent_Declare(
        WinPixEventRuntime
        URL https://www.nuget.org/api/v2/package/WinPixEventRuntime/1.0.240308001
    )
    FetchContent_MakeAvailable(WinPixEventRuntime)

    set(RENDERDOC_API_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external/renderdoc")
    set(RENDERDOC_HEADER "${RENDERDOC_API_DIR}/renderdoc_app.h")

    if(NOT EXISTS "${RENDERDOC_HEADER}")
        message(STATUS "Downloading renderdoc_app.h from GitHub...")
        file(MAKE_DIRECTORY "${RENDERDOC_API_DIR}")
        file(DOWNLOAD 
            "https://raw.githubusercontent.com/baldurk/renderdoc/v1.x/renderdoc/api/app/renderdoc_app.h" 
            "${RENDERDOC_HEADER}"
            SHOW_PROGRESS
            STATUS DOWNLOAD_STATUS
        )
        list(GET DOWNLOAD_STATUS 0 STATUS_CODE)
        if(NOT STATUS_CODE EQUAL 0)
            message(FATAL_ERROR "Failed to download renderdoc_app.h")
        endif()
    endif()

else()
    message(STATUS "GPU Profiling is DISABLED")
endif()

# =========================================
# IMGUI
# =========================================
FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG        docking
)
FetchContent_MakeAvailable(imgui)

set(IMGUI_SOURCES
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_dx12.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_win32.cpp
)

# =========================================
# ENTT
# =========================================
include(FetchContent)

FetchContent_Declare(
    entt
    GIT_REPOSITORY https://github.com/skypjack/entt.git
    GIT_TAG        v3.13.1
)

FetchContent_MakeAvailable(entt)

# =========================================
# CGLTF (glTF 2.0 Parser)
# =========================================
FetchContent_Declare(
    cgltf
    GIT_REPOSITORY https://github.com/jkuhlmann/cgltf.git
    GIT_TAG        v1.14
)
FetchContent_MakeAvailable(cgltf)

# =========================================
# STB IMAGE (Texture Loader)
# =========================================
FetchContent_Declare(
    stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG        master
)
FetchContent_MakeAvailable(stb)

# =========================================
# JSON PARSER
# =========================================

include(FetchContent)

FetchContent_Declare(
  json
  GIT_REPOSITORY https://github.com/nlohmann/json.git
  GIT_TAG v3.11.3
)

FetchContent_MakeAvailable(json)

# =========================================
# SPDLOG (Fast C++ Logging)
# =========================================

set(SPDLOG_BUILD_TESTS OFF CACHE INTERNAL "")
set(SPDLOG_BUILD_EXAMPLE OFF CACHE INTERNAL "")

FetchContent_Declare(
    spdlog
    GIT_REPOSITORY https://github.com/gabime/spdlog.git
    GIT_TAG        v1.13.0
)
FetchContent_MakeAvailable(spdlog)

# ---------------------------------------------------------------------------
# Executable and Dependencies
# ---------------------------------------------------------------------------

# Строго запрещаем стандартному пайплайну MSBuild/CMake компилировать эти файлы в .obj
set_source_files_properties(${CUDA_KERNELS} PROPERTIES 
    HEADER_FILE_ONLY TRUE
    LANGUAGE ""             # Отключаем языковой маппинг CMake
    VS_TOOL_OVERRIDE "None" # Выключаем CUDA 13.2.targets в Visual Studio
)
add_executable(${PROJECT_NAME} WIN32 ${ALL_SOURCES} ${IMGUI_SOURCES} ${CUDA_KERNELS})

target_include_directories(${PROJECT_NAME} PRIVATE 
    src
    ${d3d12memoryallocator_SOURCE_DIR}/include
    ${agilitysdk_SOURCE_DIR}/build/native/include
    ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends
    ${entt_SOURCE_DIR}/src
    ${cgltf_SOURCE_DIR}
    ${stb_SOURCE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(${PROJECT_NAME} PRIVATE
    d3d12.lib dxgi.lib d3dcompiler.lib dxguid.lib
    D3D12MemoryAllocator
    EnTT::EnTT
    CUDA::cuda_driver
    delayimp.lib
    nlohmann_json::nlohmann_json
    spdlog::spdlog
)

if(ENABLE_PROFILING)
    target_include_directories(${PROJECT_NAME} PRIVATE 
        ${winpixeventruntime_SOURCE_DIR}/Include/WinPixEventRuntime
    )
    target_link_libraries(${PROJECT_NAME} PRIVATE
        ${winpixeventruntime_SOURCE_DIR}/bin/x64/WinPixEventRuntime.lib
    )
    target_compile_definitions(${PROJECT_NAME} PRIVATE USE_PROFILING)

    add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${winpixeventruntime_SOURCE_DIR}/bin/x64/WinPixEventRuntime.dll"
        "$<TARGET_FILE_DIR:${PROJECT_NAME}>/WinPixEventRuntime.dll"
        COMMENT "Copying WinPixEventRuntime.dll to output directory..."
    )
endif()

# ---------------------------------------------------------------------------
# MSVC Compiler & Linker Settings
# ---------------------------------------------------------------------------
if(MSVC)
    target_compile_options(${PROJECT_NAME} PRIVATE /W4)
    target_compile_definitions(${PROJECT_NAME} PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)

    # --- ИНТЕГРАЦИЯ ДЛЯ INTELLISENSE (.cu файлы) ---
    # Прописываем пути к CUDA Toolkit в VC++ Directories -> Include Directories
    set_target_properties(${PROJECT_NAME} PROPERTIES 
        VS_GLOBAL_IncludePath "${CUDAToolkit_INCLUDE_DIRS};$(IncludePath)"
    )
    # Помогаем парсеру Visual Studio распознавать специфичный синтаксис
    target_compile_definitions(${PROJECT_NAME} PRIVATE __CUDACC__)
    # -----------------------------------------------

    # Debug/Release configs
    target_compile_options(${PROJECT_NAME} PRIVATE
        $<$<CONFIG:Release>:/O2> $<$<CONFIG:Release>:/Zi> $<$<CONFIG:Release>:/Zo>
    )
    target_link_options(${PROJECT_NAME} PRIVATE
        $<$<CONFIG:Release>:/DEBUG> $<$<CONFIG:Release>:/OPT:REF> $<$<CONFIG:Release>:/OPT:ICF>
    )

    # Retail config
    target_compile_options(${PROJECT_NAME} PRIVATE
        $<$<CONFIG:Retail>:/O2> $<$<CONFIG:Retail>:/GL> $<$<CONFIG:Retail>:/Gw> $<$<CONFIG:Retail>:/GS->
    )
    target_compile_definitions(${PROJECT_NAME} PRIVATE $<$<CONFIG:Retail>:NDEBUG RETAIL_BUILD>)
    target_link_options(${PROJECT_NAME} PRIVATE
        $<$<CONFIG:Retail>:/LTCG> $<$<CONFIG:Retail>:/OPT:REF> $<$<CONFIG:Retail>:/OPT:ICF>
    )
    target_link_options(${PROJECT_NAME} PRIVATE /DELAYLOAD:nvcuda.dll)
endif()

# ---------------------------------------------------------------------------
# CUDA Kernels — PTX Compilation (Intermediate)
# ---------------------------------------------------------------------------

# Промежуточная папка
set(PTX_INTERMEDIATE_DIR "${CMAKE_CURRENT_BINARY_DIR}/ptx_intermediate")

foreach(KERNEL_RELATIVE_PATH ${CUDA_KERNELS})
    get_filename_component(_abs_source "${CMAKE_CURRENT_SOURCE_DIR}/${KERNEL_RELATIVE_PATH}" ABSOLUTE)
    get_filename_component(_kernel_name ${KERNEL_RELATIVE_PATH} NAME_WE)
    
    set(_ptx_out_path "${PTX_INTERMEDIATE_DIR}/${_kernel_name}.ptx")

    add_custom_command(
        OUTPUT "${_ptx_out_path}"
        # 1. Готовим промежуточную папку
        COMMAND ${CMAKE_COMMAND} -E make_directory "${PTX_INTERMEDIATE_DIR}"
        
        # 2. Компилируем ядро
        COMMAND ${CMAKE_CUDA_COMPILER}
                -ptx
                "${_abs_source}"
                -o "${_ptx_out_path}"
                -arch=sm_75
                --std=c++17
                -I"${CMAKE_CURRENT_SOURCE_DIR}/src"
                --machine 64
                -lineinfo
                $<$<CONFIG:Debug>:-G>
        
        # 3. Разрываем цикл! Используем $<CONFIG> вместо TARGET_FILE_DIR
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/shaders"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different 
                "${_ptx_out_path}" 
                "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/shaders/${_kernel_name}.ptx"
                
        DEPENDS "${_abs_source}"
        VERBATIM
        COMMENT "Compiling and deploying CUDA Kernel: ${_kernel_name}.ptx to $<CONFIG>/shaders"
    )
    list(APPEND KERNEL_PTX_FILES "${_ptx_out_path}")
endforeach()

add_custom_target(CompileKernels ALL DEPENDS ${KERNEL_PTX_FILES})
add_dependencies(${PROJECT_NAME} CompileKernels)

# ---------------------------------------------------------------------------
# Post-Build: Unified shaders/ directory (HLSL + PTX рядом с .exe)
# ---------------------------------------------------------------------------
# Все runtime-шейдеры и ядра живут в одной папке shaders/ рядом с бинарём.
# Каждая конфигурация (Debug/Release/Retail) получает свою копию через
# $<TARGET_FILE_DIR>, поэтому ничего не перетирается.

set(HLSL_SHADER_SOURCES
    src/shaders/common.hlsli
    src/shaders/pbr.hlsl
    src/shaders/lighting.hlsl
    src/shaders/taa.hlsl
    src/shaders/postprocess.hlsl
    src/shaders/compute_tess.hlsl
    src/shaders/generate_mips.hlsl
    src/shaders/particles.hlsl
)

add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${PROJECT_NAME}>/shaders"
    COMMENT "Creating shaders/ directory..."
)

# Копируем все HLSL/HLSLI
foreach(_shader ${HLSL_SHADER_SOURCES})
    get_filename_component(_shader_name ${_shader} NAME)
    add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/${_shader}"
            "$<TARGET_FILE_DIR:${PROJECT_NAME}>/shaders/${_shader_name}"
    )
endforeach()

# Перебираем каждый сгенерированный PTX и копируем индивидуально
foreach(_ptx ${KERNEL_PTX_FILES})
    get_filename_component(_ptx_name "${_ptx}" NAME)
    add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${_ptx}"
            "$<TARGET_FILE_DIR:${PROJECT_NAME}>/shaders/${_ptx_name}"
        COMMENT "Deploying PTX: ${_ptx_name} -> shaders/"
    )
endforeach()

# ---------------------------------------------------------------------------
# Post-Build: Agility SDK
# ---------------------------------------------------------------------------
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${PROJECT_NAME}>/D3D12"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${agilitysdk_SOURCE_DIR}/build/native/bin/x64/D3D12Core.dll"
        "$<TARGET_FILE_DIR:${PROJECT_NAME}>/D3D12/D3D12Core.dll"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${agilitysdk_SOURCE_DIR}/build/native/bin/x64/d3d12SDKLayers.dll"
        "$<TARGET_FILE_DIR:${PROJECT_NAME}>/D3D12/d3d12SDKLayers.dll"
    COMMENT "Deploying DirectX 12 Agility SDK binaries..."
)

# ---------------------------------------------------------------------------
# Post-Build: DXC Runtime DLLs
# ---------------------------------------------------------------------------
find_program(DXC_EXE NAMES dxc)

if(DXC_EXE)
    get_filename_component(DXC_DIR "${DXC_EXE}" DIRECTORY)
    set(DXCOMPILER_DLL "${DXC_DIR}/dxcompiler.dll")
    set(DXIL_DLL "${DXC_DIR}/dxil.dll")

    if(EXISTS "${DXCOMPILER_DLL}" AND EXISTS "${DXIL_DLL}")
        message(STATUS "Found DXC environment at: ${DXC_DIR}")
        add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${DXCOMPILER_DLL}" $<TARGET_FILE_DIR:${PROJECT_NAME}>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${DXIL_DLL}" $<TARGET_FILE_DIR:${PROJECT_NAME}>
            COMMENT "Copying dxcompiler.dll and dxil.dll to output directory..."
        )
    else()
        message(WARNING "DXC DLLs not found next to dxc.exe! Runtime shader compilation will fail.")
    endif()
else()
    message(WARNING "dxc.exe not found in PATH or SDK! Ensure Windows SDK is installed.")
endif()