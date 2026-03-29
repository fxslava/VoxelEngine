cmake_minimum_required(VERSION 3.15)
project(DX12App LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Configuration Types setup
if(CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_CONFIGURATION_TYPES "Debug;Release;Retail" CACHE STRING "Available configurations" FORCE)
endif()

# ---------------------------------------------------------------------------
# Source Files Definition (Organized by modules)
# ---------------------------------------------------------------------------

# Main Entry
set(SOURCE_ROOT
    src/main.cpp
)

# Core Module (Windowing, Interfaces)
set(SOURCE_CORE
    src/core/window.h
    src/core/window.cpp
    src/core/iRenderer.h
    src/core/dxHelper.h
    src/core/debugVariable.h
    src/core/debugRegistry.h
    src/core/debugRegistry.cpp
    src/core/transform.h
    src/core/camera.h
)

# Graphics Module - Hardware & Core Systems
set(SOURCE_GRAPHICS_BASE
    src/graphics/graphicsDevice.h
    src/graphics/graphicsDevice.cpp
    src/graphics/graphicsSettings.h
    src/graphics/gpuResource.h
    src/graphics/gpuResource.cpp
    src/graphics/gpuTexture.h
    src/graphics/gpuTexture.cpp
    src/graphics/dx12Renderer.h
    src/graphics/dx12Renderer.cpp
    src/graphics/renderGraph/rgBuilder.h
    src/graphics/renderGraph/rgHandle.h
    src/graphics/renderGraph/renderGraph.h
    src/graphics/renderGraph/renderGraph.cpp
    src/graphics/textureDesc.h
    src/graphics/bufferDesc.h
    src/graphics/renderTargetManager.h
    src/graphics/renderTargetManager.cpp
    src/graphics/staticMesh.h
    src/graphics/staticMesh.cpp
    src/graphics/bindlessRegistry.h
    src/graphics/bindlessRegistry.cpp
)

# Graphics Module - Command Management
set(SOURCE_GRAPHICS_COMMANDS
    src/graphics/commandInterfaces.h
    src/graphics/d3d12CommandQueue.h
    src/graphics/d3d12CommandQueue.cpp
    src/graphics/d3d12CommandList.h
    src/graphics/d3d12CommandList.cpp
)

# Graphics Module - Pipeline & Shaders
set(SOURCE_GRAPHICS_PIPELINE
    src/graphics/shaderSystem.h
    src/graphics/shaderSystem.cpp
    src/graphics/psoSystem.h
    src/graphics/psoSystem.cpp
    src/graphics/rootSignatureBuilder.h
    src/graphics/rootSignatureBuilder.cpp
    src/graphics/shaderReflector.h
    src/graphics/shaderReflector.cpp
)

# Graphics Module - Memory & Descriptors
set(SOURCE_GRAPHICS_MEMORY
    src/graphics/poolDescriptorAllocator.h
    src/graphics/poolDescriptorAllocator.cpp
    src/graphics/linearDescriptorAllocator.h
    src/graphics/linearDescriptorAllocator.cpp
    src/graphics/dynamicBufferManager.h
    src/graphics/dynamicBufferManager.cpp
    src/graphics/stagingManager.h
    src/graphics/stagingManager.cpp
)

# Combine all sources for the target
set(ALL_SOURCES 
    ${SOURCE_ROOT}
    ${SOURCE_CORE}
    ${SOURCE_GRAPHICS_BASE}
    ${SOURCE_GRAPHICS_COMMANDS}
    ${SOURCE_GRAPHICS_PIPELINE}
    ${SOURCE_GRAPHICS_MEMORY}
)

# ---------------------------------------------------------------------------
# Visual Studio Filters (IDE Organization)
# ---------------------------------------------------------------------------
source_group("Root" FILES ${SOURCE_ROOT})
source_group("Core" FILES ${SOURCE_CORE})
source_group("Graphics\\Base" FILES ${SOURCE_GRAPHICS_BASE})
source_group("Graphics\\Commands" FILES ${SOURCE_GRAPHICS_COMMANDS})
source_group("Graphics\\Pipeline" FILES ${SOURCE_GRAPHICS_PIPELINE})
source_group("Graphics\\Memory" FILES ${SOURCE_GRAPHICS_MEMORY})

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

# ---------------------------------------------------------------------------
# Executable and Dependencies
# ---------------------------------------------------------------------------
add_executable(${PROJECT_NAME} WIN32 ${ALL_SOURCES} ${IMGUI_SOURCES})

target_include_directories(${PROJECT_NAME} PRIVATE 
    src
    ${d3d12memoryallocator_SOURCE_DIR}/include
    ${agilitysdk_SOURCE_DIR}/build/native/include
    ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends
)

target_link_libraries(${PROJECT_NAME} PRIVATE
    d3d12.lib dxgi.lib d3dcompiler.lib dxguid.lib
    D3D12MemoryAllocator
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
endif()

# ---------------------------------------------------------------------------
# Post-Build Steps: Asset Management
# ---------------------------------------------------------------------------
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${PROJECT_NAME}>/shaders"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/shaders.hlsl"
    "$<TARGET_FILE_DIR:${PROJECT_NAME}>/shaders/shaders.hlsl"
    COMMENT "Organizing assets in output directory..."
)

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