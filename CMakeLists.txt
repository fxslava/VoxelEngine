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
)

# Graphics Module - Hardware & Core Systems
set(SOURCE_GRAPHICS_BASE
    src/graphics/graphicsDevice.h
    src/graphics/graphicsDevice.cpp
    src/graphics/graphicsSettings.h
    src/graphics/gpuResource.h
    src/graphics/gpuResource.cpp
    src/graphics/dx12Renderer.h
    src/graphics/dx12Renderer.cpp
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

# ---------------------------------------------------------------------------
# Executable and Dependencies
# ---------------------------------------------------------------------------
add_executable(${PROJECT_NAME} WIN32 ${ALL_SOURCES})

target_include_directories(${PROJECT_NAME} PRIVATE src)

target_link_libraries(${PROJECT_NAME} PRIVATE
    d3d12.lib dxgi.lib d3dcompiler.lib dxguid.lib
)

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