cmake_minimum_required(VERSION 3.15)
project(DX12App LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_CONFIGURATION_TYPES "Debug;Release;Retail" CACHE STRING "Available configurations" FORCE)
endif()

set(CMAKE_CXX_FLAGS_RETAIL "${CMAKE_CXX_FLAGS_RELEASE}" CACHE STRING "C++ flags for Retail")
set(CMAKE_C_FLAGS_RETAIL "${CMAKE_C_FLAGS_RELEASE}" CACHE STRING "C flags for Retail")
set(CMAKE_EXE_LINKER_FLAGS_RETAIL "${CMAKE_EXE_LINKER_FLAGS_RELEASE}" CACHE STRING "Linker flags for Retail")

# Explicitly list source files (better practice than GLOB)
set(SOURCES
    src/main.cpp
    src/core/window.cpp
    src/graphics/dx12Renderer.cpp
    src/graphics/linearDescriptorAllocator.cpp
    src/graphics/poolDescriptorAllocator.cpp
    src/graphics/d3d12CommandQueue.cpp
    src/graphics/d3d12CommandList.cpp
    src/graphics/shaderSystem.cpp
    src/graphics/psoSystem.cpp
    src/graphics/rootSignatureBuilder.cpp
    src/graphics/shaderReflector.cpp
    src/graphics/dynamicBufferManager.cpp
    src/graphics/gpuResource.cpp
    src/graphics/graphicsDevice.cpp
)

add_executable(${PROJECT_NAME} WIN32 ${SOURCES})

# Make 'src' the root for includes
target_include_directories(${PROJECT_NAME} PRIVATE src)

target_link_libraries(${PROJECT_NAME} PRIVATE
    d3d12.lib dxgi.lib d3dcompiler.lib dxguid.lib
)

if(MSVC)
    target_compile_options(${PROJECT_NAME} PRIVATE /W4)
    target_compile_definitions(${PROJECT_NAME} PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)

    target_compile_options(${PROJECT_NAME} PRIVATE
        $<$<CONFIG:Release>:/O2> $<$<CONFIG:Release>:/Zi> $<$<CONFIG:Release>:/Zo>
    )
    target_link_options(${PROJECT_NAME} PRIVATE
        $<$<CONFIG:Release>:/DEBUG> $<$<CONFIG:Release>:/OPT:REF> $<$<CONFIG:Release>:/OPT:ICF>
    )

    target_compile_options(${PROJECT_NAME} PRIVATE
        $<$<CONFIG:Retail>:/O2> $<$<CONFIG:Retail>:/GL> $<$<CONFIG:Retail>:/Gw> $<$<CONFIG:Retail>:/GS->
    )
    target_compile_definitions(${PROJECT_NAME} PRIVATE $<$<CONFIG:Retail>:NDEBUG RETAIL_BUILD>)
    target_link_options(${PROJECT_NAME} PRIVATE
        $<$<CONFIG:Retail>:/LTCG> $<$<CONFIG:Retail>:/OPT:REF> $<$<CONFIG:Retail>:/OPT:ICF>
    )
endif()

# =========================================
# Post-Build Steps: Copying Assets
# =========================================
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/shaders.hlsl"
    "$<TARGET_FILE_DIR:${PROJECT_NAME}>/shaders/shaders.hlsl"
    COMMENT "Copying shaders to output directory..."
)